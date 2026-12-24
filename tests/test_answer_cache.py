"""The answer cache, single-flight and the query-embedding LRU."""

import json
import re
import threading
import time

import httpx
import pytest

from citetrail import answer_cache
from citetrail.contract import REFUSAL, Answer, Citation
from ingest_support import Api, body
from load_support import FakeModel
from load_support import body as ask
from test_load_server import in_threads, post, until

FOUND = Answer("cited", "x", [Citation("p", "d", "h", "2026-01-01", None, "t")])


def declined(code):
    return Answer("replaced", REFUSAL, failures=[code])


# --- unit ---------------------------------------------------------------------------------------


def req(**kw):
    return {"query": "late fee?", "labels": ["public"], "tags": [], **kw}


def test_unit_the_key_changes_with_every_field_that_changes_the_answer():
    base = answer_cache.key(req(), "v1")
    changed = [
        answer_cache.key(req(query="other"), "v1"),
        answer_cache.key(req(), "v2"),
        answer_cache.key(req(labels=["public", "verified"]), "v1"),
        answer_cache.key(req(tags=["t"]), "v1"),
        answer_cache.key(req(as_of="2025-06-01"), "v1"),
        answer_cache.key(req(include_superseded=True), "v1"),
    ]
    assert len({base, *changed}) == 7


def test_unit_the_key_ignores_spacing_unicode_form_and_what_only_cuts_the_response():
    base = answer_cache.key(req(query="late fee?"), "v1")
    assert answer_cache.key(req(query="  late \t fee?\n"), "v1") == base
    assert answer_cache.key(req(query="late\xa0fee?"), "v1") == base  # NFKC
    assert answer_cache.key(req(max_items=3, deadline_ms=9, want_draft=True), "v1") == base
    assert answer_cache.key(req(include_superseded=False), "v1") == base
    assert answer_cache.key(req(query="Late fee?"), "v1") != base  # case may change a meaning


@pytest.mark.parametrize(
    "answer, degraded, want",
    [
        (FOUND, False, True), (FOUND, True, False),
        (declined("model_declined"), False, True), (declined("uncited"), False, True),
        (declined("quote"), False, True), (declined("input_too_long"), False, True),
        (declined("deadline"), False, False), (declined("step_limit"), False, False),
        (declined("model_declined"), True, False),
    ],
)  # fmt: skip
def test_unit_only_found_and_final_none_are_cacheable(answer, degraded, want):
    assert answer_cache.cacheable(answer, degraded) is want


def test_unit_ttl_and_the_entry_bound():
    now = [0.0]
    cache = answer_cache.AnswerCache(10, max_entries=2, clock=lambda: now[0])
    cache.put("a", FOUND)
    assert cache.get("a") is FOUND
    now[0] = 10.0
    assert cache.get("a") is None  # expired at ttl
    cache.put("a", FOUND)
    cache.put("b", FOUND)
    cache.put("c", FOUND)
    assert cache.get("a") is None and cache.get("b") is FOUND  # the oldest went


def test_unit_a_zero_ttl_keeps_nothing():
    cache = answer_cache.AnswerCache(0)
    cache.put("a", FOUND)
    assert cache.get("a") is None


# --- integration: the cache over HTTP -------------------------------------------------------------


def test_int_a_repeat_is_answered_from_the_cache_and_is_identical(serve):
    model, _, url = serve(FakeModel(), cache_ttl_s=60)
    first, second = post(url, ask(0)), post(url, ask(0, query="  late fee 0?"))
    assert first.status_code == 200 and first.json()["status"] == "found"
    assert second.json() == first.json() and model.requests == 1


def test_int_a_cache_hit_is_logged_with_counters_and_no_question_text(serve, capsys):
    _, _, url = serve(FakeModel(), cache_ttl_s=60)
    post(url, ask(0))
    post(url, ask(0))
    err = capsys.readouterr().err
    assert re.search(r"POST /v1/ground 200 \d+ms cache=hit hits=1 misses=1", err)
    assert "late fee 0" not in err


def test_int_each_caller_still_gets_their_own_max_items_cut(serve):
    model, _, url = serve(FakeModel(), cache_ttl_s=60)
    post(url, ask(0, max_items=1))
    assert post(url, ask(0, max_items=5)).status_code == 200 and model.requests == 1


@pytest.mark.parametrize(
    "other",
    [{"labels": ["public", "verified"]}, {"as_of": "2026-06-01"}, {"include_superseded": True}],
)
def test_int_a_different_label_set_edition_or_date_is_a_different_question(serve, other):
    model, _, url = serve(FakeModel(), cache_ttl_s=60)
    post(url, ask(0))
    assert post(url, ask(0, **other)).status_code == 200 and model.requests == 2


def test_int_a_zero_ttl_turns_the_cache_off(serve):
    model, _, url = serve(FakeModel(), cache_ttl_s=0)
    post(url, ask(0))
    post(url, ask(0))
    assert model.requests == 2


def test_int_a_deadline_answer_is_never_cached(serve):
    model, _, url = serve(FakeModel(delay=5), cache_ttl_s=60)
    assert post(url, ask(0, deadline_ms=200)).json()["reason"] == "deadline"
    model.delay = 0
    again = post(url, ask(0))
    assert again.json()["status"] == "found" and model.requests == 2


def test_int_an_outage_is_not_cached(serve):
    class Down(FakeModel):
        def chat(self, messages, json_mode=False, **opts):
            if self.text == "down":
                raise ValueError("model down")
            return super().chat(messages, json_mode, **opts)

    model, _, url = serve(Down(text="down"), cache_ttl_s=60)
    assert post(url, ask(0)).status_code == 503
    model.text = "The fee is £12."
    assert post(url, ask(0)).json()["status"] == "found"


def test_int_a_degraded_search_is_not_cached(serve):
    model, server, url = serve(FakeModel(), cache_ttl_s=60)
    server.backend.retriever.degraded = lambda: True
    post(url, ask(0))
    post(url, ask(0))
    assert model.requests == 2


def test_int_a_final_none_is_cached(serve):
    model, _, url = serve(FakeModel(text="a figure that is not in the file: £99"), cache_ttl_s=60)
    first, second = post(url, ask(0)), post(url, ask(0))
    assert first.json()["status"] == "none" and second.json() == first.json()
    assert model.requests == 1


# --- single-flight --------------------------------------------------------------------------------


def test_int_identical_questions_in_flight_share_one_model_call(serve):
    gate = threading.Event()
    model, _, url = serve(FakeModel(hold=gate), queue_max=10, cache_ttl_s=0)
    threads, out = in_threads(lambda i: post(url, ask(0, deadline_ms=60_000)), 6)
    assert until(lambda: model.active == 1)
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(10)
    assert [r.status_code for r in out] == [200] * 6 and model.requests == 1
    assert len({json.dumps(r.json(), sort_keys=True) for r in out}) == 1


def test_int_one_waiter_leaving_does_not_abort_the_shared_call(serve):
    gate = threading.Event()
    model, _, url = serve(FakeModel(hold=gate), queue_max=10)
    stay = threading.Thread(target=lambda: post(url, ask(0, deadline_ms=60_000)))
    stay.start()
    assert until(lambda: model.active == 1)
    with pytest.raises(httpx.ReadTimeout):
        post(url, ask(0, deadline_ms=60_000), timeout=0.3)  # a second waiter joins, then leaves
    time.sleep(0.2)
    assert not model.aborted.is_set()
    gate.set()
    stay.join(10)
    assert model.requests == 1


def _quick(url):
    try:
        post(url, ask(0, deadline_ms=60_000), timeout=0.4)
    except httpx.ReadTimeout:
        return "gone"


def test_int_the_last_waiter_leaving_aborts_the_call(serve):
    model, _, url = serve(FakeModel(delay=30), queue_max=10)
    threads, _ = in_threads(lambda i: _quick(url), 3)
    for t in threads:
        t.join(10)
    assert model.aborted.wait(5) and model.requests == 1


def test_int_a_follower_with_more_time_asks_again_when_the_shared_answer_ran_out_of_time(serve):
    model, _, url = serve(FakeModel(delay=0.4), queue_max=10, cache_ttl_s=0)
    threads, out = in_threads(lambda i: post(url, ask(0, deadline_ms=300)), 1)
    assert until(lambda: model.active >= 1)
    follower = post(url, ask(0, deadline_ms=20_000))
    threads[0].join(10)
    assert out[0].json()["reason"] == "deadline"
    assert follower.json()["status"] == "found" and model.requests == 2


# --- index_version in the key: a swap or a withdrawal ends the old answers ---------------------


def test_int_an_ingest_swap_and_a_withdrawal_end_the_cached_answer(api: Api):
    assert api.put().status_code == 200
    llm, calls = api.server.backend.llm, []
    real = llm.chat
    llm.chat = lambda *a, **k: calls.append(1) or real(*a, **k)
    first = api.ground()
    assert first.json()["status"] == "found" and api.ground().json() == first.json()
    asked = len(calls)
    assert asked == 2  # open, answer: the repeat came from the cache
    new = "# Card fees\n\nThe late payment fee is £12. A second line.\n"
    assert api.put(doc=body(new, revision=2)).status_code == 200
    second = api.ground()
    assert second.json()["index_version"] != first.json()["index_version"]
    assert len(calls) == asked + 2  # the swap made the old answer unreachable
    assert api.delete().status_code == 200
    assert api.ground().json()["status"] == "none"
