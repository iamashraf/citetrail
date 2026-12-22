"""The adapter against a live citetrail server (ephemeral port, scripted model, real synapse-docs
bundle built in tmp). Integration first, then boundaries."""

import json
import threading
import time
from pathlib import Path

import pytest
from standins import types

from adapters.synapse import CitetrailBackend, SearchUnavailable, load
from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.server import make_server
from hostkit.client import GroundClient
from hostkit.results import ProviderRejected

TOKEN = "integration-token"
CARDS = "/fees/fees-cards.md"
STAFF = "/products/offers-existing-customer-loan-rates.md"
PUBLIC_Q = "What is the debit card foreign transaction fee?"
STAFF_Q = "What is the loyalty loan rate?"
SCRIPT = {
    PUBLIC_Q: (CARDS, "The fee is 2.75% of the amount."),
    STAFF_Q: (STAFF, "The loyalty rate is 16.9% for £1,000 to £4,999."),
}


class Model:
    """Scripted: open the file for a known question, answer from it; decline anything else."""

    model = "fake"

    def __init__(self):
        self.shown, self.delay, self.questions = [], 0.0, 0
        self.lock = threading.Lock()

    def chat(self, messages, json_mode=False, **opts):
        time.sleep(self.delay)
        with self.lock:
            self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
            if len(messages) == 2:
                self.questions += 1
        question = messages[1]["content"].split("Question: ")[1].split("\n")[0]
        if question not in SCRIPT:
            return json.dumps({"action": "decline"})
        path, text = SCRIPT[question]
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": path})
        return json.dumps({"action": "answer", "answer": text, "sources": [path]})


class Citetrail:
    def __init__(self, bundle, cap=2):
        self.bundle, self.model = bundle, Model()
        self.server = make_server(OKFBackend(bundle, self.model), TOKEN, "127.0.0.1", 0, cap)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.up = True

    def kill(self):
        if self.up:
            self.server.shutdown()
            self.server.server_close()
            self.up = False


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("adapter") / "bundle"
    build(Path(__file__).parents[2] / "corpus/synapse-docs", out)
    return Bundle(out)


@pytest.fixture
def ct(bundle):
    server = Citetrail(bundle)
    yield server
    server.kill()


def make(ct, token=TOKEN, deadline_ms=10_000):
    return CitetrailBackend(GroundClient(ct.url, token, 10), deadline_ms, types)


# integration


def test_public_question_gives_a_public_passage(ct):
    got = make(ct).search(PUBLIC_Q, "unverified")
    ((p, score),) = got.passages
    assert got.status == "ok" and score == 1.0 and p.audience == "public"
    assert "2.75%" in p.text and p.passage_id.startswith("citetrail:") and p.doc_id


def test_verified_only_question_is_a_refusal_for_an_unverified_caller(ct):
    got = make(ct).search(STAFF_Q, "unverified")
    assert got.status == "not_in_context" and got.passages == []
    assert not any("16.9%" in s for s in ct.model.shown)  # the provider never read it


def test_the_same_question_is_answered_for_a_verified_caller(ct):
    ((p, _),) = make(ct).search(STAFF_Q, "verified").passages
    assert p.audience == "verified" and "16.9%" in p.text


def test_a_question_the_documents_do_not_cover_is_a_refusal_not_an_error(ct):
    got = make(ct).search("Who won the 1998 World Cup?", "verified")
    assert got.status == "not_in_context" and got.passages == []


def test_version_and_passages_follow_the_provider(ct):
    b = make(ct)
    assert b.version == ct.bundle.index_version and b.passages == [] and len(b) == 1
    b.search(PUBLIC_Q, "unverified")
    assert b.version == ct.bundle.index_version and len(b.passages) == 1
    b.search("Who won the 1998 World Cup?", "unverified")
    assert b.passages == []


def test_passage_ids_are_stable_across_searches_and_adapters(ct):
    ids = {make(ct).search(PUBLIC_Q, "unverified").passages[0][0].passage_id for _ in range(3)}
    assert len(ids) == 1


def test_without_hides_the_found_document(ct):
    b = make(ct)
    doc = b.search(PUBLIC_Q, "unverified").passages[0][0].doc_id
    assert b.without(doc).search(PUBLIC_Q, "unverified").status == "not_in_context"
    assert b.search(PUBLIC_Q, "unverified").status == "ok"


def test_load_reads_the_environment(ct, monkeypatch):
    monkeypatch.setenv("CITETRAIL_URL", ct.url)
    monkeypatch.setenv("CITETRAIL_TOKEN", TOKEN)
    backend, _, rebuild = load()
    assert rebuild is None and backend.version == ct.bundle.index_version


def test_concurrent_searches_never_cross_tiers(bundle):
    ct = Citetrail(bundle, cap=8)  # no load shedding: every search must answer
    ct.model.delay = 0.02
    b = make(ct)
    seen, lock = [], threading.Lock()

    def run(tier):
        try:
            got = b.search(STAFF_Q, tier)
            outcome = [(p.audience, tier) for p, _ in got.passages] or [("-", tier)]
        except SearchUnavailable:
            outcome = [("down", tier)]
        with lock:
            seen.extend(outcome)

    threads = [threading.Thread(target=run, args=(t,)) for t in ["unverified", "verified"] * 4]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    ct.kill()
    assert len(seen) == 8
    assert not [s for s in seen if s[0] == "verified" and s[1] == "unverified"]
    assert seen.count(("verified", "verified")) == 4 and seen.count(("-", "unverified")) == 4


# boundaries


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_empty_queries_do_not_call_the_provider(ct, query):
    before = ct.model.questions
    got = make(ct).search(query, "verified")
    assert got.status == "not_in_context" and ct.model.questions == before


@pytest.mark.parametrize("query", ["?!", "…"])
def test_punctuation_only_queries_are_a_refusal(ct, query):
    assert make(ct).search(query, "verified").status == "not_in_context"


def test_a_ten_thousand_char_query_is_refused_without_a_call_or_truncation(ct):
    b = make(ct)
    got = b.search("What is the fee? " * 600, "verified")
    assert len("What is the fee? " * 600) > 10_000
    assert got.status == "not_in_context" and ct.model.questions == 0


def test_unicode_queries_round_trip_and_decline_cleanly(ct):
    for q in ["¿Cuál es la tarifa? 💳", "日本語の質問", "Ünïcödé fée", "e" + chr(0x301) + "?"]:
        assert make(ct).search(q, "verified").status == "not_in_context"


def test_a_deadline_of_one_ms_is_search_down_not_a_refusal(ct):
    ct.model.delay = 0.05
    with pytest.raises(SearchUnavailable):
        make(ct, deadline_ms=1).search(PUBLIC_Q, "unverified")


def test_wrong_token_at_start_is_rejected(ct):
    with pytest.raises(ProviderRejected):
        make(ct, token="wrong")


def test_wrong_token_later_is_search_down_naming_no_secret(ct):
    b = make(ct)
    b._client.token = "wrong"
    with pytest.raises(SearchUnavailable, match="HTTP 401") as err:
        b.search(PUBLIC_Q, "unverified")
    assert TOKEN not in str(err.value) and "wrong" not in str(err.value)


def test_server_killed_mid_test_is_search_down_and_never_a_refusal(ct):
    b = make(ct)
    assert b.search(PUBLIC_Q, "unverified").status == "ok"
    ct.kill()
    with pytest.raises(SearchUnavailable):
        b.search(PUBLIC_Q, "unverified")
    with pytest.raises(SearchUnavailable):  # and it stays down, not cached as "none"
        b.search(STAFF_Q, "verified")


def test_top_k_reaches_the_live_provider_and_a_huge_one_is_clamped_not_rejected(ct):
    for top_k in (1, 3, 10**9):  # unclamped, the provider would answer 422
        got = make(ct).search(PUBLIC_Q, "unverified", top_k=top_k)
        assert got.status == "ok" and "2.75%" in got.passages[0][0].text
