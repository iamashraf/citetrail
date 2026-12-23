"""The server in front of a slow model: cheap routes stay fast, load is shed, callers can leave."""

import json
import re
import threading
import time

import httpx
import pytest

from citetrail.capabilities import CONTRACT
from load_support import TOKEN, FakeModel, body

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def post(url, payload, timeout=10, verify=True):
    return httpx.post(
        url + "/v1/ground", json=payload, headers=AUTH, timeout=timeout, trust_env=False,
        verify=verify,
    )  # fmt: skip


def caps(url, verify=True):
    return httpx.get(url + "/v1/capabilities", headers=AUTH, trust_env=False, verify=verify)


def until(check, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


def in_threads(fn, n):
    out = [None] * n

    def run(i):
        out[i] = fn(i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    return threads, out


# --- cheap routes never wait behind the model -----------------------------------------------


def test_int_capabilities_health_and_cache_hits_answer_fast_while_50_calls_are_queued(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    gate.set()
    _, _, url = serve(model, slots=1, queue_max=60, cache_ttl_s=60)
    assert post(url, body(0)).status_code == 200  # fills the cache
    gate.clear()
    threads, out = in_threads(lambda i: post(url, body(i + 1, deadline_ms=600_000)), 51)
    assert until(lambda: caps(url).json()["load"]["queue_depth"] >= 49)
    # The model calls stay held until gate.set(), so a route queued behind them would never
    # return: a 2 s bound proves "not behind the model" and survives a starved CPU.
    start = time.monotonic()
    got = caps(url)
    took = time.monotonic() - start
    assert took < 2 and got.json()["load"]["queue_depth"] >= 49
    for route in ("/healthz", "/readyz"):
        start = time.monotonic()
        assert httpx.get(url + route, trust_env=False).status_code == 200
        assert time.monotonic() - start < 2
    start = time.monotonic()
    hit = post(url, body(0))
    assert hit.status_code == 200 and time.monotonic() - start < 2
    gate.set()
    for t in threads:
        t.join(30)
    assert [r.status_code for r in out] == [200] * 51 and model.peak == 1


def test_int_a_burst_holds_no_more_handler_threads_than_the_bound(serve):
    gate = threading.Event()
    _, _, url = serve(FakeModel(hold=gate), slots=1, queue_max=2)
    threads, out = in_threads(lambda i: post(url, body(i, deadline_ms=600_000)), 12)
    assert until(lambda: sum(r is not None for r in out) >= 9)  # 3 held, the rest refused
    assert {r.status_code for r in out if r} == {429}  # the queue bound, not a thread per caller
    gate.set()
    for t in threads:
        t.join(30)
    assert sorted(r.status_code for r in out).count(200) == 3


# --- shedding ---------------------------------------------------------------------------------


def test_int_a_predicted_wait_past_the_deadline_is_503_overloaded_with_whole_second_retry(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=10, min_service_s=1.0, service_s=2.0)
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    r = post(url, body(1, deadline_ms=1500))  # 2 s wait + 1 s minimum > 1.5 s
    assert r.status_code == 503 and r.json()["error"] == "overloaded"
    assert (
        re.fullmatch(r"[0-9]+", r.headers["retry-after"])
        and 1 <= int(r.headers["retry-after"]) <= 300
    )
    assert caps(url).json()["load"]["shed_total"] == 1 and model.requests == 1
    gate.set()
    held.join(10)


def test_int_a_deadline_that_passes_in_the_queue_is_503_never_200_none_deadline(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=5, min_service_s=0.01, service_s=0.01)
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    r = post(url, body(1, deadline_ms=400))
    assert r.status_code == 503 and r.json()["error"] == "overloaded"
    assert caps(url).json()["load"]["queue_depth"] == 0  # its task was dropped, not left queued
    gate.set()
    held.join(10)
    assert model.requests == 1  # the dropped call never reached the model


def test_int_an_idle_server_answers_a_short_deadline_with_none_deadline_not_a_shed(serve):
    model = FakeModel(delay=2.0)
    _, _, url = serve(model, slots=1, min_service_s=5.0)
    r = post(url, body(0, deadline_ms=200))
    assert r.status_code == 200 and r.json()["reason"] == "deadline"
    assert caps(url).json()["load"]["shed_total"] == 0 and until(lambda: model.aborted.is_set())


def test_int_a_follower_with_less_time_than_the_shared_call_is_shed_at_once(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=10, min_service_s=1.0, service_s=2.0)
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    leader = threading.Thread(target=lambda: lead.append(post(url, body(1, deadline_ms=600_000))))
    lead = []
    leader.start()
    assert until(lambda: caps(url).json()["load"]["queue_depth"] == 1)
    start = time.monotonic()
    r = post(url, body(1, deadline_ms=1500))  # same question, a 2 s wait + 1 s does not fit
    assert r.status_code == 503 and r.json()["error"] == "overloaded"
    assert time.monotonic() - start < 0.3 and caps(url).json()["load"]["shed_total"] == 1
    gate.set()
    held.join(10)
    leader.join(10)
    assert lead[0].status_code == 200 and model.requests == 2  # the shared call still ran


def test_int_followers_of_a_shared_call_do_not_use_the_leaders_cap(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=4, cache_ttl_s=0)
    threads, out = in_threads(lambda i: post(url, body(0, deadline_ms=600_000)), 100)
    assert until(lambda: model.active == 1)
    time.sleep(0.3)
    gate.set()
    for t in threads:
        t.join(30)
    assert [r.status_code for r in out] == [200] * 100 and model.requests == 1


def test_int_with_no_queue_a_second_question_is_429_busy_and_a_late_follower_is_too(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, min_service_s=1.0, service_s=2.0)  # queue_max defaults to 0
    assert caps(url).json()["load"]["queue_max"] == 0
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    other = post(url, body(1, deadline_ms=600_000))  # a leader with no slot and no queue
    assert other.status_code == 429 and other.json()["error"] == "busy"
    assert re.fullmatch(r"[0-9]+", other.headers["retry-after"])
    follower = post(url, body(0, deadline_ms=1500))  # shares the run, which cannot end in time
    assert follower.status_code == 429 and follower.json()["error"] == "busy"
    assert caps(url).json()["load"]["shed_total"] == 0  # v0.3 hosts never see a 503 overloaded
    gate.set()
    held.join(10)


def test_int_with_no_queue_a_follower_with_time_shares_the_running_call(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1)
    first = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    first.start()
    assert until(lambda: model.active == 1)
    threads, out = in_threads(lambda i: post(url, body(0, deadline_ms=600_000)), 3)
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(10)
    first.join(10)
    assert [r.status_code for r in out] == [200] * 3 and model.requests == 1


def test_int_with_no_queue_no_call_waits_behind_a_full_run(serve):
    model = FakeModel(delay=0.3)
    _, _, url = serve(model, slots=1)  # queue_max 0
    depths, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            depths.append(caps(url).json()["load"]["queue_depth"])
            time.sleep(0.005)

    watcher = threading.Thread(target=watch)
    watcher.start()
    threads, out = in_threads(lambda i: post(url, body(i, deadline_ms=600_000)), 21)
    for t in threads:
        t.join(30)
    stop.set()
    watcher.join(5)
    codes = [r.status_code for r in out]
    assert set(codes) <= {200, 429} and codes.count(200) == model.requests >= 1
    assert model.peak == 1 and max(depths) == 0  # nobody was queued: served at once or told busy


# --- what a run teaches the predictor ---------------------------------------------------------


def test_int_a_model_slower_than_every_deadline_still_teaches_the_predictor(serve):
    model = FakeModel(delay=0.6, honour_timeout=True)  # a run is 1.2 s, the deadline 0.8 s
    _, _, url = serve(model, slots=1, queue_max=5, min_service_s=0.05, service_s=0.1)
    for i in range(3):
        r = post(url, body(i, deadline_ms=800))
        assert r.status_code == 200 and r.json()["reason"] == "deadline"
    load = caps(url).json()["load"]
    assert load["p50_ms"] is not None and load["p50_ms"] >= 700  # was null: never measured
    assert caps(url).json()["p95_ms"] == load["p95_ms"] is not None  # the v0.3 field agrees
    held = threading.Thread(target=lambda: post(url, body(10, deadline_ms=800)))
    held.start()
    assert until(lambda: model.active == 1)
    start = time.monotonic()
    r = post(url, body(11, deadline_ms=300))  # the average is now past 0.3 s: refused at once
    assert r.status_code == 503 and time.monotonic() - start < 0.2
    held.join(10)


def test_int_a_shared_call_runs_for_the_waiter_with_the_most_time_and_costs_one_run(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=5, min_service_s=0.05, service_s=0.05)
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    short = threading.Thread(target=lambda: shorts.append(post(url, body(1, deadline_ms=300))))
    shorts = []
    short.start()
    assert until(lambda: caps(url).json()["load"]["queue_depth"] == 1)
    follower = []
    long = threading.Thread(target=lambda: follower.append(post(url, body(1, deadline_ms=20_000))))
    long.start()
    time.sleep(0.5)  # the short caller is gone (503); the call stays queued for the long one
    gate.set()
    for t in (held, short, long):
        t.join(10)
    assert shorts[0].status_code == 503 and follower[0].json()["status"] == "found"
    assert model.requests == 2 and caps(url).json()["load"]["shed_total"] == 1


def test_int_a_half_closed_client_counts_as_gone(serve):
    import socket

    model = FakeModel(delay=30)
    _, _, url = serve(model)
    payload = json.dumps(body(0, deadline_ms=600_000)).encode()
    head = (
        f"POST /v1/ground HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n"
    ).encode()
    with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1]))) as s:
        s.sendall(head + payload)
        s.shutdown(socket.SHUT_WR)  # documented: this is read as "the client left"
        s.settimeout(5)
        assert s.recv(1024) == b""  # no reply
    assert until(lambda: caps(url).json()["load"]["queue_depth"] == 0 and model.active == 0)
    model.delay = 0
    assert post(url, body(1)).status_code == 200  # nothing was left holding the slot


# --- cancellation -----------------------------------------------------------------------------


def test_int_a_client_that_leaves_aborts_the_running_call_and_frees_the_slot(serve):
    model = FakeModel(delay=30)
    _, _, url = serve(model, slots=1)
    with pytest.raises(httpx.ReadTimeout):
        post(url, body(0, deadline_ms=600_000), timeout=0.3)
    assert model.aborted.wait(5) and until(lambda: model.active == 0)
    model.delay = 0
    assert post(url, body(1)).status_code == 200  # the slot came back


def test_int_a_client_that_leaves_the_queue_is_dropped_and_never_runs(serve):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=5)
    held = threading.Thread(target=lambda: post(url, body(0, deadline_ms=600_000)))
    held.start()
    assert until(lambda: model.active == 1)
    with pytest.raises(httpx.ReadTimeout):
        post(url, body(1, deadline_ms=600_000), timeout=0.3)
    assert until(lambda: caps(url).json()["load"]["queue_depth"] == 0)
    gate.set()
    held.join(10)
    assert model.requests == 1


def test_int_a_call_that_runs_past_its_deadline_is_aborted_and_answers_none_deadline(serve):
    model = FakeModel(delay=30)
    _, _, url = serve(model, slots=1)
    start = time.monotonic()
    r = post(url, body(0, deadline_ms=300))
    assert r.status_code == 200 and r.json()["reason"] == "deadline"
    assert time.monotonic() - start < 3 and model.aborted.wait(5)


def test_int_a_tls_client_that_leaves_aborts_the_call(serve, pki):
    import ssl

    from citetrail.server import tls_context

    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    model = FakeModel(delay=30)
    _, _, url = serve(model, tls=ctx)
    client = ssl.create_default_context(cafile=pki.ca)
    client.load_cert_chain(pki.client.crt, pki.client.key)
    with pytest.raises(httpx.ReadTimeout):
        post(url, body(0, deadline_ms=600_000), timeout=0.3, verify=client)
    assert model.aborted.wait(5)


# --- capabilities -----------------------------------------------------------------------------


def test_int_capabilities_carry_the_slots_and_a_load_object_and_keep_the_contract(serve):
    _, _, url = serve(FakeModel(), slots=3, queue_max=7)
    c = caps(url).json()
    assert c["contract"] == CONTRACT and c["limits"]["max_concurrency"] == 3
    assert c["load"] == {
        "queue_depth": 0, "queue_max": 7, "p50_ms": None, "p95_ms": None, "shed_total": 0
    }  # fmt: skip
    assert post(url, body(0)).status_code == 200
    assert caps(url).json()["load"]["p50_ms"] is not None


def test_int_no_query_text_reaches_a_log_line(serve, capsys):
    gate = threading.Event()
    model = FakeModel(hold=gate)
    _, _, url = serve(model, slots=1, queue_max=5, min_service_s=1.0, service_s=2.0)
    held = threading.Thread(
        target=lambda: post(url, body(0, query="CANARYONE held?", deadline_ms=600_000))
    )
    held.start()
    assert until(lambda: model.active == 1)
    post(url, body(1, query="CANARYTWO shed?", deadline_ms=1500))
    with pytest.raises(httpx.ReadTimeout):
        post(url, body(2, query="CANARYTHREE gone?", deadline_ms=600_000), timeout=0.2)
    gate.set()
    held.join(10)
    err = capsys.readouterr().err
    assert "CANARY" not in err and "shed queue_depth=" in err
