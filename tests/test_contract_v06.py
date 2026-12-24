"""Contract 0.6: advertised limits and latency, timings_ms on request, cache bypass, shed counts."""

import threading
import time

import httpx
import pytest

from citetrail import latency
from citetrail.ground_request import validate
from load_support import TOKEN, FakeModel, body

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def post(url, payload):
    return httpx.post(url + "/v1/ground", json=payload, headers=AUTH, timeout=10, trust_env=False)


def caps(url):
    return httpx.get(url + "/v1/capabilities", headers=AUTH, trust_env=False).json()


# --- capabilities --------------------------------------------------------------------------


def test_int_capabilities_advertise_the_limits_and_flags(serve):
    _, _, url = serve(FakeModel(), slots=2, queue_max=3)
    c = caps(url)
    limits = c["limits"]
    assert c["contract"] == "0.6"
    assert limits["max_concurrency"] == limits["model_concurrency"] == 2
    assert limits["queue_max"] == c["load"]["queue_max"] == 3
    assert limits["max_inflight"] >= limits["model_concurrency"]
    assert c["supports"]["shed"] is True and c["supports"]["timings"] is True
    assert c["latency"]["window_s"] > 0 and c["latency"]["found"]["samples"] == 0
    assert "p50_ms" not in c["latency"]["found"]  # fewer than 20 calls: no numbers
    assert not {"cache_hit_rps", "retrieve_rps", "model_rps"} & set(c["load"])


# --- timings and cache ---------------------------------------------------------------------


def test_int_timings_only_when_asked(serve):
    _, _, url = serve(FakeModel(), cache_ttl_s=60)
    plain = post(url, body(1)).json()
    assert "timings_ms" not in plain and "cache" not in plain
    asked = post(url, body(2, timings=True)).json()
    t = asked["timings_ms"]
    assert set(t) == {"retrieve", "queue", "model", "verify", "total"} and asked["cache"] == "miss"
    assert all(type(v) is int and v >= 0 for v in t.values())
    assert sum(v for k, v in t.items() if k != "total") <= t["total"]


def test_int_a_cache_hit_says_so_and_has_no_model_time(serve):
    model, _, url = serve(FakeModel(), cache_ttl_s=60)
    post(url, body(3))
    hit = post(url, body(3, timings=True)).json()
    assert hit["cache"] == "hit" and hit["timings_ms"]["model"] == 0
    assert model.requests == 1


def test_int_bypass_runs_the_model_and_neither_reads_nor_fills_the_cache(serve):
    model, _, url = serve(FakeModel(), cache_ttl_s=60)
    first = post(url, body(4, cache="bypass", timings=True)).json()
    assert first["cache"] == "miss" and model.requests == 1
    second = post(url, body(4, cache="bypass")).json()  # the first did not fill the cache
    assert model.requests == 2
    assert second["status"] == first["status"] == "found"
    post(url, body(4))  # a normal call fills it ...
    post(url, body(4, cache="bypass"))  # ... and a bypass still runs the model
    assert model.requests == 4


@pytest.mark.parametrize("bad", ["skip", 1, True, None])
def test_unit_cache_accepts_only_bypass(bad):
    with pytest.raises(Exception, match="cache"):
        validate(body(5, cache=bad))
    assert validate(body(5, cache="bypass"))["cache"] == "bypass"


def test_unit_timings_must_be_a_boolean():
    with pytest.raises(Exception, match="timings"):
        validate(body(6, timings="yes"))


# --- trace id --------------------------------------------------------------------------------


def test_int_the_trace_id_of_a_request_comes_back_in_a_header(serve):
    _, _, url = serve(FakeModel(), cache_ttl_s=60)
    trace = "0af7651916cd43dd8448eb211c80319c"
    with_header = httpx.post(
        url + "/v1/ground", json=body(9), trust_env=False, timeout=10,
        headers={**AUTH, "traceparent": f"00-{trace}-b7ad6b7169203331-01"},
    )  # fmt: skip
    assert with_header.headers["X-Trace-Id"] == trace
    assert "X-Trace-Id" not in post(url, body(10)).headers


# --- shed count ----------------------------------------------------------------------------


def test_int_a_shed_is_counted_apart_from_the_latency(serve):
    gate = threading.Event()
    model, _, url = serve(FakeModel(hold=gate), slots=1, queue_max=0)
    holder = threading.Thread(target=lambda: post(url, body(7, deadline_ms=20_000)))
    holder.start()
    while model.active == 0:
        time.sleep(0.01)
    r = post(url, body(8))
    gate.set()
    holder.join()
    assert r.status_code == 429 and caps(url)["latency"]["sheds"] == 1


# --- the window ----------------------------------------------------------------------------


def test_unit_window_hides_numbers_under_20_samples_then_shows_them():
    w = latency.Window()
    for i in range(19):
        w.done("found", 1000 + i, {"retrieve": 30, "model": 900})
    assert w.latency()["found"] == {"samples": 19}
    w.done("found", 3000, {"retrieve": 30, "model": 900})
    found = w.latency()["found"]
    assert found["samples"] == 20 and found["p50_ms"] <= found["p95_ms"] == 1018


def test_unit_window_counts_a_deadline_and_a_shed_apart():
    w = latency.Window()
    w.deadline(), w.shed(), w.shed()
    got = w.latency()
    assert got["deadline_declines"] == 1 and got["sheds"] == 2 and got["found"]["samples"] == 0


def test_unit_window_forgets_calls_older_than_the_window():
    now = [0.0]
    w = latency.Window(clock=lambda: now[0], window_s=100)
    for _ in range(25):
        w.done("none", 1500, {})
    assert w.latency()["none"]["samples"] == 25
    now[0] = 101.0
    assert w.latency()["none"] == {"samples": 0}


def test_unit_rates_are_one_over_the_median_stage_time():
    w = latency.Window()
    for _ in range(20):
        w.done("found", 2500, {"retrieve": 40, "model": 2000})
        w.done("cache_hit", 10, {})
    r = w.rates(slots=1)
    assert r["model_rps"]["value"] == 0.5 and r["retrieve_rps"]["value"] == 25.0
    assert r["cache_hit_rps"]["value"] == 100.0 and r["model_rps"]["samples"] == 20
    assert w.rates(slots=2)["model_rps"]["value"] == 1.0
    assert latency.Window().rates(1) == {}
