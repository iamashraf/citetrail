"""The load test harness against a fake model with a realistic (scaled-down) service time.

One model run is two calls of 25 ms: 50 ms of service on one slot, so 1.5 s of deadline holds about
30 runs. What the runs below prove is the shape, not a speed: callers are answered or refused at
once, none waits past its deadline, no refusal is a 200 none/deadline, and identical questions
cost one model run.
"""

import importlib.util
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from load_support import TOKEN, FakeModel

SPEC = importlib.util.spec_from_file_location(
    "loadtest", Path(__file__).parent.parent / "scripts" / "loadtest.py"
)
loadtest = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loadtest)
DEADLINE = 1500


@pytest.fixture
def rig(serve):
    def start(distinct=0, **kw):
        model, server, url = serve(
            FakeModel(delay=0.025), queue_max=64, min_service_s=0.05, service_s=0.05, **kw
        )
        http = httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {TOKEN}"}, trust_env=False, timeout=10
        )
        send = loadtest.sender(http, ["public"], DEADLINE)

        def wave(callers, distinct=distinct):
            size = distinct or callers
            before = loadtest.load_of(http)
            start = time.perf_counter()
            results = loadtest.run_wave(send, callers, lambda i: f"late fee for plan {i % size}?")
            wall = time.perf_counter() - start
            return results, loadtest.summarise(results, wall, before, loadtest.load_of(http)), wall

        return model, wave

    return start


@pytest.fixture
def real_ratio(serve):
    """Production is 2.5 s of service against a 5 s deadline. This is that, scaled by 1/10."""

    def start():
        model, server, url = serve(
            FakeModel(delay=0.125), queue_max=64, min_service_s=0.1, service_s=0.25, cache_ttl_s=0
        )
        http = httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {TOKEN}"}, trust_env=False, timeout=10
        )
        send = loadtest.sender(http, ["public"], 500)

        def wave(callers):
            before = loadtest.load_of(http)
            begin = time.perf_counter()
            results = loadtest.run_wave(send, callers, lambda i: f"late fee for plan {i}?")
            wall = time.perf_counter() - begin
            report = loadtest.summarise(results, wall, before, loadtest.load_of(http))
            report["slot_utilisation_measured"] = round(model.busy_s / wall, 2)
            print("real-ratio wave", json.dumps(report))
            return report

        return model, wave

    return start


@pytest.mark.parametrize("callers", [10, 20, 50])
def test_int_at_the_real_ratio_most_callers_are_shed_early_and_none_get_a_late_none(
    real_ratio, callers
):
    model, wave = real_ratio()
    report = wave(callers)
    assert report["answered"] + report["shed_503"] == callers and report["answered"] >= 1
    assert report["none_deadline"] == 0 and report["busy_429"] == 0 and report["failed"] == 0
    assert report["shed_503"] >= callers - 4  # about two fit in 5 s of a 2.5 s model
    assert report["shed_p95_ms"] < 250  # refused with time left
    assert report["all_p99_ms"] < 500 + 150  # and nobody waits past the deadline
    assert model.peak == 1 and report["server_shed_total"] == report["shed_503"]


def test_int_10_callers_are_all_answered_inside_the_deadline(rig):
    model, wave = rig()
    results, report, _ = wave(10)
    assert report["answered"] == 10 and report["shed_503"] == 0 and model.peak == 1
    assert report["all_p99_ms"] < DEADLINE and report["none_deadline"] == 0


@pytest.mark.parametrize("callers", [20, 50])
def test_int_20_and_50_distinct_callers_are_answered_or_refused_at_once(rig, callers):
    model, wave = rig()
    results, report, wall = wave(callers)
    assert report["answered"] + report["shed_503"] == callers  # nobody times out, nobody 429s
    assert report["none_deadline"] == 0 and report["failed"] == 0 and report["busy_429"] == 0
    assert report["answered"] >= 15 and model.peak == 1  # the one slot never ran two at once
    assert report["all_p99_ms"] < DEADLINE + 500  # none waited past its deadline
    assert report["server_shed_total"] == report["shed_503"]
    if callers == 50:
        assert (
            report["shed_503"] >= 10 and report["shed_p95_ms"] < 0.6 * DEADLINE
        )  # refused with time left
        assert model.busy_s / wall > 0.6  # the slot was kept busy, not idle behind the queue


def test_int_50_callers_on_10_questions_cost_about_10_model_runs(rig):
    model, wave = rig(cache_ttl_s=60)
    results, report, _ = wave(50, distinct=10)
    assert report["answered"] == 50 and report["shed_503"] == 0
    assert model.requests <= 12  # single-flight and the cache: 40 callers did not run the model
    runs = model.requests
    again = wave(50, distinct=10)[1]
    # all from the cache: no model run at all. Not a speed check: a hit is slow on a starved CPU.
    assert model.requests == runs and again["answered"] == 50
    assert 1 - model.requests / 100 >= 0.85  # cache hit rate over the two waves


def test_int_the_report_has_the_numbers_a_run_needs(rig):
    _, wave = rig()
    report = wave(10)[1]
    for key in ("all_p50_ms", "all_p95_ms", "all_p99_ms", "shed_503", "fast_rate",
                "server_shed_total", "slot_utilisation_est"):  # fmt: skip
        assert key in report


def test_unit_percentile_is_nearest_rank():
    assert loadtest.percentile([], 0.5) is None
    assert loadtest.percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert loadtest.percentile(list(range(1, 101)), 0.99) == 99


def test_int_the_script_prints_no_token_or_path(serve, tmp_path, capsys):
    secret = "tok-SECRET-value-123"
    token_file = tmp_path / "token-file-NAME"
    token_file.write_text(secret + "\n")
    _, _, url = serve(FakeModel(), queue_max=8, cache_ttl_s=60)
    import citetrail.server  # noqa: F401  (the fixture's token differs: ask with the right one)

    token_file.write_text(TOKEN + "\n")
    code = loadtest.main(
        ["--url", url, "--token-file", str(token_file), "--callers", "3", "--deadline-ms", "5000"]
    )
    out = capsys.readouterr()
    assert code == 0 and '"answered": 3' in out.out
    assert TOKEN not in out.out + out.err and "token-file-NAME" not in out.out + out.err


def test_int_the_script_over_mtls_reads_cert_paths_and_prints_none(serve, pki, tmp_path, capsys):
    from citetrail.server import tls_context

    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    _, _, url = serve(FakeModel(), tls=ctx, queue_max=8)  # 2 callers at once, 1 slot: queue them
    token_file = tmp_path / "t"
    token_file.write_text(TOKEN)
    args = ["--url", url, "--token-file", str(token_file), "--ca", pki.ca, "--cert",
            pki.client.crt, "--key", pki.client.key, "--callers", "2"]  # fmt: skip
    assert loadtest.main(args) == 0
    text = capsys.readouterr()
    assert '"answered": 2' in text.out
    for secret in (TOKEN, pki.ca, pki.client.crt, pki.client.key, str(token_file)):
        assert secret not in text.out + text.err


def test_int_a_missing_token_file_exits_without_naming_the_path(tmp_path, capsys):
    with pytest.raises(SystemExit) as err:
        loadtest.main(["--url", "http://127.0.0.1:1", "--token-file", str(tmp_path / "nope")])
    assert "nope" not in str(err.value)


_ = threading
