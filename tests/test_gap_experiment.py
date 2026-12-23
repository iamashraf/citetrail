"""The offline part of scripts/gap_experiment.py: table arithmetic and the start guards."""

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rep, exp = load("gap_report"), load("gap_experiment")


def row(i, outcome, trace=(), ms=1000, **kw):
    return {"id": i, "outcome": outcome, "trace": list(trace), "answer_ms": ms, "source": "t", **kw}


BASE = [
    row("a1", "false_answer", answerable=False),
    row("a2", "correct", answerable=True),
    row("h1", "correct", answerable=True),
    row("a3", "declined", answerable=False),
]


def test_calls_and_side_ms_count_time_ran_and_unusable():
    r = row("x", "declined", ["scope_gate: unusable 120 ms", "span_judge: skipped 0 ms"])
    assert rep.side_ms(r) == (120, 1, 1)
    r = row(
        "x", "correct", ["scope_gate: general 80 ms", "span_judge: accepted 900 ms", "opened a"]
    )
    assert rep.side_ms(r) == (980, 2, 0)


def test_summarise_names_caught_lost_hard_negatives_and_pays_only_where_called():
    rows = [
        row("a1", "declined", ["scope_gate: other 100 ms"], 900, answerable=False),
        row("a2", "declined", ["span_judge: rejected 200 ms"], 3000, answerable=True),
        row("h1", "declined", ["span_judge: rejected 300 ms"], 3500, answerable=True),
        row("a3", "declined", [], 1000, answerable=False),  # no call: not in the added average
    ]
    s = rep.summarise(BASE, rows)
    assert s["caught"] == ["a1"] and s["correct_lost"] == ["a2", "h1"]
    assert s["hard_negatives_lost"] == ["h1"] and s["unusable_rate"] == 0.0
    assert (s["added_ms_p50"], s["added_ms_p95"], s["added_ms_p50_answerable"]) == (200, 300, 200)
    assert s["share_under_2_5s"] == 0.5 and s["calls"]["span_judge"] == {"ran": 2, "skipped": 0}


def test_skipped_calls_are_counted_and_flagged_as_not_fitting():
    rows = [row(f"a{i}", "false_answer", ["scope_gate: skipped 0 ms"]) for i in range(3)]
    s = rep.summarise(BASE, rows)
    assert s["calls"]["scope_gate"] == {"ran": 0, "skipped": 3} and s["added_ms_p50"] == 0
    text = rep.table(BASE, {"base": BASE, "gate": rows})
    assert "scope_gate was skipped on 3 of 3 rows" in text and "non-voice path" in text


def test_r_any_is_scored_from_the_stored_span():
    q, quote = "is there a charge for moving money", "Money moved is instant."
    rows = [row("a1", "false_answer", span="charge for moving money", question=q, answer=quote)]
    assert rep.summarise(BASE, rows)["r_any_would_catch"] == ["a1"]


def test_table_is_split_by_source_file():
    other = [row("z1", "correct", source="fresh", answerable=True)]
    text = rep.table(BASE + other, {"base": BASE + other})
    assert "### t" in text and "### fresh" in text


def test_held_out_paths_are_refused_unless_allowed():
    for name in ("answers_fresh2_sealed.jsonl", "synapse-frozen-set-v1.jsonl"):
        with pytest.raises(SystemExit, match="held out"):
            exp.check_questions([Path("data/eval") / name], False)
        exp.check_questions([Path("data/eval") / name], True)
    exp.check_questions([Path("data/eval/answers_tune.jsonl")], False)


def test_blocked_ports_are_refused_before_any_network_call(monkeypatch):
    def no_network(*a, **kw):
        raise AssertionError("a client was created for a blocked port")

    monkeypatch.setattr(exp.httpx, "Client", no_network)
    monkeypatch.setattr(exp, "refusals", no_network)
    for port in (8000, 8720, 8730, 8740, 8741):
        with pytest.raises(SystemExit, match=f"port {port}"):
            exp.check_host(f"http://127.0.0.1:{port}", {"m"})


def test_host_refusals_from_swap_or_heavy_models_stop_the_run(monkeypatch):
    monkeypatch.setattr(
        exp, "refusals", lambda http, models: ["swap used 18000 MB is above 17408 MB"]
    )
    with pytest.raises(SystemExit, match="swap used"):
        exp.check_host("http://127.0.0.1:11434", {"m"})
    monkeypatch.setattr(exp, "refusals", lambda http, models: [])
    exp.check_host("http://127.0.0.1:11434", {"m"})  # nothing to refuse: no call is made


def test_reproduction_ignores_deadline_rows(tmp_path):
    ref = tmp_path / "ref.jsonl"
    ref.write_text('{"id": "a", "outcome": "correct"}\n{"id": "b", "outcome": "correct"}\n')
    rows = [
        {"id": "a", "outcome": "declined", "failures": ["deadline"]},
        {"id": "b", "outcome": "declined", "failures": ["model_declined"]},
        {"id": "c", "outcome": "correct"},
    ]
    assert exp.reproduces(rows, ref) == ["b"]


def machine(swap_mb=1000):
    def run(cmd):
        if cmd[0] == "sysctl":
            return f"total = 19456.00M  used = {swap_mb}.00M  free = 1.00M  (encrypted)"
        return "(page size of 16384 bytes)\nPages free: 100.\nPages speculative: 10.\n"

    return run


def ps(models):
    body = {"models": [{"name": n, "size": s} for n, s in models.items()]}
    return httpx.Client(
        base_url="http://x", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    )


def test_refusals_swap_above_the_limit_and_a_foreign_heavy_model():
    host = load("latency_host")
    assert host.refusals(ps({"m": 12 * 10**9}), {"m"}, machine()) == []
    assert "swap used 18000 MB" in host.refusals(ps({}), {"m"}, machine(18000))[0]
    why = host.refusals(ps({"other": 9 * 10**9, "tiny": 10**9}), {"m"}, machine())
    assert len(why) == 1 and "another heavy model is loaded: other" in why[0]


def test_the_deadline_passes_through_timed_and_zero_means_none():
    seen = []

    class Backend:
        def answer(self, question, **kw):
            seen.append(kw)

    for ms, want in ((2300, 2300), (0, None)):
        timed = exp.Timed(Backend(), ms)
        timed.answer("q", tier="verified")
        assert seen[-1] == {"deadline_ms": want, "tier": "verified"} and timed.answer_ms >= 0
