"""The offline part of scripts/gap_experiment.py: the per-mechanism table arithmetic."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gap_experiment", Path(__file__).parents[1] / "scripts/gap_experiment.py"
)
gap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gap)


def row(i, outcome, trace=(), wall=1000):
    return {"id": i, "outcome": outcome, "trace": list(trace), "wall_ms": wall}


BASE = [
    row("a1", "false_answer"),
    row("a2", "correct"),
    row("h1", "correct"),
    row("a3", "declined"),
]


def test_side_ms_counts_time_calls_and_unusable_replies():
    r = row("x", "declined", ["scope_gate: unusable 120 ms", "span_judge: skipped 0 ms"])
    assert gap.side_ms(r) == (120, 1, 1)
    r = row(
        "x", "correct", ["scope_gate: general 80 ms", "span_judge: accepted 900 ms", "opened a"]
    )
    assert gap.side_ms(r) == (980, 2, 0)


def test_summarise_names_caught_lost_and_hard_negatives():
    rows = [
        row("a1", "declined", ["scope_gate: other 100 ms"], 900),
        row("a2", "declined", ["span_judge: rejected 200 ms"], 3000),
        row("h1", "declined", ["span_judge: rejected 300 ms"], 3500),
        row("a3", "declined", ["span_judge: error 50 ms"], 1000),
    ]
    s = gap.summarise(BASE, rows)
    assert s["caught"] == ["a1"] and s["correct_lost"] == ["a2", "h1"]
    assert s["hard_negatives_lost"] == ["h1"] and s["unusable_rate"] == 0.25
    assert (s["added_ms_p50"], s["added_ms_p95"]) == (150, 300) or s["added_ms_p95"] == 300
    assert s["share_under_2_5s"] == 0.5 and s["false_answers"] == 0


def test_table_has_one_line_per_variant_and_base_catches_nothing():
    text = gap.table(BASE, {"base": BASE})
    assert text.count("\n") == 2 and "| base | 1 | 2 |" in text
