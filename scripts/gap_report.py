"""Pure arithmetic for scripts/gap_experiment.py: per-mechanism numbers from graded rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citetrail.span_judge import rejects  # noqa: E402

SLOW = 2500  # ms: the latency budget the share is measured against
FAULTS = ("unusable", "error", "late")  # a side call that gave nothing usable (fail-open)
NAMES = ("scope_gate", "span_judge")


def calls(row: dict) -> list[tuple[str, str, int]]:
    """(mechanism, label, ms) for each side call the trace records."""
    out = []
    for line in row.get("trace", []):
        name, _, rest = line.partition(": ")
        if name in NAMES:
            label, _, ms = rest.removesuffix(" ms").rpartition(" ")
            out.append((name, label, int(ms)))
    return out


def side_ms(row: dict) -> tuple[int, int, int]:
    """(ms the side calls added, calls that ran, of which gave nothing usable)."""
    ran = [c for c in calls(row) if c[1] != "skipped"]
    return sum(c[2] for c in ran), len(ran), sum(c[1] in FAULTS for c in ran)


def pct(values: list[int], q: int) -> int:
    """Nearest-rank percentile."""
    return sorted(values)[max(0, -(-q * len(values) // 100) - 1)] if values else 0


def summarise(base: list[dict], rows: list[dict], hard_prefix: str = "h") -> dict:
    """The per-mechanism numbers of one variant against the base rows."""
    was = {r["id"]: r["outcome"] for r in base}
    caught = [
        r["id"] for r in rows if r["outcome"] == "declined" and was.get(r["id"]) == "false_answer"
    ]
    lost = [r["id"] for r in rows if was.get(r["id"]) == "correct" and r["outcome"] != "correct"]
    ran = bad = 0
    count = {n: {"ran": 0, "skipped": 0} for n in NAMES}
    for r in rows:
        _, n, b = side_ms(r)
        ran, bad = ran + n, bad + b
        for name, label, _ in calls(r):
            count[name]["skipped" if label == "skipped" else "ran"] += 1
    paid = [side_ms(r)[0] for r in rows if side_ms(r)[1]]  # only rows where a call ran
    paid_answerable = [side_ms(r)[0] for r in rows if side_ms(r)[1] and r.get("answerable")]
    wall = [r["answer_ms"] for r in rows if "answer_ms" in r]
    # R-any, scored from the stored raw span: judge accepted, but any missing stem would reject
    any_rule = [
        r for r in rows
        if r.get("span") and r["outcome"] in ("correct", "false_answer", "confident_wrong")
        and rejects(r["span"], r["question"], r["answer"], any_stem=True)
    ]  # fmt: skip
    return {
        "false_answers": sum(r["outcome"] == "false_answer" for r in rows),
        "correct": sum(r["outcome"] == "correct" for r in rows),
        "caught": sorted(caught),
        "correct_lost": sorted(lost),
        "hard_negatives_lost": sorted(i for i in lost if i.startswith(hard_prefix)),
        "unusable_rate": round(bad / ran, 3) if ran else 0.0,
        "calls": count,
        "added_ms_p50": pct(paid, 50),
        "added_ms_p95": pct(paid, 95),
        "added_ms_p50_answerable": pct(paid_answerable, 50),
        "share_under_2_5s": round(sum(w < SLOW for w in wall) / len(wall), 3) if wall else 0.0,
        "r_any_would_catch": sorted(r["id"] for r in any_rule if r["outcome"] == "false_answer"),
        "r_any_would_lose": sorted(r["id"] for r in any_rule if r["outcome"] == "correct"),
    }


def table(base: list[dict], runs: dict[str, list[dict]], hard_prefix: str = "h") -> str:
    """One table per source file (the tune bar cannot be read off a pooled table), plus notes."""
    head = (
        "| variant | false answers | correct | caught | correct lost | hard negatives lost "
        "| unusable rate | gate ran/skipped | judge ran/skipped | added ms p50 (answerable) | p95 "
        "| share < 2.5 s | R-any would catch / lose |"
    )
    out, notes = [], []
    for source in sorted({r.get("source", "") for r in base}):
        part = [r for r in base if r.get("source", "") == source]
        out += ["", f"### {source or 'all'}", head, "|---|" + "---|" * 12]
        for name, rows in runs.items():
            rows = [r for r in rows if r.get("source", "") == source]
            s = summarise(part, rows, hard_prefix)
            g, j = s["calls"]["scope_gate"], s["calls"]["span_judge"]
            out.append(
                f"| {name} | {s['false_answers']} | {s['correct']} | {' '.join(s['caught'])} "
                f"| {' '.join(s['correct_lost'])} | {' '.join(s['hard_negatives_lost'])} "
                f"| {s['unusable_rate']} | {g['ran']}/{g['skipped']} | {j['ran']}/{j['skipped']} "
                f"| {s['added_ms_p50']} ({s['added_ms_p50_answerable']}) | {s['added_ms_p95']} "
                f"| {s['share_under_2_5s']} | {' '.join(s['r_any_would_catch'])} / "
                f"{' '.join(s['r_any_would_lose'])} |"
            )
    for name, rows in runs.items():
        total = summarise(base, rows, hard_prefix)["calls"]
        for mech, c in total.items():
            if c["skipped"] > c["ran"]:
                notes.append(
                    f"- {name}: {mech} was skipped on {c['skipped']} of {c['skipped'] + c['ran']} "
                    "rows: it does not fit this deadline. It is for the non-voice path (more time) "
                    "or needs a smaller model."
                )
    return "\n".join(out + ([""] + notes if notes else []))
