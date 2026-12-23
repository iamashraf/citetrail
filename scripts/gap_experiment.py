"""Replay harness for the unanswerable-gap window: scope_gate and span_judge against a live Ollama.

BY HAND ONLY. It calls the model at --base-url (no default, so nothing runs by accident) once per
question and variant, one variant at a time. Nothing here is imported by the app or the tests
except summarise(), which is pure.

  uv run python scripts/gap_experiment.py --base-url http://HOST:PORT --out reports/gap

Writes <out>/<variant>.jsonl (one graded row per question, with wall_ms and the side-call ms) and
<out>/table.md (per-mechanism table against the base variant). Rows hold question text: keep the
output out of logs and commits.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VARIANTS = {
    "base": (False, False),
    "gate": (True, False),
    "judge": (False, True),
    "both": (True, True),
}
SLOW = 2500  # ms: the latency budget the share is measured against
SIDE_FAULT = ("unusable", "error", "late")  # a side call that gave nothing usable (fail-open)


def side_ms(row: dict) -> tuple[int, int, int]:
    """(ms the side calls added, side calls that ran, of which gave nothing usable)."""
    ms = ran = bad = 0
    for line in row.get("trace", []):
        name, _, rest = line.partition(": ")
        if name in ("scope_gate", "span_judge"):
            label, _, tail = rest.rpartition(" ms")[0].rpartition(" ")
            ms += int(tail)
            if label != "skipped":
                ran += 1
                bad += label in SIDE_FAULT
    return ms, ran, bad


def _pct(values: list[int], q: int) -> int:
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
    for r in rows:
        _, n, b = side_ms(r)
        ran, bad = ran + n, bad + b
    added = [side_ms(r)[0] for r in rows]
    wall = [r["wall_ms"] for r in rows if "wall_ms" in r]
    return {
        "false_answers": sum(r["outcome"] == "false_answer" for r in rows),
        "correct": sum(r["outcome"] == "correct" for r in rows),
        "caught": sorted(caught),
        "correct_lost": sorted(lost),
        "hard_negatives_lost": sorted(i for i in lost if i.startswith(hard_prefix)),
        "unusable_rate": round(bad / ran, 3) if ran else 0.0,
        "added_ms_p50": _pct(added, 50),
        "added_ms_p95": _pct(added, 95),
        "share_under_2_5s": round(sum(w < SLOW for w in wall) / len(wall), 3) if wall else 0.0,
    }


def table(base: list[dict], runs: dict[str, list[dict]], hard_prefix: str = "h") -> str:
    lines = [
        "| variant | false answers | correct | caught | correct lost | hard negatives lost "
        "| unusable rate | added ms p50 | p95 | share < 2.5 s |",
        "|---|" + "---|" * 9,
    ]
    for name, rows in runs.items():
        s = summarise(base, rows, hard_prefix)
        lines.append(
            f"| {name} | {s['false_answers']} | {s['correct']} | {' '.join(s['caught'])} "
            f"| {' '.join(s['correct_lost'])} | {' '.join(s['hard_negatives_lost'])} "
            f"| {s['unusable_rate']} | {s['added_ms_p50']} | {s['added_ms_p95']} "
            f"| {s['share_under_2_5s']} |"
        )
    return "\n".join(lines)


def _backend(config: Path, base_url: str):
    import yaml

    from citetrail.backend import load_backend, load_config

    cfg = load_config(config) | {"base_url": base_url}
    with tempfile.NamedTemporaryFile("w", dir=config.parent, suffix=".yaml") as tmp:
        tmp.write(yaml.safe_dump(cfg))  # relative bundle path still resolves from config.parent
        tmp.flush()
        return load_backend(Path(tmp.name)), cfg


def main() -> None:
    from citetrail import eval as evaluation
    from citetrail.llm import OllamaClient

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--questions", type=Path, nargs="+")
    ap.add_argument("--variants", default="base,gate,judge,both")
    ap.add_argument("--out", type=Path, default=Path("reports/gap"))
    ap.add_argument("--hard-prefix", default="h", help="ids starting with this are hard negatives")
    ap.add_argument("--no-judge", action="store_true", help="strict must_contain match only")
    args = ap.parse_args()
    data = ROOT / "data/eval"
    paths = args.questions or [
        p
        for p in [data / "answers_tune.jsonl", *sorted(data.glob("answers_fresh*.jsonl"))]
        if p.exists()
    ]
    questions = [q for p in paths for q in evaluation.load_questions(p)]
    names = args.variants.split(",")
    if unknown := set(names) - set(VARIANTS):
        sys.exit(f"unknown variant: {sorted(unknown)}")
    backend, cfg = _backend(args.config, args.base_url)
    judge = (
        None
        if args.no_judge
        else OllamaClient(cfg["model"], args.base_url, cfg["num_ctx"], keep_alive=cfg["keep_alive"])
    )
    args.out.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[dict]] = {}
    for name in names:  # one variant at a time: the model is one GPU
        backend.scope_gate, backend.span_judge = VARIANTS[name]
        rows = runs[name] = []
        with (args.out / f"{name}.jsonl").open("w") as out:
            for i, q in enumerate(questions, 1):
                start = time.monotonic()
                row = evaluation.grade(q, backend, judge)
                row["wall_ms"] = round((time.monotonic() - start) * 1000)  # includes the judge
                rows.append(row)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{name} {i}/{len(questions)} {q['id']} {row['outcome']}", file=sys.stderr)
    if "base" in runs:
        text = table(runs["base"], runs, args.hard_prefix)
        (args.out / "table.md").write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
