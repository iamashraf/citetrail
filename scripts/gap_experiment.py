"""Replay harness for the unanswerable-gap window: scope_gate and span_judge against a live Ollama.

BY HAND ONLY. It calls the model at --base-url (no default, so nothing runs by accident) once per
question and variant, one variant at a time. It refuses to start on a blocked port, a full swap or
another heavy model in Ollama. The base variant runs first; with --reference its outcomes are
checked against a saved run before any other variant starts.

  uv run python scripts/gap_experiment.py --base-url http://HOST:PORT \
      --questions data/eval/answers_tune.jsonl --reference s5.jsonl --out reports/gap

--questions is required. A path containing "sealed" or "frozen" is refused without --allow-sealed.
--deadline-ms (default 2300, Synapse's) is passed to every question; 0 means none. Under it a side
call that does not fit is skipped, and the table counts those.

Writes <out>/<variant>.jsonl (graded rows, with answer_ms, source and the judge's raw span) and
<out>/table.md. Rows hold question text: keep the output out of logs and commits.
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gap_report  # noqa: E402
import httpx  # noqa: E402
import yaml  # noqa: E402
from latency_host import refusals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "base": (False, False),
    "gate": (True, False),
    "judge": (False, True),
    "both": (True, True),
}
BLOCKED_PORTS = frozenset({8000, 8720, 8730, 8740, 8741})  # other providers' ports
HELD_OUT = ("sealed", "frozen")
JUDGE_PROMPT_START = "A bank will send the passage below"


class Recorder:
    """Wraps the model client: keeps this question's replies so the raw span can be stored."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def chat(self, messages, json_mode=False, **opts):
        reply = self.inner.chat(messages, json_mode, **opts)
        self.calls.append((messages[0]["content"], reply))
        return reply

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Timed:
    """The backend as eval.grade sees it, with the deadline passed and the answer time kept
    apart from grading (the grader's own model call is not part of the answer)."""

    def __init__(self, backend, deadline_ms: int):
        self.backend, self.deadline_ms, self.answer_ms = backend, deadline_ms, 0

    def answer(self, question, **kw):
        start = time.monotonic()
        try:
            return self.backend.answer(question, deadline_ms=self.deadline_ms or None, **kw)
        finally:
            self.answer_ms = round((time.monotonic() - start) * 1000)


def check_questions(paths: list[Path], allow_sealed: bool) -> None:
    for p in paths:
        if not allow_sealed and any(w in str(p).lower() for w in HELD_OUT):
            sys.exit(f"refused: {p} is held out ({'/'.join(HELD_OUT)}); pass --allow-sealed")


def check_host(base_url: str, models: set[str]) -> None:
    """Exit unless it is safe to put a heavy job on this host."""
    if (port := httpx.URL(base_url).port) in BLOCKED_PORTS:  # before any client exists
        sys.exit(f"refused: port {port} belongs to another provider")
    with httpx.Client(base_url=base_url) as http:
        if why := refusals(http, models):
            sys.exit("refused: " + "; ".join(why))


def span_of(recorder: Recorder) -> str | None:
    from citetrail.span_judge import unmatched

    for prompt, reply in recorder.calls:
        if prompt.startswith(JUDGE_PROMPT_START):
            return unmatched(reply)
    return None


def reproduces(rows: list[dict], reference: Path) -> list[str]:
    """Ids whose outcome differs from the saved run. A row that hit the deadline is no evidence."""
    saved = {
        r["id"]: r["outcome"] for r in map(json.loads, reference.read_text().splitlines()) if r
    }
    return sorted(
        r["id"] for r in rows
        if r["id"] in saved and r["outcome"] != saved[r["id"]]
        and "deadline" not in r.get("failures", [])
    )  # fmt: skip


def run_variant(
    name, backend, timed, recorder, questions, judge, out_path, evaluation
) -> list[dict]:
    backend.scope_gate, backend.span_judge = VARIANTS[name]
    rows = []
    with out_path.open("w") as out:
        for i, q in enumerate(questions, 1):
            recorder.calls.clear()
            row = evaluation.grade(q, timed, judge)
            row |= {"answer_ms": timed.answer_ms, "source": q["_source"], "span": span_of(recorder)}
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{name} {i}/{len(questions)} {q['id']} {row['outcome']}", file=sys.stderr)
            if i % 10 == 0 and (
                paid := [gap_report.side_ms(r)[0] for r in rows if gap_report.side_ms(r)[1]]
            ):
                print(
                    f"  side calls so far: mean {sum(paid) // len(paid)} ms over {len(paid)} rows",
                    file=sys.stderr,
                )
    return rows


def main() -> None:
    from citetrail import eval as evaluation
    from citetrail import sidecall
    from citetrail.backend import load_backend, load_config
    from citetrail.llm import OllamaClient

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--questions", type=Path, nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--variants", default="gate,judge,both", help="base always runs first")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/gap")
    ap.add_argument("--reference", type=Path, help="saved base rows (jsonl with id, outcome)")
    ap.add_argument("--deadline-ms", type=int, default=2300)
    ap.add_argument("--hard-prefix", default="h", help="ids starting with this are hard negatives")
    ap.add_argument("--no-judge", action="store_true", help="strict must_contain match only")
    ap.add_argument("--allow-sealed", action="store_true")
    for field in ("min_call", "cap", "reserve"):
        ap.add_argument(f"--gate-{field.replace('_', '-')}", type=float)
        ap.add_argument(f"--judge-{field.replace('_', '-')}", type=float)
    args = ap.parse_args()
    check_questions(args.questions, args.allow_sealed)
    names = ["base", *[n for n in args.variants.split(",") if n not in ("", "base")]]
    if unknown := set(names) - set(VARIANTS):
        sys.exit(f"unknown variant: {sorted(unknown)}")
    for which, attr in (("gate", "GATE"), ("judge", "JUDGE")):
        given = {f: getattr(args, f"{which}_{f}") for f in ("min_call", "cap", "reserve")}
        setattr(
            sidecall,
            attr,
            dataclasses.replace(
                getattr(sidecall, attr), **{k: v for k, v in given.items() if v is not None}
            ),
        )
    cfg = load_config(args.config) | {"base_url": args.base_url}
    check_host(args.base_url, {cfg["model"], cfg.get("embed_model", "")})
    questions = [
        q | {"_source": p.stem} for p in args.questions for q in evaluation.load_questions(p)
    ]
    tmp = args.config.parent / f".gap-config-{time.time_ns()}.yaml"
    tmp.write_text(yaml.safe_dump(cfg))  # same folder: the bundle path stays relative to it
    try:
        backend = load_backend(tmp)
    finally:
        tmp.unlink()
    recorder = backend.llm = Recorder(backend.llm)
    timed = Timed(backend, args.deadline_ms)
    judge = (
        None
        if args.no_judge
        else OllamaClient(cfg["model"], args.base_url, cfg["num_ctx"], keep_alive=cfg["keep_alive"])
    )
    args.out.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[dict]] = {}
    for name in names:  # one variant at a time: the model is one GPU
        runs[name] = run_variant(
            name, backend, timed, recorder, questions, judge, args.out / f"{name}.jsonl", evaluation
        )
        if name == "base" and args.reference and (diff := reproduces(runs[name], args.reference)):
            sys.exit(f"base does not reproduce the reference on {len(diff)} ids, stopping: {diff}")
    text = gap_report.table(runs["base"], runs, args.hard_prefix)
    (args.out / "table.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
