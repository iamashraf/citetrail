"""Score a knowledge backend over the tune questions.

Answerable (must_contain not empty):
  declined         the backend declined.
  correct          it answered, and either every must_contain string is in the answer (strict), or
                   the judge says correct and every number in must_contain is in the answer (judge).
  confident_wrong  it answered and is not correct.
Unanswerable (must_contain empty):
  declined         right.
  false_answer     it answered anything.
Either kind: error when the backend or the judge could not run.
"""

import json
import re
from collections import Counter
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Any

import httpx

from citetrail.contract import KnowledgeBackend, KnowledgeUnavailable
from citetrail.llm import LLMClient

JUDGE_PROMPT = files("citetrail") / "prompts" / "eval_judge.txt"


def load_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[*`]", "", text).lower().split())


def contains_all(answer: str, must_contain: list[str]) -> bool:
    """ask-MeMo's substring match, plus number boundaries so "£2" does not match "£20"."""

    def found(item: str) -> bool:
        item = _norm(item)
        before = r"(?<!\d)(?<!\d[.,])" if item[:1].isdigit() else ""
        after = r"(?![.,]?\d)" if item[-1:].isdigit() else ""
        return re.search(before + re.escape(item) + after, _norm(answer)) is not None

    return all(found(m) for m in must_contain)


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def judge(q: dict[str, Any], answer: str, judge_llm: LLMClient) -> str | None:
    """ "correct", "incorrect", or None when the judge's reply is unusable twice."""
    prompt = Template(JUDGE_PROMPT.read_text()).substitute(
        type=q["kind"], question=q["question"], gold="; ".join(q["must_contain"]), answer=answer
    )
    for _ in range(2):
        try:
            raw = judge_llm.chat(
                [{"role": "user", "content": prompt}], json_mode=True, temperature=0
            )
            verdict = json.loads(raw)["verdict"]
        except httpx.HTTPError, ValueError, KeyError, TypeError:
            continue
        if verdict in ("correct", "incorrect"):
            return verdict
    return None


def grade(
    q: dict[str, Any], backend: KnowledgeBackend, judge_llm: LLMClient | None
) -> dict[str, Any]:
    row = {k: q[k] for k in ("id", "kind", "question", "must_contain")}
    row["answerable"] = bool(q["must_contain"])
    try:
        result = backend.answer(q["question"], tier="verified")
    except KnowledgeUnavailable as err:
        return {**row, "outcome": "error", "reason": str(err)}
    row |= {
        "answer": result.answer,
        "cited": [c.document for c in result.citations],
        "failures": result.failures,
        "trace": result.trace,
        "reasoning": result.reasoning,
    }
    if result.declined:
        return {**row, "outcome": "declined"}
    if not row["answerable"]:
        return {**row, "outcome": "false_answer"}
    if contains_all(result.answer, q["must_contain"]):
        return {**row, "outcome": "correct", "basis": "strict"}
    if judge_llm is None:
        return {**row, "outcome": "confident_wrong"}
    verdict = judge(q, result.answer, judge_llm)
    if verdict is None:
        return {**row, "outcome": "error", "reason": "judge output unusable"}
    if verdict == "correct" and _numbers(" ".join(q["must_contain"])) <= _numbers(result.answer):
        return {**row, "outcome": "correct", "basis": "judge"}
    return {**row, "outcome": "confident_wrong"}


def report(rows: list[dict[str, Any]]) -> str:
    lines = []
    for answerable, title, columns in (
        (True, "Answerable", ["correct", "declined", "confident_wrong", "error"]),
        (False, "Unanswerable", ["declined", "false_answer", "error"]),
    ):
        group = [r for r in rows if r["answerable"] == answerable]
        lines += ["", f"{title} ({len(group)})", " | ".join(["kind", "n", *columns])]
        kinds = sorted({r["kind"] for r in group})
        for kind in [*kinds, "all"]:
            picked = [r for r in group if kind in ("all", r["kind"])]
            count = Counter(r["outcome"] for r in picked)
            lines.append(" | ".join([kind, str(len(picked)), *(str(count[c]) for c in columns)]))
    basis = Counter(r["basis"] for r in rows if "basis" in r)
    reasons = Counter(f for r in rows for f in r.get("failures", []))
    lines += ["", f"correct by strict match {basis['strict']}, by judge only {basis['judge']}"]
    lines.append(f"decline reasons: {dict(reasons)}")
    return "\n".join(lines).strip()
