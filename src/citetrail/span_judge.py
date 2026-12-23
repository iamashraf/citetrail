"""Blind span judge: the model names the part of the question the quote leaves unanswered.

It may only reject by copying question words, and code checks the copy. A reply that is empty,
not in the question or unusable accepts the answer (fail open).
"""

import json
import re

from citetrail import sidecall, telemetry
from citetrail.lexical import tokens
from citetrail.llm import LLMClient


def judge(
    llm: LLMClient, question: str, title: str, quote: str, end: float | None
) -> tuple[str, int]:
    """(label, elapsed ms). Label: rejected, accepted, unusable, skipped, late or error."""
    text = sidecall.prompt("span_judge.txt", question=question, title=title, quote=quote)
    with telemetry.span("span_judge"):
        raw, status, ms = sidecall.ask(llm, text, end, sidecall.JUDGE)
    if raw is None:
        return status, ms
    span = unmatched(raw)
    if span is None:
        return "unusable", ms
    return ("rejected" if rejects(span, question, quote) else "accepted"), ms


def unmatched(raw: str) -> str | None:
    try:
        span = json.loads(raw)["unmatched"]
    except ValueError, KeyError, TypeError:
        return None
    return span if isinstance(span, str) else None


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\S+", text.lower()))


def rejects(span: str, question: str, quote: str, any_stem: bool = False) -> bool:
    """True when span is copied from the question, has a content word, and the quote lacks it.

    Default (R-none): no content stem of the span is in the quote. any_stem (R-any): at least one
    is missing; it only exists so the replay can score both rules from one reply.
    """
    words = tokens(span)
    if not words or not re.search(rf"(?<!\w){re.escape(_norm(span))}(?!\w)", _norm(question)):
        return False  # not copied from the question, or only a fragment of a word
    in_quote = set(tokens(quote))
    missing = [w not in in_quote for w in words]
    return any(missing) if any_stem else all(missing)
