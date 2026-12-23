"""Question-only scope gate: one word says whether the files can answer this kind of question."""

import json

from citetrail import sidecall, telemetry
from citetrail.llm import LLMClient

KINDS = ("general", "own_records", "action", "other")
MAIN_RESERVE = 2.0  # seconds kept for the main call that follows


def classify(llm: LLMClient, question: str, end: float | None) -> tuple[str, int]:
    """(kind, elapsed ms). Anything unusable, late, skipped or failed is "general": fail open.

    The label is "unusable", "skipped" or "error" for those cases, so a trace can count them.
    """
    with telemetry.span("scope_gate"):
        raw, status, ms = sidecall.ask(
            llm, sidecall.prompt("scope_gate.txt", question=question), end, MAIN_RESERVE
        )
    if raw is None:
        return status, ms
    return (kind if (kind := kind_of(raw)) else "unusable"), ms


def kind_of(raw: str) -> str | None:
    try:
        kind = json.loads(raw)["kind"]
    except ValueError, KeyError, TypeError:
        return None
    return kind if kind in KINDS else None


def declines(label: str) -> bool:
    """Only a clear non-general kind declines."""
    return label in KINDS and label != "general"
