"""One short, deadline-bound model call beside the main one (scope gate, span judge)."""

import time
from importlib.resources import files
from string import Template

from citetrail.contract import KnowledgeUnavailable
from citetrail.llm import LLMClient
from citetrail.support import chat, time_left

MIN_CALL = 1.0  # seconds a call needs to be worth starting
CAP = 3.0  # longest a side call may run, deadline or not
MAX_TOKENS = 40


def prompt(name: str, **values: str) -> str:
    return Template((files("citetrail") / "prompts" / name).read_text()).substitute(values)


def ask(
    llm: LLMClient, text: str, end: float | None, reserve: float = 0.0
) -> tuple[str | None, str, int]:
    """(reply, status, elapsed ms). Status is ok, skipped (too little time: no call made), late
    (the deadline or the cap passed) or error (the model failed). Never raises for a model fault,
    never runs past the deadline minus reserve, the time kept for the call that follows."""
    left = time_left(end).get("timeout")
    if left is not None and left - reserve < MIN_CALL:
        return None, "skipped", 0
    timeout = CAP if left is None else min(CAP, left - reserve)
    start = time.monotonic()
    try:
        raw = chat(
            llm, [{"role": "user", "content": text}], end,
            temperature=0, num_predict=MAX_TOKENS, timeout=timeout,
        )  # fmt: skip
    except KnowledgeUnavailable:
        return None, "error", round((time.monotonic() - start) * 1000)
    ms = round((time.monotonic() - start) * 1000)
    return raw, "ok" if raw is not None else "late", ms
