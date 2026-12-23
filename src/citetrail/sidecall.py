"""One short, deadline-bound model call beside the main one (scope gate, span judge)."""

import time
from dataclasses import dataclass
from importlib.resources import files
from string import Template

from citetrail.contract import KnowledgeUnavailable
from citetrail.llm import LLMClient
from citetrail.support import chat, time_left

MAX_TOKENS = 40


@dataclass(frozen=True)
class Budget:
    """How much time a side call may take. Seconds. Defaults are guesses until the window
    measures them: set reserve from the measured p95 of the main call, then re-run."""

    min_call: float  # least time left (after the reserve) that makes a call worth starting
    cap: float  # longest the call may run, deadline or not
    reserve: float  # time kept for the work that follows the call


# The main call is about 2 s at p50, so the gate keeps 2 s for it. Under Synapse's 2.3 s deadline
# that leaves nothing: the gate is then for callers with more time (the non-voice path), or needs a
# smaller model. The harness reports how often each call was skipped.
GATE = Budget(min_call=0.5, cap=1.5, reserve=2.0)
# The judge is last: it keeps only a short grace so the cited answer still returns in time.
JUDGE = Budget(min_call=0.5, cap=1.5, reserve=0.2)


def prompt(name: str, **values: str) -> str:
    return Template((files("citetrail") / "prompts" / name).read_text()).substitute(values)


def ask(
    llm: LLMClient, text: str, end: float | None, budget: Budget
) -> tuple[str | None, str, int]:
    """(reply, status, elapsed ms). Status is ok, skipped (too little time: no call made), late
    (the deadline or the cap passed) or error (the model failed). Never raises for a model fault
    and never runs past the deadline minus the reserve."""
    left = time_left(end).get("timeout")
    if left is not None and left - budget.reserve < budget.min_call:
        return None, "skipped", 0
    timeout = budget.cap if left is None else min(budget.cap, left - budget.reserve)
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
