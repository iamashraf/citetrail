"""Evidence sizing: the part of a cited document that holds the verified quote, within a budget.

A document is cut into units (a heading, a list item, a table row, a sentence) on its own lines,
so a run of whole units is always one contiguous piece of the normalised text. Sizing runs after the
model call and the quote check, so it never changes which document is cited.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from citetrail.grounding import _norm

CHARS_PER_TOKEN = 4  # max_evidence_tokens * this = max_evidence_chars
_HEADING = re.compile(r"#{2,6}\s")
_BLOCK = re.compile(r"\s*(?:[-*+]\s|\d+[.)]\s|\|)")  # a list item or a table row
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(£€$])")


@dataclass(frozen=True)
class Sized:
    text: str
    truncated: bool  # shorter than the section that holds the quote
    exceeds: bool  # the quote's own units are over the budget


def units(body: str, normalise: Callable[[str], str]) -> list[tuple[int, str]]:
    """(section number, unit text) in document order. The opening block is section 0, and every
    heading of level 2 or more starts a section. Text is whitespace-normalised."""
    out: list[tuple[int, str]] = []
    section = 0
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _HEADING.match(line):
            section += 1
            parts = [line]
        elif _BLOCK.match(raw):
            parts = [line]
        else:
            parts = _SENTENCE.split(line)
        out += [(section, n) for p in parts if (n := normalise(p))]
    return out


def _locate(texts: list[str], quote: str) -> tuple[int, int] | None:
    """First and last unit that the quote's lines touch, or None when a line is not found."""
    joined, starts = "", []
    for t in texts:
        starts.append(len(joined))
        joined += _norm(t) + " "
    first = last = None
    for line in quote.splitlines():
        want = _norm(line)
        if not want.strip("-: "):
            continue
        at = joined.find(want)
        if at < 0:
            return None
        lo = max(i for i, s in enumerate(starts) if s <= at)
        hi = max(i for i, s in enumerate(starts) if s < at + len(want))
        first = lo if first is None else min(first, lo)
        last = hi if last is None else max(last, hi)
    return None if first is None else (first, last)


def size(body: str, quote: str, budget: int, normalise: Callable[[str], str]) -> Sized:
    """The evidence text for one cited document under a budget in characters.

    The whole section that holds the quote when it fits, else a window of whole units around the
    quote, else the quote's own units. A quote found in no unit falls back to the opening section.
    """
    cut = units(body, normalise)
    texts = [t for _, t in cut]
    if not texts:
        return Sized("", False, False)
    span = _locate(texts, quote)
    if span is None:
        span = (0, max(i for i, (s, _) in enumerate(cut) if s == 0))
    lo, hi = span
    wanted = range(cut[lo][0], cut[hi][0] + 1)
    first = min(i for i, (s, _) in enumerate(cut) if s in wanted)
    last = max(i for i, (s, _) in enumerate(cut) if s in wanted)

    def join(a: int, b: int) -> str:
        return " ".join(texts[a : b + 1])

    if len(join(first, last)) <= budget:
        return Sized(join(first, last), False, False)
    if len(join(lo, hi)) > budget:
        return Sized(join(lo, hi), True, True)
    a, b = lo, hi
    while True:
        grew = False
        if b < last and len(join(a, b + 1)) <= budget:
            b, grew = b + 1, True
        if a > first and len(join(a - 1, b)) <= budget:
            a, grew = a - 1, True
        if not grew:
            return Sized(join(a, b), True, False)
