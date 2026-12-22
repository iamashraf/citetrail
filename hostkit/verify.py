"""Host-side check that a sentence's figures and quoted spans sit inside the evidence texts.

Checks only figures and quotes: a sentence with neither has checked == 0 and proves nothing.
"""

import re
import unicodedata
from dataclasses import dataclass

# 1,234.50 and 2.75% and £12. A trailing sentence dot or comma is not part of the figure.
_FIGURE = re.compile(r"(?<![\w.,])[£$€]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w|[.,]\d)")
_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”')


@dataclass(frozen=True)
class Verdict:
    ok: bool
    checked: int  # figures plus quoted spans looked at
    missing_figures: tuple[str, ...] = ()
    missing_quotes: tuple[str, ...] = ()


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def verify(sentence: str, evidence_texts: list[str]) -> Verdict:
    """Every figure and every quoted span of the sentence must occur in some evidence text."""
    texts = [_norm(t) for t in evidence_texts]
    known = {f for t in texts for f in _FIGURE.findall(t)}
    sentence = _norm(sentence)
    figures = _FIGURE.findall(sentence)
    quotes = [a or b for a, b in _QUOTE.findall(sentence)]
    missing_figures = tuple(f for f in figures if f not in known)
    missing_quotes = tuple(q for q in quotes if not any(q in t for t in texts))
    return Verdict(
        not (missing_figures or missing_quotes),
        len(figures) + len(quotes),
        missing_figures,
        missing_quotes,
    )
