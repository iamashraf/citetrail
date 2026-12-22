"""Code-only grounding checks: no model call, so they fit any latency budget."""

import re
import unicodedata
from collections.abc import Callable
from collections.abc import Set as AbstractSet

from citetrail.bundle import Concept, edition_year
from citetrail.figures import figures

# models retype hyphens and apostrophes with look-alike characters
_LOOKALIKES = str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2018\u2019\u201c\u201d", "-----''\"\"")


def _norm(text: str) -> str:
    """Ignore Markdown marks, table pipes and look-alikes; words and figures must match."""
    text = unicodedata.normalize("NFKC", text).translate(_LOOKALIKES)
    return " ".join(re.sub(r"[*_`|]", " ", text).split()).lower()


def quoted_from(quote: str, cited: list[Concept]) -> bool:
    """Every line of the quote is word for word in a cited file; table rules are skipped."""
    lines = [n for line in quote.splitlines() if (n := _norm(line)).strip("-: ")]
    bodies = [_norm(c.body) for c in cited]
    return bool(lines) and all(len(n) >= 3 and any(n in b for b in bodies) for n in lines)


def code_check(answer: str, quote: str, cited: list[Concept]) -> str | None:
    if not quoted_from(quote, cited):
        return "quote"
    # an answer may name the year of the edition it cites
    years = {("", str(y)) for c in cited if (y := edition_year(c))}
    return None if figures(answer) <= figures(quote) | years else "figures"


def check(
    text: str,
    sources: object,
    read: dict[str, Concept],
    years: AbstractSet[int],
    past: bool,
    find: Callable[[str], str | None],
) -> tuple[list[Concept], str | None]:
    """The cited concepts, or the reason the answer must be replaced."""
    if isinstance(sources, str):
        sources = [sources]
    if not text or not isinstance(sources, list) or not sources:
        return [], "uncited"
    paths = [find(s) if isinstance(s, str) else None for s in sources]
    known = [p for p in paths if p is not None and p in read]
    if len(known) != len(paths):
        return [], "uncited"
    cited = [read[p] for p in dict.fromkeys(known)]
    old = {edition_year(c) for c in cited if c.meta.get("status") == "deprecated"}
    if not years <= old or (past and not old):
        return [], "currency"
    if not figures(text) <= set().union(*(figures(c.body) for c in cited)):
        return [], "figures"
    return cited, None
