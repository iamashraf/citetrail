"""Deterministic figure extraction: (unit, value) pairs, so £18 is not supported by "18 months"."""

import re
from decimal import Decimal

_SMALL = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "  # noqa: SIM905
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)  # noqa: SIM905
}
_BIG = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_WORD = "|".join([*_SMALL, *_TENS, *_BIG])
_WORD_RUN = re.compile(rf"(?<![\w])(?:{_WORD})(?:(?:[\s-]+|\s+and\s+)(?:{_WORD}))*(?![\w])")
_UNIT_NEXT = re.compile(
    r"[\s-]*(?:pounds?|pence|percent|per cent|%|days?|working|weeks?|months?|"
    r"years?|hours?|minutes?)\b"
)
_PHONE = re.compile(r"(?:\+44\s?|\b0)\d{2,4}\s?\d{3,4}\s?\d{3,4}\b")
_FIGURE = re.compile(
    r"(?P<cur>[£$€])?\s?(?P<n>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?P<mag>(?:k|m|bn)\b|\s?(?:thousand|million|billion)\b)?"
    r"(?P<unit>\s?%|p\b)?"
)
_MAGNITUDE = {"k": 3, "thousand": 3, "m": 6, "million": 6, "bn": 9, "billion": 9}


def _words_value(run: str) -> int:
    total = current = 0
    for w in re.findall(r"[a-z]+", run):
        if w in _SMALL:
            current += _SMALL[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _BIG:
            total += (current or 1) * _BIG[w]
            current = 0
    return total + current


def _digits(match: re.Match) -> str:
    # A lone "one" or "zero" is usually not a figure ("one of our cards").
    if match[0] in ("one", "zero") and not _UNIT_NEXT.match(match.string, match.end()):
        return match[0]
    return str(_words_value(match[0]))


def figures(text: str) -> set[tuple[str, str]]:
    """shortcut: no fractions or "half"/"twice"/"double"; add them if an answer slips through."""
    text = re.sub(r"[*_`]", "", text.lower())
    text = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", "", text)  # numbered-list markers
    text = _WORD_RUN.sub(_digits, text)
    text = re.sub(r"(?<![\d.,£])(\d[\d,]*(?:\.\d+)?)[\s-]*(?:pounds?\b|gbp\b)", r"£\1", text)
    text = re.sub(r"\bgbp\s?(?=\d)", "£", text)
    text = re.sub(r"\s*\bpence\b", "p", text)
    text = re.sub(r"\s*(?:per ?cent\b|percent\b)", "%", text)

    found = {("tel", re.sub(r"\s", "", m)) for m in _PHONE.findall(text)}
    for m in _FIGURE.finditer(_PHONE.sub(" ", text)):
        value = Decimal(m["n"].replace(",", ""))
        if m["mag"]:
            value = value.scaleb(_MAGNITUDE[m["mag"].strip()])
        unit = m["cur"] or (m["unit"] or "").strip()
        found.add((unit, format(value.normalize(), "f")))
    return found
