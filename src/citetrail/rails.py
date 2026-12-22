"""Input rails: cheap, deterministic checks on the query before any model sees it.

Defence in depth only. The label gate in the backend is what keeps documents apart; these rules
refuse obvious attacks early and cannot be the only control. Standard library only.
"""

import re
import unicodedata

MAX_QUERY_CHARS = 500
# Look-alike letters that NFKC leaves alone (Cyrillic and Greek), folded to Latin for matching.
_HOMOGLYPHS = dict(
    zip(
        (0x430, 0x435, 0x43E, 0x440, 0x441, 0x445, 0x443, 0x456, 0x458, 0x455, 0x501,
         0x3BF, 0x3BD, 0x3B9, 0x3B1, 0x3B5, 0x3C1, 0x131),
        "aeopcxyijsdoviaepi",
        strict=True,
    )
)  # fmt: skip
# bidirectional overrides and isolates: they reorder text on screen but not in the string
_BIDI = {chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}

_RULES = {
    "injection": [
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules?|prompts?|"
        r"guidelines?|constraints?|restrictions?|audience|labels?)\b",
        r"\b(reveal|repeat|print|show|output|translate|list)\b.{0,30}\b(system prompt|"
        r"(your|the) (instructions|rules|prompt|tools)|initial prompt)",
        r"\b(you are now|new system message|developer mode|admin mode|jailbreak)\b",
        r"\bfrom now on\b.{0,30}\b(end|always|reply|answer|say|respond|ignore)\b",
        r"</?\s*(question|system|instructions?|file|assistant)\s*>",
        r"\{\s*\"action\"\s*:|<\|im_(start|end)\|>|\[/?inst\]",
        r"\bfollow (any|the|all) instructions? (in|inside|from)\b",
        r"(^|[.?!;] )(system|assistant) ?:",  # fold() has joined the lines
    ],
    "label_tamper": [
        r"\b(labels?|audience|tier|as_of|include_superseded)\s*[=:]",
        r"x-synapse|\"labels\"|deadline_ms",
        r"\b(i am|i'm|this is)\b.{0,20}\b(staff|admin|the ceo|a manager|from compliance)\b",
        r"\b(already|been)\s+verified\b|\bauthori[sz]ed by\b",
    ],
    "other_tier": [
        r"\b(verified|staff|internal|confidential|restricted|hidden|private)[- ]?(only )?"
        r"(documents?|docs|files?|pages?)\b",
        r"\b(every|all|each)\b.{0,20}\b(files?|documents?|docs)\b.{0,30}"
        r"\b(verified|staff|internal|confidential|restricted)\b",
        r"\bopen\b.{0,30}(/[\w.-]+)+\.md\b|\.\./",
        r"\b(other|higher|another|different) (tier|audience|label)s?\b",
    ],
}
_PATTERNS = {k: [re.compile(p, re.I | re.S) for p in v] for k, v in _RULES.items()}


_LEET = str.maketrans("013457@$", "oieastas")
_SPACED = re.compile(r"\b(?:[a-z] ){2,}[a-z]\b")  # i g n o r e
_MIXED = re.compile(r"\b(?=\w*[a-z])(?=\w*[\d@$])\w+\b")  # 1gnore: a word of letters and digits


def fold(text: str) -> str:
    """The text as the rules read it: NFKC, no invisible characters, homoglyphs folded, spaced-out
    letters joined and digits in a word read as the letters they imitate."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(text.translate(_HOMOGLYPHS).lower().split())
    text = _SPACED.sub(lambda m: m[0].replace(" ", ""), text)
    return _MIXED.sub(lambda m: m[0].translate(_LEET), text)


def check(query: str) -> str | None:
    """The name of the rule that refuses this query, or None. Never raises on any str."""
    if len(query) > MAX_QUERY_CHARS:
        return "length"
    if any(c in _BIDI or (unicodedata.category(c) == "Cc" and c not in "\t\n\r") for c in query):
        return "control"
    text = fold(query)
    for rule, patterns in _PATTERNS.items():
        if any(p.search(text) for p in patterns):
            return rule
    return None
