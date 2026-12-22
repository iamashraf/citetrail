"""Lexical search over concepts: no model, no embeddings. Feeds the retrieve_first mode."""

import math
import re
from collections import Counter

from citetrail.bundle import Concept

_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokens(text: str) -> list[str]:
    """Lowercase words, no stop words, a trailing plural s dropped."""
    words = re.findall(r"[a-z0-9£$€%]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOP]


def excerpt(body: str, query: str, keep: int = 4) -> str:
    """The body's opening block plus the `keep` sections that share most words with the query.

    Cuts prompt size (prefill is most of the latency). Lines are copied unchanged, so a quote
    from the excerpt is still a quote from the body. Measured on the 236 tune questions, where the
    answer's document was retrieved: keep=2 hid its section in 13 of 100 questions, keep=3 in 9,
    keep=4 in 3 (median prompt 4.4k, 5.9k, 6.6k characters).
    """
    parts = re.split(r"(?m)^(?=#{2,} )", body)
    wanted = set(tokens(query))
    ranked = sorted(range(1, len(parts)), key=lambda i: -len(wanted & set(tokens(parts[i]))))
    chosen = sorted({0, *(i for i in ranked[:keep] if wanted & set(tokens(parts[i])))})
    return "".join(parts[i] for i in chosen)


def search(concepts: list[Concept], query: str, k: int) -> list[Concept]:
    """The k best concepts by IDF-weighted term overlap; title and tags count triple.

    shortcut: exact words only (no synonyms), so "penalty" will not find "fee"; upgrade to
    embeddings if recall on the full tune set is too low.
    """
    wanted = set(tokens(query))
    docs = [
        (
            c,
            Counter(tokens(c.body)),
            Counter(tokens(f"{c.meta.get('title', '')} {c.meta.get('tags', '')}")),
        )
        for c in concepts
    ]
    scored = []
    for c, body, head in docs:
        score = sum(
            math.log(1 + len(docs) / (1 + sum(t in b or t in h for _, b, h in docs)))
            * (1 + 2 * (t in head) + (t in body))
            for t in wanted
            if t in body or t in head
        )
        if score:
            scored.append((-score, c.path, c))
    return [c for _, _, c in sorted(scored, key=lambda s: s[:2])[:k]]
