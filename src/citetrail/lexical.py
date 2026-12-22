"""Word search with no model: stop words, a small stemmer and BM25F over a bundle's concepts."""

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
_SUFFIXES = ("ing", "edly", "ed", "es", "ly", "s")
# BM25F field weights: a title match counts triple, a heading or tag match double
_WEIGHTS = {"body": 1.0, "title": 3.0, "headings": 2.0, "tags": 2.0}
K1, B = 1.5, 0.75


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    """Lowercase words without stop words, each cut to a stem ("charges" and "charged" meet)."""
    return [_stem(w) for w in re.findall(r"[a-z0-9£$€%]+", text.lower()) if w not in _STOP]


def _fields(concept: Concept) -> dict[str, float]:
    """Weighted term counts over the concept's fields."""
    headings = " ".join(re.findall(r"(?m)^#{1,6} (.*)$", concept.body))
    text = {
        "body": concept.body,
        "title": str(concept.meta.get("title", "")),
        "headings": headings,
        "tags": str(concept.meta.get("tags", "")),
    }
    counts: dict[str, float] = {}
    for name, value in text.items():
        for word in tokens(value):
            counts[word] = counts.get(word, 0.0) + _WEIGHTS[name]
    return counts


class Bm25:
    """Ranks concepts for a query. Built once per bundle; ranking is a few hundred microseconds."""

    def __init__(self, concepts: list[Concept]):
        self._paths = [c.path for c in concepts]
        self._counts = [_fields(c) for c in concepts]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._average = sum(self._lengths) / len(concepts) if concepts else 0.0
        self._docs_with: Counter[str] = Counter(w for c in self._counts for w in c)

    def rank(self, query: str) -> dict[str, float]:
        """Score by path for every concept that shares a word with the query; others are absent."""
        n = len(self._paths)
        scores: dict[str, float] = {}
        for word in set(tokens(query)):
            idf = math.log(1 + (n - self._docs_with[word] + 0.5) / (self._docs_with[word] + 0.5))
            for path, counts, length in zip(self._paths, self._counts, self._lengths, strict=True):
                if tf := counts.get(word):
                    norm = tf + K1 * (1 - B + B * length / self._average)
                    scores[path] = scores.get(path, 0.0) + idf * tf * (K1 + 1) / norm
        return scores
