"""Dense search: one vector per section of each concept, kept in a file beside the bundle.

A vector is stored under the hash of the text it came from, so a new bundle version embeds only
the sections that changed. The file holds vectors and hashes, never document text.
"""

import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from citetrail.bundle import Concept

BATCH = 16
BUILD_TIMEOUT = 120.0  # seconds for one batch of up to BATCH sections
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "  # what nomic-embed-text expects
MAX_CHUNK = 3000

Vector = list[float]


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], timeout: float) -> list[Vector]:
        """One vector per text. Raises EmbeddingUnavailable when the backend cannot answer."""
        ...


class CachedEmbedder:
    """Keeps the vector of each single-text call (a query) in an LRU. A batch (the index build) and
    a failure pass straight through. It outlives a bundle swap: a query vector does not depend on
    the bundle."""

    def __init__(self, inner: Embedder, size: int = 256):
        self.model, self._inner, self._size = inner.model, inner, size
        self._items: OrderedDict[str, Vector] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def embed(self, texts: list[str], timeout: float) -> list[Vector]:
        if len(texts) != 1:
            return self._inner.embed(texts, timeout)
        with self._lock:
            if (hit := self._items.get(texts[0])) is not None:
                self._items.move_to_end(texts[0])
                return [hit]
        vector = self._inner.embed(texts, timeout)[0]
        with self._lock:
            self._items[texts[0]] = vector
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        return [vector]


def _unit(vector: Vector) -> Vector:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def chunks(concept: Concept) -> list[str]:
    """The texts to embed: every section, and the title with its description."""
    title = str(concept.meta.get("title", ""))
    head = f"{title}. {concept.meta.get('description', '')}"
    sections = re.split(r"(?m)^(?=#{2,} )", concept.body)
    texts = [f"{title}\n{s[:MAX_CHUNK]}" for s in sections if s.strip()] + [head[:MAX_CHUNK]]
    return [DOC_PREFIX + t for t in texts]


def keys(concepts: Iterable[Concept]) -> set[str]:
    """The keys the vectors of these concepts are stored under."""
    return {_key(t) for c in concepts for t in chunks(c)}


def cache_path(bundle: Path) -> Path:
    """The vector file beside a bundle."""
    return bundle.with_name(f"{bundle.name}.embeddings.json")


def embed_query(embedder: Embedder, query: str, timeout: float) -> Vector:
    return _unit(embedder.embed([QUERY_PREFIX + query], timeout)[0])


class DenseIndex:
    """Every section vector of one bundle version, ready to score a query."""

    def __init__(self, rows: list[tuple[str, Vector]]):
        self._rows = rows

    def rank(self, query: Vector, paths: set[str]) -> dict[str, float]:
        """The best section score by path, for the given paths."""
        best: dict[str, float] = {}
        for path, vector in self._rows:
            if path in paths:
                score = sum(a * b for a, b in zip(query, vector, strict=True))
                best[path] = max(score, best.get(path, -1.0))
        return best


def build(
    concepts: list[Concept], embedder: Embedder, store: dict[str, Vector]
) -> tuple[DenseIndex, dict[str, Vector]]:
    """The index, and the vectors it uses by text hash.

    Only texts missing from store are embedded, and each batch goes into store at once, so a
    build that fails halfway keeps its progress. Raises ValueError on vectors of mixed sizes.
    """
    wanted = [(c.path, t, _key(t)) for c in concepts for t in chunks(c)]
    missing = list({k: t for _, t, k in wanted if k not in store}.items())
    for i in range(0, len(missing), BATCH):
        batch = missing[i : i + BATCH]
        embedded = embedder.embed([t for _, t in batch], BUILD_TIMEOUT)
        store |= {k: _unit(v) for (k, _), v in zip(batch, embedded, strict=True)}
    if len({len(store[k]) for _, _, k in wanted}) > 1:
        raise ValueError("vectors of mixed sizes")
    return DenseIndex([(path, store[key]) for path, _, key in wanted]), {
        k: store[k] for _, _, k in wanted
    }


def load(path: Path, model: str) -> dict[str, Vector]:
    """The stored vectors; none when the file is absent, damaged or from another model."""
    try:
        data = json.loads(path.read_text())
        vectors = data["vectors"]
        numbers = (isinstance(x, int | float) for v in vectors.values() for x in v)
        same_size = len({len(v) for v in vectors.values()}) <= 1
        return vectors if data["model"] == model and same_size and all(numbers) else {}
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        return {}


def save(path: Path, version: str, model: str, vectors: dict[str, Vector]) -> None:
    """Write the vectors of this bundle version in one rename: no reader sees half a file."""
    tmp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")  # two builds may run at once
    try:
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            json.dump({"index_version": version, "model": model, "vectors": vectors}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _file(path: Path) -> dict:
    """The file as written, whatever model wrote it; empty when it is absent or damaged."""
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data["vectors"], dict) else {}
    except OSError, ValueError, KeyError, TypeError:
        return {}


def stored(path: Path) -> set[str]:
    """The keys of every vector in the file."""
    return set(_file(path).get("vectors", {}))


def prune(path: Path, keep: set[str]) -> None:
    """Drop every vector whose key is not in keep: the vectors of a removed document."""
    data = _file(path)
    vectors = data.get("vectors", {})
    if vectors.keys() <= keep:
        return
    kept = {k: v for k, v in vectors.items() if k in keep}
    save(path, data.get("index_version", ""), data.get("model", ""), kept)
