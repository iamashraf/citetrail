"""Which concepts, and which parts of them, the retrieve_first model sees.

Search fuses meaning (embeddings) with words (BM25), and uses words alone when the embedding
backend is down or still building its index. A bad embedding backend costs recall, never an answer.
"""

import contextlib
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from citetrail import embeddings, telemetry
from citetrail.bundle import Bundle, Concept
from citetrail.embeddings import DenseIndex, Embedder
from citetrail.lexical import Bm25, tokens
from citetrail.llm import EmbeddingUnavailable

QUERY_TIMEOUT = 1.5  # seconds for the one query embedding (about 0.02 s when Ollama is up)
COOLDOWN = 30.0  # after a failure, use BM25 this long before asking the embedding backend again


def excerpt(body: str, query: str, keep: int = 4) -> str:
    """The body's opening block plus `keep` sections: most shared words first, then document order.

    A question by meaning ("penalty" for "fee") shares no word with its section, so sections that
    share none still fill the keep slots rather than being dropped.

    Cuts prompt size (prefill is most of the latency). Lines are copied unchanged, so a quote
    from the excerpt is still a quote from the body. Measured on the 236 tune questions, where the
    answer's document was retrieved: keep=2 hid its section in 13 of 100 questions, keep=3 in 9,
    keep=4 in 3 (median prompt 4.4k, 5.9k, 6.6k characters).
    """
    parts = re.split(r"(?m)^(?=#{2,} )", body)
    wanted = set(tokens(query))
    ranked = sorted(range(1, len(parts)), key=lambda i: -len(wanted & set(tokens(parts[i]))))
    chosen = sorted({0, *ranked[:keep]})  # sections sharing no word fill the rest in order
    return "".join(parts[i] for i in chosen)


RRF_K = 60  # the usual reciprocal-rank-fusion constant


def _fuse(*rankings: dict[str, float]) -> dict[str, float]:
    """Reciprocal rank fusion: a path scores 1/(RRF_K + rank) in each ranking that holds it.
    A word match the embeddings rank low (a rare id or name) still reaches the top k. With no
    word match the order is the embeddings' own."""
    fused: dict[str, float] = {}
    for scores in rankings:
        for rank, path in enumerate(sorted(scores, key=lambda p: (-scores[p], p))):
            fused[path] = fused.get(path, 0.0) + 1 / (RRF_K + rank + 1)
    return fused


class _Shared:
    """What every Retriever of one backend shares across bundle versions."""

    def __init__(self) -> None:
        self.vectors: dict[str, embeddings.Vector] = {}  # by text hash; only grows until a clear
        self.newest = 0  # number of the latest Retriever: older builds stop and do not save
        self.building = threading.Lock()  # builds run one at a time, so a write adds no duplicates


class Retriever:
    """The top k concepts for a question. One per bundle version: a write makes a new one."""

    def __init__(
        self,
        bundle: Bundle,
        embedder: Embedder | None = None,
        cache: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        shared: _Shared | None = None,
    ):
        self._bundle = bundle
        self._concepts = list(bundle.concepts.values())
        self._bm25 = Bm25(self._concepts)
        self._embedder, self._cache, self._clock = embedder, cache, clock
        self._shared = shared or _Shared()
        self._shared.newest += 1
        self._number = self._shared.newest
        self._dense: DenseIndex | None = None
        self._retry_at = 0.0
        self._lock = threading.Lock()
        self._starting = False
        self.ready = threading.Event()  # set when the index build ended, well or not
        self._start_build()

    def for_bundle(self, bundle: Bundle) -> Retriever:
        """The retriever for a new bundle version. Vectors of unchanged sections are reused."""
        return Retriever(bundle, self._embedder, self._cache, self._clock, self._shared)

    def _start_build(self) -> None:
        with self._lock:
            if self._embedder is None:
                self.ready.set()
            if self._embedder is None or self._starting:
                return
            self._starting = True
            self.ready.clear()
        threading.Thread(target=self._build, daemon=True).start()

    def _build(self) -> None:
        assert self._embedder is not None
        shared = self._shared
        try:
            with shared.building:
                if self._number < shared.newest:
                    return  # a newer version is queued: this one is already replaced
                if self._cache:
                    shared.vectors |= embeddings.load(self._cache, self._embedder.model)
                self._dense, needed = embeddings.build(
                    self._concepts, self._embedder, shared.vectors
                )
                if self._number == shared.newest:
                    shared.vectors = needed  # the vectors of a removed document do not stay
                    self._save(needed)
        except (EmbeddingUnavailable, ValueError) as err:
            if isinstance(err, ValueError):
                shared.vectors.clear()  # vectors of mixed sizes: start again
            self._retry_at = self._clock() + COOLDOWN
        finally:
            with self._lock:
                self._starting = False
            self.ready.set()

    def _save(self, vectors: dict[str, embeddings.Vector]) -> None:
        assert self._embedder is not None
        if self._cache is not None:
            # a read-only folder costs a rebuild at the next start, not the index
            with contextlib.suppress(OSError):
                embeddings.save(
                    self._cache, self._bundle.index_version, self._embedder.model, vectors
                )

    def degraded(self) -> bool:
        """Meaning search is configured but not in use now (still building, or in cooldown)."""
        return self._embedder is not None and (
            self._dense is None or self._clock() < self._retry_at
        )

    def _dense_scores(self, query: str, paths: set[str], timeout: float) -> dict[str, float] | None:
        """Scores by path, or None when the embedding backend cannot be used right now."""
        if self._embedder is None or timeout <= 0:
            return None
        if self._dense is None:
            if self._clock() >= self._retry_at:
                self._start_build()  # the backend was down at start: try again
            return None
        if self._clock() < self._retry_at:
            return None
        try:
            vector = embeddings.embed_query(self._embedder, query, min(timeout, QUERY_TIMEOUT))
            return self._dense.rank(vector, paths)
        except EmbeddingUnavailable:
            self._retry_at = self._clock() + COOLDOWN
        except ValueError:  # the model now answers with another size than the index holds
            self._shared.vectors.clear()
            if clear := getattr(self._embedder, "clear", None):
                clear()  # kept query vectors have the old size too
            self._dense, self._retry_at = None, self._clock()
        return None

    def search(
        self, pool: list[Concept], query: str, k: int, timeout: float = QUERY_TIMEOUT
    ) -> list[Concept]:
        """The k best concepts of pool. BM25 returns nothing when no word is shared."""
        by_path = {c.path: c for c in pool}
        dense = self._dense_scores(query, set(by_path), timeout)
        telemetry.record({"citetrail.search": "bm25" if dense is None else "dense"})
        words = {p: s for p, s in self._bm25.rank(query).items() if p in by_path}
        scores = words if dense is None else _fuse(dense, words)
        best = sorted(scores, key=lambda p: (-scores[p], p))[:k]
        return [by_path[p] for p in best]
