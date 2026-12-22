"""Which concepts, and which parts of them, the retrieve_first model sees.

Search ranks by meaning (embeddings) and falls back to words (BM25) when the embedding backend
is down or still building its index. A bad embedding backend costs recall, never an answer.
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


class Retriever:
    """The top k concepts for a question. One per bundle version: a write makes a new one."""

    def __init__(
        self,
        bundle: Bundle,
        embedder: Embedder | None = None,
        cache: Path | None = None,
        known: dict[str, embeddings.Vector] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._bundle = bundle
        self._concepts = list(bundle.concepts.values())
        self._bm25 = Bm25(self._concepts)
        self._embedder, self._cache, self._clock = embedder, cache, clock
        self._vectors = known or {}
        self._dense: DenseIndex | None = None
        self._retry_at = 0.0
        self._lock = threading.Lock()
        self._building = False
        self.ready = threading.Event()  # set when the index build ended, well or not
        self._start_build()

    def for_bundle(self, bundle: Bundle) -> Retriever:
        """The retriever for a new bundle version. Vectors of unchanged sections are reused."""
        return Retriever(bundle, self._embedder, self._cache, self._vectors, self._clock)

    def _start_build(self) -> None:
        with self._lock:
            if self._embedder is None:
                self.ready.set()
            if self._embedder is None or self._building:
                return
            self._building = True
            self.ready.clear()
        threading.Thread(target=self._build, daemon=True).start()

    def _build(self) -> None:
        assert self._embedder is not None
        try:
            known = (
                embeddings.load(self._cache, self._embedder.model) if self._cache else {}
            ) | self._vectors
            self._dense, self._vectors = embeddings.build(self._concepts, self._embedder, known)
            self._save()
        except EmbeddingUnavailable, ValueError:
            self._retry_at = self._clock() + COOLDOWN
        finally:
            with self._lock:
                self._building = False
            self.ready.set()

    def _save(self) -> None:
        assert self._embedder is not None
        if self._cache is None:
            return
        # a read-only folder costs a rebuild at the next start, not the index
        with contextlib.suppress(OSError):
            embeddings.save(
                self._cache, self._bundle.index_version, self._embedder.model, self._vectors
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
        except EmbeddingUnavailable, ValueError:
            self._retry_at = self._clock() + COOLDOWN
            return None

    def search(
        self, pool: list[Concept], query: str, k: int, timeout: float = QUERY_TIMEOUT
    ) -> list[Concept]:
        """The k best concepts of pool. BM25 returns nothing when no word is shared."""
        by_path = {c.path: c for c in pool}
        scores = self._dense_scores(query, set(by_path), timeout)
        telemetry.record({"citetrail.search": "bm25" if scores is None else "dense"})
        if scores is None:
            scores = {p: s for p, s in self._bm25.rank(query).items() if p in by_path}
        best = sorted(scores, key=lambda p: (-scores[p], p))[:k]
        return [by_path[p] for p in best]
