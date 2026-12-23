"""The query-embedding LRU."""

import pytest

from citetrail.embeddings import CachedEmbedder
from citetrail.llm import EmbeddingUnavailable


class Inner:
    model = "m"

    def __init__(self):
        self.calls, self.fail = [], False

    def embed(self, texts, timeout):
        self.calls.append(list(texts))
        if self.fail:
            raise EmbeddingUnavailable("down")
        return [[float(len(t))] for t in texts]


def test_unit_a_query_vector_is_kept_a_batch_and_a_failure_are_not():
    inner = Inner()
    emb = CachedEmbedder(inner, size=2)
    assert emb.embed(["abc"], 1.5) == [[3.0]] and emb.embed(["abc"], 0.1) == [[3.0]]
    assert inner.calls == [["abc"]]  # the second call did not ask, whatever its timeout
    assert emb.embed(["a", "b"], 5) == [[1.0], [1.0]] and emb.embed(["a", "b"], 5)
    assert len(inner.calls) == 3  # batches pass through
    inner.fail = True
    with pytest.raises(EmbeddingUnavailable):
        emb.embed(["new"], 1.5)
    inner.fail = False
    assert emb.embed(["new"], 1.5) == [[3.0]] and inner.calls[-1] == ["new"]  # not cached as failed
    emb.embed(["x"], 1)
    emb.embed(["y"], 1)  # size 2: "abc" is out
    n = len(inner.calls)
    emb.embed(["abc"], 1)
    assert len(inner.calls) == n + 1 and emb.model == "m"
    emb.clear()
    emb.embed(["abc"], 1)
    assert len(inner.calls) == n + 2
