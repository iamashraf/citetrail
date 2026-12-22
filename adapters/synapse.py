"""Synapse knowledge backend that asks a running citetrail provider.

Point Synapse at it: KNOWLEDGE_BACKEND=adapters.synapse:load, with CITETRAIL_URL and
CITETRAIL_TOKEN set.
Standard library plus hostkit. Synapse's types (and numpy) are imported inside functions, so this
module imports without Synapse installed.
"""

import hashlib
import math
import os
import unicodedata

from hostkit.client import (
    TRANSIENT,
    ContractMismatch,
    GroundClient,
    ProviderRejected,
    ProviderUnavailable,
)

LABELS = {"unverified": ["public"], "verified": ["public", "verified"]}
DEADLINE_MS = 2000  # used when search() gets no deadline_ms; Synapse's worker gives up at 2.5 s
MAX_QUERY_CHARS = 500  # the provider's own cap, used until its capabilities say otherwise
DIM = 128
SHARED = "shared"


class SearchUnavailable(RuntimeError):
    """Raised for "search down". Synapse turns any exception from search() into a 503."""


def normalise(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def unit_vector(query: str, dim: int = DIM) -> list[float]:
    """Deterministic pseudo-embedding: sha256 blocks of the normalised query, scaled to norm 1."""
    text = normalise(query)
    raw: list[float] = []
    block = 0
    while len(raw) < dim:
        digest = hashlib.sha256(f"{block}:{text}".encode("utf-8", "surrogatepass")).digest()
        raw += [int.from_bytes(digest[i : i + 4], "big") / 2**32 - 0.5 for i in range(0, 32, 4)]
        block += 1
    raw = raw[:dim]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def audience(labels: list[str]) -> str:
    """Public only if the document is labelled public and nothing else (only those get cached)."""
    return "public" if set(labels) == {"public"} else "verified"


def to_passage(item: dict, make):
    """A provider evidence item as a Synapse Passage (make is the Passage constructor)."""
    stem = item["document_id"].rsplit("/", 1)[-1].removesuffix(".md")
    title = item.get("title") or stem
    return make(
        passage_id=f"{item['id']}#{item['sha256'][:8]}",  # a changed text is a new id
        doc_id=stem,
        document=title,
        heading_path=item.get("title", ""),
        audience=audience(item["labels"]),
        text=item["text"],
        superseded_by=item.get("superseded_by"),
        effective_date=item.get("effective_date") or "",
        tags=tuple(item.get("tags") or ()),
        scope=SHARED,
    )


def searchable(query: object, limit: int) -> bool:
    """False for what Synapse itself would not search, and for what the provider would reject."""
    if not isinstance(query, str) or len(query) > limit:
        return False
    try:
        query.encode()
    except UnicodeEncodeError:  # a lone surrogate
        return False
    return not all(unicodedata.category(c)[0] in "ZC" for c in query)  # nothing but blanks


def _synapse():
    from synapse.knowledge import search
    from synapse.knowledge.passages import Passage

    return Passage, search.SearchResult, search.effective_threshold


class CitetrailBackend:
    """Implements Synapse's KnowledgeBackend. The provider holds the documents, so:

    - passages is the evidence of the latest search, not a corpus (Synapse's answer cache then
      stores an answer only if no other search ran in between);
    - __len__ is that count, floored at 1 while the provider reports documents, because Synapse
      refuses to start on an empty index;
    - embed_query is a hash of the question, so the answer cache matches only the same question.
    """

    def __init__(self, client: GroundClient, deadline_ms: int = DEADLINE_MS, types=None,
                 exclude: frozenset[str] = frozenset()):  # fmt: skip
        self._client, self._deadline_ms, self._types = client, deadline_ms, types or _synapse
        self._exclude = exclude
        caps = client.capabilities or client.register()
        self._limit = (caps.get("limits") or {}).get("max_query_chars") or MAX_QUERY_CHARS
        cap = (caps.get("limits") or {}).get("max_items")
        self._max_items = cap if type(cap) is int and cap >= 1 else None
        self._nonempty = ((caps.get("limits") or {}).get("max_item_chars") or 0) > 0
        self._seen: tuple[str, list] = (
            caps.get("index_version") or "unknown",
            [],
        )  # one swap: (version, passages)

    @property
    def passages(self) -> list:
        return list(self._seen[1])

    @property
    def version(self) -> str:
        return self._seen[0]

    def __len__(self) -> int:
        return max(len(self._seen[1]), 1 if self._nonempty else 0)

    def _empty(self, score: float = 0.0):
        _, result, _ = self._types()
        return result("not_in_context", score, [])

    def _items(self, top_k) -> int | None:
        """top_k as max_items, clamped to the declared limit; None leaves the provider default."""
        if self._max_items is None or type(top_k) is not int:
            return None
        return max(1, min(top_k, self._max_items))

    def search(
        self, query, tier, tag=None, scope=SHARED, top_k=3, method=None, min_score=None,
        deadline_ms=None,
    ):  # fmt: skip
        labels = LABELS.get(tier)  # an unknown tier is never widened to a known one
        if labels is None or not searchable(query, self._limit):
            return self._empty()
        tags = (tag,) if isinstance(tag, str) else tag
        try:
            wait = (
                deadline_ms if type(deadline_ms) is int and deadline_ms >= 1 else self._deadline_ms
            )
            got = self._client.ground(
                query, labels, wait, tags=list(tags or ()), max_items=self._items(top_k)
            )
        except ProviderUnavailable as err:
            raise SearchUnavailable(f"provider unavailable: {err.reason}") from None
        except (
            ProviderRejected
        ) as err:  # a bad token or request is a setup fault, not "not in the documents"
            raise SearchUnavailable(f"provider rejected the request: HTTP {err.status}") from None
        if got.status == "none":
            if got.reason in TRANSIENT:  # said nothing about the documents
                raise SearchUnavailable(f"provider declined: {got.reason}")
            self._seen = (got.index_version, [])
            return self._empty()
        make, result, threshold = self._types()
        found = [to_passage(e, make) for e in got.evidence]
        found = [p for p in found if p.doc_id not in self._exclude]
        if tags:  # a tagged search looks only inside its domain
            found = [p for p in found if set(tags) & set(p.tags)]
        found = found[:top_k]
        self._seen = (got.index_version, found)
        # 1.0 clears Synapse's gate; a thin answer sits at the gate so Synapse offers a human
        score = threshold() if got.low_confidence or got.degraded else 1.0
        if not found or score < max(threshold(), min_score or 0.0):
            return self._empty(score)
        return result("ok", score, [(p, score) for p in found])

    def embed_query(self, query: str):
        import numpy as np

        return np.asarray(unit_vector(query), dtype=np.float64)

    def without(self, doc_id: str) -> CitetrailBackend:
        view = CitetrailBackend(
            self._client, self._deadline_ms, self._types, self._exclude | {doc_id}
        )
        view._seen = self._seen
        return view


def load():
    """KNOWLEDGE_BACKEND="adapters.synapse:load": (backend, count_tokens, rebuild=None)."""
    url, token = os.environ.get("CITETRAIL_URL"), os.environ.get("CITETRAIL_TOKEN")
    if not url or not token:
        raise RuntimeError("CITETRAIL_URL and CITETRAIL_TOKEN must be set")
    client = GroundClient(url, token, timeout_s=5.0)
    try:
        backend = CitetrailBackend(client)
    except (ProviderUnavailable, ContractMismatch, ProviderRejected) as err:
        raise RuntimeError(f"citetrail not usable at start: {type(err).__name__}") from None
    return backend, lambda text: len(text.split()), None
