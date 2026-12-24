"""GET /v1/capabilities: what this provider is, what it holds and what it accepts."""

from typing import Any, Protocol

from citetrail.bundle import DOC_ID, RESERVED, Bundle, concept_labels
from citetrail.contract import KnowledgeBackend
from citetrail.evidence import CHARS_PER_TOKEN
from citetrail.ground import MAX_ITEMS, PROVIDER, normalise
from citetrail.ground_request import MAX_BODY_BYTES, MAX_DEADLINE_MS, MAX_QUERY_CHARS
from citetrail.ingest import Store
from citetrail.ingest_purge import MAX_TOMBSTONES
from citetrail.llm import LLMClient

MAX_CAPS_TAGS = 256  # the list is for discovery: the first 256 in sorted order
CONTRACT = "0.6"  # additive since 0.2: a 0.2 to 0.5 host keeps working


class BundleBackend(KnowledgeBackend, Protocol):
    """A backend that answers from one in-memory bundle, which a write swaps."""

    bundle: Bundle
    llm: LLMClient

    def with_bundle(self, bundle: Bundle) -> BundleBackend:
        """The same backend over the bundle a write just swapped in."""
        ...


def with_load(srv) -> dict:
    """The capabilities with the live numbers: a copy, the shared dict never changes.

    Contract 0.6, all additive and feature-detected: limits.model_concurrency (the model slots,
    equal to max_concurrency), max_inflight and queue_max, supports.shed and timings, the measured
    latency, and load.cache_hit_rps, retrieve_rps and model_rps."""
    caps, load = srv.capabilities, srv.admission.load()
    limits = {
        **caps["limits"],
        "model_concurrency": caps["limits"]["max_concurrency"],
        "max_inflight": srv.max_inflight,
        "queue_max": load["queue_max"],
    }
    return {
        **caps,
        "limits": limits,
        "supports": {**caps["supports"], "shed": True, "timings": True},
        "load": {**load, **srv.window.rates(srv.admission.slots)},
        "latency": srv.window.latency(),
        "p95_ms": load["p95_ms"],  # one measured value, not two
    }


def capabilities(
    backend: BundleBackend, max_concurrency: int, store: Store | None = None, purge: bool = False
) -> dict:
    """supports.ingest is present and true only when a store (a write token) is configured, and
    supports.purge only when a purge token is too."""
    concepts = backend.bundle.concepts.values()
    caps: dict[str, Any] = {
        "contract": CONTRACT,
        "provider": PROVIDER,
        "index_version": backend.bundle.index_version,
        "provenance": "quotable",
        "labels": sorted(set().union(*(concept_labels(c) for c in concepts))),
        "tags": sorted({str(t) for c in concepts for t in c.meta.get("tags") or ()})[
            :MAX_CAPS_TAGS
        ],
        "limits": {
            "max_query_chars": MAX_QUERY_CHARS,
            "max_items": MAX_ITEMS,
            "max_item_chars": max((len(normalise(c.body)) for c in concepts), default=0),
            "max_deadline_ms": MAX_DEADLINE_MS,
            "max_body_bytes": MAX_BODY_BYTES,
            "max_concurrency": max_concurrency,
            "evidence_chars_per_token": CHARS_PER_TOKEN,
        },
        "supports": {
            "draft": False, "as_of": True, "include_superseded": True, "tags": True,
            "evidence_budget": True,
        },
        "p95_ms": None,  # not measured yet
    }  # fmt: skip
    if store is not None:  # absent means read-only, so a 0.2 host sees what it saw before
        caps["supports"] |= {"ingest": True, "ingest_async": False, "supersedes_mode": "retain"}
        caps["limits"] |= {
            "max_document_bytes": store.max_bytes,
            "max_documents": store.max_documents,
            "max_ingest_body_bytes": store.max_body,
            "document_id_pattern": f"^{DOC_ID.pattern}$",  # anchored, as the contract publishes it
            "reserved_ids": sorted(RESERVED),
        }
        if store.allowed is not None:
            caps["ingest_labels"] = sorted(store.allowed)
        if purge:
            caps["supports"]["purge"] = True
            caps["limits"] |= {
                "purge_complete_days": store.backup_days,  # a purge is complete when backups expire
                "backup_retention_days": store.backup_days,
                "max_tombstones": MAX_TOMBSTONES,
            }
    return caps
