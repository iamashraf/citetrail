"""POST /v1/documents/{id}/purge: who may call it, and HTTP in, one Purger call, HTTP out.

The purge token is a third secret: it opens this route and GET of one document (to verify), and
nothing else. The write token is refused here, so a leaked write token can withdraw, never destroy.
"""

import hashlib

from citetrail import purge_ledger
from citetrail.embeddings import CachedEmbedder
from citetrail.ingest import Store

SUFFIX = "/purge"
MAX_BODY = 4096


def denied(
    ex, write_token: str, purge_token: str | None, doc_id: str | None, purging: bool
) -> int | None:
    """The refusal status for the bearer on this route, or None when it may go on."""
    if purge_token and ex.bearer_ok(purge_token):
        verify = ex.command == "GET" and doc_id is not None
        return None if purging or verify else 403
    if not ex.bearer_ok(write_token):
        return 401
    return 403 if purging and purge_token else None


def _queries(srv) -> CachedEmbedder | None:
    found = getattr(srv.backend, "embedder", None)
    return found if isinstance(found, CachedEmbedder) else None


def forget(srv) -> None:
    """Drop every cached answer and query vector: they may quote the document."""
    srv.cache.clear()
    if queries := _queries(srv):
        queries.clear()


def _caches(srv) -> list[dict]:
    queries = _queries(srv)
    return [
        {"store": "answer_cache", "count": len(srv.cache)},
        {"store": "query_cache", "count": len(queries) if queries else 0},
    ]


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def run(ex, store: Store, doc_id: str) -> tuple[tuple[int, dict], dict]:
    """((status, reply), audit fields). 202 means serving has stopped and a store (or the operator's
    backups, until backups_expire_on) still holds it."""
    req = purge_ledger.parse(ex._read_json(MAX_BODY))
    seen = {
        "purge_request_id": req["purge_request_id"], "reason": req["reason"],
        "audit": _hash(req["audit_id"]), "approver": _hash(req["approved_by"]),
    }  # fmt: skip
    reply, applied = store.purger.purge(doc_id, req)
    if not applied:
        return (200, reply | {"caches": _caches(ex.srv)}), seen | {"result": "dry_run"}
    done = all(v == "erased" for v in reply["stores"].values())  # backups count: 202 until gone
    return (200 if done else 202, reply), seen | {
        "result": "purged" if done else "partial", "purge_id": reply["purge_id"],
    }  # fmt: skip
