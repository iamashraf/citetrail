"""The /v1/documents routes: HTTP in, one Store call, HTTP out. Every write is audited."""

import sys
from datetime import datetime
from email.message import Message
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote

from citetrail import purge_api
from citetrail.bundle import DOC_ID
from citetrail.errors import RETRY, UNAVAILABLE, Invalid
from citetrail.ingest import Store
from citetrail.ingest_record import Rejected

PREFIX = "/v1/documents"
STATES = ("pending", "indexed", "failed", "withdrawn")


class Exchange(Protocol):
    """The part of the HTTP handler these routes use."""

    command: str
    headers: Message
    trace_id: str | None

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> int: ...
    def _read_json(self, limit: int) -> object: ...
    def bearer_ok(self, token: str) -> bool: ...
    def identity_ok(self) -> bool: ...
    @property
    def srv(self) -> Any: ...


def audit(ex: Exchange, op: str, doc_id: str, **seen: object) -> None:
    """One stderr line per write: ids, counts and hashes only. Never text, title or label values."""
    old, new = str(seen.pop("old", "")), str(seen.pop("new", ""))
    fields = {"revision": "-", "sha": "-", "bytes": 0, "labels": 0, "result": "-", **seen}
    tail = f" trace={ex.trace_id}" if ex.trace_id else ""
    print(
        f"audit op={op} id={doc_id if DOC_ID.fullmatch(doc_id) else '-'} "
        + " ".join(f"{k}={v}" for k, v in fields.items())
        + f" old={old[:12] or '-'} new={new[:12] or '-'}{tail}",
        file=sys.stderr,
    )


def _listing(store: Store, args: dict) -> tuple[int, dict]:
    state, raw = args.get("state", [""])[0], args.get("updated_since", [""])[0]
    if state and state not in STATES:
        raise Rejected(422, "invalid", "state")
    since = None
    if raw:
        try:
            since = datetime.fromisoformat(raw)
        except ValueError:
            raise Rejected(422, "invalid", "updated_since") from None
        if since.tzinfo is None:  # a time without a zone means different things to the two sides
            raise Rejected(422, "invalid", "updated_since")
    found, nxt = store.list(args.get("cursor", [""])[0], state, since)
    return 200, {"documents": found, **({"next": nxt} if nxt else {})}


def _write(ex: Exchange, store: Store, doc_id: str, args: dict, seen: dict) -> tuple[int, dict]:
    before = store.bundle.index_version
    if ex.command == "PUT":
        body = ex._read_json(store.max_body)
        if isinstance(body, dict):
            seen["revision"] = body["revision"] if type(body.get("revision")) is int else 1
            seen["labels"] = len(body["labels"]) if isinstance(body.get("labels"), list) else 0
        dry = args.get("dry_run", [""])[0] in ("true", "1")
        state, result = store.put(doc_id, body, dry_run=dry, seen=seen)
        if "retained" in seen:
            seen["superseded_index_version"] = state["index_version"][:12]
        op = "dry_run" if dry else "put"
    else:
        state, result = store.withdraw(doc_id, args.get("reason", ["withdrawn"])[0])
        op = "delete"
    audit(ex, op, doc_id, result=result, old=before, new=state["index_version"],
          sha=state.get("record_sha256", "-"), **seen)  # fmt: skip
    if result == "valid":
        keys = ("id", "revision", "record_sha256", "content_sha256", "index_version")
        return 200, {k: state[k] for k in keys} | {"valid": True}
    return 200, state


def serve(
    ex: Exchange, store: Store | None, write_token: str | None, path: str, query: str,
    purge_token: str | None = None,
) -> int:  # fmt: skip
    raw = path.removeprefix(PREFIX + "/") if path != PREFIX else None
    purging = raw is not None and raw.endswith(purge_api.SUFFIX)  # before unquote: %2F is no route
    doc_id = (
        None if raw is None else unquote(raw.removesuffix(purge_api.SUFFIX) if purging else raw)
    )
    if store is None or write_token is None or doc_id == "":  # ingest is off, or an empty id
        return ex._send(404, {"error": "not_found"})
    allowed = ("GET",) if doc_id is None else ("POST",) if purging else ("GET", "PUT", "DELETE")
    if ex.command not in allowed:
        return ex._send(405, {"error": "method_not_allowed"}, {"Allow": ", ".join(allowed)})
    refused = purge_api.denied(ex, write_token, purge_token, doc_id, purging)
    if refused == 401:
        return ex._send(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
    if refused or not ex.identity_ok():
        return ex._send(403, {"error": "forbidden"})
    args = parse_qs(query)
    length = str(ex.headers.get("Content-Length", ""))
    seen = {"bytes": int(length) if length.isdigit() else 0} if doc_id else {}
    op = "purge" if purging else ex.command.lower()
    try:
        if doc_id is None:
            return ex._send(*_listing(store, args))
        if purging:
            if purge_token is None:  # this provider does not declare supports.purge
                raise Rejected(422, "unsupported")
            before = store.bundle.index_version
            reply, fields = purge_api.run(ex, store, doc_id)
            audit(ex, "purge", doc_id, old=before, new=store.bundle.index_version, **seen, **fields)
            return ex._send(*reply)
        if ex.command == "GET":
            if (gone := store.purger.gone(doc_id)) is not None:
                return ex._send(410, gone)
            state = store.get(doc_id)
            return ex._send(*((200, state) if state else (404, {"error": "not_found"})))
        return ex._send(*_write(ex, store, doc_id, args, seen))
    except Invalid as err:
        status, error = {"content_type": (415, "invalid"), "too_large": (413, "too_large")}.get(
            str(err), (422, "invalid")
        )
        out = {"error": error, **({"field": str(err)} if error == "invalid" else {})}
    except Rejected as err:
        status, out = (
            err.status,
            {"error": err.error, **({"field": err.field} if err.field else {})},
        )
    except OSError:  # disk full, a failed rebuild: nothing was swapped, the old bundle serves
        audit(ex, op, doc_id or "-", result="unavailable", **seen)
        return ex._send(503, UNAVAILABLE, RETRY)
    except Exception:  # a bug is a 500, not a "retry later" the host would repeat forever
        audit(ex, op, doc_id or "-", result="error", **seen)
        raise
    audit(ex, op, doc_id or "-", result=out["error"], **seen)
    return ex._send(status, out, RETRY if status == 503 else None)
