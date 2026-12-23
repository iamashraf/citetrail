"""Purge (contract v0.4 rev 8): destroy one withdrawn or superseded document, once and for good.

One staged generation commit, the same machinery as a PUT: the source file goes, the bundle is
rebuilt without it, and the ledger row is written beside the manifest. Whatever is left after the
commit (old generations and bundle versions, vectors nobody owns, caches) is removed by finish(),
which is safe to repeat: a retry with the same purge_request_id runs it again. A purged id stays
as a text-free tombstone in the manifest, so no PUT, DELETE or restore can bring it back.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from citetrail import bundle as okf
from citetrail import embeddings, ingest_retain, purge_ledger
from citetrail.bundle import InvalidDocument, check_id
from citetrail.generations import bundle_lock
from citetrail.ingest_record import Rejected, invalid

if TYPE_CHECKING:
    from citetrail.ingest import Store

MAX_TOMBSTONES = 10_000  # each purged id stays in the ledger and manifest for good
STORES = ("index", "text", "vectors", "derived")  # the cache and the backups are not on disk here


def mark(entry: dict | None, row: dict) -> dict:
    """The manifest tombstone of a purged id: no text, no hash."""
    gone = ingest_retain.tombstone(entry, row["purged_at"], row["index_version"])
    return {k: v for k, v in gone.items() if k != "record_sha256"} | {"purged": True}


class Purger:
    def __init__(self, store: Store):
        self.s = store
        self._clean: set[str] = set()  # ids whose disk stores were found erased since start

    # -- the request ------------------------------------------------------------------------

    def purge(self, doc_id: str, req: dict) -> tuple[dict, bool]:
        """(reply, applied) for a parsed request. A dry run is not applied and changes nothing.
        An id that is already purged answers with its receipt, after cleaning up once more."""
        s = self.s
        try:
            check_id(doc_id)
        except InvalidDocument:
            raise invalid("id") from None
        with bundle_lock(s.out, s.wait):
            rows = purge_ledger.load(s.source)
            same = next(
                (i for i, r in rows.items() if r["purge_request_id"] == req["purge_request_id"]),
                None,
            )
            if same and (
                same != doc_id or rows[same]["fingerprint"] != purge_ledger.fingerprint(doc_id, req)
            ):
                raise Rejected(409, "purge_conflict")
            if doc_id in rows:
                if req["dry_run"]:
                    return self.plan(doc_id, rows[doc_id]["state"], req), False
                self.replay()  # a purge that stopped before its commit is finished now
                self.finish()
                return self.receipt(doc_id, rows[doc_id]), True
            if len(rows) >= MAX_TOMBSTONES:
                raise Rejected(413, "too_large", "documents")
            state = self._state(doc_id, req)
            if req["dry_run"]:
                return self.plan(doc_id, state, req), False
            when = datetime.now(UTC).isoformat(timespec="seconds")
            row = purge_ledger.new_row(rows, doc_id, req, state, when)

            def edit(m: dict, version: str) -> None:
                row["index_version"] = version
                rows[doc_id] = row
                m[doc_id] = mark(m.get(doc_id), row)

            s._transact({doc_id: None}, s._manifest(), edit, ledger=rows)
            self.finish()
            return self.receipt(doc_id, row), True

    def _state(self, doc_id: str, req: dict) -> str:
        """withdrawn, superseded or unknown, or Rejected: only an id that is not served may go."""
        s = self.s
        entry = s._manifest().get(doc_id)
        if entry is None:
            path = s.source / f"{doc_id}.md"
            if not path.exists():
                if req["expected_record_sha256"] != "0" * 64:  # the host sends zeros for an id
                    raise Rejected(409, "sha_mismatch", "expected_record_sha256")  # it never saw
                return "unknown"
            meta, _ = okf.split_front_matter(path.read_bytes().decode())  # a seed document
            if not meta.get("superseded_by"):
                raise Rejected(409, "current_edition")
            return "superseded"
        sent = req["expected_record_sha256"]
        if (
            entry.get("record_sha256", sent) != sent
        ):  # an old tombstone holds none: nothing to check
            raise Rejected(409, "sha_mismatch", "expected_record_sha256")
        if entry["state"] == "withdrawn":
            return "withdrawn"
        if entry.get("superseded_by"):
            return "superseded"
        raise Rejected(409, "current_edition")

    # -- start and cleanup ------------------------------------------------------------------

    def replay(self) -> None:
        """At start, before the first request: the ledger wins over a source or a manifest that
        was restored from before a purge. Raises ValueError on a bad ledger."""
        s = self.s
        rows = purge_ledger.load(s.source)
        manifest = s._manifest()
        stale = [
            i
            for i in rows
            if (s.source / f"{i}.md").exists() or not manifest.get(i, {}).get("purged")
        ]
        if stale:

            def edit(m: dict, version: str) -> None:
                for i in stale:
                    m[i] = mark(m.get(i), rows[i])

            s._transact(dict.fromkeys(stale), manifest, edit, ledger=rows)

    def finish(self) -> None:
        """Remove what a purge may have left, and flush the caches. Safe to repeat."""
        s = self.s
        if not purge_ledger.load(s.source):
            return
        s.gens.adopt()  # old generations, and the links of a crashed commit
        okf.publish(s.out, s.out.parent / s.out.resolve().name)  # drops every other version
        embeddings.prune(embeddings.cache_path(s.out), embeddings.keys(s.bundle.concepts.values()))
        if s.on_purge:
            s.on_purge()

    # -- what is left -----------------------------------------------------------------------

    def _old_versions(self) -> list[Path]:
        live = self.s.out.resolve()
        return [p for p in okf.versions(self.s.out) if p.resolve() != live]

    def _left(self, doc_id: str) -> dict[str, int]:
        """counts(), but an id found clean is not searched for again: it cannot come back."""
        if doc_id in self._clean:
            return dict.fromkeys(STORES, 0)
        left = self.counts(doc_id)
        if not any(left.values()):
            self._clean.add(doc_id)
        return left

    def counts(self, doc_id: str) -> dict[str, int]:
        """How much of the id is still held, by store."""
        s, name = self.s, f"{doc_id}.md"
        roots = [s.source, s.out, *s.gens.others(), *self._old_versions()]
        concepts = s.bundle.concepts
        key = next((k for k in concepts if k.endswith(f"/{name}")), None)
        link = f"(/{key})"
        others = {k: c for k, c in concepts.items() if k != key}
        owned = embeddings.keys(others.values())
        return {
            "index": sum(link in body for body in s.bundle.indexes.values()) if key else 0,
            "text": sum(1 for root in roots for _ in root.rglob(name)),
            "vectors": len(embeddings.stored(embeddings.cache_path(s.out)) - owned),
            "derived": sum(
                link in c.meta["x-related"] or c.meta.get("superseded_by") == f"/{key}"
                for c in others.values()
            ) if key else 0,
        }  # fmt: skip

    def plan(self, doc_id: str, state: str, req: dict) -> dict:
        """The dry run reply."""
        name = f"{doc_id}.md"
        old = [f"{doc_id}@{p.suffix[1:13]}" for p in self._old_versions() if any(p.rglob(name))]
        return {
            "purge_request_id": req["purge_request_id"], "id": doc_id, "state": state,
            "artifacts": [{"store": k, "count": n} for k, n in self.counts(doc_id).items()],
            "editions": [doc_id] * (self.s.source / name).exists() + old,
            "backup_retention_days": self.s.backup_days,
        }  # fmt: skip

    def receipt(self, doc_id: str, row: dict) -> dict:
        """The reply of a purge, with the store statuses as they are now."""
        left = self._left(doc_id)
        expires = date.fromisoformat(row["purged_at"][:10]) + timedelta(self.s.backup_days)
        stores = {k: "hidden" if left[k] else "erased" for k in STORES}
        stores |= {
            "cache": "erased",
            "backups": "hidden" if datetime.now(UTC).date() < expires else "erased",
        }
        return {
            "purge_id": row["purge_id"], "id": doc_id, "purge_request_id": row["purge_request_id"],
            "purged_at": row["purged_at"], "index_version": row["index_version"],
            "backups_expire_on": expires.isoformat(), "stores": stores,
        }  # fmt: skip

    def gone(self, doc_id: str) -> dict | None:
        """The 410 body of a purged id, or None."""
        row = purge_ledger.load(self.s.source).get(doc_id)
        if row is None:
            return None
        got = self.receipt(doc_id, row)
        return {"error": "purged"} | {
            k: got[k] for k in ("id", "purge_id", "purged_at", "index_version", "stores")
        }
