"""The ingest store: documents in a source dir, a manifest of what the live bundle holds.

The source is a symlink to a generation dir that holds the *.md files and manifest.json. A write
builds the next generation beside it, renders and load-checks the bundle from it, and then commits
with ONE symlink rename (plus a directory fsync). The files and the manifest therefore always
agree, whatever kills the process: before the commit the old generation is the truth, after it the
new one is, and start() finishes the bundle swap from whichever it finds. One writer at a time
(a flock beside the bundle, shared with citetrail build). Nothing here logs or raises text.

A withdrawn id is final: a tombstone, never reused. An edition is one PUT with supersedes: the new
document is applied and the old ones are tombstoned in one commit, under one index_version.
"""

import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import yaml

from citetrail import bundle as okf
from citetrail import ingest_retain as retain
from citetrail import purge_ledger
from citetrail.bundle import RESERVED, Bundle, InvalidDocument, check_id
from citetrail.generations import Generations, bundle_lock, fsync_dir, write_file
from citetrail.ingest_purge import Purger
from citetrail.ingest_record import (
    BODY_SLACK,
    JSON_ESCAPE,
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENTS,
    Rejected,
    invalid,
    parse_put,
    record_sha256,
    source_text,
)

WAIT_S = 10.0  # how long a write waits for the lock before 503 busy
PAGE = 100
REASONS = ("withdrawn", "unrouted")


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(
        self,
        source: Path,
        out: Path,
        allowed_labels: frozenset[str] | None = None,
        max_document_bytes: int = MAX_DOCUMENT_BYTES,
        max_documents: int = MAX_DOCUMENTS,
        wait: float = WAIT_S,
        backup_days: int = 0,
    ):
        self.source, self.out = source, out
        self.gens = Generations(source)
        self.allowed = allowed_labels
        self.max_bytes, self.max_documents, self.wait = max_document_bytes, max_documents, wait
        self.bundle: Bundle  # set by start(), before the first request
        self.on_change: Callable[[Bundle], None] | None = None  # runs inside the writer lock
        self.on_purge: Callable[[], None] | None = None  # flushes the caches, inside the lock
        self.backup_days, self.purger = backup_days, Purger(self)

    @property
    def manifest_path(self) -> Path:
        return self.source / "manifest.json"

    @property
    def max_body(self) -> int:
        return self.max_bytes * JSON_ESCAPE + BODY_SLACK

    # -- state ------------------------------------------------------------------------------

    def _manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text())
        except FileNotFoundError:
            return {}

    def _stems(self) -> set[str]:
        return {p.stem for p in self.source.glob("*.md") if p.stem.lower() not in RESERVED}

    def _state(self, doc_id: str, entry: dict) -> dict:
        return {"id": doc_id, **entry, "index_version": self.bundle.index_version}

    def get(self, doc_id: str) -> dict | None:
        entry = self._manifest().get(doc_id)
        return self._state(doc_id, entry) if entry else None

    def list(
        self, cursor: str = "", state: str = "", since: datetime | None = None
    ) -> tuple[list[dict], str | None]:
        """Ids after cursor in order, optionally one state only, or updated at or after since."""
        manifest = self._manifest()
        # updated_at is whole seconds: floor the filter so a cursor never misses a write
        if since is not None:
            since = since.replace(microsecond=0)
        ids = sorted(
            i for i, e in manifest.items()
            if i > cursor
            and state in ("", e["state"])
            and (since is None or datetime.fromisoformat(e["updated_at"]) >= since)
        )  # fmt: skip
        page = ids[:PAGE]
        return [self._state(i, manifest[i]) for i in page], (page[-1] if len(ids) > PAGE else None)

    def _transact(
        self,
        changes: dict[str, str | None],
        manifest: dict,
        edit: Callable[[dict, str], None],
        dry_run: bool = False,
        links: dict | None = None,
        ledger: dict | None = None,
    ) -> None:
        """Stage, render and load-check, then commit once and publish the bundle.

        edit(manifest, version) changes the manifest once the new index_version is known. A dry
        run stops after the load check. Any failure leaves the old generation and bundle.
        """
        previous = self.source.resolve()
        links = retain.seed_links(self.source) if links is None else links
        ledger = purge_ledger.load(self.source) if ledger is None else ledger
        gen = self.gens.stage(changes)
        final, created = None, False
        try:
            try:
                final, created, _ = okf.prepare(gen, self.out)
                fresh = Bundle(final)
            except ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError:
                raise invalid("text") from None
            if not dry_run:
                edit(manifest, fresh.index_version)
                write_file(
                    gen / "manifest.json", json.dumps(manifest, sort_keys=True).encode(), 0o600
                )
                for name, hidden in ((retain.LINKS, links), (purge_ledger.LEDGER, ledger)):
                    if hidden:  # carried into every generation: stage copies only the documents
                        write_file(gen / name, json.dumps(hidden, sort_keys=True).encode(), 0o600)
                if ledger:  # durable outside the generation BEFORE the commit: a restore of the
                    purge_ledger.save_outer(self.source, ledger)  # source cannot lose a purge
                fsync_dir(gen)
                self.gens.commit(gen)
                okf.publish(self.out, final)
                self.bundle = fresh
        except BaseException:
            # the rename is the commit point, whatever raised: ask the disk, not a flag
            if self.source.resolve() == gen.resolve():
                try:
                    self.gens.commit(previous)
                except BaseException:  # source keeps naming gen: serve it, a retry is a noop
                    self.bundle = fresh
                    self._changed()
                    raise
            self._discard(gen, final if created else None)
            raise
        if dry_run:
            self._discard(gen, final if created else None)
            return
        shutil.rmtree(previous, ignore_errors=True)  # the old text is gone from disk
        self._changed()

    @staticmethod
    def _discard(gen: Path, version_dir: Path | None) -> None:
        shutil.rmtree(gen, ignore_errors=True)
        if version_dir is not None:
            shutil.rmtree(version_dir, ignore_errors=True)

    def _changed(self) -> None:
        if self.on_change:
            self.on_change(self.bundle)

    # -- writes -----------------------------------------------------------------------------

    def start(self) -> Bundle:
        """Finish what a crash left, then rebuild the bundle from the committed generation."""
        with bundle_lock(self.out):
            self.gens.adopt()
            retain.seed_links(self.source)  # refuse to start on a bad link file
            self.purger.replay()  # and on a bad ledger; a restore cannot undo a purge
            okf.sweep(self.out)
            okf.build(self.source, self.out)
            self.bundle = Bundle(self.out)
            self.purger.finish()
        return self.bundle

    def put(
        self, doc_id: str, body: object, dry_run: bool = False, seen: dict | None = None
    ) -> tuple[dict, str]:
        """Apply one edition. Returns (state, "applied" | "noop" | "valid") or raises Rejected.

        supersedes tombstones the named documents in the same commit, or with keep_superseded
        retains them as superseded editions (contract v0.4, E6 order). dry_run runs every check,
        including the build and its load check, and stores nothing. seen gets the counts the
        audit line of a retain PUT reports.
        """
        record = parse_put(doc_id, body, self.allowed, self.max_bytes)
        sha = record_sha256(record)
        keys = ("revision", "content_sha256", "labels", "effective_date", "tags", "supersedes")
        entry = {k: record[k] for k in keys} | {"record_sha256": sha}
        if record["keep_superseded"]:
            entry["keep_superseded"] = True
        with bundle_lock(self.out, self.wait):
            if doc_id in purge_ledger.load(self.source):  # also after a purge whose commit failed
                raise Rejected(409, "purged")
            manifest = self._manifest()
            current = manifest.get(doc_id)
            if current and current["state"] == "withdrawn":  # a tombstone is final
                raise Rejected(409, "purged" if current.get("purged") else "withdrawn")
            if current:
                same = current["revision"] == record["revision"]
                if same and current["record_sha256"] == sha:
                    return self._state(doc_id, current), "noop"
                if current.get("superseded_by"):
                    raise Rejected(409, "superseded")  # a replaced edition is immutable
                if record["revision"] < current["revision"]:
                    raise Rejected(409, "stale_revision")
                if same:
                    raise Rejected(409, "revision_conflict")
            elif seed := retain.seed_entry(self.source, doc_id, record, sha):
                return self._state(doc_id, seed), "noop"  # a superseded seed is immutable
            retain.later_revision(current, record)
            keep: list[str] = []
            restored = None if current else retain.restore(manifest, doc_id, record)
            ended, relinks = restored if restored else (None, {})
            old = record["supersedes"]
            if record["keep_superseded"]:
                keep, withdrawn = retain.retain_targets(manifest, doc_id, record)
                retain.labels_ok(manifest, doc_id, record, keep)
                if seen is not None:
                    seen |= {"keep_superseded": True, "targets": len(old), "retained": len(keep),
                             "retain_target_withdrawn": withdrawn}  # fmt: skip
                old = []  # nothing is tombstoned; withdrawn and unrouted targets stay as they are
            else:
                retain.tombstone_targets(manifest, record)
            freed = set(old)
            if len((self._stems() - freed) | {doc_id}) > self.max_documents:
                raise Rejected(413, "too_large", "documents")

            def edit(m: dict, version: str) -> None:
                now = _stamp()
                for each in old:
                    m[each] = retain.tombstone(m.get(each), now, version)
                for each, (by, until) in relinks.items():
                    m[each] |= {"superseded_by": by, "valid_until": until, "updated_at": now}
                for each in keep:
                    m[each] |= {
                        "superseded_by": doc_id, "valid_until": record["effective_date"],
                        "superseded_index_version": version, "updated_at": now,
                    }  # fmt: skip
                m[doc_id] = entry | {
                    "state": "indexed", "updated_at": now, "applied_index_version": version
                } | ({"superseded_by": ended[0], "valid_until": ended[1],
                      "superseded_index_version": version} if ended else {})  # fmt: skip

            changes: dict[str, str | None] = {
                doc_id: source_text(record, ended),
                **dict.fromkeys(old),
            }
            for each, (by, until) in (
                {k: (doc_id, record["effective_date"]) for k in keep} | relinks
            ).items():
                text = (self.source / f"{each}.md").read_bytes().decode()
                changes[each] = retain.ended_source(text, by, until)
            self._transact(changes, manifest, edit, dry_run)
            if dry_run:
                return self._state(doc_id, entry), "valid"
            return self._state(doc_id, manifest[doc_id]), "applied"

    def withdraw(self, doc_id: str, reason: str = "withdrawn") -> tuple[dict, str]:
        """Delete the text. Unconditional and safe to repeat; an unknown id gets a tombstone.

        reason withdrawn: the tombstone is final, the id never comes back (409 on any PUT).
        reason unrouted: the text goes, nothing is kept, and the id may be written again.
        """
        try:
            check_id(doc_id)
        except InvalidDocument:
            raise invalid("id") from None
        if reason not in REASONS:
            raise invalid("reason")
        with bundle_lock(self.out, self.wait):
            manifest = self._manifest()
            entry = manifest.get(doc_id)
            if entry and entry["state"] == "withdrawn":
                return self._state(doc_id, entry), "noop"

            def edit(m: dict, version: str) -> None:
                if reason == "unrouted":
                    m.pop(doc_id, None)
                else:
                    m[doc_id] = retain.tombstone(entry, _stamp(), version)

            gone = (self.source / f"{doc_id}.md").exists()  # removing a file cannot break a build
            links = retain.links_after_delete(self.source, doc_id, entry, reason)
            self._transact({doc_id: None} if gone else {}, manifest, edit, links=links)
            if reason == "unrouted":
                return {"id": doc_id, "revision": 0, "state": "unrouted",
                        "index_version": self.bundle.index_version}, "applied"  # fmt: skip
            return self._state(doc_id, manifest[doc_id]), "applied"
