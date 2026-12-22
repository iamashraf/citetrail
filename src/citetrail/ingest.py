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
from citetrail.bundle import RESERVED, Bundle, InvalidDocument, check_id
from citetrail.generations import Generations, bundle_lock, fsync_dir, write_file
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


def _tombstone(entry: dict | None, now: str, version: str) -> dict:
    if entry and entry["state"] == "withdrawn":
        return entry
    return {
        "revision": entry["revision"] if entry else 0, "state": "withdrawn",
        "withdrawn_at": now, "updated_at": now, "withdrawn_index_version": version,
    }  # fmt: skip


class Store:
    def __init__(
        self,
        source: Path,
        out: Path,
        allowed_labels: frozenset[str] | None = None,
        max_document_bytes: int = MAX_DOCUMENT_BYTES,
        max_documents: int = MAX_DOCUMENTS,
        wait: float = WAIT_S,
    ):
        self.source, self.out = source, out
        self.gens = Generations(source)
        self.allowed = allowed_labels
        self.max_bytes, self.max_documents, self.wait = max_document_bytes, max_documents, wait
        self.bundle: Bundle  # set by start(), before the first request
        self.on_change: Callable[[Bundle], None] | None = None  # runs inside the writer lock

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
    ) -> None:
        """Stage, render and load-check, then commit once and publish the bundle.

        edit(manifest, version) changes the manifest once the new index_version is known. A dry
        run stops after the load check. Any failure leaves the old generation and bundle.
        """
        previous = self.source.resolve()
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
                write_file(gen / "manifest.json", json.dumps(manifest, sort_keys=True).encode())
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
            okf.sweep(self.out)
            okf.build(self.source, self.out)
            self.bundle = Bundle(self.out)
        return self.bundle

    def put(self, doc_id: str, body: object, dry_run: bool = False) -> tuple[dict, str]:
        """Apply one edition. Returns (state, "applied" | "noop" | "valid") or raises Rejected.

        supersedes tombstones the named documents in the same commit. dry_run runs every check,
        including the build and its load check, and stores nothing.
        """
        record = parse_put(doc_id, body, self.allowed, self.max_bytes)
        sha = record_sha256(record)
        entry = {
            k: record[k]
            for k in (
                "revision",
                "content_sha256",
                "labels",
                "effective_date",
                "tags",
                "supersedes",
            )
        } | {"record_sha256": sha}
        with bundle_lock(self.out, self.wait):
            manifest = self._manifest()
            current = manifest.get(doc_id)
            if current and current["state"] == "withdrawn":
                raise Rejected(409, "withdrawn")  # a tombstone is final
            if current:
                if record["revision"] < current["revision"]:
                    raise Rejected(409, "stale_revision")
                if record["revision"] == current["revision"]:
                    if current["record_sha256"] == sha:
                        return self._state(doc_id, current), "noop"
                    raise Rejected(409, "revision_conflict")
            old = record["supersedes"]
            if len((self._stems() - set(old)) | {doc_id}) > self.max_documents:
                raise Rejected(413, "too_large", "documents")

            def edit(m: dict, version: str) -> None:
                now = _stamp()
                for each in old:
                    m[each] = _tombstone(m.get(each), now, version)
                m[doc_id] = entry | {
                    "state": "indexed", "updated_at": now, "applied_index_version": version
                }  # fmt: skip

            self._transact(
                {doc_id: source_text(record), **dict.fromkeys(old)}, manifest, edit, dry_run
            )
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
                    m[doc_id] = _tombstone(entry, _stamp(), version)

            gone = (self.source / f"{doc_id}.md").exists()  # removing a file cannot break a build
            self._transact({doc_id: None} if gone else {}, manifest, edit)
            if reason == "unrouted":
                return {"id": doc_id, "revision": 0, "state": "unrouted",
                        "index_version": self.bundle.index_version}, "applied"  # fmt: skip
            return self._state(doc_id, manifest[doc_id]), "applied"
