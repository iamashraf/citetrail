"""The ingest store: documents in a source dir, a manifest of what the live bundle holds.

One writer at a time (a flock on source/.lock, shared with the CLI build). A write is checked in a
staging copy first, then the source files are replaced, the bundle is rebuilt and swapped, and last
the manifest is written. A crash anywhere leaves the old bundle loadable, and a retry of the same
write applies, because the manifest only moves after the swap. Nothing here logs or raises text.

A withdrawn id is final: a tombstone, never reused. An edition is one PUT with supersedes: the new
document is applied and the old ones are tombstoned in the same swap, under one index_version.
"""

import fcntl
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import yaml

from citetrail import bundle as okf
from citetrail.bundle import RESERVED, Bundle, InvalidDocument, check_id
from citetrail.ingest_record import (
    BODY_SLACK,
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


@contextmanager
def source_lock(source: Path, wait: float | None = None) -> Iterator[None]:
    """Exclusive flock on source/.lock. wait=None blocks. A timeout raises Rejected 503 busy."""
    source.mkdir(parents=True, exist_ok=True)
    with open(source / ".lock", "a") as handle:
        deadline = None if wait is None else time.monotonic() + wait
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if deadline is None else fcntl.LOCK_NB))
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Rejected(503, "busy") from None
                time.sleep(0.01)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")  # not *.md, so a build never reads it
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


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
        self.allowed = allowed_labels
        self.max_bytes, self.max_documents, self.wait = max_document_bytes, max_documents, wait
        self.manifest_path = source / "manifest.json"
        self.bundle: Bundle | None = None
        self.on_change: Callable[[Bundle], None] | None = None  # runs inside the writer lock

    @property
    def max_body(self) -> int:
        return self.max_bytes + BODY_SLACK

    # -- state ------------------------------------------------------------------------------

    def _manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text())
        except FileNotFoundError:
            return {}

    def _save(self, manifest: dict) -> None:
        _atomic_write(self.manifest_path, json.dumps(manifest, sort_keys=True).encode())

    def _stems(self) -> set[str]:
        return {p.stem for p in self.source.glob("*.md") if p.stem not in RESERVED}

    def _state(self, doc_id: str, entry: dict) -> dict:
        return {"id": doc_id, **entry, "index_version": self.bundle.index_version}

    def get(self, doc_id: str) -> dict | None:
        entry = self._manifest().get(doc_id)
        return self._state(doc_id, entry) if entry else None

    def list(
        self, cursor: str = "", state: str = "", since: str = ""
    ) -> tuple[list[dict], str | None]:
        """Ids after cursor in order, optionally one state only, or updated at or after since."""
        manifest = self._manifest()
        ids = sorted(
            i for i, e in manifest.items()
            if i > cursor and state in ("", e["state"]) and e["updated_at"] >= since
        )  # fmt: skip
        page = ids[:PAGE]
        return [self._state(i, manifest[i]) for i in page], (page[-1] if len(ids) > PAGE else None)

    # -- writes -----------------------------------------------------------------------------

    def start(self) -> Bundle:
        """Rebuild from source: a crash between a source write and the swap is applied here."""
        with source_lock(self.source):
            okf.sweep(self.out)
            okf.build(self.source, self.out)
            self.bundle = Bundle(self.out)
        return self.bundle

    def _dry_run(self, changes: dict[str, str | None]) -> None:
        """Build the corpus with these changes in a scratch copy. Nothing live is touched."""
        with tempfile.TemporaryDirectory(dir=self.out.parent, prefix=f"{self.out.name}.tmp-") as t:
            staging = Path(t) / "source"
            staging.mkdir()
            for file in self.source.glob("*.md"):
                try:
                    os.link(file, staging / file.name)  # files are replaced, never edited in place
                except OSError:
                    shutil.copyfile(file, staging / file.name)
            for name, text in changes.items():
                (staging / f"{name}.md").unlink(missing_ok=True)
                if text is not None:
                    (staging / f"{name}.md").write_bytes(text.encode())
            try:
                okf.dry_build(staging, Path(t) / "bundle")
            except ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError:
                raise invalid("text") from None

    def _changed(self) -> None:
        if self.on_change:
            self.on_change(self.bundle)

    def _swap(self, changes: dict[str, str | None]) -> None:
        """Write or delete (None) source files, rebuild and swap. Undo every file on an error."""
        before = {}
        for name in changes:
            path = self.source / f"{name}.md"
            before[path] = path.read_bytes() if path.exists() else None
        try:
            for name, text in changes.items():
                path = self.source / f"{name}.md"
                if text is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write(path, text.encode())
            okf.build(self.source, self.out)
            self.bundle = Bundle(self.out)
        except BaseException:
            for path, data in before.items():
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write(path, data)
            raise

    def put(self, doc_id: str, body: object, dry_run: bool = False) -> tuple[dict, str]:
        """Apply one edition. Returns (state, "applied" | "noop" | "valid") or raises Rejected.

        supersedes tombstones the named documents in the same swap. dry_run runs every check,
        including a scratch build, and stores nothing.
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
        with source_lock(self.source, self.wait):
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
            changes = {doc_id: source_text(record), **dict.fromkeys(old)}
            self._dry_run(changes)
            if dry_run:
                return self._state(doc_id, entry), "valid"
            self._swap(changes)
            now, version = _stamp(), self.bundle.index_version
            for each in old:
                manifest[each] = _tombstone(manifest.get(each), now, version)
            manifest[doc_id] = entry | {
                "state": "indexed",
                "updated_at": now,
                "applied_index_version": version,
            }
            self._save(manifest)
            self._changed()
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
        with source_lock(self.source, self.wait):
            manifest = self._manifest()
            entry = manifest.get(doc_id)
            if entry and entry["state"] == "withdrawn":
                return self._state(doc_id, entry), "noop"
            if (self.source / f"{doc_id}.md").exists():  # removing a file cannot break a build
                self._swap({doc_id: None})
            if reason == "unrouted":
                manifest.pop(doc_id, None)
                gone = {"revision": 0, "state": "unrouted"}
            else:
                gone = manifest[doc_id] = _tombstone(entry, _stamp(), self.bundle.index_version)
            self._save(manifest)
            self._changed()
            return self._state(doc_id, gone), "applied"
