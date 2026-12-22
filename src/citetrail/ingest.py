"""The ingest store: documents in a source dir, a manifest of what the live bundle holds.

One writer at a time (a flock on source/.lock, shared with the CLI build). A write is checked in a
staging copy first, then the source file is replaced, the bundle is rebuilt and swapped, and last
the manifest is written. A crash anywhere leaves the old bundle loadable, and a retry of the same
write applies, because the manifest only moves after the swap. Nothing here logs or raises text.
"""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import yaml

from citetrail import bundle as okf
from citetrail.bundle import RESERVED, Bundle, InvalidDocument, check_document, check_id

MAX_DOCUMENT_BYTES = 262_144
MAX_DOCUMENTS = 1000
BODY_SLACK = 16 * 1024  # the JSON around the text
WAIT_S = 10.0  # how long a write waits for the lock before 503 busy
PAGE = 100
MAX_LABELS, MAX_LABEL_CHARS = 32, 64


class Rejected(Exception):
    """A per-document outcome with its HTTP status. Fixed names only, never document text."""

    def __init__(self, status: int, error: str, field: str | None = None):
        super().__init__(error)
        self.status, self.error, self.field = status, error, field


@contextmanager
def source_lock(source: Path, wait: float | None = None):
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


def record_sha256(record: dict) -> str:
    """Canonical JSON of every field except revision. A label change alone changes it."""
    fields = {k: v for k, v in record.items() if k != "revision"}
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _invalid(field: str) -> Rejected:
    return Rejected(422, "invalid", field)


def parse_put(doc_id: str, body: object, allowed: frozenset[str] | None, max_bytes: int) -> dict:
    """The record a PUT body describes, or Rejected. Unknown fields are ignored (B1)."""
    try:
        check_id(doc_id)
    except InvalidDocument:
        raise _invalid("id") from None
    if not isinstance(body, dict):
        raise _invalid("body")
    revision = body.get("revision")
    if type(revision) is not int or revision < 1:
        raise _invalid("revision")
    text = body.get("text")
    if not isinstance(text, str):
        raise _invalid("text")
    try:
        raw = text.encode()
    except UnicodeEncodeError:  # a lone surrogate
        raise _invalid("text") from None
    if len(raw) > max_bytes:
        raise Rejected(413, "too_large", "text")
    labels = body.get("labels")
    if (
        not isinstance(labels, list)
        or not 0 < len(labels) <= MAX_LABELS
        or not all(isinstance(x, str) and x.strip() and len(x) <= MAX_LABEL_CHARS for x in labels)
    ):
        raise _invalid("labels")
    stamp = body.get("effective_date")
    try:
        if not isinstance(stamp, str) or len(stamp) != 10:
            raise ValueError
        date.fromisoformat(stamp)
    except ValueError:
        raise _invalid("effective_date") from None
    newer = body.get("superseded_by")
    tags = body.get("tags", [])
    if not isinstance(tags, list) or not all(
        isinstance(t, str) and t and not any(c.isspace() or c == "," for c in t) for t in tags
    ):
        raise _invalid("tags")
    extras = {}
    for key in ("approved_by", "source"):
        extras[key] = body.get(key, "")
        if not isinstance(extras[key], str):
            raise _invalid(key)
    try:
        check_document(doc_id, {"superseded_by": newer}, text)
    except InvalidDocument as err:
        raise _invalid(err.field) from None
    if body.get("content_sha256") != hashlib.sha256(raw).hexdigest():
        raise Rejected(422, "sha_mismatch", "content_sha256")
    if allowed is not None and not set(labels) <= allowed:
        raise Rejected(403, "label_not_allowed", "labels")
    return {
        "id": doc_id, "revision": revision, "text": text, "labels": sorted(set(labels)),
        "effective_date": stamp, "superseded_by": newer, "tags": tags, **extras,
    }  # fmt: skip


def _source_text(record: dict) -> str:
    meta = {"labels": record["labels"], "effective_date": record["effective_date"]}
    if record["superseded_by"]:
        meta["superseded_by"] = record["superseded_by"]
    if record["tags"]:
        meta["tags"] = ", ".join(record["tags"])
    for key in ("approved_by", "source"):
        if record[key]:
            meta[key] = record[key]
    return okf._front(meta) + record["text"]


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def normalised_sha256(text: str) -> str:
    """The evidence sha256: over NFKC-normalised, whitespace-collapsed text."""
    return hashlib.sha256(
        " ".join(unicodedata.normalize("NFKC", text).split()).encode()
    ).hexdigest()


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

    def list(self, cursor: str = "") -> tuple[list[dict], str | None]:
        manifest = self._manifest()
        ids = sorted(i for i in manifest if i > cursor)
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

    def _dry_run(self, record: dict) -> None:
        """Build the corpus with this record in a scratch copy. Source and bundle stay untouched."""
        with tempfile.TemporaryDirectory(dir=self.out.parent, prefix=f"{self.out.name}.tmp-") as t:
            staging = Path(t) / "source"
            staging.mkdir()
            for file in self.source.glob("*.md"):
                try:
                    os.link(file, staging / file.name)  # files are replaced, never edited in place
                except OSError:
                    shutil.copyfile(file, staging / file.name)
            (staging / f"{record['id']}.md").unlink(missing_ok=True)
            (staging / f"{record['id']}.md").write_bytes(_source_text(record).encode())
            try:
                okf.dry_build(staging, Path(t) / "bundle")
            except ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError:
                raise _invalid("text") from None

    def _link_of(self, doc_id: str) -> str | None:
        try:
            meta = okf.split_front_matter((self.source / f"{doc_id}.md").read_bytes().decode())[0]
        except FileNotFoundError:
            return None
        return meta.get("superseded_by") if isinstance(meta, dict) else None

    def _check_successor(self, record: dict) -> None:
        node = record["superseded_by"]
        if node is None:
            return
        if not (self.source / f"{node}.md").exists():  # unknown, or withdrawn
            raise _invalid("superseded_by")
        for _ in range(self.max_documents + 1):  # a cycle would walk back to this id
            if node == record["id"]:
                raise _invalid("superseded_by")
            node = self._link_of(node)
            if node is None:
                return
        raise _invalid("superseded_by")

    def _swap(self, path: Path, data: bytes | None, before: bytes | None) -> None:
        """Write (or delete, data None) one source file, rebuild, swap. Undo the file on error."""
        try:
            if data is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_write(path, data)
            okf.build(self.source, self.out)
            self.bundle = Bundle(self.out)
        except BaseException:
            if before is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_write(path, before)
            raise

    def put(self, doc_id: str, body: object) -> tuple[dict, str]:
        """Apply one edition. Returns (state, "applied" | "noop") or raises Rejected."""
        record = parse_put(doc_id, body, self.allowed, self.max_bytes)
        sha = record_sha256(record)
        with source_lock(self.source, self.wait):
            manifest = self._manifest()
            current = manifest.get(doc_id)
            if current:
                if record["revision"] < current["revision"]:
                    raise Rejected(409, "stale_revision")
                if record["revision"] == current["revision"]:
                    if current["state"] == "indexed" and current["record_sha256"] == sha:
                        return self._state(doc_id, current), "noop"
                    raise Rejected(409, "revision_conflict")
            if doc_id not in (stems := self._stems()) and len(stems) >= self.max_documents:
                raise Rejected(413, "too_large", "documents")
            self._check_successor(record)
            self._dry_run(record)
            path = self.source / f"{doc_id}.md"
            before = path.read_bytes() if path.exists() else None
            self._swap(path, _source_text(record).encode(), before)
            manifest[doc_id] = {
                "revision": record["revision"], "state": "indexed", "record_sha256": sha,
                "labels": record["labels"], "effective_date": record["effective_date"],
                "superseded_by": record["superseded_by"], "updated_at": _stamp(),
            }  # fmt: skip
            self._save(manifest)
            return self._state(doc_id, manifest[doc_id]), "applied"

    def withdraw(self, doc_id: str, revision: object) -> tuple[dict, str]:
        """Tombstone: the text is deleted, the id and revision stay. Unknown ids get a tombstone."""
        try:
            check_id(doc_id)
        except InvalidDocument:
            raise _invalid("id") from None
        if type(revision) is not int or revision < 1:
            raise _invalid("revision")
        with source_lock(self.source, self.wait):
            manifest = self._manifest()
            current = manifest.get(doc_id)
            if current:
                if revision < current["revision"]:
                    raise Rejected(409, "stale_revision")
                if revision == current["revision"]:
                    if current["state"] == "withdrawn":
                        return self._state(doc_id, current), "noop"
                    raise Rejected(409, "revision_conflict")
            path = self.source / f"{doc_id}.md"
            if path.exists():  # removing a file cannot break a build: no dry run, never blocked
                self._swap(path, None, path.read_bytes())
            now = _stamp()
            manifest[doc_id] = {
                "revision": revision,
                "state": "withdrawn",
                "withdrawn_at": now,
                "updated_at": now,
            }
            self._save(manifest)
            return self._state(doc_id, manifest[doc_id]), "applied"
