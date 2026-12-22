"""What a PUT body means: validation, the record, and its hash. Pure functions, no files."""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta

from citetrail import bundle as okf
from citetrail.bundle import InvalidDocument, check_document, check_id

MAX_DOCUMENT_BYTES = 262_144
MAX_DOCUMENTS = 1000
BODY_SLACK = 16 * 1024  # the JSON around the text
MAX_LABELS, MAX_LABEL_CHARS = 32, 64
MAX_SUPERSEDES = 16
BOM = chr(0xFEFF)
HASHED = ("id", "text", "labels", "effective_date", "tags", "approved_by", "source", "supersedes")


class Rejected(Exception):
    """A per-document outcome with its HTTP status. Fixed names only, never document text."""

    def __init__(self, status: int, error: str, field: str | None = None):
        super().__init__(error)
        self.status, self.error, self.field = status, error, field


def invalid(field: str) -> Rejected:
    return Rejected(422, "invalid", field)


def record_sha256(record: dict) -> str:
    """sha256 of the canonical JSON of the DocumentPut fields id, text, labels, effective_date,
    tags, approved_by, source, supersedes. An absent, null, empty-string or empty-list optional is
    left out. labels, tags and supersedes are sorted sets. Not revision, not content_sha256. Keys
    sorted, no spaces, UTF-8, no ASCII escapes: for these field types that is RFC 8785 (JCS)."""
    fields = {k: record[k] for k in HASHED if record.get(k) not in (None, "", [])}
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _clean(value: object) -> bool:
    """A string that can be written out: no lone surrogates."""
    if not isinstance(value, str):
        return False
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def _id_list(body: dict, key: str, own: str) -> list[str]:
    found = body.get(key, [])
    if not isinstance(found, list) or len(found) > MAX_SUPERSEDES or own in found:
        raise invalid(key)
    try:
        for each in found:
            if not _clean(each):
                raise InvalidDocument(key)
            check_id(each)
    except InvalidDocument:
        raise invalid(key) from None
    return sorted(set(found))


def parse_put(doc_id: str, body: object, allowed: frozenset[str] | None, max_bytes: int) -> dict:
    """The record a PUT body describes, or Rejected. Unknown fields are ignored (B1)."""
    try:
        check_id(doc_id)
    except InvalidDocument:
        raise invalid("id") from None
    if not isinstance(body, dict):
        raise invalid("body")
    revision = body.get("revision", 1)  # optional: a host with write-once ids never needs it
    if type(revision) is not int or revision < 1:
        raise invalid("revision")
    text = body.get("text")
    if not _clean(text):
        raise invalid("text")
    raw = text.encode()
    if len(raw) > max_bytes:
        raise Rejected(413, "too_large", "text")
    if "\r" in text or text.startswith(BOM):  # LF only, no BOM, and never rewritten
        raise invalid("text")
    labels = body.get("labels")
    if (
        not isinstance(labels, list)
        or not 0 < len(labels) <= MAX_LABELS
        or not all(_clean(x) and x.strip() and len(x) <= MAX_LABEL_CHARS for x in labels)
    ):
        raise invalid("labels")
    stamp = body.get("effective_date")
    try:
        if not _clean(stamp) or len(stamp) != 10:
            raise ValueError
        day = date.fromisoformat(stamp)
    except ValueError:
        raise invalid("effective_date") from None
    if day > datetime.now(UTC).date() + timedelta(days=1):  # a day of slack for clock zones
        raise invalid("effective_date")
    tags = body.get("tags", [])
    if not isinstance(tags, list) or not all(
        _clean(t) and t and not any(c.isspace() or c == "," for c in t) for t in tags
    ):
        raise invalid("tags")
    extras = {}
    for key in ("approved_by", "source"):
        extras[key] = body.get(key, "")
        if not _clean(extras[key]):
            raise invalid(key)
    supersedes = _id_list(body, "supersedes", doc_id)
    try:
        check_document(doc_id, {}, text)
    except InvalidDocument as err:
        raise invalid(err.field) from None
    content = hashlib.sha256(raw).hexdigest()
    if body.get("content_sha256") != content:
        raise Rejected(422, "sha_mismatch", "content_sha256")
    if allowed is not None and not set(labels) <= allowed:
        raise Rejected(403, "label_not_allowed", "labels")
    return {
        "id": doc_id, "revision": revision, "text": text, "labels": sorted(set(labels)),
        "effective_date": stamp, "tags": sorted(set(tags)), "supersedes": supersedes,
        "content_sha256": content, **extras,
    }  # fmt: skip


def source_text(record: dict) -> str:
    """The source file for a record: front matter the store writes, then the verbatim text."""
    meta = {"labels": record["labels"], "effective_date": record["effective_date"]}
    if record["tags"]:
        meta["tags"] = ", ".join(record["tags"])
    for key in ("approved_by", "source"):
        if record[key]:
            meta[key] = record[key]
    return okf._front(meta) + record["text"]
