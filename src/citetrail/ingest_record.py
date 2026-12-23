"""What a PUT body means: validation, the record, and its hash. Pure functions, no files."""

import hashlib
import json
import re
from datetime import UTC, date, datetime, timedelta

from citetrail import bundle as okf
from citetrail.bundle import InvalidDocument, check_document, check_id
from citetrail.ground_request import MAX_LABELS

MAX_DOCUMENT_BYTES = 262_144
MAX_DOCUMENTS = 1000
BODY_SLACK = 16 * 1024  # the JSON around the text
JSON_ESCAPE = 6  # a control character in ASCII-escaped JSON is six bytes: size the body for it
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
LABEL = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}"
)  # one shape, so nothing hides by a stray space
MAX_SUPERSEDES = 16
MAX_TAGS, MAX_TAG_CHARS, MAX_TEXT_FIELD = 32, 64, 256
BOM = chr(0xFEFF)
HASHED = (
    "id", "text", "labels", "effective_date", "tags", "approved_by", "source", "supersedes",
    "keep_superseded",
)  # fmt: skip


class Rejected(Exception):
    """A per-document outcome with its HTTP status. Fixed names only, never document text."""

    def __init__(self, status: int, error: str, field: str | None = None):
        super().__init__(error)
        self.status, self.error, self.field = status, error, field


def invalid(field: str) -> Rejected:
    return Rejected(422, "invalid", field)


def record_sha256(record: dict) -> str:
    """sha256 of the canonical JSON of the DocumentPut fields id, text, labels, effective_date,
    tags, approved_by, source, supersedes, keep_superseded. An absent, null, empty-string,
    empty-list or false optional is left out (false by identity: 0 == False, so a tuple would
    also drop 0). labels, tags and supersedes are sorted sets. Not revision, not content_sha256.
    Keys
    sorted, no spaces, UTF-8, no ASCII escapes: for these field types that is RFC 8785 (JCS)."""
    fields = {k: v for k in HASHED if (v := record.get(k)) is not False and v not in (None, "", [])}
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
    if not isinstance(text, str) or not _clean(text):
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
        or not all(isinstance(x, str) and _clean(x) and LABEL.fullmatch(x) for x in labels)
    ):
        raise invalid("labels")
    stamp = body.get("effective_date")
    try:
        if not isinstance(stamp, str) or not _clean(stamp) or not DATE.fullmatch(stamp):
            raise ValueError
        day = date.fromisoformat(stamp)
    except ValueError:
        raise invalid("effective_date") from None
    if day > datetime.now(UTC).date() + timedelta(days=1):  # a day of slack for clock zones
        raise invalid("effective_date")
    tags = body.get("tags", [])
    if (
        not isinstance(tags, list)
        or len(tags) > MAX_TAGS
        or not all(
            isinstance(t, str)
            and _clean(t)
            and 0 < len(t) <= MAX_TAG_CHARS
            and not any(c.isspace() or c == "," for c in t)
            for t in tags
        )
    ):
        raise invalid("tags")
    extras = {}
    for key in ("approved_by", "source"):
        extras[key] = body.get(key, "")
        if not _clean(extras[key]) or len(extras[key]) > MAX_TEXT_FIELD:
            raise invalid(key)
    supersedes = _id_list(body, "supersedes", doc_id)
    keep = body.get("keep_superseded", False)
    if type(keep) is not bool or (keep and not supersedes):
        raise invalid("keep_superseded")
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
        "keep_superseded": keep, "content_sha256": content, **extras,
    }  # fmt: skip


def source_text(record: dict, ended: tuple[str, str] | None = None) -> str:
    """The source file for a record: front matter the store writes, then the verbatim text.

    ended is (successor id, valid_until) for an edition stored already superseded (E17).
    """
    meta = {"labels": record["labels"], "effective_date": record["effective_date"]}
    if ended:
        meta |= {"superseded_by": ended[0], "valid_until": ended[1]}
    if record["tags"]:
        meta["tags"] = ", ".join(record["tags"])
    for key in ("approved_by", "source"):
        if record[key]:
            meta[key] = record[key]
    return okf._front(meta) + record["text"]
