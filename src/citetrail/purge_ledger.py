"""The purge ledger (contract v0.4 rev 8): which ids were purged, and the receipt of each.

A hidden file in every generation, carried forward like seed-links.json: never listed, never
built. It holds ids, hashes and dates, never text. An erasure row keeps no record hash.

A copy of every row also lives OUTSIDE the generations, beside the source symlink
(<source>.purge-ledger.json, append-only, 0600, synced before the generation commit). A restore
of the whole source dir brings back the old generation and its old ledger, but not that file.
load() returns the union, start() refuses a bad file and re-applies it over a restored source.
"""

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from citetrail.bundle import DOC_ID
from citetrail.generations import fsync_dir, write_file
from citetrail.ingest_record import invalid

LEDGER = "purge-ledger.json"
REASONS = ("retention", "erasure", "legal", "mistake")
STATES = ("withdrawn", "superseded", "unknown")
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
PURGE_ID = re.compile(r"pg-[0-9]{4,}")
HEX64 = re.compile(r"[0-9a-f]{64}")
MAX_NOTE = 128
ROW = {
    "purge_id", "purge_request_id", "fingerprint", "purged_at", "index_version", "reason",
    "audit_id", "approved_by", "state",
}  # fmt: skip


def _note(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= MAX_NOTE and value.isprintable()


def _match(pattern: re.Pattern, value: object) -> bool:
    return isinstance(value, str) and bool(pattern.fullmatch(value))


FIELDS = {
    "purge_request_id": lambda v: _match(REQUEST_ID, v),
    "expected_record_sha256": lambda v: _match(HEX64, v),
    "reason": lambda v: v in REASONS,
    "audit_id": _note,
    "approved_by": _note,
}


def parse(body: object) -> dict:
    """The fields of a purge request, or Rejected 422 naming the first bad one."""
    if not isinstance(body, dict):
        raise invalid("body")
    for key, ok in FIELDS.items():
        if not ok(body.get(key)):
            raise invalid(key)
    dry = body.get("dry_run", False)
    if type(dry) is not bool:
        raise invalid("dry_run")
    return {k: body[k] for k in FIELDS} | {"dry_run": dry}


def fingerprint(doc_id: str, req: dict) -> str:
    """What makes two requests the same: every field but dry_run. No text hash for an erasure."""
    same = {k: req[k] for k in FIELDS} | {"id": doc_id}
    if req["reason"] == "erasure":  # the hash of the text would let a ledger reader test a guess
        del same["expected_record_sha256"]
    return hashlib.sha256(json.dumps(same, sort_keys=True).encode()).hexdigest()


def new_row(rows: dict, doc_id: str, req: dict, state: str, when: str) -> dict:
    last = max((int(r["purge_id"][3:]) for r in rows.values()), default=0)
    row = {
        "purge_id": f"pg-{last + 1:04d}", "purge_request_id": req["purge_request_id"],
        "fingerprint": fingerprint(doc_id, req), "purged_at": when, "index_version": "",
        "reason": req["reason"], "audit_id": req["audit_id"], "approved_by": req["approved_by"],
        "state": state,
    }  # fmt: skip
    if req["reason"] != "erasure":
        row["record_sha256"] = req["expected_record_sha256"]
    return row


def _when(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _row(row: object) -> bool:
    if not isinstance(row, dict) or set(row) - {"record_sha256"} != ROW:
        return False
    return (
        all(isinstance(v, str) for v in row.values())
        and _match(PURGE_ID, row["purge_id"]) and _match(REQUEST_ID, row["purge_request_id"])
        and _match(HEX64, row["fingerprint"]) and _match(HEX64, row["index_version"])
        and _when(row["purged_at"]) and row["state"] in STATES and row["reason"] in REASONS
        and _note(row["audit_id"]) and _note(row["approved_by"])
        and (row["reason"] == "erasure") == ("record_sha256" not in row)
        and (row["reason"] == "erasure" or _match(HEX64, row["record_sha256"]))
    )  # fmt: skip


def outer_path(source: Path) -> Path:
    return source.with_name(f"{source.name}.{LEDGER}")


def save_outer(source: Path, rows: dict) -> None:
    """Add rows to the outer ledger: atomic, 0600, synced. Rows are never removed."""
    path = outer_path(source)
    tmp = path.with_name(path.name + ".tmp")  # one writer at a time: the bundle lock
    write_file(tmp, json.dumps(_read(path) | rows, sort_keys=True).encode(), 0o600)
    os.replace(tmp, path)
    fsync_dir(path.parent)


def heal(source: Path) -> None:
    """Write back to the outer file any row it lacks (it was deleted, or restored from older)."""
    rows = load(source)
    if rows and rows != _read(outer_path(source)):
        save_outer(source, rows)


def load(source: Path) -> dict[str, dict]:
    """The rows by id, from the generation and the outer file together."""
    return _read(source / LEDGER) | _read(outer_path(source))


_parsed: dict[Path, tuple[tuple, dict]] = {}  # path -> (stat signature, rows)


def _read(path: Path) -> dict[str, dict]:
    """One file's rows. A missing file has none. A bad file is a ValueError that says so and
    never echoes it. A file that has not changed (mtime, size, inode) is not parsed again."""
    try:
        st = path.stat()
    except FileNotFoundError:
        _parsed.pop(path, None)
        return {}
    sig = (st.st_mtime_ns, st.st_size, st.st_ino)
    if (hit := _parsed.get(path)) and hit[0] == sig:
        return dict(hit[1])
    try:
        rows = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError:  # truncated or not UTF-8
        rows = None
    if not isinstance(rows, dict) or not all(
        isinstance(i, str) and DOC_ID.fullmatch(i) and _row(r) for i, r in rows.items()
    ):
        raise ValueError(f"{path.name} is not a purge ledger: restore it from a backup")
    _parsed[path] = (sig, rows)
    return dict(rows)
