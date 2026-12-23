"""Retained editions (contract v0.4 rev 5): the checks a PUT makes against the manifest.

Pure functions over the manifest dict, no files. A held retain record is a live entry whose stored
revision was a retain PUT (keep_superseded true). Its tombstone keeps supersedes and
effective_date, so the history it named survives its withdrawal (E17).
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from citetrail import bundle as okf
from citetrail.ingest_record import Rejected, invalid, source_text


def _now() -> datetime:
    return datetime.now(UTC)


def stamp(manifest: dict) -> str:
    """updated_at for a write under the commit lock: never before any stamp the manifest holds."""
    latest = max((e["updated_at"] for e in manifest.values() if "updated_at" in e), default="")
    return max(_now().isoformat(timespec="seconds"), latest)  # same UTC format: strings sort


def live(entry: dict | None) -> bool:
    return entry is not None and entry["state"] != "withdrawn"


def held(entry: dict | None) -> bool:
    return live(entry) and bool(entry and entry.get("keep_superseded"))  # type: ignore[union-attr]


def _retain_names(entry: dict) -> list[str]:
    """What a retain record names: a live held record, or a withdrawn one that kept its list."""
    return entry.get("supersedes", []) if held(entry) or entry["state"] == "withdrawn" else []


def naming(manifest: dict, doc_id: str) -> list[str]:
    """Ids of the retain records (live or withdrawn) whose supersedes holds doc_id."""
    return sorted(i for i, e in manifest.items() if doc_id in _retain_names(e))


def immediate(manifest: dict, doc_id: str) -> str | None:
    """The naming record that names no other naming record of doc_id (E17, rev 5 R2)."""
    names = naming(manifest, doc_id)
    return next((b for b in names if not set(manifest[b]["supersedes"]) & set(names)), None)


def later_revision(current: dict | None, record: dict) -> None:
    """E7: a later revision of a held retain record keeps its flag, its targets and its date."""
    if not held(current) or current is None:
        return
    if not record["keep_superseded"]:
        raise invalid("keep_superseded")
    if not set(current["supersedes"]) <= set(record["supersedes"]):
        raise invalid("supersedes")
    if record["effective_date"] != current["effective_date"]:
        raise invalid("effective_date")


def retain_targets(manifest: dict, doc_id: str, record: dict) -> tuple[list[str], int]:
    """E4: the current targets to retain, and how many were withdrawn. Raises 422 or 409."""
    ids = record["supersedes"]
    own = set((manifest.get(doc_id) or {}).get("supersedes", ()))
    keep, withdrawn = [], 0
    for target in ids:
        entry = manifest.get(target)
        if entry is None:
            named = any(target in (manifest.get(o) or {}).get("supersedes", ()) for o in ids)
            if target in own or named:  # unrouted earlier: nothing kept, nothing to change
                continue
            raise invalid("supersedes")
        if entry["state"] == "withdrawn":
            withdrawn += 1
        elif (by := entry.get("superseded_by")) is None:
            keep.append(target)
        elif by != doc_id and by not in ids:
            raise Rejected(409, "superseded", "supersedes")
    return keep, withdrawn


def tombstone_targets(manifest: dict, record: dict) -> None:
    """E5: the old path never erases a retained edition, or an id a retain record still names."""
    for target in record["supersedes"]:
        entry = manifest.get(target)
        if (entry is None and naming(manifest, target)) or (
            live(entry) and entry and entry.get("superseded_by")
        ):
            raise Rejected(409, "superseded", "supersedes")


def labels_ok(manifest: dict, doc_id: str, record: dict, keep: list[str]) -> None:
    """E18: the successor's labels are a subset of each live edition it replaces directly."""
    mine = set(record["labels"])
    direct = {i for i, e in manifest.items() if live(e) and e.get("superseded_by") == doc_id}
    for target in {*keep, *direct}:
        if not mine <= set(manifest[target]["labels"]):
            raise invalid("labels")


LINKS = "seed-links.json"  # {id: superseded_by}, provider-internal: never listed, never built


def seed_links(source: Path) -> dict[str, str]:
    """The links of seeds that were unrouted while front matter superseded them. Older
    generations have no such file."""
    try:
        links = json.loads((source / LINKS).read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError:  # truncated or not UTF-8: say so, never echo it
        links = None
    if not isinstance(links, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in links.items()
    ):
        raise ValueError(f"{LINKS} is not a map of ids to ids: restore it from a backup")
    return links


def links_after_delete(source: Path, doc_id: str, entry: dict | None, reason: str) -> dict:
    """The seed links once doc_id is deleted. Unrouting such a seed keeps its link, so a later
    PUT is 409 superseded, never a current edition beside its successor. A tombstone replaces it.
    The link stays if the successor goes: rev 7 says an edition never becomes current again."""
    links = seed_links(source)
    path = source / f"{doc_id}.md"
    if reason == "withdrawn":
        links.pop(doc_id, None)
    elif entry is None and path.exists():
        meta, _ = okf.split_front_matter(path.read_bytes().decode())
        if meta.get("superseded_by"):
            links[doc_id] = meta["superseded_by"]
    return links


def tombstone(entry: dict | None, now: str, version: str) -> dict:
    if entry and entry["state"] == "withdrawn":
        return entry
    kept = (  # a retain record keeps what E17 needs to restore the editions it named
        {k: entry[k] for k in ("supersedes", "effective_date")} if held(entry) and entry else {}
    )
    if entry and "record_sha256" in entry:  # a purge of this id is checked against it
        kept["record_sha256"] = entry["record_sha256"]
    return {
        "revision": entry["revision"] if entry else 0, "state": "withdrawn",
        "withdrawn_at": now, "updated_at": now, "withdrawn_index_version": version, **kept,
    }  # fmt: skip


def seed_entry(source: Path, doc_id: str, record: dict, sha: str) -> dict | None:
    """A PUT of a seed (a source file, no manifest entry) that front matter supersedes.

    Rev 7: a superseded edition is immutable. An exact repeat is a noop, anything else 409, so a
    plain PUT can never drop the link and make an old edition current. None: not such a seed.
    """
    path = source / f"{doc_id}.md"
    if not path.exists():
        if doc_id in seed_links(source):  # unrouted earlier: the file is gone, the link is not
            raise Rejected(409, "superseded")
        return None
    meta, body = okf.split_front_matter(path.read_bytes().decode())
    if not meta.get("superseded_by"):
        return None
    mine, text = okf.split_front_matter(source_text(record))
    kept = {k: v for k, v in meta.items() if k not in ("superseded_by", "valid_until")}
    if (kept, body, record["revision"], record["supersedes"]) != (mine, text, 1, []):  # revision 1
        raise Rejected(409, "superseded")
    return {
        "revision": record["revision"], "state": "indexed", "record_sha256": sha,
        "content_sha256": record["content_sha256"], "superseded_by": meta["superseded_by"],
    }  # fmt: skip


Link = tuple[str, str]  # (successor id, valid_until)


def restore(manifest: dict, doc_id: str, record: dict) -> tuple[Link, dict[str, Link]] | None:
    """E17: the link of a PUT of an id a retain record names and none holds, and the links of
    the other held editions that record names whose own links change (rev 7: sorted by
    effective_date, each ends where the next starts, the last where the naming record starts).
    """
    by = immediate(manifest, doc_id)
    if by is None:
        return None
    if record["supersedes"]:  # it would make a cycle or erase a current edition
        raise invalid("supersedes")
    if live(manifest[by]) and not set(manifest[by]["labels"]) <= set(record["labels"]):
        raise invalid("labels")
    held_by_it = [
        (manifest[t]["effective_date"], t)
        for t in manifest[by]["supersedes"]
        if t != doc_id and live(manifest.get(t)) and manifest[t].get("superseded_by")
    ]
    group = sorted([(record["effective_date"], doc_id), *held_by_it])
    ends = [*group[1:], (manifest[by]["effective_date"], by)]
    links = {t: (nxt, until) for (_, t), (until, nxt) in zip(group, ends, strict=True)}
    mine = links.pop(doc_id)
    return mine, {
        t: link
        for t, link in links.items()
        if link != (manifest[t]["superseded_by"], manifest[t]["valid_until"])
    }


def ended_source(text: str, by: str, until: str) -> str:
    """The source text of a target with its successor and end date added to the front matter."""
    meta, body = okf.split_front_matter(text)
    return okf._front(meta | {"superseded_by": by, "valid_until": until}) + body
