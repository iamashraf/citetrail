"""Build an OKF v0.3 bundle from the bank's Markdown documents, and load one."""

import hashlib
import os
import posixpath
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import unquote

import yaml

RELATED = "\n# Related\n\n"  # appended after the verbatim source body
DOC_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
RESERVED = frozenset({"index", "log", "readme"})  # names the bundle or the folder already uses
SECTIONS = {
    "products": "Accounts, cards, loans, mortgages, savings, offers and eligibility criteria.",
    "fees": "Fee schedules, current and superseded editions.",
    "guides": "How to do things, opening hours and contact details.",
    "policies": "Complaints, disputes, fraud, lost cards, privacy and account closure.",
}
BY_PREFIX = {
    "fees-": ("fees", "Fee Schedule"),
    "guide-": ("guides", "Guide"),
    "policy-": ("policies", "Policy"),
}


@dataclass
class Concept:
    path: str  # bundle-relative, e.g. fees/fees-cards.md
    meta: dict
    body: str  # without the generated Related section


class InvalidDocument(ValueError):
    """A document the bundle cannot hold. field is a fixed name, never document text."""

    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


def check_id(doc_id: str) -> None:
    if not DOC_ID.fullmatch(doc_id) or doc_id in RESERVED:
        raise InvalidDocument("id")


def _is_date(value: object) -> bool:
    try:
        date.fromisoformat(str(value))
    except ValueError:
        return False
    return True


def check_document(doc_id: str, meta: dict, text: str) -> None:
    """Raise InvalidDocument(field) unless the id, front matter and body can be built."""
    check_id(doc_id)
    newer = meta.get("superseded_by")
    if newer is not None and (
        not isinstance(newer, str) or not DOC_ID.fullmatch(newer) or newer == doc_id
    ):
        raise InvalidDocument("superseded_by")
    until = meta.get("valid_until")
    if until is not None and not _is_date(until):
        raise InvalidDocument("valid_until")
    # a title line, a blank line, then the paragraph that becomes the description; and nothing
    # that could read as front matter or as the generated Related section
    if text.startswith("---") or RELATED in text or not re.match(r"# \S.*\n\n\S", text):
        raise InvalidDocument("text")


def split_front_matter(text: str) -> tuple[dict, str]:
    match = re.match(r"---\n(.*?\n)---\n", text, re.S)
    if not match:
        return {}, text
    return yaml.safe_load(match[1]) or {}, text[match.end() :]


def _read(path: Path) -> str:
    return path.read_bytes().decode()  # no newline translation: bodies are copied exactly


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())


def _front(meta: dict) -> str:
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000) + "---\n"


def _entry(title: str, path: str, description: str) -> str:
    return f"* [{title}](/{path}) - {description}\n"


class Doc(NamedTuple):
    path: str
    kind: str
    title: str
    description: str
    meta: dict
    body: str


def _grab(pattern: str, body: str) -> str:
    found = re.search(pattern, body, re.M)
    if found is None:  # check_document has already refused a body without them
        raise ValueError("a document without a title and a paragraph")
    return found[1].strip()


def _load(source: Path) -> dict[str, Doc]:
    """Every source document that has front matter, checked, by stem."""
    docs: dict[str, Doc] = {}
    for src in sorted(source.glob("*.md")):
        meta, body = split_front_matter(_read(src))
        if not meta:  # README.md describes the folder
            continue
        try:
            check_document(src.stem, meta, body)
        except InvalidDocument as err:
            raise ValueError(f"{src.name}: invalid {err.field}") from None
        section, kind = next(
            (v for k, v in BY_PREFIX.items() if src.stem.startswith(k)), ("products", "Product")
        )
        description = _grab(r"^# .+\n\n(.+)$", body)
        # the first paragraph alone does not say which facts a file holds
        headings = "; ".join(h.strip() for h in re.findall(r"^##+ (.+)$", body, re.M))
        if headings:
            description += f" Sections: {headings}."
        docs[src.stem] = Doc(
            f"{section}/{src.name}", kind, _grab(r"^# (.+)$", body), description, meta, body
        )
    return docs


def _write_concepts(docs: dict[str, Doc], out: Path) -> None:
    tags = {s: re.findall(r"[^,\s]+", str(d.meta.get("tags", ""))) for s, d in docs.items()}
    for stem, doc in docs.items():
        newer = doc.meta.get("superseded_by")
        front: dict[str, Any] = {
            "type": doc.kind,
            "title": doc.title,
            "description": doc.description,
        }
        front |= {"tags": tags[stem], "status": "deprecated" if newer else "stable"}
        named = newer  # kept below even when the successor is withdrawn (E13)
        newer = newer if newer in docs else None  # a withdrawn successor: deprecated, no successor
        if newer:
            front["superseded_by"] = "/" + docs[newer].path
        # No `verified` or `stale_after`: the sources give neither, and the spec says do not invent.
        front["generated"] = {"by": "citetrail/0.1.0"}
        front["sources"] = [{"resource": f"urn:synapse-docs:{stem}", "title": doc.title}]
        for key in ("audience", "approved_by", "effective_date"):
            front[f"x-synapse-{key}"] = str(doc.meta.get(key, ""))
        if named and ("valid_until" in doc.meta or not newer):  # keep the id (E13)
            front["x-synapse-superseded_by"] = named
        if "valid_until" in doc.meta:  # a retained edition always has both
            front["x-synapse-valid_until"] = str(doc.meta["valid_until"])
        if "labels" in doc.meta:
            front["x-synapse-labels"] = doc.meta["labels"]

        links = [newer] if newer else []
        links += [s for s, d in docs.items() if d.meta.get("superseded_by") == stem]
        shared = sorted(
            (-len(set(tags[stem]) & set(tags[s])), s) for s in docs if s != stem and s not in links
        )
        links += [s for score, s in shared if score][:4]
        related = "".join(f"* [{docs[s].title}](/{docs[s].path})\n" for s in links)
        _write(out / doc.path, _front(front) + doc.body + (RELATED + related if related else ""))


def _write_indexes(docs: dict[str, Doc], out: Path) -> None:
    for section in SECTIONS:
        current: list[str] = []
        old: list[str] = []
        for doc in docs.values():
            if doc.path.startswith(section + "/"):
                entry = _entry(doc.title, doc.path, doc.description)
                (old if doc.meta.get("superseded_by") else current).append(entry)
        text = f"# {section.title()}\n\n" + "".join(current)
        if old:
            text += "\n# Superseded editions\n\n" + "".join(old)
        _write(out / section / "index.md", text)

    root = {
        "okf_version": "0.3",
        "title": "Synapse Bank knowledge",
        "description": "Products, fees, guides and policies of the fictional Synapse Bank.",
    }
    entries = "".join(_entry(s.title(), f"{s}/index.md", d) for s, d in SECTIONS.items())
    _write(out / "index.md", _front(root) + "# Sections\n\n" + entries)


def _render(source: Path, out: Path) -> int:
    """Write one concept per source document that has front matter into the empty dir out."""
    docs = _load(source)
    _write_concepts(docs, out)
    _write_indexes(docs, out)
    return len(docs)


def _versions(out: Path) -> list[Path]:
    return [
        p for p in out.parent.glob(f"{out.name}.*") if re.fullmatch(r"[0-9a-f]{64}", p.suffix[1:])
    ]


def _point(out: Path, final: Path) -> None:
    """Make out a symlink to final. One os.replace: a reader sees the old or the new bundle."""
    if out.exists() and not out.is_symlink():  # a plain directory from before: keep it as a version
        if not any(out.iterdir()):
            out.rmdir()
        elif (kept := out.parent / f"{out.name}.{Bundle(out).index_version}").exists():
            shutil.rmtree(out)  # the new bundle has the same content
        else:
            os.replace(out, kept)
    link = out.parent / f"{out.name}.link-{uuid.uuid4().hex}"
    os.symlink(final.name, link)
    os.replace(link, out)


def sweep(out: Path) -> None:
    """Remove what a crashed build left behind. The caller holds the source lock."""
    for stray in (*out.parent.glob(f"{out.name}.tmp-*"), *out.parent.glob(f"{out.name}.link-*")):
        if stray.is_dir() and not stray.is_symlink():
            shutil.rmtree(stray, ignore_errors=True)
        else:
            stray.unlink(missing_ok=True)  # a link left by a kill inside _point


def prepare(source: Path, out: Path) -> tuple[Path, bool, int]:
    """Render source in a temp sibling, load-check it, and name it out.<version>.

    Returns (version dir, whether it is new, concept count). Nothing live changes: out still
    points where it did. The caller holds the bundle lock.
    """
    if out.exists() and not out.is_symlink() and any(out.iterdir()):
        index = out / "index.md"
        if not index.exists() or "okf_version" not in split_front_matter(_read(index))[0]:
            raise ValueError(f"{out} is not empty and is not a bundle; refusing to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    sweep(out)
    tmp = out.parent / f"{out.name}.tmp-{uuid.uuid4().hex}"
    try:
        count = _render(source, tmp)
        final = out.parent / f"{out.name}.{Bundle(tmp).index_version}"  # the load check
        created = not final.exists()  # else the same content is already on disk
        if created:
            os.replace(tmp, final)
        else:
            shutil.rmtree(tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final, created, count


def publish(out: Path, final: Path) -> None:
    """Swap the out symlink to final, then drop the other versions."""
    _point(out, final)
    for old in _versions(out):
        if old != final:
            shutil.rmtree(old, ignore_errors=True)


def build(source: Path, out: Path) -> int:
    """prepare then publish. A failure at any step leaves the bundle out points at untouched."""
    final, _, count = prepare(source, out)
    publish(out, final)
    return count


class Bundle:
    """Every Markdown file of a bundle, held in memory: nothing outside the root can be read."""

    def __init__(self, root: Path):
        if not (root / "index.md").is_file():
            raise FileNotFoundError(f"no bundle at {root}; run: citetrail build")
        base = root.resolve()
        self.concepts: dict[str, Concept] = {}
        self.indexes: dict[str, str] = {}
        digest = hashlib.sha256()
        for file in sorted(root.rglob("*.md")):
            rel = file.relative_to(root)
            if any(p.startswith(".") for p in rel.parts) or not file.resolve().is_relative_to(base):
                continue
            path, text = rel.as_posix(), _read(file)
            digest.update(f"{path}\0{text}\0".encode())
            if rel.name == "index.md":
                self.indexes[path] = split_front_matter(text)[1]
            elif rel.name != "log.md":
                meta, body = split_front_matter(text)
                if isinstance(meta, dict) and meta.get("type"):
                    self.concepts[path] = Concept(path, meta, body.split(RELATED)[0])
                    self.concepts[path].meta["x-related"] = body.partition(RELATED)[2]
        self.index_version = digest.hexdigest()  # changes with any byte of any file

    def resolve(self, target: str, from_path: str = "index.md") -> str | None:
        """OKF §6: a leading / is the bundle root, anything else is relative to the file."""
        target = unquote(target.split("#")[0].strip())
        if not target or ":" in target:
            return None
        if not target.startswith("/"):
            target = posixpath.join(posixpath.dirname(from_path), target)
        path = posixpath.normpath(target.lstrip("/"))
        for candidate in (path, posixpath.join(path, "index.md")):
            if candidate in self.concepts or candidate in self.indexes:
                return candidate
        return None


def is_stale(value: object, now: datetime) -> bool:
    """OKF §5.5: absent is not stale; a value that cannot be parsed is never fresh."""
    if value in (None, ""):
        return False
    when: Any = value  # YAML gives a date or a datetime, a string is parsed below
    try:
        if isinstance(value, str):  # date only is 10 characters
            when = (date if len(value) == 10 else datetime).fromisoformat(value)
        if not isinstance(when, datetime):
            when = datetime(when.year, when.month, when.day, tzinfo=UTC)
        return now >= when
    except ValueError, TypeError, AttributeError:
        return True


def edition_date(concept: Concept) -> date | None:
    try:
        return date.fromisoformat(str(concept.meta.get("x-synapse-effective_date")))
    except ValueError:
        return None


def valid_until(concept: Concept) -> date | None:
    """The stored exclusive end of a retained edition, or None (current, or end unknown)."""
    try:
        return date.fromisoformat(str(concept.meta["x-synapse-valid_until"]))
    except KeyError, ValueError:
        return None


def edition_year(concept: Concept) -> int | None:
    edition = edition_date(concept)
    return edition.year if edition else None


def concept_labels(concept: Concept) -> frozenset[str]:
    """Audience plus labels. None means the concept is visible to nobody."""
    extra = concept.meta.get("x-synapse-labels")
    found = [concept.meta.get("x-synapse-audience"), *(extra if isinstance(extra, list) else [])]
    return frozenset(label for label in found if isinstance(label, str) and label)
