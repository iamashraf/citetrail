"""What a caller may see in a bundle: visibility, link listings, and opening one file."""

import re
from datetime import UTC, date, datetime

from citetrail import telemetry
from citetrail.bundle import Bundle, Concept, concept_labels, edition_date, is_stale


def visible(concept: Concept, labels: frozenset[str]) -> bool:
    """Current enough to use, and open to this caller: it must hold ALL the concept's labels.

    A concept with no label is visible to nobody.
    """
    meta = concept.meta
    return (
        (bool(own := concept_labels(concept)) and own <= labels)
        and meta.get("status", "stable") in ("stable", "deprecated", None, "")
        and not is_stale(meta.get("stale_after"), datetime.now(UTC))
    )


class Reader:
    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    def listing(self, text: str, path: str, labels: frozenset[str]) -> str:
        """Link lines, without those that point at concepts this caller may not see."""
        lines = []
        for line in text.splitlines():
            link = re.search(r"\]\(([^)]+)\)", line)
            target = link and self.bundle.resolve(link[1], path)
            concept = self.bundle.concepts.get(target) if target else None
            if not concept or visible(concept, labels):
                lines.append(line)
        return "\n".join(lines)

    def offered(self, listing: str, path: str) -> list[str]:
        links = re.findall(r"\]\(([^)]+)\)", listing)
        return [p for link in links if (p := self.bundle.resolve(link, path))]

    def find(self, target: str, read: dict[str, Concept]) -> str | None:
        """Root first, then relative to a file already read or a section index."""
        bases = ["index.md", *read, *self.bundle.indexes]
        return next((p for b in bases if (p := self.bundle.resolve(target, b))), None)

    def in_force(self, concept: Concept, as_of: date, labels: frozenset[str]) -> bool:
        """Effective by as_of and not yet replaced by then.

        A successor the caller cannot see counts as replacing it: its date must not leak.
        """
        start = edition_date(concept)
        if start is None or start > as_of:
            return False
        newer = self.bundle.concepts.get(
            self.bundle.resolve(str(concept.meta.get("superseded_by", "")), concept.path) or ""
        )
        if newer and not visible(newer, labels):
            return False
        end = newer and edition_date(newer)
        return not end or end > as_of

    def open(
        self,
        target: str,
        labels: frozenset[str],
        past: bool,
        read: dict[str, Concept],
        trace: list[str],
        as_of: date | None = None,
    ) -> str:
        """The text the model sees for target; read and trace record what happened."""
        path = self.find(target, read)
        if path in self.bundle.indexes:
            return self._open_index(path, labels, trace)
        concept = self.bundle.concepts.get(path) if path else None
        # with as_of, an edition not yet effective on that date does not exist for this call
        start = edition_date(concept) if concept else None
        hidden = bool(as_of and (start is None or start > as_of))
        if path is None or not concept or not visible(concept, labels) or hidden:
            trace.append(f"could not open {target}")
            return f"No such file: {target}"
        # the target is model text; only a visible path that resolved to a bundle file is recorded
        telemetry.record({"citetrail.path": path})
        # an old edition opens when the host allowed it or it was in force on as_of
        old_ok = past or bool(as_of and self.in_force(concept, as_of, labels))
        note = ""
        if concept.meta.get("status") == "deprecated" and not old_ok:
            swap = self._replacement(concept, labels, as_of)
            if swap is None:
                trace.append(f"refused superseded {path}")
                why = (
                    f"was not in force on {as_of}"
                    if as_of
                    else "and the question is not about the past"
                )
                return f"/{path} is superseded {why}."
            newer, replacement = swap
            trace.append(f"{path} is superseded, opened {newer} instead")
            note = f"/{path} is superseded; this is its replacement.\n"
            concept, path = replacement, newer
            telemetry.record({"citetrail.path": path})
        else:
            trace.append(f"opened {path}")
        if concept.meta.get("status") == "deprecated":
            note = "SUPERSEDED EDITION. Use only for the period it names.\n"
        read[path] = concept
        related = self.listing(concept.meta.get("x-related", ""), path, labels)
        telemetry.record({"citetrail.offered": self.offered(related, path)})
        return (
            f"{note}File /{path} (effective {concept.meta.get('x-synapse-effective_date')}):\n"
            f"{concept.body}\nRelated:\n{related}"
        )

    def _open_index(self, path: str, labels: frozenset[str], trace: list[str]) -> str:
        telemetry.record({"citetrail.path": path})
        trace.append(f"opened {path}")
        listing = self.listing(self.bundle.indexes[path], path, labels)
        telemetry.record({"citetrail.offered": self.offered(listing, path)})
        return f"File /{path}:\n{listing}"

    def _replacement(
        self, concept: Concept, labels: frozenset[str], as_of: date | None
    ) -> tuple[str, Concept] | None:
        """Follow superseded_by to the first visible edition that is current or in force on as_of.

        None when a hop is missing, hidden from the caller, or loops back.
        """
        seen = {concept.path}
        while True:
            newer = self.bundle.resolve(str(concept.meta.get("superseded_by", "")), concept.path)
            nxt = self.bundle.concepts.get(newer) if newer else None
            if newer is None or newer in seen or not nxt or not visible(nxt, labels):
                return None
            if nxt.meta.get("status") != "deprecated" or (
                as_of and self.in_force(nxt, as_of, labels)
            ):
                return newer, nxt
            seen.add(newer)
            concept = nxt
