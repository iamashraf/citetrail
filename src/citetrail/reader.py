"""What a caller may see in a bundle: visibility, link listings, and opening one file."""

import re
from datetime import UTC, date, datetime

from citetrail import telemetry
from citetrail.bundle import Bundle, Concept, concept_labels, edition_date, is_stale, valid_until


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
    def __init__(self, bundle: Bundle, tags: frozenset[str] = frozenset()):
        self.bundle = bundle
        self.tags = tags  # a topic filter, not access: it narrows what is listed and opened

    def listing(
        self, text: str, path: str, labels: frozenset[str], past: bool, as_of: date | None
    ) -> str:
        """Link lines, without those that point at editions this caller may not be served."""
        lines = []
        for line in text.splitlines():
            link = re.search(r"\]\(([^)]+)\)", line)
            target = link and self.bundle.resolve(link[1], path)
            concept = self.bundle.concepts.get(target) if target else None
            if not concept or self.servable(concept, labels, past, as_of):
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
        newer = self._successor(concept)
        if newer and not visible(newer, labels):
            return False
        end = self.end(concept)
        if not end:  # superseded with no end known (a seed document): never in force (E9, E13)
            return not (
                concept.meta.get("superseded_by") or concept.meta.get("x-synapse-superseded_by")
            )
        return end > as_of

    def end(self, concept: Concept) -> date | None:
        """Where an edition stops: its stored valid_until (D2), else its successor's start."""
        newer = self._successor(concept)
        return valid_until(concept) or (edition_date(newer) if newer else None)

    def _successor(self, concept: Concept) -> Concept | None:
        path = self.bundle.resolve(str(concept.meta.get("superseded_by", "")), concept.path)
        return self.bundle.concepts.get(path or "")

    def servable(
        self, concept: Concept, labels: frozenset[str], past: bool, as_of: date | None
    ) -> bool:
        """THE edition rule, for every read path: may this caller be served this edition now?

        Labels first (its own), then the date (not yet effective on as_of is nothing), then a
        superseded edition only when its successor is open to the caller too (D7) and the request
        asked for the past or it was in force on as_of.
        """
        if not self.listed(concept, labels, as_of):
            return False
        if concept.meta.get("status") != "deprecated":
            return True
        newer = self._successor(concept)
        if newer and not visible(newer, labels):  # a narrowed successor must not leave it wider
            return False
        return past or bool(as_of and self.in_force(concept, as_of, labels))

    def listed(self, concept: Concept, labels: frozenset[str], as_of: date | None) -> bool:
        """Open to this caller, on the requested topic and, with as_of, already effective then."""
        start = edition_date(concept)
        return (
            visible(concept, labels)
            and not (as_of and (start is None or start > as_of))
            and (
                not self.tags or not self.tags.isdisjoint(map(str, concept.meta.get("tags") or ()))
            )
        )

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
            return self._open_index(path, labels, past, as_of, trace)
        concept = self.bundle.concepts.get(path) if path else None
        if path is None or not concept or not self.listed(concept, labels, as_of):
            trace.append(f"could not open {target}")
            return f"No such file: {target}"
        # the target is model text; only a visible path that resolved to a bundle file is recorded
        telemetry.record({"citetrail.path": path})
        # an old edition opens when the host allowed it or it was in force on as_of
        note = ""
        if not self.servable(concept, labels, past, as_of):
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
        related = self.listing(concept.meta.get("x-related", ""), path, labels, past, as_of)
        telemetry.record({"citetrail.offered": self.offered(related, path)})
        return (
            f"{note}File /{path} (effective {concept.meta.get('x-synapse-effective_date')}):\n"
            f"{concept.body}\nRelated:\n{related}"
        )

    def _open_index(
        self, path: str, labels: frozenset[str], past: bool, as_of: date | None, trace: list[str]
    ) -> str:
        telemetry.record({"citetrail.path": path})
        trace.append(f"opened {path}")
        listing = self.listing(self.bundle.indexes[path], path, labels, past, as_of)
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
            if newer is None or newer in seen or not nxt or not self.listed(nxt, labels, as_of):
                return None
            if self.servable(nxt, labels, False, as_of):
                return newer, nxt
            seen.add(newer)
            concept = nxt
