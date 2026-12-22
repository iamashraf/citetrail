"""Stand-ins for Synapse's Passage and SearchResult, so adapter tests run without Synapse.
The e2e test compares their fields with the real classes, so a Synapse change fails there.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    document: str
    heading_path: str
    audience: str
    text: str
    superseded_by: str | None = None
    effective_date: str = ""
    approved_by: str = ""
    tags: tuple[str, ...] = ()
    scope: str = "shared"


@dataclass
class SearchResult:
    status: str
    gate_score: float
    passages: list


THRESHOLD = 0.65620157122612


def types():
    return Passage, SearchResult, lambda: THRESHOLD
