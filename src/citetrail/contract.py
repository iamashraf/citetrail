"""The knowledge-backend contract: question in; a grounded answer or a decline, with citations, out.

Standard library only and nothing backend-specific, so any knowledge backend can implement it.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Protocol

Tier = Literal["unverified", "verified"]
REFUSAL = "I cannot confirm that from the bank's documents."


class KnowledgeUnavailable(Exception):
    """The backend could not run. Not the same as a decline."""


@dataclass(frozen=True)
class Citation:
    """The keys of a Synapse search passage (without its per-search n, score and tokens)."""

    passage_id: str
    document: str
    heading_path: str
    effective_date: str
    superseded_by: str | None
    text: str
    tags: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    path: str = ""  # bundle-relative, unique where document (the file stem) is not
    valid_until: str | None = None  # exclusive end of a retained edition (contract v0.4, E13)


@dataclass(frozen=True)
class Answer:
    status: Literal["cited", "replaced"]  # "replaced": declined, answer holds REFUSAL
    answer: str
    citations: list[Citation] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)  # reason codes for a decline
    trace: list[str] = field(default_factory=list)  # human-readable steps, backend's own words
    # the model's own account of its choices; may quote the question, so it stays local
    reasoning: list[str] = field(default_factory=list)

    @property
    def declined(self) -> bool:
        return self.status == "replaced"


class KnowledgeBackend(Protocol):
    def answer(
        self,
        question: str,
        *,
        tier: Tier = "unverified",
        labels: frozenset[str] | None = None,
        as_of: date | None = None,
        include_superseded: bool = False,
        tags: frozenset[str] = frozenset(),
        deadline_ms: int | None = None,
    ) -> Answer:
        """Decline with reason "deadline" when deadline_ms is spent. Raise KnowledgeUnavailable
        when the backend cannot run.

        labels (the host's call) replaces tier and the question-text rules: the host also decides
        as_of, include_superseded and tags (a topic filter: ANY one tag matches). Without labels,
        tier maps to labels and the rules apply.
        """
        ...
