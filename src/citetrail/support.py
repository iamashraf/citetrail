"""Helpers shared by the agent loop and the retrieve-first path."""

import json
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from citetrail import cancel
from citetrail.bundle import Concept, concept_labels
from citetrail.contract import REFUSAL, Answer, Citation, KnowledgeUnavailable
from citetrail.llm import LLMClient

# Same signals as Synapse's asks_about_past, plus "old ... statement/table/edition".
_PAST = re.compile(
    r"\b(last year|previous|used to|back in|before the change|"
    r"old\b.{0,20}\b(rate|fee|charge|statement|table|edition|price))",
    re.I,
)
_YEAR = re.compile(r"(?<![£$€\d,.])\b(?:19|20)\d{2}\b(?![,.]\d)")


@dataclass(frozen=True)
class Query:
    """One question as the backend runs it: who asks, which edition, how long it may take."""

    question: str
    labels: frozenset[str]
    past: bool  # older editions may be opened
    years: frozenset[int]  # earlier years the question names
    as_of: date | None
    include_superseded: bool
    end: float | None  # time.monotonic() deadline
    today: date
    tags: frozenset[str] = frozenset()  # topic filter: one match is enough; empty narrows nothing

    @property
    def past_ok(self) -> bool:
        """Old editions may open freely: the text asked for the past, or include_superseded alone.

        With as_of, include_superseded adds nothing (E11): an old edition must be in force then.
        """
        return self.past or (self.include_superseded and self.as_of is None)


def past_years(question: str, today: date) -> set[int]:
    """Earlier years the question names outright."""
    years = {int(y) for y in _YEAR.findall(question) if int(y) < today.year}
    if re.search(r"\blast year\b", question, re.I):
        years.add(today.year - 1)
    return years


def period(question: str, today: date) -> tuple[frozenset[int], bool]:
    """The earlier years the question names, and whether it asks about the past at all."""
    years = past_years(question, today)
    return frozenset(years), bool(years) or bool(_PAST.search(question))


def time_left(end: float | None) -> dict[str, float]:
    """The chat timeout option: empty when the host set no deadline."""
    return {} if end is None else {"timeout": end - time.monotonic()}


def chat(
    llm: LLMClient, messages: list[dict[str, str]], end: float | None, **opts: Any
) -> str | None:
    """The model's reply, or None when the host's deadline passed during the call."""
    if scope := cancel.current():
        scope.reached = True
    try:
        raw = llm.chat(messages, json_mode=True, **opts)
    except httpx.TimeoutException as err:
        if end is not None:
            return None
        raise KnowledgeUnavailable(f"model call failed: {err}") from err
    except (httpx.HTTPError, ValueError, KeyError) as err:
        raise KnowledgeUnavailable(f"model call failed: {err}") from err
    if end is not None and time.monotonic() > end:
        return None
    return raw


def parse_reply(raw: str) -> tuple[dict, Any]:
    """The reply object and its action; ({}, None) when the reply is not a JSON object with one."""
    try:
        reply = json.loads(raw)
        return reply, reply["action"]
    except ValueError, KeyError, TypeError:
        return {}, None


def declined(reason: str, trace: list[str], reasoning: list[str] | None = None) -> Answer:
    trace.append(f"declined: {reason}")
    return Answer(
        "replaced",
        REFUSAL,
        failures=[reason],
        trace=trace,
        reasoning=[] if reasoning is None else reasoning,
    )


def citation(c: Concept, end: date | None = None) -> Citation:
    stem = Path(c.path).stem
    newer = c.meta.get("x-synapse-superseded_by") or c.meta.get("superseded_by")
    return Citation(
        passage_id=stem,
        document=stem,
        heading_path=str(c.meta.get("title", stem)),
        effective_date=str(c.meta.get("x-synapse-effective_date", "")),
        superseded_by=Path(str(newer)).stem if newer else None,
        text=c.body,
        tags=tuple(c.meta.get("tags") or ()),
        labels=tuple(sorted(concept_labels(c))),
        path=c.path,
        valid_until=end.isoformat() if end else None,
    )
