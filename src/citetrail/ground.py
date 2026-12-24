"""The /v1/ground call: evidence for a host, never prose. The host decides labels and editions."""

import hashlib
import re
import unicodedata
from datetime import date
from importlib.metadata import version
from typing import Any, Protocol

from citetrail import rails
from citetrail.bundle import Bundle
from citetrail.contract import KnowledgeBackend
from citetrail.evidence import size

MAX_ITEMS = 5
PROVIDER = {"name": "citetrail", "version": version("citetrail")}
# the backend's failure codes, as the contract's reasons
REASONS = {
    "uncited": "below_gate",
    "figures": "below_gate",
    "currency": "below_gate",
    "quote": "below_gate",
    "model_declined": "not_in_corpus",
    "out_of_scope": "refused",  # scope_gate: the question is not about the files' general terms
    "unanswered": "not_in_corpus",  # span_judge: the quote leaves part of the question open
    "step_limit": "step_limit",
    "deadline": "deadline",
    "input_too_long": "input_too_long",
}


# final: a decline about the corpus, safe to cache. transient: says nothing about the corpus, so a
# host falls through to another provider and never caches it.
FINAL_REASONS = frozenset(
    {"not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"}
)
TRANSIENT_REASONS = frozenset({"deadline", "step_limit"})
MAX_PATH_CHARS = 160  # leaves room for "@date#sN" inside the 200-char id body
_ID_BAD = re.compile(r"[^A-Za-z0-9._:/-]")  # also "@" and "#": they separate the date and span
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def evidence_id(path: str, effective_date: str = "", span: int | None = None) -> str:
    """citetrail:<relative path>@<date>[#s<n>]. The whole path, so cards/fees.md and loans/fees.md
    differ. A path with characters outside the id alphabet (or too long) is cleaned and gets a
    short hash of the original, so two different paths still give two ids."""
    path = path.lstrip("/").removesuffix(".md")
    clean = _ID_BAD.sub("_", path)
    if clean != path or len(clean) > MAX_PATH_CHARS:
        clean = f"{clean[: MAX_PATH_CHARS - 9]}-{hashlib.sha256(path.encode()).hexdigest()[:8]}"
    date_part = f"@{effective_date}" if _DATE.fullmatch(effective_date or "") else ""
    return f"{PROVIDER['name']}:{clean}{date_part}" + (f"#s{span}" if span is not None else "")


class BundleBackend(KnowledgeBackend, Protocol):
    """A knowledge backend that also exposes the bundle whose version it reports."""

    bundle: Bundle


def ground(backend: BundleBackend, request: dict, rail=rails.check) -> dict:
    """request is already validated. Raises KnowledgeUnavailable when the backend cannot run."""
    response: dict[str, Any] = {
        "status": "none",
        "evidence": [],
        "index_version": backend.bundle.index_version,
        "provider": PROVIDER,
    }
    if request["deadline_ms"] <= 0:  # the host's time went before the call began
        return {**response, "reason": "deadline"}
    as_of = request.get("as_of")
    if rule := rail(request["query"]):  # a refusal is an answer, never an error
        return {**response, "reason": "input_too_long" if rule == "length" else "refused"}
    result = backend.answer(
        request["query"],
        labels=frozenset(request["labels"]),
        as_of=date.fromisoformat(as_of) if as_of else None,
        include_superseded=request.get("include_superseded", False),
        tags=frozenset(request.get("tags", ())),
        deadline_ms=request["deadline_ms"],
    )
    if result.declined:  # an unknown code is still a decline, never an outage
        code = result.failures[0] if result.failures else ""
        return {**response, "reason": REASONS.get(code, "below_gate")}
    response["status"] = "found"
    limit = min(request.get("max_items") or MAX_ITEMS, MAX_ITEMS)  # clamped, never rejected
    if len(result.citations) > limit:
        response["notes"] = ["truncated"]
    citations = result.citations
    # E21 is a host rule; sorting here as well is harmless: newest first, then the cut
    if request.get("include_superseded") and not as_of:
        citations = sorted(
            sorted(citations, key=lambda c: c.document),
            key=lambda c: c.effective_date,
            reverse=True,
        )
    seen = set()
    budget = request.get("evidence_budget_chars")  # one budget for all the items together
    for c in citations[:limit]:
        sized = None
        if budget is not None:
            if budget <= 0 or (response["evidence"] and response["evidence"][-1]["exceeds_budget"]):
                response["notes"] = ["truncated"]
                break
            sized = size(c.text, result.answer, budget, normalise)
            budget -= len(sized.text)
        text = sized.text if sized else normalise(c.text)
        eid = evidence_id(c.path or c.document, c.effective_date)
        if eid in seen:  # ids are unique within a response
            continue
        seen.add(eid)
        response["evidence"].append(
            {
                "id": eid,
                "text": text,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "document_id": c.document,
                "title": c.heading_path,
                "labels": list(c.labels),
                "effective_date": c.effective_date,
                "superseded_by": c.superseded_by,
                "valid_until": c.valid_until,
                **(
                    {"evidence_truncated": sized.truncated, "exceeds_budget": sized.exceeds}
                    if sized
                    else {}
                ),
            }
        )
    return response
