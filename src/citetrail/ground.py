"""The /v1/ground call: evidence for a host, never prose. The host decides labels and editions."""

import hashlib
import unicodedata
from datetime import date
from importlib.metadata import version

from citetrail import rails
from citetrail.contract import KnowledgeBackend

MAX_ITEMS = 5
PROVIDER = {"name": "citetrail", "version": version("citetrail")}
# the backend's failure codes, as the contract's reasons
REASONS = {
    "uncited": "below_gate",
    "figures": "below_gate",
    "currency": "below_gate",
    "quote": "below_gate",
    "model_declined": "not_in_corpus",
    "step_limit": "step_limit",
    "deadline": "deadline",
    "input_too_long": "input_too_long",
}


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def ground(backend: KnowledgeBackend, request: dict, rail=rails.check) -> dict:
    """request is already validated. Raises KnowledgeUnavailable when the backend cannot run."""
    as_of = request.get("as_of")
    if rule := rail(request["query"]):  # a refusal is an answer, never an error
        return {
            "status": "none",
            "reason": "input_too_long" if rule == "length" else "refused",
            "evidence": [],
            "index_version": backend.bundle.index_version,
            "provider": PROVIDER,
        }
    result = backend.answer(
        request["query"],
        labels=frozenset(request["labels"]),
        as_of=date.fromisoformat(as_of) if as_of else None,
        include_superseded=request.get("include_superseded", False),
        deadline_ms=request["deadline_ms"],
    )
    response = {
        "status": "none" if result.declined else "found",
        "evidence": [],
        "index_version": backend.bundle.index_version,
        "provider": PROVIDER,
    }
    if result.declined:
        response["reason"] = REASONS[result.failures[0]]
        return response
    for c in result.citations[: request.get("max_items") or MAX_ITEMS]:
        text = normalise(c.text)
        response["evidence"].append(
            {
                "id": f"citetrail:{c.document}@{c.effective_date}",
                "text": text,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "document_id": c.document,
                "title": c.heading_path,
                "labels": list(c.labels),
                "effective_date": c.effective_date,
                "superseded_by": c.superseded_by,
            }
        )
    return response
