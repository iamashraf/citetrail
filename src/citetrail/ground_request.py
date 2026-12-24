"""The /v1/ground request body: its limits and its validation."""

import re
import unicodedata
from datetime import date

from citetrail.errors import Invalid
from citetrail.evidence import CHARS_PER_TOKEN

MAX_QUERY_CHARS = 500
MAX_BODY_BYTES = 16 * 1024
MAX_DEADLINE_MS = 600_000  # a larger deadline (batch) is cut to this
MAX_LABELS, MAX_LABEL_CHARS = 32, 64
MAX_TAGS, MAX_TAG_CHARS = 32, 64  # the same bounds as a PUT's tags
FIELDS = {
    "query", "labels", "deadline_ms", "as_of", "include_superseded", "max_items", "want_draft",
    "tags", "max_evidence_chars", "max_evidence_tokens", "cache", "timings",
}  # fmt: skip


def _flag(body: dict, key: str) -> None:
    if not isinstance(body.get(key, False), bool):
        raise Invalid(key)


def validate(body: object) -> dict:
    """The request as the contract allows it, or Invalid. Labels come back deduplicated."""
    if not isinstance(body, dict):
        raise Invalid("body")
    query = body.get("query")
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        raise Invalid("query")
    try:
        query.encode()  # a lone surrogate cannot be sent on
    except UnicodeEncodeError:
        raise Invalid("query") from None
    # blanks, control and zero-width characters alone are not a question
    if all(unicodedata.category(c)[0] in "ZC" for c in query):
        raise Invalid("query")
    labels = body.get("labels")
    if (
        not isinstance(labels, list)
        or not 0 < len(labels) <= MAX_LABELS
        or not all(isinstance(x, str) and x.strip() and len(x) <= MAX_LABEL_CHARS for x in labels)
    ):
        raise Invalid("labels")
    deadline = body.get("deadline_ms")
    if type(deadline) is not int or deadline <= 0:
        raise Invalid("deadline_ms")
    as_of = body.get("as_of")
    if "as_of" in body:  # null is invalid, never read as absent (rev 7, E-73)
        try:
            if not isinstance(as_of, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", as_of):
                raise ValueError
            date.fromisoformat(as_of)
        except ValueError:
            raise Invalid("as_of") from None
    _flag(body, "include_superseded")
    _flag(body, "want_draft")
    _flag(body, "timings")
    if body.get("cache", "bypass") != "bypass":  # the one value the contract names
        raise Invalid("cache")
    items = body.get("max_items", 1)
    if type(items) is not int or items < 1:  # a larger one is clamped in ground, not rejected
        raise Invalid("max_items")
    tags = body.get("tags", [])
    if (
        not isinstance(tags, list)
        or len(tags) > MAX_TAGS
        or not all(isinstance(t, str) and 0 < len(t) <= MAX_TAG_CHARS for t in tags)
    ):  # an unknown tag is a none, so only the shape is checked here
        raise Invalid("tags")
    budgets = []
    for field, per in (("max_evidence_chars", 1), ("max_evidence_tokens", CHARS_PER_TOKEN)):
        if field in body:
            value = body[field]
            if type(value) is not int or value < 1:  # no upper bound: a large one returns it whole
                raise Invalid(field)
            budgets.append(value * per)
    return {
        **{k: v for k, v in body.items() if k in FIELDS},  # unknown fields are ignored
        **({"evidence_budget_chars": min(budgets)} if budgets else {}),
        "labels": sorted(set(labels)),
        "tags": sorted(set(tags)),
        "deadline_ms": min(deadline, MAX_DEADLINE_MS),
    }
