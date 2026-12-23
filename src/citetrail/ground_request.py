"""The /v1/ground request body: its limits and its validation."""

import re
import unicodedata
from datetime import date

from citetrail.errors import Invalid, Unsupported

MAX_QUERY_CHARS = 500
MAX_BODY_BYTES = 16 * 1024
MAX_DEADLINE_MS = 600_000  # a larger deadline (batch) is cut to this
MAX_LABELS, MAX_LABEL_CHARS = 32, 64
FIELDS = {
    "query", "labels", "deadline_ms", "as_of", "include_superseded", "max_items", "want_draft",
    "tags",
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
    items = body.get("max_items", 1)
    if type(items) is not int or items < 1:  # a larger one is clamped in ground, not rejected
        raise Invalid("max_items")
    tags = body.get("tags", [])
    if not isinstance(tags, list):
        raise Invalid("tags")
    if tags:  # no tags are declared: ignoring them would widen the result
        raise Unsupported("tags")
    return {
        **{k: v for k, v in body.items() if k in FIELDS},  # unknown fields are ignored
        "labels": sorted(set(labels)),
        "deadline_ms": min(deadline, MAX_DEADLINE_MS),
    }
