"""The wire format: checks on what the host sends and on what a provider sends back."""

import hashlib
import json
import re
import secrets
from collections.abc import Sequence

from hostkit.results import CONTRACT_MAJOR, ContractMismatch, ProviderUnavailable, Result

ID_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}")
TRACEPARENT_RE = re.compile(r"[0-9a-f]{2}-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}")


def new_traceparent() -> str:
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def bad(reason: str = "schema") -> ProviderUnavailable:
    return ProviderUnavailable(reason)


def _str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _strs(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def _evidence(item: object, labels: set[str], allow_old: bool) -> dict:
    if not isinstance(item, dict) or not all(_str(item.get(k)) for k in ("id", "text", "sha256")):
        raise bad()
    if not ID_RE.fullmatch(item["id"]):
        raise bad("id")
    if not _str(item.get("document_id")) or not _strs(item.get("labels")):
        raise bad()
    for key in ("title", "heading_path"):
        if key in item and not isinstance(item[key], str):
            raise bad()
    for key in ("effective_date", "superseded_by"):
        if item.get(key) is not None and not isinstance(item[key], str):
            raise bad()
    if "tags" in item and not _strs(item["tags"]):
        raise bad()
    score = item.get("score", 0)
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise bad()
    try:
        digest = hashlib.sha256(item["text"].encode()).hexdigest()
    except UnicodeEncodeError:  # a lone surrogate
        raise bad() from None
    if digest != item["sha256"].lower():
        raise bad("sha256")
    # a document is visible only if ALL its labels are allowed; unlabelled is visible to nobody
    if not item["labels"] or not set(item["labels"]) <= labels:
        raise bad("labels")
    if item.get("superseded_by") and not allow_old:
        raise bad("currency")
    return item


def parse_response(raw: bytes, labels: set[str], allow_old: bool) -> Result:
    """The contract's GroundResponse, checked by hand. Anything else is ProviderUnavailable."""
    try:
        body = json.loads(raw)
    except ValueError, RecursionError:
        raise bad("json") from None
    if not isinstance(body, dict) or body.get("status") not in ("found", "none"):
        raise bad()
    provider = body.get("provider")
    if (
        not _str(body.get("index_version"))
        or not isinstance(provider, dict)
        or not _str(provider.get("name"))
        or not _str(provider.get("version"))
    ):
        raise bad()
    degraded, low_confidence = body.get("degraded", False), body.get("low_confidence", False)
    if not (isinstance(degraded, bool) and isinstance(low_confidence, bool)):
        raise bad()
    if not isinstance(body.get("evidence"), list):
        raise bad()
    reason = body.get("reason")
    if body["status"] == "none" and (not _str(reason) or body["evidence"]):
        raise bad()  # a none names its reason (unknown is final) and has no evidence
    if body["status"] == "found" and not body["evidence"]:
        raise bad()  # found with nothing to quote
    if reason is not None and not isinstance(reason, str):
        raise bad()
    evidence = tuple(_evidence(e, labels, allow_old) for e in body["evidence"])
    rid = body.get("request_id")
    return Result(
        body["status"], reason, evidence, body["index_version"], provider, degraded, low_confidence,
        rid if isinstance(rid, str) and len(rid) <= 128 else None,
    )  # fmt: skip


def parse_capabilities(raw: bytes) -> dict:
    try:
        caps = json.loads(raw)
    except ValueError, RecursionError:
        raise ContractMismatch("capabilities are not JSON") from None
    contract = caps.get("contract") if isinstance(caps, dict) else None
    if not isinstance(contract, str) or not re.fullmatch(r"\d+\.\d+", contract):
        raise ContractMismatch("no contract version")
    if contract.split(".")[0] != CONTRACT_MAJOR:
        raise ContractMismatch("contract major differs")
    if (
        caps.get("provenance") not in ("quotable", "ungrounded")
        or not _strs(caps.get("labels"))
        or not isinstance(caps.get("limits"), dict)
        or not isinstance(caps.get("provider"), dict)
        or not _str(caps.get("index_version"))
        or not isinstance(caps.get("supports"), dict)
    ):
        raise ContractMismatch("capabilities incomplete")
    return caps


def check_ground_args(
    query: object,
    labels: Sequence[object],
    deadline_ms: object,
    max_items: object,
    traceparent: str | None,
    tracestate: str | None,
) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not labels or not all(isinstance(x, str) and x for x in labels):
        raise ValueError("labels must be a non-empty list of strings")
    if type(deadline_ms) is not int or deadline_ms < 1:
        raise ValueError("deadline_ms must be an integer of at least 1")
    if max_items is not None and (type(max_items) is not int or max_items < 1):
        raise ValueError("max_items must be an integer of at least 1")
    if traceparent is not None and not TRACEPARENT_RE.fullmatch(traceparent):
        raise ValueError("traceparent must be a W3C traceparent")
    if tracestate is not None and not re.fullmatch(r"[\x20-\x7e]{1,512}", tracestate):
        raise ValueError("tracestate must be printable ASCII, at most 512 chars")
