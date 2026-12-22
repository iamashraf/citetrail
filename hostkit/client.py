"""Host-side client for the provider contract: POST /v1/ground and GET /v1/capabilities.

Knows only the HTTP contract, nothing about any provider. Standard library only. No exception
text holds the query, a label or a response body.
"""

import contextlib
import hashlib
import http.client
import json
import math
import re
import secrets
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import urlsplit

CONTRACT_MAJOR = "0"
MAX_BODY_BYTES = 1 << 20  # a larger response is an outage, not an answer
GRACE_S = 0.1  # a provider declines "deadline" at deadline_ms; let that reply arrive
FINAL = frozenset({"not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"})
TRANSIENT = frozenset({"deadline", "step_limit"})  # a none that says nothing about the corpus
UNAVAILABLE_4XX = frozenset({408, 429})
ID_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}")
TRACEPARENT_RE = re.compile(r"[0-9a-f]{2}-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}")
MAX_RETRY_AFTER_S = 60.0  # a provider cannot park itself for longer than this


class ProviderUnavailable(Exception):
    """5xx, 429, timeout, transport error or a reply that breaks the contract. Never a "none"."""

    def __init__(self, reason: str, retry_after_s: float | None = None):
        super().__init__(reason)
        self.reason, self.retry_after_s = reason, retry_after_s


class ProviderRejected(Exception):
    """The provider refused the request itself (401, 422, other 4xx): a host bug, not an outage."""

    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class ContractMismatch(Exception):
    """At registration: another contract major, or capabilities the host cannot use."""


class _ConnectError(Exception):
    pass


class _Resp(tuple):
    """(status, body) that also carries the Retry-After header, so it still unpacks as a pair."""

    retry_after: float | None = None


def new_traceparent() -> str:
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


@dataclass(frozen=True)
class Result:
    status: str  # found | none
    reason: str | None
    evidence: tuple[dict, ...]
    index_version: str
    provider: dict
    degraded: bool = False
    low_confidence: bool = False
    request_id: str | None = None

    @property
    def transient(self) -> bool:
        """A none that is not a verdict on the corpus: routing treats it as unavailable."""
        return self.status == "none" and (self.degraded or self.reason in TRANSIENT)

    @property
    def cacheable(self) -> bool:
        # an unknown reason is a final none, but never cached
        return not self.degraded and (self.status == "found" or self.reason in FINAL)


def _bad(reason: str = "schema") -> ProviderUnavailable:
    return ProviderUnavailable(reason)


def _str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _strs(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def _evidence(item: object, labels: set[str], allow_old: bool) -> dict:
    if not isinstance(item, dict) or not all(_str(item.get(k)) for k in ("id", "text", "sha256")):
        raise _bad()
    if not ID_RE.fullmatch(item["id"]):
        raise _bad("id")
    if not _str(item.get("document_id")) or not _strs(item.get("labels")):
        raise _bad()
    for key in ("title", "heading_path"):
        if key in item and not isinstance(item[key], str):
            raise _bad()
    for key in ("effective_date", "superseded_by"):
        if item.get(key) is not None and not isinstance(item[key], str):
            raise _bad()
    if "tags" in item and not _strs(item["tags"]):
        raise _bad()
    score = item.get("score", 0)
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise _bad()
    try:
        digest = hashlib.sha256(item["text"].encode()).hexdigest()
    except UnicodeEncodeError:  # a lone surrogate
        raise _bad() from None
    if digest != item["sha256"].lower():
        raise _bad("sha256")
    # a document is visible only if ALL its labels are allowed; unlabelled is visible to nobody
    if not item["labels"] or not set(item["labels"]) <= labels:
        raise _bad("labels")
    if item.get("superseded_by") and not allow_old:
        raise _bad("currency")
    return item


def parse_response(raw: bytes, labels: set[str], allow_old: bool) -> Result:
    """The contract's GroundResponse, checked by hand. Anything else is ProviderUnavailable."""
    try:
        body = json.loads(raw)
    except ValueError, RecursionError:
        raise _bad("json") from None
    if not isinstance(body, dict) or body.get("status") not in ("found", "none"):
        raise _bad()
    provider = body.get("provider")
    if (
        not _str(body.get("index_version"))
        or not isinstance(provider, dict)
        or not _str(provider.get("name"))
        or not _str(provider.get("version"))
    ):
        raise _bad()
    degraded, low_confidence = body.get("degraded", False), body.get("low_confidence", False)
    if not (isinstance(degraded, bool) and isinstance(low_confidence, bool)):
        raise _bad()
    if not isinstance(body.get("evidence"), list):
        raise _bad()
    reason = body.get("reason")
    if body["status"] == "none" and (not _str(reason) or body["evidence"]):
        raise _bad()  # a none names its reason (unknown is final) and has no evidence
    if body["status"] == "found" and not body["evidence"]:
        raise _bad()  # found with nothing to quote
    if reason is not None and not isinstance(reason, str):
        raise _bad()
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


def _check_ground_args(query, labels, deadline_ms, max_items, traceparent, tracestate) -> None:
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


class GroundClient:
    def __init__(
        self, url: str, token: str | None, timeout_s: float = 5.0, max_body: int = MAX_BODY_BYTES,
        clock=time.monotonic, ssl_context: ssl.SSLContext | None = None,
        cert_files: tuple[str, str, str] | None = None,
    ):  # fmt: skip
        """https needs mutual TLS: pass ssl_context, or cert_files=(client cert, client key, CA)."""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("url must be http(s)://host[:port]")
        if ssl_context is not None and cert_files is not None:
            raise ValueError("pass ssl_context or cert_files, not both")
        if (ssl_context or cert_files) and parts.scheme != "https":
            raise ValueError("a TLS context needs an https url")
        if cert_files is not None:
            cert, key, ca = cert_files
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ssl_context.minimum_version = ssl.TLSVersion.TLSv1_2
            ssl_context.load_cert_chain(cert, key)
            ssl_context.load_verify_locations(cafile=ca)
        self.ssl_context = ssl_context
        self._parts, self._host = parts, parts.hostname
        self.token, self.timeout_s = token, timeout_s
        self.max_body, self.clock = max_body, clock
        self.capabilities: dict | None = None

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        if self._parts.scheme == "https":
            return http.client.HTTPSConnection(
                self._host, self._parts.port, timeout=timeout, context=self.ssl_context
            )
        return http.client.HTTPConnection(self._host, self._parts.port, timeout=timeout)

    def _headers(self, has_body: bool, extra: dict | None) -> dict:
        headers = {"Accept": "application/json", **(extra or {})}
        if self.token is not None:
            headers["Authorization"] = f"Bearer {self.token}"
        if has_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _read(self, resp: http.client.HTTPResponse) -> _Resp:
        """The status and body, refusing one over max_body; Retry-After is capped."""
        length = resp.getheader("Content-Length", "")
        if length.isdigit() and int(length) > self.max_body:
            raise _bad("oversize")
        data = resp.read(self.max_body + 1)
        if len(data) > self.max_body:
            raise _bad("oversize")
        out = _Resp((resp.status, data))
        retry = resp.getheader("Retry-After", "")
        if retry.isdigit():
            out.retry_after = min(int(retry), MAX_RETRY_AFTER_S)
        return out

    def _send(
        self, method: str, path: str, body: bytes | None, timeout: float, extra: dict | None = None
    ) -> tuple[int, bytes]:
        conn = self._connection(timeout)
        # one wall-clock budget for connect, send and every read: a slow drip cannot outlast it
        end = time.monotonic() + timeout
        lock, expired = threading.Lock(), []

        def expire():  # wakes a read that is blocked on a drip
            with lock:
                expired.append(True)
                if conn.sock is not None:
                    with contextlib.suppress(OSError):
                        conn.sock.shutdown(socket.SHUT_RDWR)

        watchdog = threading.Timer(timeout, expire)
        watchdog.daemon = True
        watchdog.start()
        headers = self._headers(body is not None, extra)
        try:
            try:
                conn.connect()
            except TimeoutError:
                raise _bad("timeout") from None
            except ssl.SSLError:  # untrusted server certificate, or the handshake was refused
                raise _bad("tls") from None
            except OSError:
                raise _ConnectError from None
            with lock:
                if expired or end - time.monotonic() <= 0:
                    raise _bad("timeout")
                conn.sock.settimeout(end - time.monotonic())
            conn.request(method, path, body, headers)
            return self._read(conn.getresponse())
        except TimeoutError:
            raise _bad("timeout") from None
        except ssl.SSLError:  # TLS 1.3: a refused client cert shows up on first read
            raise _bad("tls") from None
        except OSError, http.client.HTTPException:
            raise _bad("timeout" if expired else "transport") from None
        finally:
            watchdog.cancel()
            conn.close()

    def _checked(self, status: int, data: bytes, retry_after: float | None = None) -> bytes:
        if status == 200:
            return data
        if 400 <= status < 500 and status not in UNAVAILABLE_4XX:
            raise ProviderRejected(status)
        if status in (429, 503):  # the error body may say it in ms; the larger of the two wins
            try:
                ms = json.loads(data).get("retry_after_ms")
            except ValueError, RecursionError, AttributeError:
                ms = None
            if type(ms) is int and ms >= 0:
                retry_after = max(retry_after or 0.0, min(ms / 1000, MAX_RETRY_AFTER_S))
        raise ProviderUnavailable(f"http_{status}", retry_after)

    def _limit(self, key: str) -> int | None:
        value = ((self.capabilities or {}).get("limits") or {}).get(key)
        return value if type(value) is int and value > 0 else None

    def register(self, timeout_s: float | None = None) -> dict:
        """Fetch capabilities and check the contract major. Fails closed. Keeps the old ones on
        failure. timeout_s only lowers the client cap."""
        timeout = self.timeout_s if timeout_s is None else min(self.timeout_s, timeout_s)
        try:
            out = self._send("GET", "/v1/capabilities", None, timeout)
        except _ConnectError:
            raise _bad("connect") from None
        self.capabilities = parse_capabilities(
            self._checked(*out, getattr(out, "retry_after", None))
        )
        return self.capabilities

    def ground(
        self,
        query: str,
        labels: list[str] | tuple[str, ...],
        deadline_ms: int,
        as_of: date | str | None = None,
        include_superseded: bool = False,
        tags: list[str] | None = None,
        max_items: int | None = None,
        traceparent: str | None = None,
        tracestate: str | None = None,
    ) -> Result:
        _check_ground_args(query, labels, deadline_ms, max_items, traceparent, tracestate)
        trace = {"traceparent": traceparent or new_traceparent()}
        if tracestate:
            trace["tracestate"] = tracestate
        cap = self._limit("max_items")
        if max_items is not None and cap:
            max_items = min(max_items, cap)  # a provider clamps too; the host never asks for more
        allowed = set(labels)
        request: dict[str, Any] = {"query": query, "labels": sorted(allowed)}
        if max_items is not None:
            request["max_items"] = max_items
        if as_of is not None:
            request["as_of"] = as_of if isinstance(as_of, str) else as_of.isoformat()
        if include_superseded:
            request["include_superseded"] = True
        if self.capabilities is not None:  # tags must be ones the provider declares
            declared = self.capabilities.get("tags")
            tags = [t for t in tags or () if isinstance(declared, list) and t in declared]
        if tags:
            request["tags"] = list(tags)
        allow_old = include_superseded or as_of is not None
        start = self.clock()
        for attempt in (1, 2):
            left_ms = math.ceil(deadline_ms - (self.clock() - start) * 1000)
            if left_ms < 1:
                raise _bad("deadline")
            body = json.dumps({**request, "deadline_ms": left_ms}).encode()
            # the deadline sets the socket timeout; the provider clamps to its max_deadline_ms
            wait_ms = min(left_ms, self._limit("max_deadline_ms") or left_ms)
            timeout = wait_ms / 1000 + GRACE_S
            try:
                out = self._send("POST", "/v1/ground", body, timeout, trace)
            except _ConnectError:
                if attempt == 2:  # one retry, on connect error only
                    raise _bad("connect") from None
                continue
            retry_after = getattr(out, "retry_after", None)
            return parse_response(self._checked(*out, retry_after), allowed, allow_old)
        raise AssertionError("unreachable")  # pragma: no cover
