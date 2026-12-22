"""Host-side client for the provider contract: POST /v1/ground and GET /v1/capabilities.

Knows only the HTTP contract, nothing about any provider. Standard library only. No exception
text holds the query, a label or a response body.
"""

import contextlib
import http.client
import json
import math
import socket
import ssl
import threading
import time
from datetime import date
from typing import Any
from urllib.parse import urlsplit

from hostkit.results import ProviderRejected, ProviderUnavailable, Result
from hostkit.wire import (
    bad,
    check_ground_args,
    new_traceparent,
    parse_capabilities,
    parse_response,
)

MAX_BODY_BYTES = 1 << 20  # a larger response is an outage, not an answer
GRACE_S = 0.1  # a provider declines "deadline" at deadline_ms; let that reply arrive
UNAVAILABLE_4XX = frozenset({408, 429})
MAX_RETRY_AFTER_S = 60.0  # a provider cannot park itself for longer than this


class _ConnectError(Exception):
    pass


class _Resp(tuple):
    """(status, body) that also carries the Retry-After header, so it still unpacks as a pair."""

    retry_after: float | None = None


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
            raise bad("oversize")
        data = resp.read(self.max_body + 1)
        if len(data) > self.max_body:
            raise bad("oversize")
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
                raise bad("timeout") from None
            except ssl.SSLError:  # untrusted server certificate, or the handshake was refused
                raise bad("tls") from None
            except OSError:
                raise _ConnectError from None
            with lock:
                if expired or end - time.monotonic() <= 0:
                    raise bad("timeout")
                conn.sock.settimeout(end - time.monotonic())
            conn.request(method, path, body, headers)
            return self._read(conn.getresponse())
        except TimeoutError:
            raise bad("timeout") from None
        except ssl.SSLError:  # TLS 1.3: a refused client cert shows up on first read
            raise bad("tls") from None
        except OSError, http.client.HTTPException:
            raise bad("timeout" if expired else "transport") from None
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
            raise bad("connect") from None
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
        check_ground_args(query, labels, deadline_ms, max_items, traceparent, tracestate)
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
                raise bad("deadline")
            body = json.dumps({**request, "deadline_ms": left_ms}).encode()
            # the deadline sets the socket timeout; the provider clamps to its max_deadline_ms
            wait_ms = min(left_ms, self._limit("max_deadline_ms") or left_ms)
            timeout = wait_ms / 1000 + GRACE_S
            try:
                out = self._send("POST", "/v1/ground", body, timeout, trace)
            except _ConnectError:
                if attempt == 2:  # one retry, on connect error only
                    raise bad("connect") from None
                continue
            retry_after = getattr(out, "retry_after", None)
            return parse_response(self._checked(*out, retry_after), allowed, allow_old)
        raise AssertionError("unreachable")  # pragma: no cover
