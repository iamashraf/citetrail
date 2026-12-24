"""The provider API over HTTP: POST /v1/ground, GET /v1/capabilities, /healthz, /readyz.

With a write token it also serves /v1/documents (ingest): PUT, DELETE and GET of one document, and
a listing. Those routes take the write token and the write identity, never the read ones.

Standard library only. No response or log line holds a question, a path or exception text.
"""

import hmac
import json
import ssl
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

from citetrail import documents_api, latency, purge_api, serve_ground, telemetry
from citetrail.admission import Admission
from citetrail.answer_cache import AnswerCache, Flights
from citetrail.bundle import Bundle
from citetrail.capabilities import BundleBackend, capabilities, with_load
from citetrail.errors import RETRY, UNAVAILABLE, Invalid
from citetrail.ground_request import MAX_BODY_BYTES, validate
from citetrail.ingest import Store
from citetrail.readiness import ready

HOST = "127.0.0.1"
LOOPBACK = ("127.0.0.1", "::1", "localhost")
# distinct questions searching at once (the queue bounds those that wait). Over it: 429 busy, with
# Retry-After from the model wait, not from the search wait.
MAX_PREPARING = 16
MAX_FOLLOWERS = 128  # threads that wait on another caller's identical question
MAX_INFLIGHT = MAX_PREPARING + MAX_FOLLOWERS  # limits.max_inflight
READY_TTL_S = 5.0  # how long a model reachability answer is reused
STAGE_NAMES = ("retrieve", "queue", "model", "verify")
ROUTES = {
    ("POST", "/v1/ground"): "ground",
    ("GET", "/v1/capabilities"): "capabilities",
    ("GET", "/healthz"): "healthz",
    ("GET", "/readyz"): "readyz",
}


def tls_context(cert: str | Path, key: str | Path, client_ca: str | Path) -> ssl.SSLContext:
    """Mutual TLS: a client without a certificate from client_ca fails the handshake."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(cert, key)
    ctx.load_verify_locations(cafile=client_ca)
    return ctx


class IdentityRefused(Exception):
    """The client cert is valid but its URI SAN is not allowed. Fixed name, no cert detail."""


def san_allowed(cert: dict, allowed) -> bool:
    """True if the cert's subjectAltName holds a URI equal to an allowed value. Exact match only."""
    return any(kind == "URI" and value in allowed for kind, value in cert.get("subjectAltName", ()))


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # a stalled client frees its thread
    peer_cert: dict
    received: float
    trace_id: str | None

    @property
    def srv(self) -> _Server:
        return cast("_Server", self.server)

    def setup(self):
        if self.srv.tls:  # the handshake runs here, in the request thread: a stalled peer
            self.request.settimeout(self.timeout)  # cannot block accept, and a failure never
            self.request.do_handshake()  # reaches a route
            self.peer_cert = self.request.getpeercert() or {}  # the routes check it again
            known = self.srv.client_sans + self.srv.write_sans
            if self.srv.client_sans and not san_allowed(self.peer_cert, known):
                raise IdentityRefused  # handle_error logs the fixed code; the socket just closes
        super().setup()

    def log_message(self, format, *args):
        """Silent: the default writes the request line, and error lines can echo input."""

    def _ground_reply(self, payload: dict) -> dict:
        """Record a finished answer for capabilities.latency and add timings_ms when asked."""
        total = round((time.monotonic() - self.received) * 1000)
        hit = self.kind == "cache_hit"
        if payload.get("reason") == "deadline":
            self.srv.window.deadline()
        elif hit or self.stages:  # a rails refusal ran no search: not a measure of an answer
            kind = "cache_hit" if hit else ("found" if payload["status"] == "found" else "none")
            self.srv.window.done(kind, total, self.stages)
        if not self.timings:
            return payload
        parts = {k: 0 if hit else self.stages.get(k, 0) for k in STAGE_NAMES}
        return {
            **payload,
            "timings_ms": {**parts, "total": max(total, sum(parts.values()))},
            "cache": "hit" if hit else "miss",
        }

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> int:
        if self.in_ground:
            if status == 200 and "status" in payload:
                payload = self._ground_reply(payload)
            elif status in (429, 503) and payload.get("error") in ("busy", "overloaded"):
                self.srv.window.shed()
        body = json.dumps(payload).encode()
        self.send_response(status)
        echo = {"X-Trace-Id": self.trace_id} if getattr(self, "trace_id", None) else {}
        for key, value in {"Content-Type": "application/json", **echo, **(headers or {})}.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return status

    def bearer_ok(self, token: str) -> bool:
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(given.encode(), token.encode())

    def _authorised(self) -> bool:
        token = self.srv.token
        if token is None:  # --insecure-localhost: refuse a foreign Host (DNS rebinding)
            port = self.srv.server_port
            return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")
        return self.bearer_ok(token)

    def _sans_ok(self, sans: tuple[str, ...]) -> bool:
        """Per-route client identity. No list means any cert the CA signed (the CLI warns)."""
        return not (self.srv.tls and sans) or san_allowed(self.peer_cert, sans)

    def _read_ok(self) -> bool:
        """The read identity. A write-only identity may not read, even with no read list."""
        if self.srv.client_sans:
            return self._sans_ok(self.srv.client_sans)
        return not (self.srv.tls and san_allowed(self.peer_cert, self.srv.write_sans))

    def identity_ok(self) -> bool:
        """The write identity, for the document routes."""
        return self._sans_ok(self.srv.write_sans)

    def _read_json(self, limit: int = MAX_BODY_BYTES) -> object:
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            raise Invalid("content_type")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            raise Invalid("body")
        if int(length) > limit:
            raise Invalid("too_large")
        try:
            return json.loads(self.rfile.read(int(length)))
        except ValueError:  # includes bad UTF-8
            raise Invalid("body") from None

    def _ground(self) -> int:
        try:
            request = validate(self._read_json())
        except Invalid as err:
            status = {"content_type": 415, "too_large": 413}.get(str(err), 422)
            return self._send(status, {"error": "invalid", "field": str(err)})
        self.in_ground, self.timings = True, bool(request.get("timings"))
        try:
            # deadline_ms is the time left when the host sent it: it counts from the first byte
            return serve_ground.run(self, request)
        except Exception:  # model down, bad reply, any bug: one fixed body
            return self._send(503, UNAVAILABLE, RETRY)

    def _route(self) -> int:
        path, _, query = self.path.partition("?")
        if path == documents_api.PREFIX or path.startswith(documents_api.PREFIX + "/"):
            return documents_api.serve(
                self, self.srv.store, self.srv.write_token, path, query, self.srv.purge_token
            )
        if path.startswith("/v1/") and (t := self.srv.purge_token) and self.bearer_ok(t):
            return self._send(403, {"error": "forbidden"})  # it opens the purge route only
        allowed = [m for m, p in ROUTES if p == path]
        if not allowed:
            return self._send(404, {"error": "not_found"})
        if self.command not in allowed:
            return self._send(405, {"error": "method_not_allowed"}, {"Allow": allowed[0]})
        if path.startswith("/v1/") and not self._authorised():
            return self._send(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
        if path.startswith("/v1/") and not self._read_ok():
            return self._send(403, {"error": "forbidden"})  # a write-only identity cannot read
        match ROUTES[self.command, path]:
            case "ground":
                return self._ground()
            case "capabilities":
                return self._send(200, with_load(self.srv))
            case "healthz":
                return self._send(200, {"status": "ok"})
            case _:
                if ready(self.srv, READY_TTL_S):
                    return self._send(200, {"status": "ready"})
                return self._send(503, UNAVAILABLE, RETRY)

    def _handle(self) -> None:
        self.received = start = time.monotonic()
        self.note = ""  # extra words for this request's log line (no question text)
        self.stages, self.kind, self.in_ground, self.timings = {}, None, False, False
        latency.STAGES.set(self.stages)  # the stage log lines fill it, in a slot worker too
        latency.TRACE.set("-")
        # continue the host's trace and log its id (never the question)
        with telemetry.continued(
            self.headers.get("traceparent"), self.headers.get("tracestate")
        ) as trace_id:
            self.trace_id = trace_id
            latency.TRACE.set(trace_id or "-")  # a slot worker copies it, the stages line reads it
            try:
                status = self._route()
            except Exception:  # a bug must not drop the connection without a body
                status = self._send(500, {"error": "internal"})
        ms = round((time.monotonic() - start) * 1000)
        tail = (f" trace={trace_id}" if trace_id else "") + self.note
        print(
            f"{self.command} {self.path.split('?')[0][:200]} {status} {ms}ms{tail}", file=sys.stderr
        )

    do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _handle


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default 5 resets a burst of connections under load
    tls: ssl.SSLContext | None = None
    client_sans: tuple[str, ...] = ()
    write_sans: tuple[str, ...] = ()
    store: Store | None = None
    token: str | None = None
    write_token: str | None = None
    purge_token: str | None = None
    max_concurrency: int = 1
    max_inflight: int = MAX_INFLIGHT
    admission: Admission
    window: latency.Window
    cache: AnswerCache
    flights: Flights
    preparing: threading.BoundedSemaphore  # leaders that are searching, before their model call
    followers: threading.BoundedSemaphore  # threads that share a leader's call
    clock: Callable[[], float]
    ready_lock: threading.Lock
    ready_cache: tuple[float, bool] | None = None
    _live: tuple[BundleBackend, dict]

    # backend and capabilities change together in one assignment, so a request never reads a
    # new index_version beside an old bundle
    @property
    def backend(self) -> BundleBackend:
        return self._live[0]

    @property
    def capabilities(self) -> dict:
        return self._live[1]

    def swap(self, bundle: Bundle) -> None:
        backend = self.backend.with_bundle(bundle)  # same model and settings, the new bundle
        self._live = (
            backend,
            capabilities(backend, self.max_concurrency, self.store, bool(self.purge_token)),
        )

    def server_close(self) -> None:
        self.admission.close()
        super().server_close()

    def get_request(self):
        conn, addr = self.socket.accept()
        if self.tls:
            conn = self.tls.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        return conn, addr

    def handle_error(self, request, client_address):
        # the default prints a traceback and the peer address; a handshake failure is routine
        print(f"connection failed: {type(sys.exception()).__name__}", file=sys.stderr)


def make_server(
    backend: BundleBackend,
    token: str | None,
    host: str = HOST,
    port: int = 0,
    max_concurrency: int = 1,
    tls: ssl.SSLContext | None = None,
    client_sans: tuple[str, ...] = (),
    write_token: str | None = None,
    write_sans: tuple[str, ...] = (),
    store: Store | None = None,
    purge_token: str | None = None,
    queue_max: int = 0,
    min_service_s: float = 1.0,
    service_s: float | None = None,
    cache_ttl_s: float = 300.0,
) -> ThreadingHTTPServer:
    """No token is allowed only on a loopback address, and never with TLS (the second factor).

    A write token turns ingest on: it needs a store, and it must differ from the read token.
    max_concurrency is the number of model slots; queue_max the callers that may wait for one.
    """
    if tls is not None and token is None:
        raise ValueError("mutual TLS needs a bearer token as the second factor")
    if token is None and host not in LOOPBACK:
        raise ValueError("a server without a token may only listen on a loopback address")
    if write_token is not None and (store is None or write_token == token or not write_token):
        raise ValueError("ingest needs a store and a write token that differs from the read token")
    if purge_token is not None and (write_token is None or purge_token in (token, write_token, "")):
        raise ValueError("purge needs a write token, and a purge token that differs from both")
    if write_token is not None and tls is not None and not write_sans:
        raise ValueError("ingest over mutual TLS needs a write identity (write_sans)")
    if set(client_sans) & set(write_sans):
        raise ValueError("a client identity may not be both a read and a write identity")
    if write_token is None and (store is not None or write_sans):
        raise ValueError("a store or write identity without a write token")
    server = _Server((host, port), Handler)
    server.tls, server.client_sans, server.write_sans = tls, tuple(client_sans), tuple(write_sans)
    server.token, server.write_token, server.max_concurrency = token, write_token, max_concurrency
    server.store, server.purge_token = store, purge_token
    server._live = (backend, capabilities(backend, max_concurrency, store, bool(purge_token)))
    if store is not None:
        store.on_change = server.swap  # inside the writer lock: swaps arrive in write order
        store.on_purge = lambda: purge_api.forget(server)
    server.clock, server.ready_lock, server.ready_cache = time.monotonic, threading.Lock(), None
    server.admission = Admission(max_concurrency, queue_max, min_service_s, service_s, server.clock)
    server.window = latency.Window(server.clock)
    server.cache, server.flights = AnswerCache(cache_ttl_s, clock=server.clock), Flights()
    server.preparing = threading.BoundedSemaphore(MAX_PREPARING)
    server.followers = threading.BoundedSemaphore(MAX_FOLLOWERS)
    return server
