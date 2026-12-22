"""The provider API over HTTP: POST /v1/ground, GET /v1/capabilities, /healthz, /readyz.

Standard library only. No response or log line holds a question, a path or exception text.
"""

import hmac
import json
import ssl
import sys
import threading
import time
import unicodedata
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from citetrail import telemetry
from citetrail.bundle import concept_labels
from citetrail.contract import KnowledgeBackend
from citetrail.ground import MAX_ITEMS, PROVIDER, ground, normalise

HOST = "127.0.0.1"
LOOPBACK = ("127.0.0.1", "::1", "localhost")
MAX_QUERY_CHARS = 500
MAX_BODY_BYTES = 16 * 1024
MAX_DEADLINE_MS = 600_000  # a larger deadline (batch) is cut to this
MAX_LABELS, MAX_LABEL_CHARS = 32, 64
RETRY_MS = 1000
RETRY = {"Retry-After": str(RETRY_MS // 1000)}  # on every 429 and 503
UNAVAILABLE = {"error": "unavailable", "retry_after_ms": RETRY_MS}
READY_TTL_S = 5.0  # how long a model reachability answer is reused
FIELDS = {
    "query", "labels", "deadline_ms", "as_of", "include_superseded", "max_items", "want_draft",
    "tags",
}  # fmt: skip
ROUTES = {
    ("POST", "/v1/ground"): "ground",
    ("GET", "/v1/capabilities"): "capabilities",
    ("GET", "/healthz"): "healthz",
    ("GET", "/readyz"): "readyz",
}


class Invalid(Exception):
    """The request breaks the contract. The argument is a fixed field name, never user text."""


class Unsupported(Invalid):
    """A field that would narrow the result and that this provider does not support (422)."""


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
    if as_of is not None:
        try:
            if not isinstance(as_of, str) or len(as_of) != 10:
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


def tls_context(cert: str, key: str, client_ca: str) -> ssl.SSLContext:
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


def capabilities(backend: KnowledgeBackend, max_concurrency: int) -> dict:
    concepts = backend.bundle.concepts.values()
    return {
        "contract": "0.2",
        "provider": PROVIDER,
        "index_version": backend.bundle.index_version,
        "provenance": "quotable",
        "labels": sorted(set().union(*(concept_labels(c) for c in concepts))),
        "tags": [],
        "limits": {
            "max_query_chars": MAX_QUERY_CHARS,
            "max_items": MAX_ITEMS,
            "max_item_chars": max((len(normalise(c.body)) for c in concepts), default=0),
            "max_deadline_ms": MAX_DEADLINE_MS,
            "max_body_bytes": MAX_BODY_BYTES,
            "max_concurrency": max_concurrency,
        },
        "supports": {"draft": False, "as_of": True, "include_superseded": True, "tags": False},
        "p95_ms": None,  # not measured yet
    }


def ready(server) -> bool:
    """Bundle loaded and versioned, and the model (if it can be pinged) reachable.

    The model answer is cached for READY_TTL_S so /readyz cannot be used to hammer it. Never
    calls generate: ping is a metadata request. Any failure is False, with no detail.
    """
    try:
        if not server.backend.bundle.index_version:
            return False
        ping = getattr(server.backend.llm, "ping", None)
        if ping is None:
            return True
        with server.ready_lock:
            now = server.clock()
            if server.ready_cache is None or now - server.ready_cache[0] >= READY_TTL_S:
                try:
                    ping()
                    server.ready_cache = (now, True)
                except Exception:
                    server.ready_cache = (now, False)
            return server.ready_cache[1]
    except Exception:
        return False


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # a stalled client frees its thread

    def setup(self):
        if self.server.tls:  # the handshake runs here, in the request thread: a stalled peer
            self.request.settimeout(self.timeout)  # cannot block accept, and a failure never
            self.request.do_handshake()  # reaches a route
            if self.server.client_sans and not san_allowed(
                self.request.getpeercert() or {}, self.server.client_sans
            ):
                raise IdentityRefused  # handle_error logs the fixed code; the socket just closes
        super().setup()

    def log_message(self, format, *args):  # noqa: A002
        """Silent: the default writes the request line, and error lines can echo input."""

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> int:
        body = json.dumps(payload).encode()
        self.send_response(status)
        for key, value in {"Content-Type": "application/json", **(headers or {})}.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return status

    def _authorised(self) -> bool:
        token = self.server.token
        if token is None:  # --insecure-localhost: refuse a foreign Host (DNS rebinding)
            port = self.server.server_address[1]
            return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(given.encode(), token.encode())

    def _read_json(self) -> object:
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            raise Invalid("content_type")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            raise Invalid("body")
        if int(length) > MAX_BODY_BYTES:
            raise Invalid("too_large")
        try:
            return json.loads(self.rfile.read(int(length)))
        except ValueError:  # includes bad UTF-8
            raise Invalid("body") from None

    def _ground(self) -> int:
        try:
            request = validate(self._read_json())
        except Invalid as err:
            if isinstance(err, Unsupported):
                return self._send(422, {"error": "unsupported_field", "field": str(err)})
            status = {"content_type": 415, "too_large": 413}.get(str(err), 422)
            return self._send(status, {"error": "invalid", "field": str(err)})
        if not self.server.slots.acquire(blocking=False):
            return self._send(429, {"error": "busy", "retry_after_ms": RETRY_MS}, RETRY)
        try:
            # deadline_ms is the time left when the host sent it: the body read counts against it
            request["deadline_ms"] -= round((time.monotonic() - self.received) * 1000)
            return self._send(200, ground(self.server.backend, request))
        except Exception:  # model down, bad reply, any bug: one fixed body
            return self._send(503, UNAVAILABLE, RETRY)
        finally:
            self.server.slots.release()

    def _route(self) -> int:
        path = self.path.split("?")[0]
        allowed = [m for m, p in ROUTES if p == path]
        if not allowed:
            return self._send(404, {"error": "not_found"})
        if self.command not in allowed:
            return self._send(405, {"error": "method_not_allowed"}, {"Allow": allowed[0]})
        if path.startswith("/v1/") and not self._authorised():
            return self._send(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
        match ROUTES[self.command, path]:
            case "ground":
                return self._ground()
            case "capabilities":
                return self._send(200, self.server.capabilities)
            case "healthz":
                return self._send(200, {"status": "ok"})
            case _:
                if ready(self.server):
                    return self._send(200, {"status": "ready"})
                return self._send(503, UNAVAILABLE, RETRY)

    def _handle(self) -> None:
        self.received = start = time.monotonic()
        # continue the host's trace and log its id (never the question)
        with telemetry.continued(
            self.headers.get("traceparent"), self.headers.get("tracestate")
        ) as trace_id:
            try:
                status = self._route()
            except Exception:  # a bug must not drop the connection without a body
                status = self._send(500, {"error": "internal"})
        ms = round((time.monotonic() - start) * 1000)
        tail = f" trace={trace_id}" if trace_id else ""
        print(
            f"{self.command} {self.path.split('?')[0][:200]} {status} {ms}ms{tail}", file=sys.stderr
        )

    do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _handle


class _Server(ThreadingHTTPServer):
    tls: ssl.SSLContext | None = None
    client_sans: tuple[str, ...] = ()

    def get_request(self):
        conn, addr = self.socket.accept()
        if self.tls:
            conn = self.tls.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        return conn, addr

    def handle_error(self, request, client_address):
        # the default prints a traceback and the peer address; a handshake failure is routine
        print(f"connection failed: {type(sys.exception()).__name__}", file=sys.stderr)


def make_server(
    backend: KnowledgeBackend,
    token: str | None,
    host: str = HOST,
    port: int = 0,
    max_concurrency: int = 2,
    tls: ssl.SSLContext | None = None,
    client_sans: tuple[str, ...] = (),
) -> ThreadingHTTPServer:
    """No token is allowed only on a loopback address, and never with TLS (the second factor)."""
    if tls is not None and token is None:
        raise ValueError("mutual TLS needs a bearer token as the second factor")
    if token is None and host not in LOOPBACK:
        raise ValueError("a server without a token may only listen on a loopback address")
    server = _Server((host, port), Handler)
    server.tls, server.client_sans = tls, tuple(client_sans)
    server.backend, server.token = backend, token
    server.slots = threading.BoundedSemaphore(max_concurrency)
    server.capabilities = capabilities(backend, max_concurrency)
    server.clock, server.ready_lock, server.ready_cache = time.monotonic, threading.Lock(), None
    return server
