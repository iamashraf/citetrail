"""The provider API over HTTP: POST /v1/ground, GET /v1/capabilities, /healthz, /readyz.

With a write token it also serves /v1/documents (ingest): PUT, DELETE and GET of one document, and
a listing. Those routes take the write token and the write identity, never the read ones.

Standard library only. No response or log line holds a question, a path or exception text.
"""

import copy
import hmac
import json
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from citetrail import documents_api, telemetry
from citetrail.bundle import concept_labels
from citetrail.contract import KnowledgeBackend
from citetrail.errors import Invalid, Unsupported
from citetrail.ground import MAX_ITEMS, PROVIDER, ground, normalise
from citetrail.ground_request import (
    MAX_BODY_BYTES,
    MAX_DEADLINE_MS,
    MAX_QUERY_CHARS,
    validate,
)
from citetrail.ingest import Store

HOST = "127.0.0.1"
LOOPBACK = ("127.0.0.1", "::1", "localhost")
RETRY_MS = 1000
RETRY = {"Retry-After": str(RETRY_MS // 1000)}  # on every 429 and 503
UNAVAILABLE = {"error": "unavailable", "retry_after_ms": RETRY_MS}
READY_TTL_S = 5.0  # how long a model reachability answer is reused
ROUTES = {
    ("POST", "/v1/ground"): "ground",
    ("GET", "/v1/capabilities"): "capabilities",
    ("GET", "/healthz"): "healthz",
    ("GET", "/readyz"): "readyz",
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


def capabilities(
    backend: KnowledgeBackend, max_concurrency: int, store: Store | None = None
) -> dict:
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
            self.peer_cert = self.request.getpeercert() or {}  # the routes check it again
            known = self.server.client_sans + self.server.write_sans
            if self.server.client_sans and not san_allowed(self.peer_cert, known):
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

    def bearer_ok(self, token: str) -> bool:
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(given.encode(), token.encode())

    def _authorised(self) -> bool:
        token = self.server.token
        if token is None:  # --insecure-localhost: refuse a foreign Host (DNS rebinding)
            port = self.server.server_address[1]
            return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")
        return self.bearer_ok(token)

    def _sans_ok(self, sans: tuple[str, ...]) -> bool:
        """Per-route client identity. No list means any cert the CA signed (the CLI warns)."""
        return not (self.server.tls and sans) or san_allowed(self.peer_cert, sans)

    def identity_ok(self) -> bool:
        """The write identity, for the document routes."""
        return self._sans_ok(self.server.write_sans)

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
        path, _, query = self.path.partition("?")
        if path == documents_api.PREFIX or path.startswith(documents_api.PREFIX + "/"):
            return documents_api.serve(
                self, self.server.store, self.server.write_token, path, query
            )
        allowed = [m for m, p in ROUTES if p == path]
        if not allowed:
            return self._send(404, {"error": "not_found"})
        if self.command not in allowed:
            return self._send(405, {"error": "method_not_allowed"}, {"Allow": allowed[0]})
        if path.startswith("/v1/") and not self._authorised():
            return self._send(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
        if path.startswith("/v1/") and not self._sans_ok(self.server.client_sans):
            return self._send(403, {"error": "forbidden"})  # a write-only identity cannot read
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
            self.trace_id = trace_id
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
    write_sans: tuple[str, ...] = ()
    store: Store | None = None

    # backend and capabilities change together in one assignment, so a request never reads a
    # new index_version beside an old bundle
    @property
    def backend(self) -> KnowledgeBackend:
        return self._live[0]

    @property
    def capabilities(self) -> dict:
        return self._live[1]

    def swap(self, bundle) -> None:
        backend = copy.copy(self.backend)  # same model and settings, the new bundle
        backend.bundle = bundle
        self._live = (backend, capabilities(backend, self.max_concurrency, self.store))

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
    write_token: str | None = None,
    write_sans: tuple[str, ...] = (),
    store: Store | None = None,
) -> ThreadingHTTPServer:
    """No token is allowed only on a loopback address, and never with TLS (the second factor).

    A write token turns ingest on: it needs a store, and it must differ from the read token.
    """
    if tls is not None and token is None:
        raise ValueError("mutual TLS needs a bearer token as the second factor")
    if token is None and host not in LOOPBACK:
        raise ValueError("a server without a token may only listen on a loopback address")
    if write_token is not None and (store is None or write_token == token or not write_token):
        raise ValueError("ingest needs a store and a write token that differs from the read token")
    if write_token is None and (store is not None or write_sans):
        raise ValueError("a store or write identity without a write token")
    server = _Server((host, port), Handler)
    server.tls, server.client_sans, server.write_sans = tls, tuple(client_sans), tuple(write_sans)
    server.token, server.write_token, server.max_concurrency = token, write_token, max_concurrency
    server.store = store
    server._live = (backend, capabilities(backend, max_concurrency, store))
    if store is not None:
        store.on_change = server.swap  # inside the writer lock: swaps arrive in write order
    server.slots = threading.BoundedSemaphore(max_concurrency)
    server.clock, server.ready_lock, server.ready_cache = time.monotonic, threading.Lock(), None
    return server
