"""A fault-injecting fake provider, so a host router is tested against what providers do wrong.

Set mode per request: fake.mode = "5xx". Real HTTP on an ephemeral loopback port.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODES = (
    "found", "none", "slow", "5xx", "429", "malformed", "empty_body", "oversize",
    "oversize_nolength", "wrong_label", "unlabelled", "sha_mismatch", "found_no_evidence",
    "bad_status", "degraded", "reject_422", "reject_401", "reject_403", "unknown_reason",
    "transient_none", "degraded_none", "duplicate_ids", "bad_id", "foreign_prefix",
    "retry_after_503", "retry_after_body", "new_index_version",
)  # fmt: skip


def evidence(text: str, labels: list[str], doc: str = "fake-fees") -> dict:
    return {
        "id": f"fake:{doc}@2026-01-01",
        "text": text,
        "document_id": doc,
        "labels": labels,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "effective_date": "2026-01-01",
        "superseded_by": None,
    }


class FakeProvider:
    def __init__(self, mode="found", token="fake-token", text="The late fee is £12.", delay=1.0,
                 oversize=2 << 20, contract="0.2", provenance="quotable", name="fake", caps=None,
                 answer=None, ev_id=None):  # fmt: skip
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.token, self.text, self.delay = mode, token, text, delay
        self.oversize, self.contract, self.provenance, self.name = (
            oversize,
            contract,
            provenance,
            name,
        )
        # a second provider that differs on purpose: caps merge into /v1/capabilities, answer into
        # every ground reply (extra or unknown fields, a reason or status the host does not know),
        # ev_id replaces the id of each evidence item
        self.caps, self.answer, self.ev_id = caps or {}, answer or {}, ev_id
        self.requests: list[dict] = []
        self.headers: list[dict] = []  # the headers of each ground call, lower-cased
        self.calls = 0
        self.caps_calls = 0
        self.caps_down = False  # capabilities answer 503 while set
        self.index_version = "fake-1"
        self.limits = {"max_query_chars": 500, "max_items": 5, "max_deadline_ms": 600_000,
                       "max_concurrency": 4}  # fmt: skip
        self.supports = {"as_of": True, "include_superseded": False}
        self.peak = self.inflight = 0  # concurrent ground calls seen
        self.released = threading.Event()  # set on stop: a "slow" reply ends at once
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                """Silent."""

            def _reply(self, status, body: bytes, length=True, extra=None):
                self.send_response(status)
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                if length:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def _json(self, status, payload, **kw):
                self._reply(status, json.dumps(payload).encode(), **kw)

            def do_GET(self):
                if self.headers.get("Authorization") != f"Bearer {fake.token}":
                    return self._json(401, {"error": "unauthorized"})
                if self.path != "/v1/capabilities":
                    return self._json(404, {})
                with fake._lock:
                    fake.caps_calls += 1
                if fake.caps_down:
                    return self._json(503, {"error": "unavailable"})
                self._json(200, {
                    "contract": fake.contract, "provider": {"name": fake.name, "version": "0"},
                    "provenance": fake.provenance, "labels": ["public", "verified"],
                    "limits": fake.limits, "index_version": fake.index_version,
                    "supports": fake.supports,
                } | fake.caps)  # fmt: skip

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with fake._lock:
                    fake.calls += 1
                    fake.requests.append(body)
                    fake.headers.append({k.lower(): v for k, v in self.headers.items()})
                if self.headers.get("Authorization") != f"Bearer {fake.token}":
                    return self._json(401, {"error": "unauthorized"})
                with fake._lock:
                    fake.inflight += 1
                    fake.peak = max(fake.peak, fake.inflight)
                try:
                    self._ground(body)
                finally:
                    with fake._lock:
                        fake.inflight -= 1

            def _ground(self, body):
                mode, labels = fake.mode, body["labels"]
                answer = {"status": "found", "index_version": fake.index_version,
                          "provider": {"name": fake.name, "version": "0"},
                          "evidence": [evidence(fake.text, labels[:1])]}  # fmt: skip
                if fake.ev_id:
                    for item in answer["evidence"]:
                        item["id"] = fake.ev_id
                limit = ({"max_query_chars": 500} | fake.caps.get("limits", {})).get(
                    "max_query_chars"
                )
                if mode == "none" or (mode == "found" and limit and len(body["query"]) > limit):
                    reason = "not_in_corpus" if mode == "none" else "input_too_long"
                    answer.update(status="none", reason=reason, evidence=[])
                elif mode == "slow":
                    fake.released.wait(fake.delay)
                elif mode == "5xx":
                    return self._json(503, {"error": "unavailable"})
                elif mode == "429":
                    return self._json(429, {"error": "busy"}, extra={"Retry-After": "1"})
                elif mode == "retry_after_503":
                    return self._json(503, {"error": "unavailable"}, extra={"Retry-After": "2"})
                elif mode == "retry_after_body":
                    return self._json(429, {"error": "busy", "retry_after_ms": 2500})
                elif mode == "reject_403":
                    return self._json(403, {"error": "forbidden"})
                elif mode == "unknown_reason":
                    answer.update(status="none", reason="rate_limited_by_vendor", evidence=[])
                elif mode == "transient_none":
                    answer.update(status="none", reason="deadline", evidence=[])
                elif mode == "degraded_none":
                    answer.update(status="none", reason="not_in_corpus", evidence=[], degraded=True)
                elif mode == "duplicate_ids":
                    answer["evidence"] = [evidence(fake.text, labels[:1])] * 2
                elif mode == "bad_id":
                    answer["evidence"][0]["id"] = "Not A Valid Id"
                elif mode == "foreign_prefix":
                    answer["evidence"][0]["id"] = "someone-else:fake-fees@2026-01-01"
                elif mode == "new_index_version":
                    answer["index_version"] = "fake-2"
                elif mode == "reject_422":
                    return self._json(422, {"error": "invalid"})
                elif mode == "reject_401":
                    return self._json(401, {"error": "unauthorized"})
                elif mode == "malformed":
                    return self._reply(200, b'{"status": "found", "evid')
                elif mode == "empty_body":
                    return self._reply(200, b"")
                elif mode == "oversize":
                    return self._reply(200, b'{"pad": "' + b"x" * fake.oversize + b'"}')
                elif mode == "oversize_nolength":
                    return self._reply(
                        200, b'{"pad": "' + b"x" * fake.oversize + b'"}', length=False
                    )
                elif mode == "wrong_label":
                    answer["evidence"] = [evidence("STAFF ONLY rate 16.9%.", ["verified"], "staff")]
                elif mode == "unlabelled":
                    answer["evidence"] = [evidence("No labels.", [], "orphan")]
                elif mode == "sha_mismatch":
                    answer["evidence"][0]["sha256"] = "0" * 64
                elif mode == "found_no_evidence":
                    answer["evidence"] = []
                elif mode == "bad_status":
                    answer["status"] = "maybe"
                elif mode == "degraded":
                    answer["degraded"] = True
                self._json(200, answer | fake.answer)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                """A host that hangs up mid-reply is the point of the fault modes."""

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        self.released.set()
        self.server.shutdown()
        self.server.server_close()
