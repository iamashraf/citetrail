"""A fault-injecting fake provider, so a host router is tested against what providers do wrong.

Set mode per request: fake.mode = "5xx". Real HTTP on an ephemeral loopback port.
"""

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODES = (
    "found", "none", "slow", "5xx", "429", "malformed", "empty_body", "oversize",
    "oversize_nolength", "wrong_label", "unlabelled", "sha_mismatch", "found_no_evidence",
    "bad_status", "degraded", "reject_422", "reject_401",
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
                 oversize=2 << 20, contract="0.1", provenance="quotable", name="fake", caps=None,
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
        self.calls = 0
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
                self._json(200, {
                    "contract": fake.contract, "provider": {"name": fake.name, "version": "0"},
                    "provenance": fake.provenance, "labels": ["public", "verified"],
                    "limits": {"max_query_chars": 500},
                } | fake.caps)  # fmt: skip

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with fake._lock:
                    fake.calls += 1
                    fake.requests.append(body)
                if self.headers.get("Authorization") != f"Bearer {fake.token}":
                    return self._json(401, {"error": "unauthorized"})
                self._ground(body)

            def _ground(self, body):
                mode, labels = fake.mode, body["labels"]
                answer = {"status": "found", "index_version": "fake-1",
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
                    time.sleep(fake.delay)
                elif mode == "5xx":
                    return self._json(503, {"error": "unavailable"})
                elif mode == "429":
                    return self._json(429, {"error": "busy"}, extra={"Retry-After": "1"})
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
        self.server.shutdown()
        self.server.server_close()
