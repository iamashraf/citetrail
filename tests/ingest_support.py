"""Shared helpers for the ingest tests: a store, a real server with a fake model, a small client."""

import hashlib
import json
import ssl
import threading

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.ingest import Rejected, Store
from citetrail.server import make_server, tls_context

READ, WRITE = "read-token", "write-token"
ID_W, ID_R = "spiffe://example.org/ns/synapse/sa/worker", "spiffe://example.org/ns/synapse/sa/chat"
PATH = "/fees/fees-cards-2026.md"
TEXT = "# Card fees\n\nThe late payment fee is £12.\n"
CANARY = "TEXTCANARY"
GROUND = {"query": "late fee?", "labels": ["public"], "deadline_ms": 5000}


class Model:
    """Opens the one document, then quotes its figure. Stateless, so safe across threads."""

    model = "fake"

    def chat(self, messages, json_mode=False, **opts):
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": PATH})
        return json.dumps({"action": "answer", "answer": "The fee is £12.", "sources": [PATH]})


def body(text=TEXT, revision=1, **kw):
    return {
        "revision": revision, "text": text, "labels": ["public"], "effective_date": "2026-01-01",
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(), **kw,
    }  # fmt: skip


put_body = body


def reject(call, *args):
    """The (status, error, field) a call raises as Rejected."""
    with pytest.raises(Rejected) as err:
        call(*args)
    return err.value.status, err.value.error, err.value.field


class Api:
    def __init__(self, url, store, server, verify=True):
        self.url, self.store, self.server = url, store, server
        self.http = httpx.Client(verify=verify, trust_env=False, timeout=10)

    def call(self, method, path, token=WRITE, **kw):
        headers = ({"Authorization": f"Bearer {token}"} if token else {}) | kw.pop("headers", {})
        return self.http.request(method, self.url + path, headers=headers, **kw)

    def put(self, doc_id="fees-cards-2026", doc=None, **kw):
        return self.call("PUT", f"/v1/documents/{doc_id}", json=doc or body(), **kw)

    def delete(self, doc_id="fees-cards-2026", query="", **kw):
        return self.call("DELETE", f"/v1/documents/{doc_id}{query}", **kw)

    def ground(self, token=READ, **kw):
        return self.call("POST", "/v1/ground", token=token, json={**GROUND, **kw})

    def caps(self, token=READ):
        return self.call("GET", "/v1/capabilities", token=token)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "source", tmp_path / "bundle", wait=0.2)
    s.start()
    return s


@pytest.fixture
def start(tmp_path):
    started = []

    def make(
        *, ctx=None, verify=True, client_sans=(), write_sans=(), write_token=WRITE, today=None,
        purge_token=None, model=None, **kw
    ):  # fmt: skip
        store = Store(tmp_path / "source", tmp_path / "bundle", **kw)
        store.start()
        server = make_server(
            OKFBackend(store.bundle, model or Model(), today=today), READ, tls=ctx,
            client_sans=client_sans, write_token=write_token, write_sans=write_sans,
            purge_token=purge_token,
            store=store if write_token else None,
        )  # fmt: skip
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        scheme = "https" if ctx else "http"
        return Api(f"{scheme}://127.0.0.1:{server.server_address[1]}", store, server, verify)

    yield make
    for server in started:
        server.shutdown()
        server.server_close()


@pytest.fixture
def api(start):
    return start()


@pytest.fixture
def mtls(start, pki):
    """(make, client): a TLS server with a read and a write identity, and a client per identity."""

    def make(**kw):
        ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
        return start(ctx=ctx, client_sans=(ID_R,), write_sans=(ID_W,), **kw)

    def client(name, uri):
        cert = pki.client_with(name, uri=uri)
        c = ssl.create_default_context(cafile=pki.ca)
        c.load_cert_chain(cert.crt, cert.key)
        return httpx.Client(verify=c, trust_env=False, timeout=10)

    return make, client
