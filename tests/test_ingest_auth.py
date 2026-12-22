"""Who may write: tokens, client identities, and what the audit line may hold."""

import socket
import ssl

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.ingest import Store
from citetrail.ingest_record import parse_put, record_sha256
from citetrail.server import make_server, tls_context
from ingest_support import CANARY, GROUND, ID_R, ID_W, READ, WRITE, Model, put_body

# --- auth ------------------------------------------------------------------------------------


def test_the_read_token_cannot_write_or_list(api):
    assert api.put(token=READ).status_code == 401
    assert api.put(token=None).status_code == 401
    assert api.call("GET", "/v1/documents", token=READ).status_code == 401
    assert api.call("GET", "/v1/documents/fees-a", token=READ).status_code == 401
    assert api.delete(token=READ).status_code == 401
    assert api.store.get("fees-cards-2026") is None


def test_the_write_token_cannot_ground_or_read_capabilities(api):
    assert api.ground(token=WRITE).status_code == 401
    assert api.caps(token=WRITE).status_code == 401
    assert api.call("GET", "/readyz", token=None).status_code == 200


def test_routes_are_404_when_ingest_is_off(start):
    off = start(write_token=None)
    assert off.call("GET", "/v1/documents", token=WRITE).status_code == 404
    assert off.put().status_code == 404
    assert off.ground().status_code == 200


def test_unknown_methods_and_empty_ids(api):
    assert api.call("POST", "/v1/documents/fees-a", json={}).status_code == 405
    assert api.call("PUT", "/v1/documents", json={}).status_code == 405
    assert api.call("GET", "/v1/documents/").status_code == 404


def test_make_server_refuses_equal_tokens_and_a_token_without_a_store(tmp_path):
    store = Store(tmp_path / "s", tmp_path / "b")
    store.start()
    backend = OKFBackend(store.bundle, Model())
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token=READ, store=store)
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token=WRITE)
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token="", store=store)


# --- logs --------------------------------------------------------------------------------------


def test_audit_lines_never_hold_text_title_or_label_values(api, capsys):
    text = f"# Title {CANARY}\n\nBody {CANARY} fee £12.\n"
    body = put_body(text, labels=["labelcanary"], tags=["tagcanary"], approved_by="approvercanary")
    api.put(doc=body)
    api.put(doc=body)
    api.put(doc=put_body(text, revision=0))
    api.delete()
    err = capsys.readouterr().err
    for secret in (CANARY, "labelcanary", "tagcanary", "approvercanary", WRITE, READ):
        assert secret not in err
    lines = [x for x in err.splitlines() if x.startswith("audit ")]
    assert len(lines) == 4
    first = lines[0]
    assert "op=put id=fees-cards-2026 revision=1" in first and "result=applied" in first
    sent = len(httpx.Request("PUT", "http://x", json=body).content)  # what Content-Length said
    sha = record_sha256(parse_put("fees-cards-2026", body, None, 10**6))
    assert " labels=1 " in first and f" bytes={sent} " in first and f" sha={sha} " in first
    assert " new=" in first and " old=" in first and " new=- " not in first
    assert "result=noop" in lines[1] and "result=invalid" in lines[2] and "op=delete" in lines[3]
    assert "PUT /v1/documents/fees-cards-2026 200" in err


def test_write_routes_need_the_write_san_and_read_routes_the_read_san(mtls):
    make, client = mtls
    api = make()
    worker, chat = client("w", ID_W), client("c", ID_R)
    url = api.url
    auth = lambda t: {"Authorization": f"Bearer {t}"}  # noqa: E731
    body = put_body()
    assert (
        worker.put(
            url + "/v1/documents/fees-cards-2026", json=body, headers=auth(WRITE)
        ).status_code
        == 200
    )
    # the chat identity with a valid write token: 403, nothing written
    r = chat.put(url + "/v1/documents/fees-b", json=body, headers=auth(WRITE))
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert chat.get(url + "/v1/documents", headers=auth(WRITE)).status_code == 403
    assert api.store.get("fees-b") is None
    # the worker identity cannot read
    g = worker.post(url + "/v1/ground", json=GROUND, headers=auth(READ))
    assert g.status_code == 403
    assert (
        chat.post(url + "/v1/ground", json=GROUND, headers=auth(READ)).json()["status"] == "found"
    )
    # a token mismatch is still 401 first
    assert (
        worker.put(url + "/v1/documents/fees-b", json=body, headers=auth(READ)).status_code == 401
    )


def test_a_write_only_identity_cannot_read_even_with_no_read_list(start, pki):
    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    api = start(ctx=ctx, write_sans=(ID_W,))  # no client_sans: reads were open to any identity
    cert = pki.client_with("w", uri=ID_W)
    c = ssl.create_default_context(cafile=pki.ca)
    c.load_cert_chain(cert.crt, cert.key)
    api.http = httpx.Client(verify=c, trust_env=False, timeout=10)
    assert api.put().status_code == 200
    assert api.caps().status_code == 403


def test_the_server_refuses_overlapping_or_missing_identities(tmp_path, pki):
    store = Store(tmp_path / "source", tmp_path / "bundle")
    store.start()
    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    base = {"write_token": WRITE, "store": store, "tls": ctx}
    backend = OKFBackend(store.bundle, Model())
    with pytest.raises(ValueError, match="write identity"):
        make_server(backend, READ, **base)
    with pytest.raises(ValueError, match="both"):
        make_server(backend, READ, client_sans=(ID_W,), write_sans=(ID_W,), **base)


def test_a_bad_content_length_is_a_client_error_not_a_crash(api):
    host, port = api.url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as s:
        s.sendall(
            f"PUT /v1/documents/fees-a HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {WRITE}\r\n"
            "Content-Type: application/json\r\nContent-Length: abc\r\n"
            "Connection: close\r\n\r\n{}".encode()
        )
        status = s.recv(64).split()[1]
    assert status in (b"400", b"411", b"413", b"422")


def test_a_bug_is_a_500_and_a_full_disk_is_a_503(api, monkeypatch):
    def fails(error):
        def boom(*a, **k):
            raise error

        return boom

    monkeypatch.setattr(api.store, "put", fails(RuntimeError("bug")))
    assert api.put().status_code == 500
    monkeypatch.setattr(api.store, "put", fails(OSError("disk full")))
    assert api.put().status_code == 503


def test_methods_the_route_does_not_take_list_what_it_does(api):
    r = api.call("POST", "/v1/documents/fees-a")
    assert r.status_code == 405 and r.headers["Allow"] == "GET, PUT, DELETE"
