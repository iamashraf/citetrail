"""Who may write: tokens, client identities, and what the audit line may hold."""

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.ingest import Store
from citetrail.ingest_record import parse_put, record_sha256
from citetrail.server import make_server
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
