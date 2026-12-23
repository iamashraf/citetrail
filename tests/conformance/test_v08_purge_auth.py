"""Contract v0.4 rev 8, purge: the third token, its identity, the fields, the audit line."""

import pytest

from citetrail.backend import OKFBackend
from citetrail.ingest import Store
from citetrail.server import make_server
from ingest_support import GROUND, ID_R, ID_W, READ, WRITE, Model
from purge_support import PURGE, V1, V2, mark, purge, purge_body, rb

DOCS = "/v1/documents/"
FORBIDDEN = {"error": "forbidden"}


def test_p20_the_write_token_cannot_purge_and_nothing_changes(held):
    r = purge(held, V1, token=WRITE)
    assert r.status_code == 403 and r.json() == FORBIDDEN
    assert held.call("GET", DOCS + V1).status_code == 200
    assert purge(held, V1, token=READ).status_code == 401
    assert purge(held, V1, token=None).status_code == 401


def test_p21_the_purge_token_opens_one_route_and_one_read(held):
    sha = held.store.get(V1)["record_sha256"]
    assert held.call("GET", DOCS + V1, token=PURGE).status_code == 200  # to verify
    for method, path, kw in (
        ("GET", "/v1/documents", {}),
        ("PUT", DOCS + "runbook-v3", {"json": rb("runbook-v3")}),
        ("DELETE", DOCS + V2, {}),
        ("POST", "/v1/ground", {"json": GROUND}),
        ("GET", "/v1/capabilities", {}),
    ):
        r = held.call(method, path, token=PURGE, **kw)
        assert (r.status_code, r.json()) == (403, FORBIDDEN), path
    assert held.store.get("runbook-v3") is None and held.store.get(V2)["state"] == "indexed"
    assert purge(held, V1, sha=sha).status_code == 200
    assert held.call("GET", "/healthz", token=None).status_code == 200


def test_p22_only_post_is_allowed_on_the_purge_route(held):
    for method in ("GET", "PUT", "DELETE"):
        r = held.call(method, DOCS + V1 + "/purge", token=PURGE)
        assert r.status_code == 405 and r.headers["Allow"] == "POST"


def test_p23_without_a_purge_token_the_provider_does_not_declare_purge(start):
    api = start()
    assert "purge" not in api.caps().json()["supports"]
    assert "backup_retention_days" not in api.caps().json()["limits"]
    r = purge(api, V1, token=WRITE)
    assert r.status_code == 422 and r.json() == {"error": "unsupported"}
    assert purge(api, V1).status_code == 401


def test_p24_capabilities_declare_purge_and_the_backup_window(start):
    caps = start(purge_token=PURGE).caps().json()
    assert caps["supports"]["purge"] is True
    assert caps["limits"]["purge_complete_days"] == caps["limits"]["backup_retention_days"] == 0
    assert caps["limits"]["max_tombstones"] == 10_000


def test_p25_the_caller_must_be_in_the_ingest_identity(mtls, pki):
    make, client = mtls
    api = make(purge_token=PURGE)
    worker, chat = client("w", ID_W), client("c", ID_R)
    url = api.url + DOCS + "runbook-v1/purge"
    auth = {"Authorization": f"Bearer {PURGE}"}
    r = chat.post(url, json=purge_body(), headers=auth)
    assert r.status_code == 403 and r.json() == FORBIDDEN
    assert api.store.get(V1) is None  # nothing was tombstoned
    assert worker.post(url, json=purge_body(), headers=auth).status_code == 200


@pytest.mark.parametrize(
    "change,field",
    [
        ({"purge_request_id": None}, "purge_request_id"),
        ({"purge_request_id": "short"}, "purge_request_id"),
        ({"purge_request_id": "x" * 65}, "purge_request_id"),
        ({"purge_request_id": "has space1"}, "purge_request_id"),
        ({"purge_request_id": 12345678}, "purge_request_id"),
        ({"expected_record_sha256": None}, "expected_record_sha256"),
        ({"expected_record_sha256": "F" * 64}, "expected_record_sha256"),
        ({"reason": "because"}, "reason"),
        ({"reason": ["legal"]}, "reason"),
        ({"audit_id": None}, "audit_id"),
        ({"audit_id": "a\nb"}, "audit_id"),
        ({"approved_by": ""}, "approved_by"),
        ({"approved_by": 7}, "approved_by"),
        ({"dry_run": None}, "dry_run"),
        ({"dry_run": "true"}, "dry_run"),
    ],
)
def test_p26_a_bad_field_is_422_invalid_and_changes_nothing(papi, change, field):
    r = papi.call("POST", DOCS + V1 + "/purge", token=PURGE, json=purge_body() | change)
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": field}
    assert papi.store.get(V1) is None


def test_p27_a_missing_field_and_a_bad_body_are_422(papi):
    body = purge_body()
    for key in ("purge_request_id", "expected_record_sha256", "reason", "audit_id", "approved_by"):
        r = papi.call(
            "POST", DOCS + V1 + "/purge", token=PURGE,
            json={k: v for k, v in body.items() if k != key},
        )  # fmt: skip
        assert r.status_code == 422 and r.json()["field"] == key
    r = papi.call("POST", DOCS + V1 + "/purge", token=PURGE, json=["x"])
    assert r.status_code == 422 and r.json()["field"] == "body"
    r = purge(papi, "Bad_Id")
    assert r.status_code == 422 and r.json()["field"] == "id"
    assert papi.call("POST", DOCS + "/purge", token=PURGE, json=purge_body()).status_code == 404


def test_p28_an_encoded_slash_does_not_reach_the_purge_route(papi):
    r = papi.call("POST", DOCS + "runbook-v1%2Fpurge", token=PURGE, json=purge_body())
    assert r.status_code == 405  # a POST on a document id, never a purge
    assert papi.store.get(V1) is None


def test_p29_the_audit_line_holds_ids_and_hashes_never_text_or_names(held, capsys):
    purge(held, V1, dry_run=True)
    purge(held, V1, sha=held.store.get(V1)["record_sha256"])
    purge(held, V1, reason="legal")
    err = capsys.readouterr().err
    lines = [x for x in err.splitlines() if x.startswith("audit ")]
    assert [x.split()[1] for x in lines] == ["op=purge"] * 3
    assert "result=dry_run" in lines[0] and "result=purged" in lines[1]
    assert "result=purge_conflict" in lines[2]
    assert "purge_id=pg-0001" in lines[1] and "purge_request_id=pr-7f3a9c01" in lines[1]
    for secret in (mark(V1), mark(V2), "jsmith", "aud-2291", PURGE, WRITE, READ):
        assert secret not in err


def test_p30_the_server_refuses_a_purge_token_that_is_not_its_own(tmp_path):
    store = Store(tmp_path / "source", tmp_path / "bundle")
    store.start()
    backend = OKFBackend(store.bundle, Model())
    for purge_token, write_token in ((READ, WRITE), (WRITE, WRITE), ("", WRITE), (PURGE, None)):
        with pytest.raises(ValueError):
            make_server(backend, READ, write_token=write_token, purge_token=purge_token,
                        store=store if write_token else None)  # fmt: skip
