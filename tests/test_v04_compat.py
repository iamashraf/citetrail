"""Contract v0.4 is additive: capabilities declare retain, and a v0.3 host sees what it saw."""

import re

import pytest

from citetrail.ingest_record import record_sha256
from retain_support import A, B, doc

V03_ENTRY = {"revision", "content_sha256", "labels", "effective_date", "tags", "supersedes",
             "record_sha256", "state", "updated_at", "applied_index_version"}  # fmt: skip


def test_capabilities_declare_retain_and_the_past_flags(api):
    caps = api.caps().json()
    assert caps["contract"] == "0.6" and re.fullmatch(r"\d+\.\d+", caps["contract"])
    assert caps["supports"]["supersedes_mode"] == "retain"  # E1
    assert caps["supports"]["include_superseded"] is True  # E2
    assert caps["supports"]["as_of"] is True


def test_a_read_only_provider_declares_no_supersedes_mode(start):
    caps = start(write_token=None).caps().json()
    assert "supersedes_mode" not in caps["supports"] and caps["contract"] == "0.6"


def test_every_v03_capabilities_key_is_still_there(api):
    caps = api.caps().json()
    assert {"contract", "provider", "index_version", "provenance", "labels", "tags", "limits",
            "supports", "p95_ms"} <= set(caps)  # fmt: skip
    assert {"draft", "as_of", "include_superseded", "tags", "ingest", "ingest_async"} <= set(
        caps["supports"]
    )


def test_a_v03_host_put_with_supersedes_tombstones_and_adds_no_fields(api):
    assert api.put(A, doc(A)).status_code == 200
    r = api.put(B, doc(B, supersedes=[A]))  # no keep_superseded: the v0.3 body
    assert r.status_code == 200 and set(r.json()) - {"id", "index_version"} == V03_ENTRY
    gone = api.call("GET", f"/v1/documents/{A}").json()
    assert gone["state"] == "withdrawn" and not {"superseded_by", "valid_until"} & set(gone)
    assert api.put(A, doc(A)).json() == {"error": "withdrawn"}  # 409 withdrawn
    assert "CANARY-fees-a" not in str(api.ground().json())


def test_the_v03_record_hash_is_the_same_with_the_new_field_absent_or_false():
    rec = {"id": "x", "text": "t", "labels": ["public"], "effective_date": "2026-01-01"}
    assert record_sha256(rec) == record_sha256(rec | {"keep_superseded": False})


@pytest.mark.parametrize("mode", [None, False])
def test_keep_superseded_false_or_absent_behaves_alike(api, mode):
    api.put(A, doc(A))
    extra = {} if mode is None else {"keep_superseded": mode}
    r = api.put(B, doc(B, supersedes=[A], **extra))
    assert r.status_code == 200 and "keep_superseded" not in r.json()
    assert api.call("GET", f"/v1/documents/{A}").json()["state"] == "withdrawn"


def test_a_retain_put_over_http_returns_the_documented_codes(api):
    api.put(A, doc(A))
    assert api.put(B, doc(B, supersedes=[A], keep_superseded=True)).status_code == 200
    assert api.put(A, doc(A, text="new", revision=2)).json() == {"error": "superseded"}
    r = api.put("fees-d", doc("fees-d", supersedes=[A], keep_superseded=True))
    assert (r.status_code, r.json()) == (409, {"error": "superseded", "field": "supersedes"})
    r = api.put("fees-e", doc("fees-e", supersedes=["fees-nope"], keep_superseded=True))
    assert (r.status_code, r.json()) == (422, {"error": "invalid", "field": "supersedes"})
