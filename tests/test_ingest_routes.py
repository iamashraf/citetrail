"""The /v1/documents routes on a real server with a fake model: writes, reads, errors."""

import hashlib
import json
import re

import pytest

from citetrail.ground import normalise
from ingest_support import TEXT, put_body

# --- put, ground, delete -------------------------------------------------------------------------


def test_put_then_ground_finds_the_document_with_the_new_index_version(api):
    first = api.ground()
    assert first.json()["status"] == "none"
    r = api.put()
    assert r.status_code == 200 and r.json()["state"] == "indexed" and r.json()["revision"] == 1
    new = r.json()["index_version"]
    assert new != first.json()["index_version"] and api.caps().json()["index_version"] == new
    found = api.ground().json()
    assert found["status"] == "found" and found["index_version"] == new
    assert found["evidence"][0]["id"].startswith("citetrail:fees/fees-cards-2026@2026-01-01")
    assert found["evidence"][0]["text"] == normalise(TEXT)


def test_a_repeat_is_a_noop_and_a_stale_or_conflicting_put_is_409(api):
    v = api.put(doc=put_body(revision=3)).json()["index_version"]
    again = api.put(doc=put_body(revision=3))
    assert again.status_code == 200 and again.json()["index_version"] == v
    stale = api.put(doc=put_body(revision=2))
    assert stale.status_code == 409 and stale.json() == {"error": "stale_revision"}
    clash = api.put(doc=put_body(revision=3, labels=["verified"]))
    assert clash.status_code == 409 and clash.json()["error"] == "revision_conflict"
    assert api.caps().json()["index_version"] == v


def test_delete_withdraws_for_good_and_ground_gives_none(api):
    api.put()
    assert api.ground().json()["status"] == "found"
    r = api.delete()
    assert r.status_code == 200 and r.json()["state"] == "withdrawn"
    assert api.ground().json()["status"] == "none"
    assert api.delete().status_code == 200  # unconditional: a retry is safe
    assert api.delete("fees-never").json()["state"] == "withdrawn"
    for revision in (1, 5):
        r = api.put(doc=put_body(revision=revision))
        assert r.status_code == 409 and r.json() == {"error": "withdrawn"}


def test_delete_reason_unrouted_lets_the_id_return(api):
    api.put()
    assert api.delete(query="?reason=unrouted").json()["state"] == "unrouted"
    assert api.call("GET", "/v1/documents/fees-cards-2026").status_code == 404
    assert api.put().status_code == 200
    assert api.delete(query="?reason=nope").json() == {"error": "invalid", "field": "reason"}


def test_revision_is_optional_over_http(api):
    body = {k: v for k, v in put_body().items() if k != "revision"}
    assert api.put(doc=body).json()["revision"] == 1


def test_supersedes_is_one_request_and_one_index_version(api):
    api.put("fees-old", put_body("# Old\n\nThe late payment fee was £15.\n"))
    before = api.caps().json()["index_version"]
    r = api.put(doc=put_body(supersedes=["fees-old"]))
    assert r.status_code == 200 and r.json()["supersedes"] == ["fees-old"]
    after = api.caps().json()["index_version"]
    assert after == r.json()["index_version"] != before
    states = {d["id"]: d for d in api.call("GET", "/v1/documents").json()["documents"]}
    assert states["fees-old"]["state"] == "withdrawn"
    assert states["fees-old"]["withdrawn_index_version"] == after
    assert states["fees-cards-2026"]["applied_index_version"] == after
    found = api.ground().json()  # only the new edition can be cited
    assert found["status"] == "found" and found["evidence"][0]["document_id"] == "fees-cards-2026"
    assert api.put("fees-old", put_body("# Old\n\nx\n")).json() == {"error": "withdrawn"}


def test_dry_run_validates_and_stores_nothing(api):
    v = api.caps().json()["index_version"]
    ok = api.call("PUT", "/v1/documents/fees-a?dry_run=true", json=put_body())
    assert ok.status_code == 200 and ok.json()["valid"] is True and ok.json()["record_sha256"]
    bad = api.call("PUT", "/v1/documents/fees-a?dry_run=true", json=put_body("no title"))
    assert bad.status_code == 422 and bad.json() == {"error": "invalid", "field": "text"}
    assert api.call("PUT", "/v1/documents/index?dry_run=true", json=put_body()).status_code == 422
    assert api.call("GET", "/v1/documents/fees-a").status_code == 404
    assert api.caps().json()["index_version"] == v
    assert api.call("GET", "/v1/documents").json()["documents"] == []


def test_get_one_and_list_show_state_but_never_text(api):
    api.put()
    api.put("fees-z", put_body("# Other\n\nx\n"))
    one = api.call("GET", "/v1/documents/fees-cards-2026")
    assert one.status_code == 200 and one.json()["labels"] == ["public"]
    assert api.call("GET", "/v1/documents/nope").status_code == 404
    listing = api.call("GET", "/v1/documents").json()
    assert [d["id"] for d in listing["documents"]] == ["fees-cards-2026", "fees-z"]
    assert "next" not in listing and "late payment" not in json.dumps(listing)
    assert (
        api.call("GET", "/v1/documents?cursor=fees-cards-2026").json()["documents"][0]["id"]
        == "fees-z"
    )


def test_a_label_change_applies_and_the_old_audience_loses_the_document(api):
    api.put()
    api.put(doc=put_body(revision=2, labels=["verified"]))
    assert api.ground().json()["status"] == "none"  # public no longer holds every label
    assert api.ground(labels=["verified"]).json()["status"] == "found"


def test_nfkc_text_keeps_the_evidence_sha_stable(api):
    plain = "# Card fees\n\nThe late payment fee is £12.\n"
    wide = "# Card fees\n\nThe late payment fee is £１２.\n"  # full-width digits
    api.put(doc=put_body(plain))
    sha = api.ground().json()["evidence"][0]["sha256"]
    api.put(doc=put_body(wide, revision=2))
    assert api.ground().json()["evidence"][0]["sha256"] == sha
    assert sha == hashlib.sha256(normalise(plain).encode()).hexdigest()


# --- errors --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change,status,error,field",
    [
        ({"labels": []}, 422, "invalid", "labels"),
        ({"content_sha256": "0" * 64}, 422, "sha_mismatch", "content_sha256"),
        ({"text": "---\naudience: public\n---\n# T\n\np\n"}, 422, "invalid", "text"),
        ({"supersedes": ["../x"]}, 422, "invalid", "supersedes"),
        ({"revision": 0}, 422, "invalid", "revision"),
    ],
)
def test_bad_bodies_are_422_with_a_field(api, change, status, error, field):
    body = put_body()
    if "text" in change:
        change["content_sha256"] = hashlib.sha256(change["text"].encode()).hexdigest()
    r = api.put(doc={**body, **change})
    assert (r.status_code, r.json()["error"], r.json().get("field")) == (status, error, field)
    assert api.call("GET", "/v1/documents").json()["documents"] == []


def test_bad_ids_content_type_and_json(api):
    assert api.put("Fees").status_code == 422
    assert api.call("PUT", "/v1/documents/%2e%2e%2fx", json=put_body()).json()["field"] == "id"
    assert api.put("index").json() == {"error": "invalid", "field": "id"}
    r = api.call(
        "PUT", "/v1/documents/fees-a", content=b"{}", headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 415
    r = api.call(
        "PUT",
        "/v1/documents/fees-a",
        content=b"{nope",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": "body"}


def test_label_allowlist_is_403(start):
    api = start(allowed_labels=frozenset({"public"}))
    assert api.put().status_code == 200
    r = api.put(doc=put_body(revision=2, labels=["public", "staff"]))
    assert r.status_code == 403 and r.json()["error"] == "label_not_allowed"


def test_document_size_boundary(start):
    api = start(max_document_bytes=200)
    head = "# T\n\n"
    exact = head + "a" * (200 - len(head))
    assert api.put(doc=put_body(exact)).status_code == 200
    over = api.put(doc=put_body(exact + "a", revision=2))
    assert over.status_code == 413 and over.json() == {"error": "too_large", "field": "text"}
    huge = api.call("PUT", "/v1/documents/fees-a", content=b"x" * 20000,
                    headers={"Content-Type": "application/json"})  # fmt: skip
    assert huge.status_code == 413 and huge.json() == {"error": "too_large"}


def test_max_documents_plus_one_is_refused(start):
    api = start(max_documents=1)
    assert api.put("fees-a").status_code == 200
    r = api.put("fees-b")
    assert r.status_code == 413 and r.json()["field"] == "documents"


def test_list_filters_and_bad_filters(api):
    api.put()
    api.put("fees-z", put_body("# Other\n\nx\n"))
    api.delete("fees-z")
    only = api.call("GET", "/v1/documents?state=withdrawn").json()["documents"]
    assert [d["id"] for d in only] == ["fees-z"]
    assert api.call("GET", "/v1/documents?updated_since=2999-01-01T00:00:00%2B00:00").json() == {
        "documents": []
    }
    assert api.call("GET", "/v1/documents?state=bogus").json()["field"] == "state"
    assert (
        api.call("GET", "/v1/documents?updated_since=yesterday").json()["field"] == "updated_since"
        and api.call("GET", "/v1/documents?updated_since=2000-01-01T00:00:00").status_code == 422
    )


# --- capabilities ----------------------------------------------------------------------------


def test_ingest_off_declares_it_and_no_write_limits(start):
    caps = start(write_token=None).caps().json()
    assert caps["contract"] == "0.4"
    assert "ingest" not in caps["supports"] and "ingest_async" not in caps["supports"]
    assert "max_document_bytes" not in caps["limits"] and "ingest_labels" not in caps


def test_ingest_on_declares_limits_id_rules_and_labels(start):
    api = start(allowed_labels=frozenset({"verified", "public"}), max_document_bytes=1000)
    caps = api.caps().json()
    assert caps["supports"]["ingest"] is True and caps["supports"]["ingest_async"] is False
    limits = caps["limits"]
    assert limits["max_document_bytes"] == 1000 and limits["max_documents"] == 1000
    assert limits["max_ingest_body_bytes"] == 6 * 1000 + 16 * 1024
    assert sorted(limits["reserved_ids"]) == ["index", "log", "readme"]
    pattern = re.compile(limits["document_id_pattern"])
    assert pattern.fullmatch("fees-cards-2026") and not pattern.fullmatch("Fees")
    assert caps["ingest_labels"] == ["public", "verified"]
    assert api.put().status_code == 200  # an id the pattern accepts is not refused
    assert api.caps().json()["labels"] == ["public"]  # labels now come from the new bundle


def test_an_upload_is_found_whatever_date_the_provider_pins_as_today(start):
    from datetime import date

    api = start(today=date(2000, 1, 1))  # config.yaml pins today; an upload is dated after it
    assert api.put().status_code == 200
    assert api.ground().json()["status"] == "found"


def test_updated_since_compares_instants_not_strings(api):
    from datetime import datetime, timedelta, timezone
    from urllib.parse import quote

    api.put()
    stamp = datetime.fromisoformat(
        api.call("GET", "/v1/documents/fees-cards-2026").json()["updated_at"]
    )
    later = (stamp + timedelta(hours=1)).astimezone(timezone(timedelta(hours=-12)))
    # as text the stamp sorts after this value, as an instant it is an hour before it
    got = api.call("GET", f"/v1/documents?updated_since={quote(later.isoformat())}").json()
    assert got == {"documents": []}
    earlier = (stamp - timedelta(hours=1)).astimezone(timezone(timedelta(hours=12)))
    got = api.call("GET", f"/v1/documents?updated_since={quote(earlier.isoformat())}").json()
    assert [d["id"] for d in got["documents"]] == ["fees-cards-2026"]


@pytest.mark.parametrize("as_of", ["2026-W01-1", "２０２６-01-01", "20260101", "2026-1-1"])
def test_as_of_must_be_a_plain_calendar_date(api, as_of):
    r = api.ground(as_of=as_of)
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": "as_of"}
