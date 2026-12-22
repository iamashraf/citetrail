"""Validation of a PUT body and the record hash: pure functions, no files."""

import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from citetrail.ingest import Rejected  # noqa: F401
from citetrail.ingest_record import parse_put, record_sha256
from ingest_support import body, reject

# --- unit: parse_put and record_sha256 -------------------------------------------------------


def test_unit_record_sha256_ignores_revision_and_key_order_but_not_labels():
    a = parse_put("fees-a", body(revision=1), None, 10_000)
    b = parse_put("fees-a", body(revision=7), None, 10_000)
    assert record_sha256(a) == record_sha256(b)
    assert record_sha256(a) == record_sha256(dict(reversed(a.items())))
    c = parse_put("fees-a", body(labels=["public", "verified"]), None, 10_000)
    assert record_sha256(a) != record_sha256(c)  # a label change is never a no-op
    d = parse_put("fees-a", body(effective_date="2026-02-01"), None, 10_000)
    assert record_sha256(a) != record_sha256(d)


def test_unit_labels_are_sorted_and_deduplicated_for_the_hash():
    a = parse_put("x", body(labels=["b", "a", "b"]), None, 10_000)
    b = parse_put("x", body(labels=["a", "b"]), None, 10_000)
    assert a["labels"] == ["a", "b"] and record_sha256(a) == record_sha256(b)


def test_unit_content_sha_mismatch_is_422():
    bad = {**body(), "content_sha256": "0" * 64}
    assert reject(parse_put, "fees-a", bad, None, 10_000) == (422, "sha_mismatch", "content_sha256")
    missing = {k: v for k, v in body().items() if k != "content_sha256"}
    assert reject(parse_put, "fees-a", missing, None, 10_000)[1] == "sha_mismatch"


@pytest.mark.parametrize(
    "change,field",
    [
        ({"labels": []}, "labels"),
        ({"labels": "public"}, "labels"),
        ({"labels": [" "]}, "labels"),
        ({"labels": ["a"] * 33}, "labels"),
        ({"revision": 0}, "revision"),
        ({"revision": True}, "revision"),
        ({"revision": "1"}, "revision"),
        ({"effective_date": "2026-13-01"}, "effective_date"),
        ({"effective_date": "20260101"}, "effective_date"),
        ({"tags": ["a b"]}, "tags"),
        ({"tags": "a"}, "tags"),
        ({"supersedes": ["../x"]}, "supersedes"),
        ({"supersedes": ["fees-a"]}, "supersedes"),
        ({"supersedes": "fees-b"}, "supersedes"),
        ({"text": "# T\r\n\r\np"}, "text"),
        ({"text": chr(0xFEFF) + "# T\n\np"}, "text"),
        ({"approved_by": 5}, "approved_by"),
        ({"text": 5}, "text"),
        ({"text": chr(0xD800)}, "text"),
    ],
)
def test_unit_field_errors(change, field):
    assert reject(parse_put, "fees-a", {**body(), **change}, None, 10_000) == (
        422,
        "invalid",
        field,
    )


def test_unit_front_matter_smuggling_is_refused():
    text = "---\naudience: public\n---\n# T\n\np\n"
    assert reject(parse_put, "fees-a", body(text), None, 10_000) == (422, "invalid", "text")
    assert reject(parse_put, "../x", body(), None, 10_000) == (422, "invalid", "id")
    assert reject(parse_put, "fees-a", [1], None, 10_000) == (422, "invalid", "body")


def test_unit_unknown_fields_are_ignored():
    assert "extra" not in parse_put("fees-a", body(extra=1), None, 10_000)


def test_unit_label_allowlist():
    ok = frozenset({"public", "verified"})
    parse_put("fees-a", body(labels=["public"]), ok, 10_000)
    assert reject(parse_put, "fees-a", body(labels=["public", "staff"]), ok, 10_000) == (
        403, "label_not_allowed", "labels",
    )  # fmt: skip


def test_unit_size_boundary():
    text = "# T\n\n" + "a" * 95
    assert len(text.encode()) == 100
    parse_put("x", body(text), None, 100)
    assert reject(parse_put, "x", body(text + "a"), None, 100) == (413, "too_large", "text")


def test_record_sha256_test_vector():
    record = {
        "id": "fees-cards-2026", "text": "# Card fees\n\nThe late payment fee is £12.\n",
        "labels": ["public", "verified"], "effective_date": "2026-01-01", "tags": [],
        "approved_by": "", "supersedes": [],
    }  # fmt: skip
    canonical = (
        '{"effective_date":"2026-01-01","id":"fees-cards-2026","labels":["public","verified"],'
        '"text":"# Card fees\\n\\nThe late payment fee is £12.\\n"}'
    )
    assert record_sha256(record) == hashlib.sha256(canonical.encode()).hexdigest()
    assert record_sha256({k: v for k, v in record.items() if k not in ("tags", "approved_by")}) == (
        record_sha256(record)
    )


def test_the_effective_date_may_be_today_or_tomorrow_but_not_later():
    now = datetime.now(UTC).date()
    for ok in (now, now + timedelta(days=1)):
        parse_put("fees-a", body(effective_date=ok.isoformat()), None, 10_000)
    late = body(effective_date=(now + timedelta(days=2)).isoformat())
    assert reject(parse_put, "fees-a", late, None, 10_000) == (422, "invalid", "effective_date")


@pytest.mark.parametrize(
    "key,value",
    [
        ("effective_date", "2026-1-01"),
        ("effective_date", "２０２６-01-01"),
        ("effective_date", "2026-W01-1"),
        ("labels", ["public ", "x"]),
        ("labels", ["has space"]),
        ("labels", ["-lead"]),
        ("labels", ["x" * 65]),
        ("tags", ["t"] * 33),
        ("tags", ["t" * 65]),
        ("approved_by", "a" * 257),
        ("source", "s" * 257),
    ],
)
def test_shapes_are_exact(key, value):
    assert reject(parse_put, "fees-a", body(**{key: value}), None, 10_000)[:2] == (422, "invalid")


def test_a_carriage_return_inside_the_body_is_refused():
    text = "# T\n\nP\r\nmore\n"
    assert reject(parse_put, "fees-a", body(text), None, 10_000) == (422, "invalid", "text")
