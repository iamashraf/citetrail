"""Task 3: the ingest store, without HTTP."""

import hashlib
import threading
from pathlib import Path

import pytest

from citetrail import bundle as okf
from citetrail import ingest
from citetrail.bundle import Bundle
from citetrail.ingest import Rejected, Store, parse_put, record_sha256

TEXT = "# Card fees\n\nThe late payment fee is £12.\n"


def body(text=TEXT, revision=1, **kw):
    return {
        "revision": revision, "text": text, "labels": ["public"], "effective_date": "2026-01-01",
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(), **kw,
    }  # fmt: skip


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "source", tmp_path / "bundle", wait=0.2)
    s.start()
    return s


def reject(call, *args):
    with pytest.raises(Rejected) as err:
        call(*args)
    return err.value.status, err.value.error, err.value.field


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
        ({"superseded_by": "../x"}, "superseded_by"),
        ({"superseded_by": "fees-a"}, "superseded_by"),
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


# --- the store -------------------------------------------------------------------------------


def test_put_builds_the_bundle_and_records_the_manifest(store):
    before = store.bundle.index_version
    state, result = store.put("fees-cards-2026", body())
    assert result == "applied" and state["state"] == "indexed" and state["revision"] == 1
    assert state["index_version"] == store.bundle.index_version != before
    concept = store.bundle.concepts["fees/fees-cards-2026.md"]
    assert concept.body == TEXT and okf.concept_labels(concept) == {"public"}
    assert store.get("fees-cards-2026")["record_sha256"] == state["record_sha256"]


def test_revision_rules(store):
    store.put("fees-a", body(revision=2))
    iv = store.bundle.index_version
    state, result = store.put("fees-a", body(revision=2))  # same record
    assert result == "noop" and state["index_version"] == iv
    assert reject(store.put, "fees-a", body("# Other\n\nx\n", revision=2)) == (
        409, "revision_conflict", None,
    )  # fmt: skip
    assert reject(store.put, "fees-a", body(revision=2, labels=["staff"]))[1] == "revision_conflict"
    assert reject(store.put, "fees-a", body(revision=1)) == (409, "stale_revision", None)
    assert store.bundle.index_version == iv
    _, result = store.put("fees-a", body("# Other\n\nx\n", revision=3))
    assert result == "applied" and store.bundle.index_version != iv


def test_identical_content_gives_the_same_index_version(store, tmp_path):
    store.put("fees-a", body())
    first = store.bundle.index_version
    store.put("fees-a", body(revision=2, source="urn:x"))  # new revision, same bundle bytes
    assert store.bundle.index_version == first


def test_withdraw_deletes_the_text_and_keeps_a_tombstone(store):
    store.put("fees-a", body(revision=1))
    state, result = store.withdraw("fees-a", 2)
    assert result == "applied" and state["state"] == "withdrawn" and "withdrawn_at" in state
    assert "fees/fees-a.md" not in store.bundle.concepts
    assert not (store.source / "fees-a.md").exists()
    assert "late payment" not in store.manifest_path.read_text()
    assert not list(store.out.parent.rglob("fees-a.md"))
    assert store.withdraw("fees-a", 2)[1] == "noop"
    assert reject(store.withdraw, "fees-a", 1) == (409, "stale_revision", None)
    assert reject(store.put, "fees-a", body(revision=1))[1] == "stale_revision"  # no resurrection
    assert store.put("fees-a", body(revision=3))[1] == "applied"  # a newer edition may return


def test_withdraw_of_an_unknown_id_makes_a_tombstone_and_retries_are_safe(store):
    iv = store.bundle.index_version
    assert store.withdraw("fees-never", 5)[1] == "applied"
    assert store.withdraw("fees-never", 5)[1] == "noop"
    assert store.bundle.index_version == iv
    assert reject(store.put, "fees-never", body(revision=4))[1] == "stale_revision"
    assert reject(store.withdraw, "Bad", 1) == (422, "invalid", "id")
    assert reject(store.withdraw, "ok", "1") == (422, "invalid", "revision")


def test_withdraw_at_the_live_revision_is_a_conflict(store):
    store.put("fees-a", body(revision=3))
    assert reject(store.withdraw, "fees-a", 3)[1] == "revision_conflict"


def test_superseded_by_must_exist_and_may_not_cycle(store):
    assert reject(store.put, "fees-a", body(superseded_by="fees-b")) == (
        422, "invalid", "superseded_by",
    )  # fmt: skip
    store.put("fees-b", body())
    store.put("fees-a", body(superseded_by="fees-b"))
    assert (
        reject(store.put, "fees-b", body(revision=2, superseded_by="fees-a"))[2] == "superseded_by"
    )
    store.put("fees-c", body(superseded_by="fees-a"))
    assert (
        reject(store.put, "fees-b", body(revision=2, superseded_by="fees-c"))[2] == "superseded_by"
    )
    meta = store.bundle.concepts["fees/fees-a.md"].meta
    assert meta["status"] == "deprecated" and meta["superseded_by"] == "/fees/fees-b.md"


def test_withdrawing_a_successor_keeps_the_old_edition_deprecated(store):
    store.put("fees-new", body())
    store.put("fees-old", body(superseded_by="fees-new"))
    store.withdraw("fees-new", 2)
    meta = store.bundle.concepts["fees/fees-old.md"].meta
    assert meta["status"] == "deprecated" and "superseded_by" not in meta
    assert reject(store.put, "fees-x", body(superseded_by="fees-new"))[2] == "superseded_by"


def test_a_bad_document_changes_nothing(store):
    store.put("fees-a", body())
    iv, manifest = store.bundle.index_version, store.manifest_path.read_bytes()
    for bad in (body("# T\n\n" + "x\n\n# Related\n\n* y\n"), body("no title")):
        assert reject(store.put, "fees-z", bad)[0] == 422
    assert store.bundle.index_version == iv and store.manifest_path.read_bytes() == manifest
    assert not (store.source / "fees-z.md").exists()


def test_max_documents(tmp_path):
    s = Store(tmp_path / "source", tmp_path / "bundle", max_documents=2)
    s.start()
    s.put("a", body())
    s.put("b", body())
    assert reject(s.put, "c", body()) == (413, "too_large", "documents")
    s.put("b", body(revision=2, labels=["staff"]))  # a replace is not a new document
    s.withdraw("b", 3)
    s.put("c", body())


def test_a_failed_rebuild_undoes_the_source_write_and_the_retry_applies(store, monkeypatch):
    real = okf.build

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(okf, "build", boom)
    with pytest.raises(OSError):
        store.put("fees-a", body())
    monkeypatch.setattr(okf, "build", real)
    assert "fees/fees-a.md" not in Bundle(store.out).concepts
    assert not (store.source / "fees-a.md").exists()  # undone, so no other write publishes it
    assert store.put("fees-a", body())[1] == "applied"


def test_a_kill_between_swap_and_manifest_is_applied_by_the_retry(store, monkeypatch):
    def boom(self, manifest):
        raise OSError("killed")

    monkeypatch.setattr(Store, "_save", boom)
    with pytest.raises(OSError):
        store.put("fees-a", body())
    monkeypatch.undo()
    assert store.get("fees-a") is None  # the manifest never moved
    fresh = Store(store.source, store.out)
    fresh.start()  # a restart rebuilds from source
    assert "fees/fees-a.md" in fresh.bundle.concepts
    assert fresh.put("fees-a", body())[1] == "applied"  # same record, manifest says new: applied
    assert fresh.put("fees-a", body())[1] == "noop"


def test_restart_serves_what_the_manifest_says(store):
    store.put("fees-a", body())
    store.withdraw("fees-a", 2)
    store.put("fees-b", body())
    fresh = Store(store.source, store.out)
    assert fresh.start().index_version == store.bundle.index_version


def test_two_threads_putting_the_same_id_apply_once(store):
    results = []

    def go():
        try:
            results.append(store.put("fees-a", body())[1])
        except Rejected as err:
            results.append(err.error)

    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["applied", "noop"]


def test_the_lock_times_out_as_busy(store):
    with ingest.source_lock(store.source):
        assert reject(store.put, "fees-a", body()) == (503, "busy", None)
    assert store.put("fees-a", body())[1] == "applied"


def test_list_pages_ids_in_order_without_text(store):
    for i in range(3):
        store.put(f"fees-{i}", body())
    store.withdraw("fees-1", 2)
    docs, nxt = store.list()
    assert [d["id"] for d in docs] == ["fees-0", "fees-1", "fees-2"] and nxt is None
    assert docs[1]["state"] == "withdrawn" and all("text" not in d for d in docs)
    assert store.list("fees-1")[0][0]["id"] == "fees-2"


def test_list_cursor_when_more_than_a_page(store, monkeypatch):
    monkeypatch.setattr(ingest, "PAGE", 2)
    for i in range(5):
        store.withdraw(f"fees-{i}", 1)
    first, nxt = store.list()
    second, nxt2 = store.list(nxt)
    third, nxt3 = store.list(nxt2)
    assert [d["id"] for d in first + second + third] == [f"fees-{i}" for i in range(5)]
    assert (nxt, nxt2, nxt3) == ("fees-1", "fees-3", None)


def test_the_source_lock_is_shared_with_the_cli_build(store):
    assert isinstance(store.source, Path)
    with (
        ingest.source_lock(store.source, wait=0.05),
        pytest.raises(Rejected),
        ingest.source_lock(store.source, wait=0.05),
    ):
        pass
