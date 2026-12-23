"""The ingest store without HTTP: revisions, tombstones, editions, listing."""

from datetime import UTC, datetime, timedelta, timezone

from citetrail import bundle as okf
from citetrail import ingest
from citetrail.ingest import Store
from ingest_support import TEXT, body, reject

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


def test_withdraw_deletes_the_text_and_the_tombstone_is_final(store):
    store.put("fees-a", body(revision=1))
    state, result = store.withdraw("fees-a")
    assert result == "applied" and state["state"] == "withdrawn" and "withdrawn_at" in state
    assert state["withdrawn_index_version"] == store.bundle.index_version == state["index_version"]
    assert "fees/fees-a.md" not in store.bundle.concepts
    assert not (store.source / "fees-a.md").exists()
    assert "late payment" not in store.manifest_path.read_text()
    assert not list(store.out.parent.rglob("fees-a.md"))
    assert store.withdraw("fees-a")[1] == "noop"  # unconditional, a retry is safe
    for revision in (1, 2, 99):  # whatever the revision, a withdrawn id never comes back
        assert reject(store.put, "fees-a", body(revision=revision)) == (409, "withdrawn", None)


def test_withdraw_of_an_unknown_id_makes_a_final_tombstone(store):
    iv = store.bundle.index_version
    assert store.withdraw("fees-never")[1] == "applied"
    assert store.withdraw("fees-never")[1] == "noop"
    assert store.bundle.index_version == iv
    assert reject(store.put, "fees-never", body()) == (409, "withdrawn", None)
    assert reject(store.withdraw, "Bad") == (422, "invalid", "id")
    assert reject(store.withdraw, "ok", "later") == (422, "invalid", "reason")


def test_unrouted_deletes_the_text_but_the_id_may_return(store):
    store.put("fees-a", body())
    state, _ = store.withdraw("fees-a", "unrouted")
    assert state["state"] == "unrouted" and "fees/fees-a.md" not in store.bundle.concepts
    assert store.get("fees-a") is None
    assert store.put("fees-a", body())[1] == "applied"


def test_revision_is_optional_and_only_checked_for_a_live_document(store):
    no_revision = {k: v for k, v in body().items() if k != "revision"}
    state, _ = store.put("fees-a", no_revision)
    assert state["revision"] == 1
    assert store.put("fees-a", no_revision)[1] == "noop"
    assert (
        reject(store.put, "fees-a", {**no_revision, "labels": ["staff"]})[1] == "revision_conflict"
    )


def test_supersedes_applies_the_new_and_tombstones_the_old_in_one_swap(store):
    store.put("fees-old", body())
    store.put("fees-older", body("# Older\n\nx\n"))
    seen = []
    store.on_change = lambda bundle: seen.append(bundle.index_version)
    state, result = store.put("fees-new", body(supersedes=["fees-old", "fees-older", "fees-gone"]))
    assert result == "applied" and len(seen) == 1 and seen[0] == state["index_version"]
    assert set(store.bundle.concepts) == {"fees/fees-new.md"}
    for old in ("fees-old", "fees-older", "fees-gone"):  # an unknown id is tombstoned too
        assert store.get(old)["state"] == "withdrawn"
        assert store.get(old)["withdrawn_index_version"] == state["index_version"]
        assert reject(store.put, old, body())[1] == "withdrawn"
    assert store.get("fees-new")["supersedes"] == ["fees-gone", "fees-old", "fees-older"]
    assert (
        store.put("fees-new", body(supersedes=["fees-old", "fees-older", "fees-gone"]))[1] == "noop"
    )


def test_supersedes_is_part_of_the_record_hash(store):
    store.put("fees-a", body())
    assert reject(store.put, "fees-a", body(supersedes=["fees-x"]))[1] == "revision_conflict"


def test_a_bad_supersedes_changes_nothing(store):
    store.put("fees-old", body())
    iv = store.bundle.index_version
    assert reject(store.put, "fees-new", body("no title", supersedes=["fees-old"]))[0] == 422
    assert store.bundle.index_version == iv and store.get("fees-old")["state"] == "indexed"
    assert reject(store.put, "fees-new", body(supersedes=["fees-new"]))[2] == "supersedes"
    assert reject(store.put, "fees-new", body(supersedes=["../x"]))[2] == "supersedes"
    assert reject(store.put, "fees-new", body(supersedes="fees-old"))[2] == "supersedes"
    assert reject(store.put, "fees-new", body(supersedes=["a"] * 17))[2] == "supersedes"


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
    s.withdraw("b")
    s.put("c", body())


def test_restart_serves_what_the_manifest_says(store):
    store.put("fees-a", body())
    store.withdraw("fees-a")
    store.put("fees-b", body())
    fresh = Store(store.source, store.out)
    assert fresh.start().index_version == store.bundle.index_version


def test_list_pages_ids_in_order_without_text(store):
    for i in range(3):
        store.put(f"fees-{i}", body())
    store.withdraw("fees-1")
    docs, nxt = store.list()
    assert [d["id"] for d in docs] == ["fees-0", "fees-1", "fees-2"] and nxt is None
    assert docs[1]["state"] == "withdrawn" and all("text" not in d for d in docs)
    assert store.list("fees-1")[0][0]["id"] == "fees-2"


def test_list_cursor_when_more_than_a_page(store, monkeypatch):
    monkeypatch.setattr(ingest, "PAGE", 2)
    for i in range(5):
        store.withdraw(f"fees-{i}")
    first, nxt = store.list()
    second, nxt2 = store.list(nxt)
    third, nxt3 = store.list(nxt2)
    assert [d["id"] for d in first + second + third] == [f"fees-{i}" for i in range(5)]
    assert (nxt, nxt2, nxt3) == ("fees-1", "fees-3", None)


def test_list_filters_by_state_and_updated_since(store):
    store.put("fees-a", body())
    store.put("fees-b", body())
    store.withdraw("fees-b")
    assert [d["id"] for d in store.list(state="indexed")[0]] == ["fees-a"]
    assert [d["id"] for d in store.list(state="withdrawn")[0]] == ["fees-b"]
    assert store.list(since=datetime(2999, 1, 1, tzinfo=UTC))[0] == []
    assert len(store.list(since=datetime(2000, 1, 1, tzinfo=UTC))[0]) == 2


def _since_ids(store, since):
    return [d["id"] for d in store.list(since=since)[0]]


def test_updated_since_never_misses_a_write_in_the_same_second_as_the_filter(store):
    stamp = datetime.fromisoformat(store.put("fees-a", body())[0]["updated_at"])
    # the stamp is whole seconds: a filter taken just before the write, in the same second, is
    # later than the stamp as an instant
    assert _since_ids(store, stamp + timedelta(milliseconds=950)) == ["fees-a"]
    assert _since_ids(store, stamp) == ["fees-a"]  # exactly the second
    assert _since_ids(store, stamp + timedelta(seconds=1)) == []


def test_updated_since_floors_a_filter_with_a_zone_offset(store):
    stamp = datetime.fromisoformat(store.put("fees-a", body())[0]["updated_at"])
    zoned = (stamp + timedelta(milliseconds=500)).astimezone(
        timezone(timedelta(hours=5, minutes=30))
    )
    assert _since_ids(store, zoned) == ["fees-a"]
    assert _since_ids(store, zoned + timedelta(seconds=1)) == []


def test_updated_since_far_in_the_future_is_empty(store):
    store.put("fees-a", body())
    assert _since_ids(store, datetime(2999, 1, 1, 0, 0, 0, 999000, tzinfo=UTC)) == []


def test_state_carries_what_a_reconciler_needs_to_diff(store):
    state, _ = store.put("fees-a", body(tags=["b", "a"], approved_by="x"))
    keys = ("content_sha256", "record_sha256", "labels", "tags", "supersedes", "state",
            "effective_date", "applied_index_version", "updated_at", "index_version")  # fmt: skip
    assert all(key in state for key in keys)
    assert state["tags"] == ["a", "b"] and state["content_sha256"] == body()["content_sha256"]


def test_a_readme_in_the_source_does_not_count_against_max_documents(tmp_path):
    s = Store(tmp_path / "source", tmp_path / "bundle", max_documents=1)
    s.start()
    (s.source / "README.md").write_text("describes the folder\n")
    (s.source / "Index.md").write_text("not a document either\n")
    assert s.put("fees-a", body())[1] == "applied"


def test_superseding_an_id_that_is_already_withdrawn_keeps_its_tombstone(store):
    store.put("fees-a", body())
    store.put("fees-b", body("# B\n\nfee b\n", supersedes=["fees-a"]))
    first = store.get("fees-a")
    store.put("fees-c", body("# C\n\nfee c\n", supersedes=["fees-a"]))
    again = store.get("fees-a")
    for key in ("withdrawn_at", "withdrawn_index_version", "updated_at", "revision"):
        assert again[key] == first[key]
    assert again["state"] == "withdrawn"
