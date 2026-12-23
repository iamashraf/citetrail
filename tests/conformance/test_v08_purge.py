"""Contract v0.4 rev 8, purge: what it removes, keeps and answers afterwards (P-1 to P-19)."""

import hashlib
import json
from datetime import date, timedelta

from citetrail import embeddings, purge_ledger
from citetrail.ingest import Store
from citetrail.lexical import Bm25
from ingest_support import body, reject
from purge_support import (
    V1,
    V2,
    V3,
    ZEROS,
    mark,
    purge,
    rb,
    traces,
)  # fmt: skip

DOCS = "/v1/documents/"


def snapshot(api):
    root = api.store.out.parent
    return {str(p): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def vector_keys(store):
    return set(embeddings.stored(embeddings.cache_path(store.out)))


def test_p1_a_dry_run_changes_nothing_and_lists_what_a_purge_removes(held):
    before = snapshot(held)
    r = purge(held, V1, dry_run=True)
    assert r.status_code == 200
    got = r.json()
    assert got["state"] == "superseded" and got["purge_request_id"] == "pr-7f3a9c01"
    counts = {a["store"]: a["count"] for a in got["artifacts"]}
    assert counts == {"index": 1, "text": 4, "vectors": 3, "derived": 1}  # v1 holds two, one orphan
    assert got["editions"] == [V1, "runbook-v1@" + "a" * 12]
    assert got["caches"] == [
        {"store": "answer_cache", "count": 1}, {"store": "query_cache", "count": 0},
    ]  # fmt: skip
    assert got["backup_retention_days"] == 0
    assert snapshot(held) == before
    assert held.call("GET", DOCS + V1).json()["state"] == "indexed"


def test_p2_a_real_purge_erases_every_store_and_changes_the_index_once(held):
    root, before = held.store.out.parent, held.caps().json()["index_version"]
    assert traces(root, mark(V1)) and traces(root, mark(V2))
    r = purge(held, V1)
    got = r.json()
    assert r.status_code == 200 and got["id"] == V1 and got["purge_id"] == "pg-0001"
    assert got["stores"] == dict.fromkeys(
        ("index", "text", "vectors", "derived", "cache", "backups"), "erased"
    )  # fmt: skip
    now = held.caps().json()["index_version"]
    assert got["index_version"] == now != before
    assert traces(root, mark(V1)) == []  # no trace in any generation, version, vector or manifest
    assert traces(root, mark(V2))  # nothing else went
    assert not list(root.glob("bundle.aaaa*")) and not list(root.glob("source.g-bbbb*"))
    assert held.ground(include_superseded=True).json()["index_version"] == now


def test_p3_orphaned_vectors_are_pruned_down_to_the_live_bundle(held):
    assert len(vector_keys(held.store)) == 5  # two sections each of v1 and v2, one nobody owns
    purge(held, V1)
    assert vector_keys(held.store) == embeddings.keys(held.store.bundle.concepts.values())
    assert len(vector_keys(held.store)) == 2


def test_p4_a_withdrawn_document_is_purged_and_the_index_stays(papi):
    papi.put(V3, rb(V3))
    papi.delete(V3)
    held_version = papi.caps().json()["index_version"]
    r = purge(papi, V3, sha=papi.call("GET", DOCS + V3).json()["record_sha256"])
    assert r.status_code == 200 and r.json()["index_version"] == held_version
    assert papi.call("GET", DOCS + V3).status_code == 410
    assert traces(papi.store.out.parent, mark(V3)) == []


def test_p5_an_unknown_id_gets_a_text_free_tombstone_so_a_late_put_never_lands(papi):
    r = purge(papi, V3, dry_run=True)
    assert r.json()["state"] == "unknown" and all(a["count"] == 0 for a in r.json()["artifacts"])
    assert purge(papi, V3).status_code == 200
    late = papi.put(V3, rb(V3))
    assert late.status_code == 409 and late.json()["error"] == "purged"
    assert papi.store.get(V3)["purged"] is True


def test_p6_a_retry_returns_the_receipt_and_another_body_is_a_conflict(held):
    first = purge(held, V1)
    again = purge(held, V1)
    assert again.status_code == 200 and again.json() == first.json()
    conflict = purge(held, V1, reason="legal")
    assert conflict.status_code == 409 and conflict.json()["error"] == "purge_conflict"
    assert purge(held, V2, sha=ZEROS).json()["error"] == "purge_conflict"  # same key, another id
    other = purge(held, V1, request_id="pr-00000002")  # a new key for a purged id: same receipt
    assert other.status_code == 200 and other.json() == first.json()


def test_p7_a_hash_that_is_not_the_last_seen_record_is_sha_mismatch(held):
    sha = held.store.get(V1)["record_sha256"]
    bad = purge(held, V1, sha="f" * 64)
    assert bad.status_code == 409 and bad.json()["error"] == "sha_mismatch"
    assert held.call("GET", DOCS + V1).status_code == 200
    assert purge(held, V1, sha=sha).status_code == 200
    held.put(V3, rb(V3))
    held.delete(V3)  # the tombstone keeps the hash, so a withdrawn id is checked too
    assert purge(held, V3, request_id="pr-00000003", sha="f" * 64).status_code == 409


def test_p8_a_current_edition_cannot_be_purged(held):
    before = snapshot(held)
    r = purge(held, V2, sha=held.store.get(V2)["record_sha256"])
    assert r.status_code == 409 and r.json()["error"] == "current_edition"
    assert snapshot(held) == before


def test_p9_after_a_purge_get_is_410_and_every_put_is_409_purged(held, tmp_path):
    purge(held, V1)
    gone = held.call("GET", DOCS + V1)
    assert gone.status_code == 410
    assert set(gone.json()) == {"error", "id", "purge_id", "purged_at", "index_version", "stores"}
    assert gone.json()["error"] == "purged" and gone.json()["stores"]["text"] == "erased"
    same = rb(V1)
    new = body("# Runbook v1\n\nSomething else entirely.\n", 2, effective_date="2025-01-01")
    for doc in (same, new):
        r = held.put(V1, doc)
        assert r.status_code == 409 and r.json()["error"] == "purged"
    assert held.call("PUT", DOCS + V1 + "?dry_run=true", json=same).status_code == 409
    held.server.shutdown()
    again = Store(tmp_path / "source", tmp_path / "bundle")
    again.start()  # a restart changes nothing
    assert again.get(V1)["purged"] is True and again.bundle.concepts.keys() == {
        "products/runbook-v2.md"
    }


def test_p10_delete_of_a_purged_id_is_a_200_noop_and_it_is_listed_withdrawn_and_purged(held):
    purge(held, V1)
    for query in ("", "?reason=unrouted"):
        r = held.delete(V1, query)
        assert r.status_code == 200 and r.json()["state"] == "withdrawn"
        assert r.json()["purged"] is True
    listed = {d["id"]: d for d in held.call("GET", "/v1/documents").json()["documents"]}
    assert listed[V1]["state"] == "withdrawn" and listed[V1]["purged"] is True
    assert "purged" not in listed[V2]
    assert held.store.get(V1)["purged"] is True


def test_p11_a_purged_id_may_stay_in_a_supersedes_and_is_never_restored(held):
    purge(held, V1)
    third = held.put(V2, rb(V2, revision=2, supersedes=[V1], keep_superseded=True))
    assert third.status_code == 200  # a later revision may still name it: it is only an id
    held.put(V3, rb(V3, supersedes=[V2, V1], keep_superseded=True))
    held.delete(V3)
    assert held.put(V1, rb(V1)).status_code == 409  # no restore (E17) brings it back
    assert held.store.get(V1)["state"] == "withdrawn"
    assert "products/runbook-v1.md" not in held.store.bundle.concepts


def test_p12_ground_and_search_never_return_a_purged_document(held):
    assert Bm25(list(held.store.bundle.concepts.values())).rank(mark(V1).lower())
    assert held.ground(include_superseded=True).json()["status"] == "found"
    purge(held, V1)
    fresh = Bm25(list(held.store.bundle.concepts.values()))
    assert fresh.rank(mark(V1).lower()) == {}
    none = held.ground(include_superseded=True).json()
    assert none["status"] == "none" and none["evidence"] == []


def test_p13_the_answer_cache_is_flushed(held):
    assert len(held.server.cache) == 1
    purge(held, V1)
    assert len(held.server.cache) == 0


def test_p14_a_purge_carries_into_every_later_generation(held, tmp_path):
    purge(held, V1)
    held.put(V3, rb(V3))
    held.delete(V3)
    held.put(V2, rb(V2, revision=2, supersedes=[V1], keep_superseded=True))
    held.server.shutdown()
    again = Store(tmp_path / "source", tmp_path / "bundle")
    again.start()
    assert again.get(V1)["purged"] is True
    assert reject(again.put, V1, rb(V1)) == (409, "purged", None)


def test_p15_an_erasure_keeps_no_text_hash_anywhere(held):
    sha = held.store.get(V1)["record_sha256"]
    assert purge(held, V1, sha=sha, reason="erasure").status_code == 200
    root = held.store.out.parent
    assert traces(root, sha) == [] and traces(root, held.store.get(V2)["content_sha256"]) != []
    ledger = json.loads((held.store.source / "purge-ledger.json").read_text())[V1]
    assert "record_sha256" not in ledger and ledger["reason"] == "erasure"
    assert "content_sha256" not in held.store._manifest()[V1]
    guess = {  # the old fingerprint held the hash: a reader of the ledger could test a text with it
        "purge_request_id": ledger["purge_request_id"], "expected_record_sha256": sha,
        "reason": "erasure", "audit_id": "aud-2291", "approved_by": "jsmith", "id": V1,
    }  # fmt: skip
    assert (
        ledger["fingerprint"]
        != hashlib.sha256(json.dumps(guess, sort_keys=True).encode()).hexdigest()
    )
    assert purge(held, V1, sha="f" * 64, reason="erasure").status_code == 200  # same key: a retry


def test_p16_a_retention_reason_keeps_the_hash_in_the_ledger_only(held):
    sha = held.store.get(V1)["record_sha256"]
    purge(held, V1, sha=sha)
    ledger = json.loads((held.store.source / "purge-ledger.json").read_text())[V1]
    assert ledger["record_sha256"] == sha and "record_sha256" not in held.store._manifest()[V1]


def test_p17_backups_are_hidden_while_the_operator_keeps_them_and_the_reply_is_202(start):
    api = start(purge_token="purge-token", backup_days=35)
    api.put(V1, rb(V1))
    api.delete(V1)
    r = purge(api, V1, sha=api.store.get(V1)["record_sha256"])
    got = r.json()
    assert r.status_code == 202
    assert got["stores"]["backups"] == "hidden" and got["stores"]["text"] == "erased"
    expires = date.fromisoformat(got["purged_at"][:10]) + timedelta(days=35)
    assert got["backups_expire_on"] == expires.isoformat()
    caps = api.caps().json()
    assert caps["limits"]["backup_retention_days"] == 35 == caps["limits"]["purge_complete_days"]
    row = api.store.purger.gone(V1) and purge_ledger.load(api.store.source)[V1]
    late = {**row, "purged_at": "2020-01-01T00:00:00+00:00"}  # the backups are long gone
    assert api.store.purger.receipt(V1, late)["stores"]["backups"] == "erased"


def test_p18_a_failed_cleanup_is_202_and_a_retry_finishes_it(held, monkeypatch):
    monkeypatch.setattr(embeddings, "prune", lambda *a: None)  # the vectors stay on disk
    r = purge(held, V1)
    assert r.status_code == 202 and r.json()["stores"]["vectors"] == "hidden"
    assert held.call("GET", DOCS + V1).json()["stores"]["vectors"] == "hidden"
    monkeypatch.undo()
    done = purge(held, V1)
    assert done.status_code == 200 and done.json()["stores"]["vectors"] == "erased"
