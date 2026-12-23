"""Contract v0.4 rev 5, retained editions: restart, capacity at the cap, and the restore and
unroute cases (E-45, E-48 to E-54, E-62 to E-66)."""

import json

import pytest

from citetrail.ingest import Store
from citetrail.reader import Reader
from retain_support import A, B, C, doc, failure, put, put_retain, retain


def state(store, name):
    return store.get(name)


def test_e45_a_restart_keeps_every_retained_edition_superseded(ab):
    before = {n: state(ab, n) for n in (A, B)}
    version = ab.bundle.index_version
    for _ in range(2):  # a real restart each time: a new store over the same directories
        again = Store(ab.source, ab.out)
        again.start()
        assert again.bundle.index_version == version
        assert state(again, A) == before[A] | {"index_version": version}
        assert state(again, B)["supersedes"] == [A]
        a = again.bundle.concepts["fees/fees-a.md"]
        assert a.meta["status"] == "deprecated" and a.meta["x-synapse-superseded_by"] == B
        assert a.meta["x-synapse-valid_until"] == "2026-01-01"
        assert again.put(B, retain(B, A))[1] == "noop"
    assert Reader(again.bundle).servable(a, frozenset({"public"}), False, None) is False


def test_e48_an_exact_repeat_at_the_document_cap_is_a_noop(tmp_path):
    s = Store(tmp_path / "s", tmp_path / "b", max_documents=2)
    s.start()
    put(s, A)
    put_retain(s, B, A)
    assert s.put(B, retain(B, A))[1] == "noop"


def test_e49_a_withdrawn_successor_does_not_let_an_unrouted_target_come_back_current(ab):
    ab.withdraw(B)
    ab.withdraw(A, "unrouted")
    got, _ = ab.put(A, doc(A))
    assert got["superseded_by"] == B and got["valid_until"] == "2026-01-01"
    assert ab.bundle.concepts["fees/fees-a.md"].meta["status"] == "deprecated"


def test_e49_a_tombstone_keeps_supersedes_and_date_for_retain_records_only(ab):
    ab.withdraw(B)
    t = state(ab, B)
    assert (
        t["state"] == "withdrawn" and t["supersedes"] == [A] and t["effective_date"] == "2026-01-01"
    )
    put(ab, "fees-p")
    ab.put("fees-q", doc("fees-q", supersedes=["fees-p"]))
    ab.withdraw("fees-q")
    assert "supersedes" not in state(ab, "fees-q") and "effective_date" not in state(ab, "fees-q")


def test_e50_a_restore_is_checked_for_labels_against_the_live_successor(store):
    put(store, A, labels=("public", "verified"))
    put_retain(store, B, A, labels=("public",))
    store.withdraw(A, "unrouted")
    assert failure(store, A, doc(A, labels=("verified",))) == (422, "invalid", "labels")
    assert state(store, A) is None


def test_e51_after_an_unroute_the_successor_can_still_get_a_new_revision(ab):
    ab.withdraw(A, "unrouted")
    got, result = ab.put(B, retain(B, A, revision=2, text="new text"))
    assert result == "applied" and state(ab, A) is None
    assert ab.put(A, doc(A))[0]["superseded_by"] == B


def test_e52_a_label_change_on_a_later_revision_is_rechecked(store):
    put(store, A, labels=("public", "verified"))
    put_retain(store, B, A, labels=("public",))
    assert failure(store, B, retain(B, A, revision=2, labels=("public", "partner"))) == (
        422, "invalid", "labels",
    )  # fmt: skip
    assert state(store, B)["revision"] == 1


def test_e53_a_tombstone_put_may_not_name_an_absent_id_a_retain_record_names(ab):
    ab.withdraw(A, "unrouted")
    assert failure(ab, "fees-d", doc("fees-d", supersedes=[A])) == (409, "superseded", "supersedes")
    assert state(ab, A) is None
    assert ab.put(A, doc(A))[0]["superseded_by"] == B


def test_e54_the_step_5_field_precedence(ab):
    assert failure(ab, B, doc(B, revision=2, supersedes=[])) == (422, "invalid", "keep_superseded")
    assert failure(ab, B, doc(B, revision=2, supersedes=[], eff="2026-02-01")) == (
        422, "invalid", "keep_superseded",
    )  # fmt: skip
    assert failure(ab, B, doc(B, revision=2, supersedes=[A, "fees-q"], keep_superseded=True,
                              eff="2026-02-01")) == (422, "invalid", "effective_date")  # fmt: skip
    assert failure(ab, B, retain(B, "fees-q", revision=2, eff="2026-02-01")) == (
        422, "invalid", "supersedes",
    )  # fmt: skip


def test_e62_a_restore_put_may_not_carry_supersedes(ab):
    ab.withdraw(B)
    ab.withdraw(A, "unrouted")
    assert failure(ab, A, retain(A, B)) == (422, "invalid", "supersedes")
    put(ab, C)
    assert failure(ab, A, doc(A, supersedes=[C])) == (422, "invalid", "supersedes")
    assert state(ab, A) is None and state(ab, C).get("superseded_by") is None


def test_e63_the_immediate_successor_is_used_on_restore(ab):
    put_retain(ab, C, A, B)
    ab.withdraw(A, "unrouted")
    assert ab.put(A, doc(A))[0]["superseded_by"] == B


def test_e65_a_flattened_list_replayed_after_an_unroute_is_accepted(ab):
    ab.withdraw(A, "unrouted")
    put_retain(ab, C, A, B)
    assert state(ab, A) is None and state(ab, B)["superseded_by"] == C


def test_e66_an_unrouted_successor_leaves_a_dangling_link_and_then_v03_behaviour(ab):
    ab.withdraw(B, "unrouted")
    assert state(ab, A)["superseded_by"] == B  # dangling, allowed (E13)
    ab.withdraw(A, "unrouted")
    assert ab.put(A, doc(A))[0].get("superseded_by") is None  # current again, as in v0.3


def test_the_manifest_never_holds_text_for_a_retained_edition(ab):
    assert "CANARY" not in json.dumps(ab._manifest())


def _e40(store):
    """E-40 lineage: B names A, C names A and B."""
    put(store, A)
    put_retain(store, B, A)
    put_retain(store, C, A, B)


@pytest.mark.parametrize("order", [(A, B), (B, A)])
def test_e71_a_restore_recomputes_every_held_edition_whatever_the_order(store, order):
    _e40(store)
    store.withdraw(B, "unrouted")
    store.withdraw(A, "unrouted")
    for name in order:
        store.put(name, doc(name))
    a, b = state(store, A), state(store, B)
    assert (a["superseded_by"], a["valid_until"]) == (B, "2026-01-01")
    assert (b["superseded_by"], b["valid_until"]) == (C, "2026-12-01")
    for as_of, only in (("2025-06-01", A), ("2026-06-01", B)):
        ended = {n: store.get(n)["valid_until"] for n in (A, B)}
        live = [n for n, e in ((A, "2025-01-01"), (B, "2026-01-01")) if e <= as_of < ended[n]]
        assert live == [only]


def test_e71_the_recompute_leaves_text_and_hash_alone_and_changes_the_index_once(store):
    _e40(store)
    store.withdraw(B, "unrouted")
    store.withdraw(A, "unrouted")
    store.put(A, doc(A))  # A now ends at C (B is gone)
    assert state(store, A)["valid_until"] == "2026-12-01"
    first = state(store, A)["record_sha256"]
    before = store.bundle.index_version
    store.put(B, doc(B))
    assert store.bundle.index_version != before
    assert (
        state(store, A)["valid_until"] == "2026-01-01" and state(store, A)["record_sha256"] == first
    )
    src = (store.source / f"{A}.md").read_text()
    assert "valid_until: '2026-01-01'" in src and "CANARY-fees-a" in src
