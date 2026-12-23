"""Contract v0.4 rev 5, retained editions: the write path (cases E-01 to E-29, E-36, E-39 to E-54,
E-62 to E-67). The store is driven directly; the HTTP mapping of Rejected is covered elsewhere."""

import json

import pytest
from retain_support import A, B, C, day, doc, failure, put, put_retain, retain

from citetrail.ingest import Store
from citetrail.ingest_record import record_sha256


def state(store, name):
    return store.get(name)


def test_e01_a_put_without_keep_superseded_tombstones_as_in_v03(store):
    put(store, A)
    store.put(B, doc(B, supersedes=[A]))
    assert state(store, A)["state"] == "withdrawn"
    assert failure(store, A, doc(A)) == (409, "withdrawn", None)


def test_e02_a_provider_that_accepts_retain_never_refuses_it_with_unsupported_field(store, api):
    # citetrail always declares retain, so E-02 (a tombstone-only provider) cannot run here
    assert api.caps().json()["supports"]["supersedes_mode"] == "retain"


def test_e03_a_retain_put_keeps_the_target_and_links_it(store):
    first = put(store, A)
    second = put_retain(store, B, A)
    a = state(store, A)
    assert a["state"] == "indexed" and a["superseded_by"] == B and a["valid_until"] == "2026-01-01"
    assert a["revision"] == 1 and a["record_sha256"] == first["record_sha256"]
    assert a["superseded_index_version"] == second["applied_index_version"]
    assert state(store, B).get("superseded_by") is None
    assert "fees/fees-a.md" in store.bundle.concepts  # the text is still held


def test_e11_e12_e13_the_index_version_changes_once_and_repeats_are_noops(store):
    put(store, A)
    before = store.bundle.index_version
    put_retain(store, B, A)
    after = store.bundle.index_version
    assert after != before
    assert store.put(B, retain(B, A))[1] == "noop" and store.bundle.index_version == after
    assert store.put(A, doc(A))[1] == "noop" and store.bundle.index_version == after


def test_e14_a_new_revision_of_a_superseded_edition_is_409_superseded(ab):
    assert failure(ab, A, doc(A, text="new text", revision=2)) == (409, "superseded", None)
    assert failure(ab, A, doc(A, text="other")) == (409, "superseded", None)  # same revision too


def test_e15_chains_and_e16_a_second_successor_is_refused(ab):
    put_retain(ab, C, B)
    assert state(ab, B)["superseded_by"] == C and state(ab, B)["valid_until"] == "2026-12-01"
    assert state(ab, A)["superseded_by"] == B  # the chain is not rewritten
    assert failure(ab, "fees-d", retain("fees-d", A)) == (409, "superseded", "supersedes")


def test_e17_a_superseded_edition_cannot_supersede_and_nothing_supersedes_itself(ab):
    assert failure(ab, A, retain(A, B)) == (409, "superseded", None)
    assert failure(ab, B, retain(B, B, revision=2)) == (422, "invalid", "supersedes")


def test_e18_e19_an_unknown_target_is_422_for_retain_and_a_tombstone_for_the_old_path(store):
    assert failure(store, B, retain(B, "fees-x")) == (422, "invalid", "supersedes")
    store.put(B, doc(B, supersedes=["fees-x"]))
    assert state(store, "fees-x")["state"] == "withdrawn"


def test_e20_a_withdrawn_target_stays_withdrawn_and_nothing_is_kept(store):
    put(store, A)
    store.withdraw(A)
    seen = {}
    store.put(B, retain(B, A), seen=seen)
    assert state(store, A)["state"] == "withdrawn" and seen["retain_target_withdrawn"] == 1


def test_e20_the_audit_line_reports_the_retain_counts_and_never_text(api, capsys):
    api.put(A, doc(A))
    assert api.put(B, retain(B, A)).status_code == 200
    err = capsys.readouterr().err
    line = next(x for x in err.splitlines() if "id=fees-b" in x)
    for want in ("keep_superseded=True", "targets=1", "retained=1", "retain_target_withdrawn=0",
                 "superseded_index_version="):  # fmt: skip
        assert want in line
    assert "CANARY" not in err


def test_e21_delete_of_a_retained_edition_erases_it_for_good(ab):
    ab.withdraw(A)
    assert state(ab, A)["state"] == "withdrawn" and "fees/fees-a.md" not in ab.bundle.concepts
    assert failure(ab, A, doc(A)) == (409, "withdrawn", None)


def test_e22_deleting_the_successor_keeps_the_link_and_the_end(ab):
    ab.withdraw(B)
    a = state(ab, A)
    assert a["superseded_by"] == B and a["valid_until"] == "2026-01-01"


def test_e23_unrouted_then_the_original_put_restores_it_as_superseded(ab):
    original = doc(A)
    ab.withdraw(A, "unrouted")
    got, result = ab.put(A, original)
    assert result == "applied" and got["superseded_by"] == B and got["valid_until"] == "2026-01-01"
    assert ab.bundle.concepts["fees/fees-a.md"].meta["status"] == "deprecated"


def test_e24b_a_successor_with_labels_outside_the_target_is_refused(store):
    put(store, A, labels=("public",))
    assert failure(store, B, retain(B, A, labels=("verified",))) == (422, "invalid", "labels")
    assert state(store, A).get("superseded_by") is None  # A stays current


def test_e24a_a_successor_may_narrow_less_not_more(store):
    put(store, A, labels=("public", "verified"))
    put_retain(store, B, A, labels=("public",))
    assert state(store, A)["superseded_by"] == B


def test_e25a_a_later_revision_may_not_drop_a_target(store):
    put(store, A)
    put(store, "fees-a2")
    put_retain(store, B, A, "fees-a2")
    assert failure(store, B, retain(B, A, revision=2, text="x")) == (422, "invalid", "supersedes")


def test_e25d_keep_superseded_true_with_no_supersedes_is_422(ab):
    assert failure(ab, B, doc(B, revision=2, supersedes=[], keep_superseded=True)) == (
        422, "invalid", "keep_superseded",
    )  # fmt: skip


def test_e25b_a_later_revision_may_not_change_the_effective_date(ab):
    assert failure(ab, B, retain(B, A, revision=2, eff="2026-02-01")) == (
        422, "invalid", "effective_date",
    )  # fmt: skip


def test_e25c_a_later_revision_with_new_text_leaves_the_target_alone(ab):
    before = state(ab, A)
    ab.put(B, retain(B, A, revision=2, text="new words"))
    assert state(ab, A) == before | {"index_version": ab.bundle.index_version}


def test_e26_a_same_day_successor_gives_an_empty_range(store):
    put(store, A, eff=day(0))
    put_retain(store, B, A, eff=day(0))
    assert state(store, A)["valid_until"] == day(0)


def test_e27_a_successor_dated_tomorrow_is_allowed(store):
    put(store, A, eff=day(-30))
    put_retain(store, B, A, eff=day(1))
    assert state(store, A)["valid_until"] == day(1)


def test_e28_retained_editions_count_toward_max_documents(tmp_path):
    s = Store(tmp_path / "s", tmp_path / "b", max_documents=2)
    s.start()
    put(s, A)
    put_retain(s, B, A)
    assert failure(s, "fees-z", doc("fees-z")) == (413, "too_large", "documents")


def test_e28b_the_tombstone_path_still_frees_the_targets_slots(tmp_path):
    s = Store(tmp_path / "s", tmp_path / "b", max_documents=2)
    s.start()
    put(s, A)
    put(s, "fees-a2")
    s.put(B, doc(B, supersedes=[A]))  # two slots stay: a2 and B
    assert state(s, B)["state"] == "indexed"


def test_e29_the_hash_includes_keep_superseded_only_when_true():
    rec = {"id": "a", "text": "t", "labels": ["p"], "effective_date": "2026-01-01",
           "supersedes": ["b"]}  # fmt: skip
    absent = record_sha256(rec)
    assert record_sha256(rec | {"keep_superseded": False}) == absent
    assert record_sha256(rec | {"keep_superseded": True}) != absent
    assert record_sha256(rec | {"keep_superseded": 0}) != absent  # 0 is not False


def test_e29_the_v03_vector_is_unchanged():
    rec = {"id": "fees-cards-2026", "text": "# Card fees\n\nThe late payment fee is £12.\n",
           "labels": ["public", "verified"], "effective_date": "2026-01-01"}  # fmt: skip
    expect = "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb"
    assert record_sha256(rec) == expect == record_sha256(rec | {"keep_superseded": False})


def test_e36_a_tombstone_put_naming_a_retained_edition_is_409(ab):
    assert failure(ab, "fees-d", doc("fees-d", supersedes=[A])) == (409, "superseded", "supersedes")
    assert state(ab, A)["state"] == "indexed"


def test_e39_keep_superseded_must_be_a_boolean_and_sticky(ab):
    assert failure(ab, B, doc(B, revision=2, supersedes=[A])) == (422, "invalid", "keep_superseded")
    assert failure(ab, "fees-z", doc("fees-z", keep_superseded=True)) == (
        422, "invalid", "keep_superseded",
    )  # fmt: skip
    assert failure(ab, "fees-z", doc("fees-z", keep_superseded="true", supersedes=[A])) == (
        422, "invalid", "keep_superseded",
    )  # fmt: skip


def test_e40_a_flattened_chain_is_accepted_and_a_stays_with_b(ab):
    put_retain(ab, C, A, B)
    assert state(ab, A)["superseded_by"] == B and state(ab, B)["superseded_by"] == C


def test_e45_a_restart_keeps_every_retained_edition_superseded(ab, tmp_path):
    before = {n: state(ab, n) for n in (A, B)}
    again = Store(ab.source, ab.out)  # a real restart: a new store over the same directories
    again.start()
    assert state(again, A) == before[A] | {"index_version": again.bundle.index_version}
    assert state(again, B)["supersedes"] == [A]
    assert again.bundle.concepts["fees/fees-a.md"].meta["status"] == "deprecated"
    assert again.bundle.concepts["fees/fees-a.md"].meta["x-synapse-superseded_by"] == B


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


def test_e49_a_tombstone_keeps_supersedes_and_date_for_retain_records_only(ab, store):
    ab.withdraw(B)
    t = state(ab, B)
    assert t["state"] == "withdrawn" and t["supersedes"] == [A] and t["effective_date"] == DATE_B
    put(ab, "fees-p")
    ab.put("fees-q", doc("fees-q", supersedes=["fees-p"]))
    ab.withdraw("fees-q")
    assert "supersedes" not in state(ab, "fees-q") and "effective_date" not in state(ab, "fees-q")


DATE_B = "2026-01-01"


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


@pytest.mark.skip(reason="E-30, E-31, E-37: asynchronous providers only; citetrail is synchronous")
def test_async_cases():
    pass


@pytest.mark.skip(reason="E-41, E-67: need an operator switch for the mode; citetrail's is static")
def test_operator_switch_cases():
    pass


@pytest.mark.skip(reason="E-64: folder or corpus ids; every citetrail id is a flat stem")
def test_folder_ids():
    pass


def test_the_manifest_never_holds_text_for_a_retained_edition(ab):
    assert "CANARY" not in json.dumps(ab._manifest())
