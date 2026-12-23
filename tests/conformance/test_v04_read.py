"""Contract v0.4 rev 5, retained editions: the read path (E-04 to E-10, E-15, E-21 to E-27, E-34,
E-35, E-38, E-46, E-49, E-66 and the evidence fields). The model is scripted and sees what a
caller may see; what it was shown is what the provider could return."""

import re
from datetime import date

import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle
from citetrail.ground import ground
from citetrail.reader import Reader
from conftest import Scripted
from retain_support import A, B, C, day, doc, put, put_retain

DECLINE = {"action": "decline"}
P, PV = frozenset({"public"}), frozenset({"public", "verified"})


def backend(store, llm=None, **kw):
    return OKFBackend(store.bundle, llm or Scripted(DECLINE), mode="retrieve_first", k=5, **kw)


def shown(store, labels=P, **kw) -> set[str]:
    """The editions the model was shown for a question that matches every document."""
    llm = Scripted(DECLINE)
    q = "fee"
    if "as_of" in kw:
        kw["as_of"] = date.fromisoformat(kw["as_of"])
    backend(store, llm).answer(q, labels=labels, **kw)
    return set(re.findall(r"File /fees/([\w-]+)\.md", " ".join(llm.shown)))


def evidence(store, name, labels=P, **kw):
    """ground() with a model that quotes the one edition name."""
    fee = f"CANARY-{name} fee is {len(name)}."
    reply = {"action": "answer", "quote": fee, "sources": [f"/fees/{name}.md"]}
    request = {"query": "fee", "labels": sorted(labels), "deadline_ms": 5000, **kw}
    return ground(backend(store, Scripted(reply)), request)


@pytest.mark.parametrize(
    "kw, expect",
    [
        ({}, {B}),  # E-04
        ({"include_superseded": True}, {A, B}),  # E-05
        ({"as_of": "2025-01-01"}, {A}),  # E-06
        ({"as_of": "2025-12-31"}, {A}),  # E-07
        ({"as_of": "2026-01-01"}, {B}),  # E-08
        ({"as_of": "2024-12-31"}, set()),  # E-09
        ({"as_of": "2025-06-01", "include_superseded": True}, {A}),  # E-10
        ({"as_of": "2026-06-01", "include_superseded": True}, {B}),  # E-11: it adds nothing
    ],
)
def test_e04_to_e10_default_include_superseded_and_as_of(ab, kw, expect):
    assert shown(ab, **kw) == expect


def test_e15_a_chain_gives_one_edition_per_date(ab):
    put_retain(ab, C, B)
    assert shown(ab) == {C}
    assert shown(ab, as_of="2026-06-01") == {B}
    assert shown(ab, include_superseded=True) == {A, B, C}


def test_e21_a_withdrawn_edition_is_never_shown(ab):
    ab.withdraw(A)
    assert shown(ab, include_superseded=True) == {B}
    assert shown(ab, as_of="2025-06-01") == set()


def test_e22_a_withdrawn_successor_still_closes_the_range(ab):
    ab.withdraw(B)
    assert shown(ab) == set()
    assert shown(ab, as_of="2025-06-01") == {A}
    assert shown(ab, as_of="2026-06-01") == set()  # not A again: its end is stored


def test_e24a_an_old_edition_is_gated_by_its_own_labels(store):
    put(store, A, labels=("public", "verified"))
    put_retain(store, B, A, labels=("public",))
    assert shown(store, P, include_superseded=True) == {B}
    assert shown(store, PV, include_superseded=True) == {A, B}


def test_e26_a_same_day_successor_gives_an_empty_range(store):
    put(store, A, eff=day(0))
    put_retain(store, B, A, eff=day(0))
    assert shown(store, as_of=day(0)) == {B}
    assert shown(store, include_superseded=True) == {A, B}


def test_e27_a_successor_dated_tomorrow_leaves_the_old_edition_in_force_today(store):
    put(store, A, eff=day(-30))
    put_retain(store, B, A, eff=day(1))
    assert shown(store) == {B}
    assert shown(store, as_of=day(0)) == {A}


def test_e34_the_text_of_a_deleted_edition_is_gone_from_every_view(ab):
    ab.withdraw(A)
    for kw in ({"include_superseded": True}, {"as_of": "2025-06-01"}, {}):
        assert evidence(ab, A, **kw)["status"] == "none"  # a model that cites A finds nothing
        assert shown(ab, **kw) <= {B}
    assert {e["document_id"] for e in evidence(ab, B)["evidence"]} == {B}
    assert not list(ab.out.parent.rglob("fees-a.md"))


def test_e35_the_listing_shows_a_retained_edition_as_indexed_with_its_successor(ab):
    listed = {d["id"]: d for d in ab.list()[0]}
    assert listed[A]["state"] == "indexed" and listed[A]["superseded_by"] == B


def test_e46_a_merge_returns_both_before_and_the_merged_edition_once_after(store):
    put(store, "fees-a1", eff="2024-01-01")
    put(store, "fees-a2", eff="2024-06-01")
    put_retain(store, B, "fees-a1", "fees-a2")
    assert shown(store, as_of="2025-06-01") == {"fees-a1", "fees-a2"}
    assert shown(store, as_of="2026-06-01") == {B}
    assert shown(store, as_of="2024-03-01") == {"fees-a1"}


def test_e49_a_restored_edition_is_never_current(ab):
    ab.withdraw(B)
    ab.withdraw(A, "unrouted")
    ab.put(A, doc(A))
    assert shown(ab) == set() and shown(ab, as_of="2025-06-01") == {A}


def test_e66_after_both_are_unrouted_the_old_edition_is_current_as_in_v03(ab):
    ab.withdraw(B, "unrouted")
    ab.withdraw(A, "unrouted")
    ab.put(A, doc(A))
    assert shown(ab) == {A}


def test_evidence_carries_superseded_by_and_valid_until(ab):
    old = evidence(ab, A, include_superseded=True)["evidence"][0]
    assert old["superseded_by"] == B and old["valid_until"] == "2026-01-01"
    assert old["effective_date"] == "2025-01-01" and old["document_id"] == A
    new = evidence(ab, B)["evidence"][0]
    assert new["superseded_by"] is None and new["valid_until"] is None


def test_evidence_keeps_the_successor_id_when_the_successor_is_withdrawn(ab):
    ab.withdraw(B)
    old = evidence(ab, A, as_of="2025-06-01")["evidence"][0]
    assert old["superseded_by"] == B and old["valid_until"] == "2026-01-01"


def test_a_default_request_never_returns_a_retained_edition_even_when_the_model_asks_for_it(ab):
    r = evidence(ab, A)  # the scripted model cites A without ever being shown it
    assert r["status"] == "none"


def test_an_agent_open_of_a_retained_edition_follows_the_visibility_rule(ab):
    reader = Reader(ab.bundle)

    def opened(labels=P, past=False, as_of=None):
        read: dict = {}
        reader.open("fees/fees-a.md", labels, past, read, [], as_of)
        return list(read)

    assert opened() == ["fees/fees-b.md"]  # default: the successor stands in
    assert opened(past=True) == ["fees/fees-a.md"]
    assert opened(as_of=date(2025, 6, 1)) == ["fees/fees-a.md"]
    assert opened(as_of=date(2026, 6, 1)) == ["fees/fees-b.md"]


def test_a_seed_edition_without_a_stored_end_keeps_the_v03_derived_end(make_bundle):
    # not E-38: a hand-written bundle keeps ending an edition where its successor starts
    llm = Scripted(DECLINE)
    OKFBackend(Bundle(make_bundle()), llm, mode="retrieve_first").answer(
        "late payment fee", labels=P, as_of=date(2025, 6, 1)
    )
    assert "fees-cards-2025" in " ".join(llm.shown)


def test_e38_a_superseded_seed_document_with_no_end_is_never_returned_for_as_of(make_bundle):
    seed = {
        "fees-f": (
            'x-synapse-audience: public\nx-synapse-effective_date: "2025-03-01"\n'
            "status: deprecated\nsuperseded_by: /docs/fees-gone.md",
            "# Card fees F\n\nThe late payment fee was £9.\n",
        )
    }

    def seen(**kw):
        llm = Scripted(DECLINE)
        OKFBackend(Bundle(make_bundle(seed)), llm, mode="retrieve_first", k=9).answer(
            "late payment fee", labels=P, **kw
        )
        return "fees-f" in " ".join(llm.shown)

    assert not seen(as_of=date(2025, 6, 1)) and not seen()
    assert seen(include_superseded=True)


def test_an_inverted_range_is_never_returned_for_as_of_and_always_for_include_superseded(ab):
    ab.withdraw(A, "unrouted")
    ab.put(A, doc(A, eff="2026-03-01"))  # restored dated after B: valid_until 2026-01-01
    assert ab.get(A)["valid_until"] == "2026-01-01"
    for as_of in ("2026-01-01", "2026-03-01", "2026-06-01", "2025-12-31"):
        assert A not in shown(ab, as_of=as_of)
    assert shown(ab, include_superseded=True) == {A, B}


def test_e21_include_superseded_evidence_is_newest_first_and_cut_by_max_items(ab):
    put_retain(ab, C, B)
    quotes = [f"CANARY-{n} fee is {len(n)}." for n in (A, B, C)]
    reply = {"action": "answer", "quote": "\n".join(quotes),
             "sources": [f"/fees/{n}.md" for n in (A, B, C)]}  # fmt: skip
    request = {
        "query": "fee",
        "labels": ["public"],
        "deadline_ms": 5000,
        "include_superseded": True,
    }
    got = ground(backend(ab, Scripted(reply)), request | {"max_items": 2})
    assert [e["document_id"] for e in got["evidence"]] == [C, B] and got["notes"] == ["truncated"]


def _seeded(tmp_path, *docs):
    """A store whose source dir already holds hand-made documents, as citetrail build reads."""
    from citetrail import bundle as okf
    from citetrail.ingest import Store

    source = tmp_path / "source"
    source.mkdir()
    for name, eff, extra in docs:
        front = {"labels": ["public"], "effective_date": eff} | extra
        (source / f"{name}.md").write_text(
            okf._front(front) + f"# Fees {name}\n\nCANARY-{name} fee is {len(name)}.\n"
        )
    s = Store(source, tmp_path / "bundle")
    s.start()
    return s


SEEDS = (("fees-sa", "2025-01-01", {"superseded_by": "fees-sb"}), ("fees-sb", "2026-01-01", {}))


def test_e38_on_the_real_build_a_seed_whose_successor_is_gone_is_never_in_force(tmp_path):
    s = _seeded(tmp_path, *SEEDS)
    assert shown(s, as_of="2025-06-01") == {"fees-sa"}  # successor present: derived end (v0.3)
    s.withdraw("fees-sb")
    assert shown(s, as_of="2025-06-01") == set() and shown(s, as_of="2030-01-01") == set()
    assert shown(s) == set() and shown(s, include_superseded=True) == {"fees-sa"}
    old = evidence(s, "fees-sa", include_superseded=True)["evidence"][0]
    assert old["superseded_by"] == "fees-sb" and old["valid_until"] is None


def test_a_seed_with_a_live_successor_reports_its_derived_end(tmp_path):
    old = evidence(_seeded(tmp_path, *SEEDS), "fees-sa", as_of="2025-06-01")["evidence"][0]
    assert old["superseded_by"] == "fees-sb" and old["valid_until"] == "2026-01-01"


def test_m1_a_narrowed_successor_after_an_unroute_does_not_open_the_old_edition_wider(ab):
    ab.withdraw(B, "unrouted")
    ab.put(B, doc(B, labels=("public", "verified")))  # a plain PUT: E18 does not run on it
    assert shown(ab, P, include_superseded=True) == set()  # B is hidden, so A is too
    assert evidence(ab, A, P, include_superseded=True)["status"] == "none"
    assert shown(ab, P, as_of="2025-06-01") == set()
    assert shown(ab, PV, include_superseded=True) == {A, B}
