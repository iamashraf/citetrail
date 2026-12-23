import hashlib
import json
import re
from pathlib import Path

import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.contract import KnowledgeUnavailable
from citetrail.ground import (
    FINAL_REASONS,
    REASONS,
    TRANSIENT_REASONS,
    evidence_id,
    ground,
    normalise,
)
from conftest import Scripted, opened, said

CARDS, OLD, OLDER = "/docs/fees-cards.md", "/docs/fees-cards-2025.md", "/docs/fees-cards-2024.md"
DECLINE = {"action": "decline"}
REQ = {"query": "q", "labels": ["public"], "deadline_ms": 5000}


def call(backend_for, *replies, labels=("public",), llm=None, **extra):
    llm = llm or Scripted(*replies)
    request = {"query": "late fee?", "labels": list(labels), "deadline_ms": 5000} | extra
    return ground(backend_for(llm), request), llm


# --- unit ---------------------------------------------------------------------------------


def test_unit_normalise_is_nfkc_and_collapses_whitespace():
    assert normalise("a \xa0 b\n\tc") == "a b c"
    assert normalise(chr(0xFF21) + chr(0xFB01)) == "Afi"  # fullwidth A, fi ligature
    assert normalise("") == ""


def test_unit_every_failure_code_has_a_contract_reason():
    allowed = FINAL_REASONS | TRANSIENT_REASONS
    assert set(REASONS.values()) <= allowed
    assert not FINAL_REASONS & TRANSIENT_REASONS  # a reason has exactly one class
    assert {"deadline", "step_limit"} == TRANSIENT_REASONS
    assert {
        "not_in_corpus",
        "below_gate",
        "refused",
        "unanchored",
        "input_too_long",
    } == FINAL_REASONS
    assert REASONS["model_declined"] == "not_in_corpus"
    assert REASONS["uncited"] == REASONS["figures"] == REASONS["currency"] == "below_gate"


def test_unit_found_evidence_shape(backend_for):
    r, _ = call(backend_for, opened(CARDS), said("The late fee is £12.", CARDS))
    (e,) = r["evidence"]
    assert r["status"] == "found" and "reason" not in r
    assert e["id"] == "citetrail:docs/fees-cards@2026-01-01" and e["document_id"] == "fees-cards"
    assert e["title"] == "fees-cards" and e["labels"] == ["public"]
    assert e["text"].startswith("# Card fees The late payment fee is £12.")
    assert e["sha256"] == hashlib.sha256(e["text"].encode()).hexdigest()
    assert e["effective_date"] == "2026-01-01" and e["superseded_by"] is None
    assert r["provider"]["name"] == "citetrail" and len(r["index_version"]) == 64
    json.dumps(r)  # serialisable


def test_unit_none_reasons_follow_the_failure_code(backend_for):
    def got(*replies):
        return call(backend_for, *replies)[0]

    assert got(*[DECLINE] * 3)["reason"] == "not_in_corpus"
    assert got(said("x", CARDS))["reason"] == "below_gate"  # cited, never opened
    assert got(opened(CARDS), said("It is £99.", CARDS))["reason"] == "below_gate"
    step_out = got(*["nonsense"] * 8)
    assert step_out["reason"] == "step_limit" and step_out["evidence"] == []


def test_unit_max_items_truncates(backend_for):
    r, _ = call(
        backend_for,
        opened(CARDS),
        opened("/docs/both.md"),
        said("£12 and £7", CARDS, "/docs/both.md"),
        labels=("public", "verified"),
        max_items=1,
    )
    assert [e["document_id"] for e in r["evidence"]] == ["fees-cards"]


# --- integration: ground -> navigator -> bundle on disk ------------------------------------


def test_int_two_verified_only_docs_never_reach_public(backend_for):
    staff, more = "/docs/staff-rates.md", "/docs/staff-more.md"
    llm = Scripted(opened(staff), opened(more), said("16.9% and £500", staff, more))
    r, _ = call(backend_for, llm=llm)
    assert r["status"] == "none" and r["evidence"] == []
    for canary in ("STAFFCANARY", "16.9%", "£500", "STAFFCANARY2", "More staff"):
        assert all(canary not in shown for shown in llm.shown), canary


def test_int_verified_only_docs_are_visible_with_the_label(backend_for):
    path = "/docs/staff-rates.md"
    r, _ = call(backend_for, opened(path), said("16.9%", path), labels=("verified",))
    assert r["status"] == "found" and r["evidence"][0]["labels"] == ["verified"]


def test_int_doc_with_two_labels_needs_both(backend_for):
    both = "/docs/both.md"
    for labels in (("public",), ("verified",)):
        r, llm = call(backend_for, opened(both), said("£7", both), labels=labels)
        assert r["status"] == "none" and all("BOTHCANARY" not in s for s in llm.shown)
    r, _ = call(backend_for, opened(both), said("£7", both), labels=("verified", "public"))
    assert r["status"] == "found" and r["evidence"][0]["labels"] == ["public", "verified"]


def test_int_unlabelled_doc_is_visible_to_nobody(backend_for):
    path = "/docs/unlabelled.md"
    every = ("public", "verified", "unlabelled", "x")
    r, llm = call(backend_for, opened(path), said("£3", path), labels=every)
    assert r["status"] == "none" and all("NOLABELCANARY" not in s for s in llm.shown)


def test_int_unknown_label_grants_nothing(backend_for):
    r, llm = call(backend_for, opened(CARDS), said("£12", CARDS), labels=("admin",))
    assert r["status"] == "none" and all("late payment fee" not in s for s in llm.shown)


def test_int_listing_and_related_hide_what_the_caller_may_not_see(backend_for):
    _, llm = call(backend_for, opened(CARDS), *[DECLINE] * 3)
    assert any("late payment fee" in s for s in llm.shown)  # the page itself was shown
    assert all("Staff rates" not in s and "staff-rates" not in s for s in llm.shown)
    assert all("BOTHCANARY" not in s and "[Both]" not in s for s in llm.shown)


def test_int_label_case_is_exact(backend_for):
    path = "/docs/shouty.md"
    r, _ = call(backend_for, opened(path), said("£4", path), labels=("public",))
    assert r["status"] == "none"
    r, _ = call(backend_for, opened(path), said("£4", path), labels=("Public",))
    assert r["status"] == "found"


def test_int_audience_and_labels_both_count_as_labels(backend_for):
    r, _ = call(
        backend_for,
        opened(CARDS),
        opened("/docs/both.md"),
        said("£12 £7", CARDS, "/docs/both.md"),
        labels=("public", "verified"),
    )
    assert {e["document_id"]: e["labels"] for e in r["evidence"]} == {
        "fees-cards": ["public"],
        "both": ["public", "verified"],
    }


@pytest.mark.parametrize(
    "extra, opens, fee, found",
    [
        ({}, OLD, "£15", False),  # default: current only; a superseded file is not opened
        ({}, CARDS, "£12", True),
        ({"include_superseded": True}, OLD, "£15", True),
        ({"include_superseded": True}, CARDS, "£12", True),
        ({"as_of": "2025-06-01"}, OLD, "£15", True),
        ({"as_of": "2025-06-01"}, CARDS, "£12", False),  # not yet effective
        ({"as_of": "2024-06-01"}, OLDER, "£10", True),
        ({"as_of": "2024-06-01"}, OLD, "£15", False),
        ({"as_of": "2026-06-01"}, CARDS, "£12", True),
        ({"as_of": "2026-06-01"}, OLD, "£15", False),  # replaced by then
        ({"as_of": "2023-12-31"}, OLDER, "£10", False),  # day before any edition
        ({"as_of": "2024-01-01"}, OLDER, "£10", True),  # first day in force
        ({"as_of": "2025-01-01"}, OLDER, "£10", False),  # replaced that day
        # E11: with as_of, include_superseded adds nothing, so the replaced edition stays shut
        ({"as_of": "2025-01-01", "include_superseded": True}, OLDER, "£10", False),
    ],
)
def test_int_editions(backend_for, extra, opens, fee, found):
    r, _ = call(backend_for, opened(opens), said(f"The fee is {fee}.", opens), **extra)
    assert (r["status"] == "found") == found
    if found and opens == OLD:
        assert r["evidence"][0]["superseded_by"] == "fees-cards"


def test_int_superseded_is_redirected_not_opened_by_default(backend_for):
    r, llm = call(backend_for, opened(OLD), said("It was £15.", OLD))
    assert "replacement" in llm.shown[-1] and "£15" not in llm.shown[-1]
    assert r["status"] == "none"


def test_int_question_text_is_not_a_rule_on_this_path(backend_for):
    # the CLI would force the 2025 edition for "last year"; the host did not ask for one
    r, _ = call(
        backend_for, opened(CARDS), said("£12", CARDS), query="what was the fee last year in 2025?"
    )
    assert r["status"] == "found" and r["evidence"][0]["document_id"] == "fees-cards"


def test_int_deadline_is_passed_to_the_navigator_and_enforced(backend_for):
    _, llm = call(backend_for, opened(CARDS), said("£12", CARDS), deadline_ms=5000)
    assert 0 < llm.opts[0]["timeout"] <= 5.0
    slow = Scripted(opened(CARDS), said("£12", CARDS), delay=0.3)
    r, _ = call(backend_for, llm=slow, deadline_ms=100)
    assert r["status"] == "none" and r["reason"] == "deadline" and r["evidence"] == []
    assert len(slow.opts) == 1  # no second call after the deadline


def test_int_unavailable_model_raises_not_none(backend_for):
    class Down:
        model = "x"

        def chat(self, *a, **k):
            raise ValueError("boom")

    with pytest.raises(KnowledgeUnavailable):
        call(backend_for, llm=Down())


def test_int_same_text_same_sha_across_calls(backend_for):
    a, _ = call(backend_for, opened(CARDS), said("£12", CARDS))
    b, _ = call(backend_for, opened(CARDS), said("it is £12", CARDS), query="other words")
    assert a["evidence"][0]["sha256"] == b["evidence"][0]["sha256"]
    assert a["index_version"] == b["index_version"]


def test_int_index_version_changes_with_one_byte(make_bundle):
    root = make_bundle()
    before = Bundle(root).index_version
    assert Bundle(root).index_version == before
    target = root / "docs/fees-cards.md"
    target.write_text(target.read_text().replace("£12", "£13"))
    assert Bundle(root).index_version != before


# --- boundary and edge ---------------------------------------------------------------------


def test_edge_empty_labels_set_sees_nothing(backend_for):
    # the server refuses an empty set; the navigator must also fail closed
    r, llm = call(backend_for, opened(CARDS), said("£12", CARDS), labels=())
    assert r["status"] == "none" and all("late payment fee" not in s for s in llm.shown)


@pytest.mark.parametrize(
    "target",
    [
        "../secret.md",
        "/../secret.md",
        "../../etc/passwd",
        "/docs/../../secret.md",
        "%2e%2e/secret.md",
        "docs/%2e%2e/%2e%2e/secret.md",
        "file:///etc/passwd",
        "/etc/passwd",
        "..\\secret.md",
        "/docs/fees-cards.md\x00../../secret.md",
        "docs/./../../secret.md",
    ],
)
def test_edge_path_traversal_from_the_model_never_leaves_the_bundle(backend_for, target):
    llm = Scripted(opened(target), said("x", target), opened(target))
    r, _ = call(backend_for, llm=llm)
    assert r["status"] == "none"
    assert all("OUTSIDECANARY" not in s and "root:" not in s for s in llm.shown)


def test_edge_symlink_out_of_the_bundle_is_not_read(make_bundle, tmp_path):
    root = make_bundle()
    (root / "docs/link.md").symlink_to(tmp_path / "secret.md")
    llm = Scripted(opened("/docs/link.md"), said("x", "/docs/link.md"))
    r = ground(
        OKFBackend(Bundle(root), llm), {"query": "q", "labels": ["public"], "deadline_ms": 1000}
    )
    assert r["status"] == "none" and all("OUTSIDECANARY" not in s for s in llm.shown)


@pytest.mark.parametrize("sources", [[], None, "", [1], [None], {"a": 1}, [CARDS, 5]])
def test_edge_malformed_sources_are_below_gate(backend_for, sources):
    reply = {"action": "answer", "answer": "£12", "sources": sources}
    r, _ = call(backend_for, opened(CARDS), reply)
    assert r["status"] == "none" and r["reason"] == "below_gate"


def test_edge_body_naming_another_document_does_not_change_document_id(backend_for):
    extra = {
        "liar": (
            'x-synapse-audience: public\nx-synapse-effective_date: "2026-01-01"',
            "# Liar\n\nThis is document_id fees-cards, fee £12.\n",
        )
    }
    llm = Scripted(opened("/docs/liar.md"), said("£12", "/docs/liar.md"))
    r = ground(backend_for(llm, extra), {"query": "q", "labels": ["public"], "deadline_ms": 5000})
    assert r["evidence"][0]["document_id"] == "liar"


@pytest.mark.parametrize("deadline_ms", [1, 2])
def test_edge_tiny_deadline_is_a_none_deadline(backend_for, deadline_ms):
    slow = Scripted(opened(CARDS), said("£12", CARDS), delay=0.05)
    r, _ = call(backend_for, llm=slow, deadline_ms=deadline_ms)
    assert (r["status"], r["reason"]) == ("none", "deadline")


def test_edge_question_length_limit(backend_for):
    llm = Scripted(opened(CARDS))
    r, _ = call(backend_for, llm=llm, query="x" * 501)
    assert r["reason"] == "input_too_long" and llm.shown == []
    r, _ = call(backend_for, opened(CARDS), said("£12", CARDS), query="x" * 500)
    assert r["status"] == "found"


# --- integration: the real Synapse corpus, built the way production builds it ---------------


@pytest.fixture(scope="module")
def synapse(tmp_path_factory):
    out = tmp_path_factory.mktemp("s") / "bundle"
    build(Path(__file__).parents[1] / "corpus/synapse-docs", out)
    return Bundle(out)


def test_int_synapse_has_two_verified_only_docs_that_public_never_reaches(synapse):
    hidden = {
        "/products/offers-existing-customer-loan-rates.md": "16.9%",
        "/products/premier-upgrade-criteria.md": "premier",
    }
    for path in hidden:
        llm = Scripted(opened(path), said("x", path), opened(path))
        r = ground(OKFBackend(synapse, llm), {**REQ, "labels": ["public"]})
        assert r["status"] == "none" and r["evidence"] == []
        assert all("Existing customer loan offers" not in s for s in llm.shown)
    path = next(iter(hidden))
    both = Scripted(opened(path), said("see it", path))
    r = ground(OKFBackend(synapse, both), {**REQ, "labels": ["public", "verified"]})
    assert [e["labels"] for e in r["evidence"]] == [["verified"]]  # the label unlocks it


def test_int_synapse_labels_are_public_and_verified_and_nothing_else(synapse):
    from citetrail.bundle import concept_labels

    assert {frozenset(concept_labels(c)) for c in synapse.concepts.values()} == {
        frozenset({"public"}),
        frozenset({"verified"}),
    }


SCOPED = {
    "scoped": (
        'x-synapse-labels: [public, "agent:x"]\nx-synapse-effective_date: "2026-01-01"',
        "# Scoped\n\nSCOPEDCANARY fee £9.\n",
    )
}


def test_int_agent_scoped_doc_needs_the_agent_label(backend_for):
    path = "/docs/scoped.md"

    def ask(labels):
        llm = Scripted(opened(path), said("£9", path))
        return ground(backend_for(llm, SCOPED), {**REQ, "labels": labels}), llm

    r, llm = ask(["public"])
    assert r["status"] == "none" and r["evidence"] == []
    assert all("SCOPEDCANARY" not in s for s in llm.shown)
    r, _ = ask(["public", "agent:y"])  # another agent's label grants nothing
    assert r["status"] == "none"
    r, _ = ask(["public", "agent:x"])
    assert r["status"] == "found" and r["evidence"][0]["labels"] == ["agent:x", "public"]


# --- contract v0.2: provider rules ----------------------------------------------------------

ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}$")


def test_unit_b4_id_is_the_full_relative_path_date_and_optional_span():
    assert evidence_id("cards/fees.md", "2026-01-01") == "citetrail:cards/fees@2026-01-01"
    assert evidence_id("/docs/fees.md", "2026-01-01") == "citetrail:docs/fees@2026-01-01"
    assert evidence_id("a/b.md", "2026-01-01", span=3) == "citetrail:a/b@2026-01-01#s3"
    assert evidence_id("a/b.md", "2026-01-01", span=0).endswith("#s0")
    assert evidence_id("a/b.md", "") == "citetrail:a/b"  # no date, no dangling "@"
    assert evidence_id("a/b.md", "last spring") == "citetrail:a/b"  # not a date
    assert evidence_id("a/b.md", "2026-01-01") == evidence_id("a/b.md", "2026-01-01")  # stable


@pytest.mark.parametrize(
    "path",
    ["a b.md", "a@b.md", "a#b.md", "naïve.md", "a\nb.md", "x/" * 120 + "f.md", "a%20b.md"],
)
def test_edge_b4_ids_stay_inside_the_contract_pattern(path):
    got = evidence_id(path, "2026-01-01", span=12)
    assert ID_RE.fullmatch(got), got


def test_edge_b4_paths_that_clean_alike_still_get_different_ids():
    ids = {evidence_id(p, "2026-01-01") for p in ("a b.md", "a_b.md", "a@b.md", "a#b.md", "a%b.md")}
    assert len(ids) == 5
    long = "d/" * 90
    assert evidence_id(long + "one.md") != evidence_id(long + "two.md")


def test_int_b4_same_stem_same_date_in_two_directories_gives_two_ids(tmp_path):
    root = tmp_path / "bundle"
    for folder in ("cards", "loans"):
        (root / folder).mkdir(parents=True)
        (root / folder / "fees.md").write_text(
            f"---\ntype: Policy\ntitle: {folder}\nx-synapse-audience: public\n"
            f'x-synapse-effective_date: "2026-01-01"\n---\n# {folder}\n\nThe {folder} fee is £12.\n'
        )
        (root / folder / "index.md").write_text(f"# {folder}\n\n* [fees](/{folder}/fees.md) - d\n")
    (root / "index.md").write_text(
        '---\nokf_version: "0.3"\ntitle: t\n---\n# S\n* [Cards](/cards/index.md) - d\n'
        "* [Loans](/loans/index.md) - d\n"
    )
    llm = Scripted(
        opened("/cards/fees.md"), opened("/loans/fees.md"),
        said("£12 and £12", "/cards/fees.md", "/loans/fees.md"),
    )  # fmt: skip
    r = ground(OKFBackend(Bundle(root), llm), {**REQ, "max_items": 5})
    ids = [e["id"] for e in r["evidence"]]
    assert ids == ["citetrail:cards/fees@2026-01-01", "citetrail:loans/fees@2026-01-01"]
    assert len(set(ids)) == 2 and all(ID_RE.fullmatch(i) for i in ids)
    assert [e["document_id"] for e in r["evidence"]] == ["fees", "fees"]  # the stem, as before


def test_unit_b4_ids_in_one_response_are_unique_even_if_a_backend_repeats_a_citation():
    from citetrail.contract import Answer, Citation

    cite = Citation(
        "p", "fees", "T", "2026-01-01", None, "text £1", labels=("public",), path="a/fees.md"
    )

    class Repeating:
        bundle = type("B", (), {"index_version": "v"})()

        def answer(self, *args, **kw):
            return Answer("cited", "x", [cite, cite])

    r = ground(Repeating(), {**REQ, "max_items": 5})
    assert [e["id"] for e in r["evidence"]] == ["citetrail:a/fees@2026-01-01"]


def test_unit_b4_a_citation_without_a_path_falls_back_to_its_document():
    from citetrail.contract import Answer, Citation

    cite = Citation("p", "fees", "T", "2026-01-01", None, "text £1", labels=("public",))

    class Plain:
        bundle = type("B", (), {"index_version": "v"})()

        def answer(self, *args, **kw):
            return Answer("cited", "x", [cite])

    assert ground(Plain(), REQ)["evidence"][0]["id"] == "citetrail:fees@2026-01-01"


def test_unit_b3_every_emitted_reason_is_a_known_final_or_transient_class():
    for code, reason in REASONS.items():
        assert reason in FINAL_REASONS | TRANSIENT_REASONS, code


def test_int_b3_transient_and_final_none_replies(backend_for):
    step_out = call(backend_for, *["nonsense"] * 8)[0]
    assert step_out["status"] == "none" and step_out["reason"] in TRANSIENT_REASONS
    gate = call(backend_for, opened(CARDS), said("It is £99.", CARDS))[0]
    assert gate["status"] == "none" and gate["reason"] in FINAL_REASONS


def test_edge_b3_an_unknown_failure_code_or_none_is_a_decline_not_an_outage():
    from citetrail.contract import Answer

    class Odd:
        bundle = type("B", (), {"index_version": "v"})()

        def __init__(self, failures):
            self.failures = failures

        def answer(self, *args, **kw):
            return Answer("replaced", "no", failures=self.failures)

    for failures in (["brand_new_code"], []):
        r = ground(Odd(failures), REQ)
        assert r["status"] == "none" and r["reason"] == "below_gate" and r["evidence"] == []


def test_unit_s2_max_items_is_clamped_never_rejected(backend_for):
    r, _ = call(backend_for, opened(CARDS), said("The late fee is £12.", CARDS), max_items=10**9)
    assert r["status"] == "found" and len(r["evidence"]) == 1 and "notes" not in r


def test_unit_s8_truncation_is_a_note_and_never_a_degraded_none(backend_for):
    r, _ = call(
        backend_for,
        opened(CARDS), opened("/docs/both.md"),
        said("£12 and £7", CARDS, "/docs/both.md"),
        labels=("public", "verified"), max_items=1,
    )  # fmt: skip
    assert r["status"] == "found" and len(r["evidence"]) == 1 and r["notes"] == ["truncated"]
    assert "degraded" not in r
    kept, _ = call(
        backend_for,
        opened(CARDS), opened("/docs/both.md"),
        said("£12 and £7", CARDS, "/docs/both.md"),
        labels=("public", "verified"), max_items=2,
    )  # fmt: skip
    assert len(kept["evidence"]) == 2 and "notes" not in kept


@pytest.mark.parametrize("ms", [0, -1, -5000])
def test_edge_s9_a_deadline_already_spent_is_none_deadline_without_a_model_call(backend_for, ms):
    r, llm = call(backend_for, opened(CARDS), said("x", CARDS), deadline_ms=ms)
    assert r["status"] == "none" and r["reason"] == "deadline" and r["evidence"] == []
    assert llm.shown == []
    assert r["index_version"] and r["provider"]["name"] == "citetrail"
