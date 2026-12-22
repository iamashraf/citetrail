"""Adapter unit tests: a stub provider client and stand-in Synapse types. No network."""

import hashlib
import sys

import pytest
from standins import THRESHOLD, Passage, SearchResult, types

from adapters.synapse import (
    DIM,
    MAX_QUERY_CHARS,
    CitetrailBackend,
    SearchUnavailable,
    audience,
    load,
    searchable,
    to_passage,
    unit_vector,
)
from hostkit.fakes import FakeProvider
from hostkit.results import ProviderRejected, ProviderUnavailable, Result

SECRET_QUERY = "my card 4929 1234 5678 9012 fee?"
ZERO_WIDTH, NBSP, LONE_SURROGATE = chr(0x200B), chr(0xA0), chr(0xD800)


def item(text="The fee is 2.75%.", labels=("public",), doc="fees-cards", **extra):
    return {
        "id": f"citetrail:{doc}@2026-01-01", "text": text, "labels": list(labels),
        "sha256": hashlib.sha256(text.encode()).hexdigest(), "document_id": doc,
        "title": "Card fees", "effective_date": "2026-01-01", "superseded_by": None, **extra,
    }  # fmt: skip


def found(*items, **kw):
    return Result("found", None, tuple(items or (item(),)), "v1", {"name": "p"}, **kw)


def none(reason="not_in_corpus"):
    return Result("none", reason, (), "v1", {"name": "p"})


class Stub:
    """Stands in for GroundClient: returns or raises what it is given, records each call."""

    def __init__(self, outcome=None, limits=None):
        self.outcome, self.calls = outcome or found(), []
        self.capabilities = {
            "index_version": "idx-1", "limits": limits or {"max_item_chars": 100},
        }  # fmt: skip

    def ground(self, query, labels, deadline_ms, **kw):
        self.calls.append((query, list(labels), deadline_ms, kw))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def backend(outcome=None, **kw):
    stub = Stub(outcome, kw.pop("limits", None))
    return CitetrailBackend(stub, types=types, **kw), stub


def test_module_imports_without_synapse():
    assert "synapse" not in sys.modules


# tier -> labels


def test_unverified_asks_for_public_only():
    b, stub = backend()
    b.search("fee?", "unverified")
    assert stub.calls[0][1] == ["public"]


def test_verified_asks_for_public_and_verified():
    b, stub = backend()
    b.search("fee?", "verified")
    assert stub.calls[0][1] == ["public", "verified"]


@pytest.mark.parametrize("tier", ["", "admin", "Verified", "UNVERIFIED", None, 1, "verified "])
def test_unknown_tier_makes_no_call_and_returns_nothing(tier):
    b, stub = backend()
    got = b.search("fee?", tier)
    assert stub.calls == [] and got.status == "not_in_context" and got.passages == []


def test_the_deadline_budget_is_passed_to_the_provider():
    b, stub = backend()
    b.search("fee?", "unverified")
    assert stub.calls[0][2] == 2000
    b2, stub2 = backend(deadline_ms=750)
    b2.search("fee?", "unverified")
    assert stub2.calls[0][2] == 750


def test_arguments_in_the_order_synapse_passes_them():
    b, _ = backend()
    got = b.search("fee?", "unverified", None, "shared", 3, "fused", None)
    assert got.status == "ok"


# found / none / unavailable


def test_found_maps_every_passage_field():
    b, _ = backend(found(item(effective_date="2026-02-03")))
    got = b.search("fee?", "unverified")
    ((p, score),) = got.passages
    assert got.status == "ok" and got.gate_score == score == 1.0
    assert isinstance(p, Passage) and isinstance(got, SearchResult)
    assert p.doc_id == "fees-cards" and p.document == "Card fees" and p.heading_path == "Card fees"
    assert p.audience == "public" and p.text == "The fee is 2.75%." and p.scope == "shared"
    assert p.effective_date == "2026-02-03" and p.superseded_by is None and p.tags == ()
    assert p.passage_id.startswith("citetrail:fees-cards@2026-01-01#")


@pytest.mark.parametrize("reason", ["not_in_corpus", "below_gate", "refused", "unanchored"])
def test_none_is_an_empty_result_so_the_refusal_gate_fires(reason):
    b, _ = backend(none(reason))
    got = b.search("fee?", "unverified")
    assert (got.status, got.passages, got.gate_score) == ("not_in_context", [], 0.0)


@pytest.mark.parametrize("reason", ["deadline", "step_limit"])
def test_a_transient_none_is_search_down_not_a_refusal(reason):
    b, _ = backend(none(reason))
    with pytest.raises(SearchUnavailable):
        b.search("fee?", "unverified")


@pytest.mark.parametrize(
    "error", [ProviderUnavailable("connect"), ProviderUnavailable("labels"), ProviderRejected(401)]
)
def test_provider_failure_raises_and_never_echoes_the_query(error):
    b, _ = backend(error)
    with pytest.raises(SearchUnavailable) as err:
        b.search(SECRET_QUERY, "unverified")
    assert "4929" not in str(err.value) and "fee" not in str(err.value)


def test_unavailable_does_not_clear_what_was_last_seen():
    b, stub = backend()
    b.search("fee?", "unverified")
    stub.outcome = ProviderUnavailable("connect")
    with pytest.raises(SearchUnavailable):
        b.search("fee?", "unverified")
    assert len(b.passages) == 1


# audience and ids


@pytest.mark.parametrize(
    ("labels", "want"),
    [(["public"], "public"), (["verified"], "verified"), (["public", "verified"], "verified"),
     (["staff"], "verified"), ([], "verified")],
)  # fmt: skip
def test_audience_is_public_only_for_exactly_public(labels, want):
    assert audience(labels) == want


def test_passage_id_is_stable_for_the_same_text_and_changes_with_it():
    one = to_passage(item(), Passage).passage_id
    assert one == to_passage(item(), Passage).passage_id
    assert one != to_passage(item(text="The fee is 9.99%."), Passage).passage_id
    assert one != to_passage(item(doc="fees-cards-2025"), Passage).passage_id


def test_doc_id_is_the_file_stem():
    assert to_passage(item(doc="/fees/fees-cards.md"), Passage).doc_id == "fees-cards"
    assert to_passage(item(doc="fees-cards"), Passage).doc_id == "fees-cards"
    assert to_passage(item(doc="a.v2"), Passage).doc_id == "a.v2"


def test_missing_title_falls_back_to_the_stem():
    e = item()
    del e["title"]
    p = to_passage(e, Passage)
    assert p.document == "fees-cards" and p.heading_path == ""


# gate score


def test_found_clears_synapse_gate_and_is_not_low_confidence():
    b, _ = backend()
    assert b.search("fee?", "unverified").gate_score >= THRESHOLD + 0.05


@pytest.mark.parametrize("flag", ["low_confidence", "degraded"])
def test_thin_answers_sit_at_the_gate_so_synapse_offers_a_human(flag):
    b, _ = backend(found(**{flag: True}))
    got = b.search("fee?", "unverified")
    assert got.status == "ok" and got.gate_score == THRESHOLD < THRESHOLD + 0.05


def test_min_score_above_the_score_refuses():
    b, _ = backend(found(low_confidence=True))
    assert b.search("fee?", "unverified", min_score=0.9).status == "not_in_context"
    b2, _ = backend()
    assert b2.search("fee?", "unverified", min_score=0.9).status == "ok"


# top_k and tags


def test_top_k_slices_and_zero_returns_nothing():
    two = found(item(doc="a"), item(doc="b"))
    b, _ = backend(two)
    assert len(b.search("q", "unverified", top_k=1).passages) == 1
    assert len(b.search("q", "unverified", top_k=5).passages) == 2
    assert b.search("q", "unverified", top_k=0).status == "not_in_context"


def test_tag_filter_keeps_only_tagged_evidence():
    b, stub = backend(found(item(doc="a", tags=["fees"]), item(doc="b")))
    got = b.search("q", "unverified", ("fees", "cards"))
    assert [p.doc_id for p, _ in got.passages] == ["a"]
    assert stub.calls[0][3]["tags"] == ["fees", "cards"]
    assert b.search("q", "unverified", "fees").status == "ok"


def test_a_tagged_search_with_no_tagged_evidence_is_a_refusal():
    b, _ = backend()
    got = b.search("q", "unverified", "fees")
    assert got.status == "not_in_context" and got.passages == [] and b.passages == []


# queries that never reach the provider


@pytest.mark.parametrize(
    "query", ["", "   ", "\n\t", ZERO_WIDTH, ZERO_WIDTH + " " + NBSP, LONE_SURROGATE]
)
def test_blank_or_unsendable_queries_make_no_call(query):
    b, stub = backend()
    assert b.search(query, "unverified").status == "not_in_context" and stub.calls == []


def test_query_length_limit_is_inclusive_and_never_truncated():
    b, stub = backend(limits={"max_query_chars": 20, "max_item_chars": 9})
    assert b.search("x" * 20, "unverified").status == "ok"
    assert b.search("x" * 21, "unverified").status == "not_in_context"
    assert [c[0] for c in stub.calls] == ["x" * 20]


def test_default_limit_is_the_providers_500_when_capabilities_name_none():
    b, stub = backend(limits={"max_item_chars": 9})
    b.search("x" * MAX_QUERY_CHARS, "unverified")
    b.search("x" * (MAX_QUERY_CHARS + 1), "unverified")
    assert len(stub.calls) == 1


def test_searchable_rejects_non_strings():
    assert not searchable(None, 10) and not searchable(b"fee", 10) and searchable("fee", 10)


# passages, version, len


def test_version_is_the_providers_index_version_and_follows_it():
    b, stub = backend()
    assert b.version == "idx-1"
    b.search("fee?", "unverified")
    assert b.version == "v1"
    stub.outcome = Result("none", "not_in_corpus", (), "v2", {"name": "p"})
    b.search("fee?", "unverified")
    assert b.version == "v2" and b.passages == []


def test_passages_are_the_last_evidence_seen_and_a_copy():
    b, _ = backend()
    assert b.passages == []
    b.search("fee?", "unverified")
    seen = b.passages
    seen.clear()
    assert len(b.passages) == 1


def test_len_is_nonzero_while_the_provider_has_documents_and_zero_when_it_has_none():
    b, _ = backend()
    assert len(b) == 1
    empty, _ = backend(limits={"max_item_chars": 0})
    assert len(empty) == 0


# without


def test_without_returns_a_filtered_view_and_leaves_the_original():
    two = found(item(doc="a"), item(doc="b"))
    b, _ = backend(two)
    view = b.without("a")
    assert [p.doc_id for p, _ in view.search("q", "unverified").passages] == ["b"]
    assert [p.doc_id for p, _ in b.search("q", "unverified").passages] == ["a", "b"]


def test_without_the_only_document_is_a_refusal_and_chains():
    b, _ = backend()
    assert b.without("fees-cards").search("q", "unverified").status == "not_in_context"
    assert b.without("zzz").search("q", "unverified").status == "ok"
    assert b.without("x").without("fees-cards").search("q", "unverified").passages == []


# embed_query


def test_unit_vector_has_norm_one_and_the_declared_size():
    for q in ["fee?", "", "x" * 10_000, "日本語 💳"]:
        v = unit_vector(q)
        assert len(v) == DIM and abs(sum(x * x for x in v) - 1) < 1e-12


def test_unit_vector_is_deterministic_and_ignores_case_space_and_width():
    assert unit_vector("What is the FEE?") == unit_vector("  what is   the fee? ")
    assert unit_vector("ＦＥＥ") == unit_vector("fee")


def test_different_questions_are_far_apart_so_the_cache_cannot_confuse_them():
    qs = [f"what is the fee for item {i}?" for i in range(60)]
    vs = [unit_vector(q) for q in qs]
    worst = max(
        sum(a * b for a, b in zip(vs[i], vs[j], strict=True))
        for i in range(len(vs)) for j in range(i)
    )  # fmt: skip
    assert worst < 0.6  # Synapse's lowest cache similarity is 0.9


def test_embed_query_is_a_float64_numpy_unit_vector():
    np = pytest.importorskip("numpy")
    v = backend()[0].embed_query("fee?")
    assert v.dtype == np.float64 and abs(float(v @ v) - 1) < 1e-12
    assert (v == backend()[0].embed_query("fee?")).all()


# load()


def test_load_needs_url_and_token(monkeypatch):
    monkeypatch.delenv("CITETRAIL_URL", raising=False)
    monkeypatch.setenv("CITETRAIL_TOKEN", "t")
    with pytest.raises(RuntimeError, match="CITETRAIL_URL"):
        load()
    monkeypatch.setenv("CITETRAIL_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("CITETRAIL_TOKEN", "")
    with pytest.raises(RuntimeError):
        load()


def test_load_returns_the_triple_synapse_expects(monkeypatch):
    with FakeProvider() as fake:
        monkeypatch.setenv("CITETRAIL_URL", fake.url)
        monkeypatch.setenv("CITETRAIL_TOKEN", fake.token)
        be, count, rebuild = load()
    assert rebuild is None and count("a b  c") == 3 and count("") == 0
    assert isinstance(be, CitetrailBackend)


def test_load_fails_closed_without_leaking_the_token(monkeypatch):
    monkeypatch.setenv("CITETRAIL_URL", "http://127.0.0.1:1")  # nothing listens
    monkeypatch.setenv("CITETRAIL_TOKEN", "sekrit-token-value")
    with pytest.raises(RuntimeError) as err:
        load()
    assert "sekrit" not in str(err.value)


def test_load_refuses_another_contract_major(monkeypatch):
    with FakeProvider(contract="9.0") as fake:
        monkeypatch.setenv("CITETRAIL_URL", fake.url)
        monkeypatch.setenv("CITETRAIL_TOKEN", fake.token)
        with pytest.raises(RuntimeError):
            load()


# the real client against the fault-injecting provider: hostkit's checks reach the adapter


@pytest.fixture
def fake_backend():
    from hostkit.client import GroundClient

    with FakeProvider() as fake:
        yield fake, CitetrailBackend(GroundClient(fake.url, fake.token, 2), types=types)


def test_a_verified_document_never_reaches_an_unverified_caller(fake_backend):
    fake, b = fake_backend
    fake.mode = "wrong_label"  # a provider that ignores the labels it was sent
    with pytest.raises(SearchUnavailable):
        b.search("q", "unverified")
    assert b.passages == []


@pytest.mark.parametrize(
    "mode",
    ["unlabelled", "sha_mismatch", "malformed", "5xx", "429", "oversize", "found_no_evidence"],
)
def test_provider_faults_are_search_down_not_passages(fake_backend, mode):
    fake, b = fake_backend
    fake.mode = mode
    with pytest.raises(SearchUnavailable):
        b.search("q", "unverified")


@pytest.mark.parametrize("mode", ["reject_401", "reject_422"])
def test_provider_rejection_is_search_down(fake_backend, mode):
    fake, b = fake_backend
    fake.mode = mode
    with pytest.raises(SearchUnavailable, match="rejected"):
        b.search("q", "unverified")


def test_fake_provider_found_and_none_round_trip(fake_backend):
    fake, b = fake_backend
    assert b.search("q", "verified").passages[0][0].text == fake.text
    fake.mode = "none"
    assert b.search("q", "verified").status == "not_in_context"
    assert fake.requests[0]["labels"] == ["public", "verified"]


# top_k as max_items, and the deadline


def limits(max_items):
    return {"max_item_chars": 100, "max_items": max_items}


@pytest.mark.parametrize(
    ("top_k", "sent"), [(1, 1), (2, 2), (3, 3), (99, 3), (10**9, 3), (0, 1), (-5, 1)]
)
def test_top_k_is_sent_as_max_items_clamped_to_the_providers_limit(top_k, sent):
    b, stub = backend(limits=limits(3))
    b.search("q", "unverified", top_k=top_k)
    assert stub.calls[0][3]["max_items"] == sent


def test_absent_top_k_asks_for_synapses_default_of_three():
    b, stub = backend(limits=limits(5))
    b.search("q", "unverified")
    assert stub.calls[0][3]["max_items"] == 3


def test_a_boolean_top_k_is_not_taken_for_an_integer():
    b, stub = backend(limits=limits(5))
    b.search("q", "unverified", top_k=True)
    assert stub.calls[0][3]["max_items"] is None


def test_no_declared_limit_sends_no_max_items():
    b, stub = backend()  # limits without max_items
    b.search("q", "unverified", top_k=4)
    assert stub.calls[0][3]["max_items"] is None


@pytest.mark.parametrize("declared", [0, -1, True, "3", None])
def test_a_nonsense_declared_limit_is_ignored_not_trusted(declared):
    b, stub = backend(limits=limits(declared))
    b.search("q", "unverified", top_k=4)
    assert stub.calls[0][3]["max_items"] is None


def test_a_deadline_from_synapse_is_used_else_the_fixed_two_seconds():
    b, stub = backend()
    b.search("q", "unverified", deadline_ms=750)
    b.search("q", "unverified")
    assert [c[2] for c in stub.calls] == [750, 2000]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "9", None])
def test_a_bad_deadline_falls_back_to_the_fixed_two_seconds(bad):
    b, stub = backend()
    b.search("q", "unverified", deadline_ms=bad)
    assert stub.calls[0][2] == 2000
