"""Contract v0.4 tags: the PUT field (I2), capabilities (S3) and the /v1/ground topic filter (B1).

A tag is a topic, not access: a document matches a request when it has ANY requested tag. The
filter narrows before search, so an unknown tag is a plain none, never an error."""

import re
from datetime import date

import pytest

from citetrail import capabilities as caps_module
from citetrail.backend import OKFBackend
from citetrail.capabilities import capabilities
from citetrail.errors import Invalid
from citetrail.ground import ground
from citetrail.ground_request import validate
from citetrail.ingest import Store
from conftest import Scripted
from ingest_support import GROUND, body, reject
from retain_support import A, B, doc, put

DECLINE = {"action": "decline"}
P = frozenset({"public"})
# index_version of a store holding only put(store, A) with no tags, taken before tags existed
NO_TAGS_INDEX_VERSION = "c700be21bfd4bf3ebee4a40d5b3b9c11b8464ed49644bd03b07097c3c9997f23"


def backend(store, llm=None):
    return OKFBackend(store.bundle, llm or Scripted(DECLINE), mode="retrieve_first", k=5)


def shown(store, **kw) -> set[str]:
    llm = Scripted(DECLINE)
    backend(store, llm).answer("fee", labels=P, **kw)
    return set(re.findall(r"File /fees/([\w-]+)\.md", " ".join(llm.shown)))


def tagged(store, name, *tags, **kw):
    return store.put(name, doc(name, tags=list(tags), **kw))[0]


# -- the PUT field ----------------------------------------------------------------------------


def test_put_stores_tags_as_a_sorted_set_and_get_and_list_return_them(store):
    state = tagged(store, A, "loans", "cards", "loans")
    assert state["tags"] == ["cards", "loans"]
    assert store.get(A)["tags"] == ["cards", "loans"]
    assert store.list()[0][0]["tags"] == ["cards", "loans"]


def test_a_document_without_tags_reports_an_empty_list(store):
    assert put(store, A)["tags"] == []


@pytest.mark.parametrize(
    "tags",
    [
        "loans",
        [1],
        [None],
        ["a b"],
        ["a,b"],
        ["a\tb"],
        [""],
        ["t" * 65],
        [f"t{i}" for i in range(33)],
        {"a": 1},
    ],
)
def test_bad_tags_are_422_field_tags(store, tags):
    assert reject(store.put, A, body(tags=tags)) == (422, "invalid", "tags")


def test_the_bounds_are_accepted(store):
    edge = [*(f"t{i}" for i in range(31)), "z" * 64]
    assert tagged(store, A, *edge)["tags"] == sorted(edge)


def test_tags_are_hashed_and_empty_or_absent_tags_are_not(store):
    plain = put(store, A)["record_sha256"]
    assert store.put(A, doc(A, tags=[]))[1] == "noop"  # empty = absent (I2)
    assert tagged(store, B, "x")["record_sha256"] != plain
    assert store.put(B, doc(B, tags=["x", "x"]))[1] == "noop"  # a sorted set


def test_a_tag_change_at_the_same_revision_is_a_conflict(store):
    tagged(store, A, "x")
    assert reject(store.put, A, doc(A, tags=["y"])) == (409, "revision_conflict", None)
    state, result = store.put(A, doc(A, tags=["y"], revision=2))
    assert result == "applied" and state["tags"] == ["y"]


def test_tags_survive_a_restart(store, tmp_path):
    tagged(store, A, "loans")
    again = Store(tmp_path / "source", tmp_path / "bundle", wait=0.2)
    again.start()
    assert again.get(A)["tags"] == ["loans"]
    assert shown(again, tags=frozenset({"loans"})) == {A}
    assert capabilities(backend(again), 1, again)["tags"] == ["loans"]


def test_a_corpus_without_tags_keeps_its_index_version(store):
    put(store, A)
    assert store.bundle.index_version == NO_TAGS_INDEX_VERSION


def test_tags_change_the_index_version(store):
    tagged(store, A, "loans")
    assert store.bundle.index_version != NO_TAGS_INDEX_VERSION


# -- capabilities -----------------------------------------------------------------------------


def test_capabilities_declare_tags_and_list_those_in_the_corpus(store):
    tagged(store, A, "loans", "cards")
    tagged(store, B, "cards", "fees")
    caps = capabilities(backend(store), 1, store)
    assert caps["supports"]["tags"] is True
    assert caps["tags"] == ["cards", "fees", "loans"]


def test_capabilities_without_tags_in_the_corpus(store):
    put(store, A)
    caps = capabilities(backend(store), 1, store)
    assert caps["supports"]["tags"] is True and caps["tags"] == []


def test_the_capabilities_tag_list_is_bounded(store, monkeypatch):
    monkeypatch.setattr(caps_module, "MAX_CAPS_TAGS", 2)
    tagged(store, A, "d", "b", "c", "a")
    assert capabilities(backend(store), 1, store)["tags"] == ["a", "b"]


# -- the /v1/ground request -------------------------------------------------------------------


def test_the_request_accepts_tags_as_a_sorted_set():
    request = validate({**GROUND, "tags": ["b", "a", "b"]})
    assert request["tags"] == ["a", "b"]


@pytest.mark.parametrize("tags", ["loans", [1], [None], [["a"]], [f"t{i}" for i in range(33)]])
def test_a_bad_tags_field_is_invalid(tags):
    with pytest.raises(Invalid) as err:
        validate({**GROUND, "tags": tags})
    assert str(err.value) == "tags"


# -- the filter -------------------------------------------------------------------------------


def two(store):
    tagged(store, A, "loans")
    tagged(store, B, "cards")
    return store


def test_a_document_matches_when_it_has_any_requested_tag(store):
    two(store)
    assert shown(store, tags=frozenset({"loans"})) == {A}
    assert shown(store, tags=frozenset({"cards"})) == {B}
    assert shown(store, tags=frozenset({"loans", "cards", "nothing"})) == {A, B}


def test_no_tags_or_an_empty_set_narrows_nothing(store):
    two(store)
    assert shown(store) == {A, B} == shown(store, tags=frozenset())


def test_an_untagged_document_never_matches_a_tag_filter(store):
    two(store)
    put(store, "fees-c")
    assert shown(store, tags=frozenset({"loans", "cards"})) == {A, B}


def test_an_unknown_tag_is_none_and_the_model_is_never_asked(store):
    two(store)
    llm = Scripted(DECLINE)
    request = {**GROUND, "tags": ["nothing"], "labels": ["public"]}
    got = ground(OKFBackend(store.bundle, llm, mode="retrieve_first", k=5), request)
    assert got["status"] == "none" and got["evidence"] == [] and llm.shown == []


def test_tags_narrow_but_never_widen_the_labels(store):
    tagged(store, A, "loans", labels=("public", "verified"))
    assert shown(store, tags=frozenset({"loans"})) == set()


def test_tags_and_superseded_editions(store):
    tagged(store, A, "loans")
    store.put(B, doc(B, tags=["cards"], supersedes=[A], keep_superseded=True))
    assert shown(store, tags=frozenset({"loans"})) == set()  # A is old, B has other tags
    assert shown(store, tags=frozenset({"loans"}), include_superseded=True) == {A}
    assert shown(store, tags=frozenset({"cards"}), include_superseded=True) == {B}
    assert shown(store, tags=frozenset({"cards"})) == {B}


def test_tags_and_as_of(store):
    tagged(store, A, "loans")
    store.put(B, doc(B, tags=["loans"], supersedes=[A], keep_superseded=True))
    assert shown(store, tags=frozenset({"loans"}), as_of=date(2025, 6, 1)) == {A}
    assert shown(store, tags=frozenset({"loans"}), as_of=date(2026, 6, 1)) == {B}


def test_the_agent_mode_opens_only_matching_documents(store):
    two(store)
    llm = Scripted({"action": "open", "path": "/fees/fees-b.md"}, DECLINE)
    OKFBackend(store.bundle, llm, mode="agent").answer("fee", labels=P, tags=frozenset({"loans"}))
    assert "No such file" in " ".join(llm.shown)


# -- over HTTP --------------------------------------------------------------------------------


def test_http_put_ground_and_capabilities(api):
    assert api.put(doc=body(tags=["loans"])).status_code == 200
    got = api.call("GET", "/v1/documents/fees-cards-2026").json()
    assert got["tags"] == ["loans"]
    caps = api.caps().json()
    assert caps["supports"]["tags"] is True and caps["tags"] == ["loans"]
    assert api.ground(tags=["nothing"]).json()["status"] == "none"
    assert api.ground(tags=["loans"]).json()["status"] == "found"
    assert api.ground(tags=["nothing", "loans"]).json()["status"] == "found"
    assert api.ground(tags="loans").status_code == 422


def test_http_bad_tags_on_put(api):
    r = api.put(doc=body(tags=["a b"]))
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": "tags"}
