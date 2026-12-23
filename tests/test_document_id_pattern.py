"""limits.document_id_pattern is published anchored, and it agrees with what the store accepts."""

import re

import pytest

from citetrail.capabilities import capabilities
from citetrail.ingest import Rejected
from ingest_support import body

IDS = ["a", "0", "fees-cards-2026", "a" * 100, "a" * 101, "A", "-a", "a b", "a_b", "a/b", "",
       "index", "log", "readme", "é", "a.b", "a-", "x" * 99 + "-"]  # fmt: skip


def test_the_published_pattern_is_anchored_as_in_the_contract(api):
    assert api.caps().json()["limits"]["document_id_pattern"] == "^[a-z0-9][a-z0-9-]{0,99}$"


@pytest.mark.parametrize("doc_id", IDS)
def test_the_store_accepts_an_id_exactly_when_the_pattern_and_reserved_ids_allow_it(store, doc_id):
    class Backend:  # capabilities() only reads the bundle
        bundle = store.bundle

    limits = capabilities(Backend(), 1, store)["limits"]  # type: ignore[arg-type]
    allowed = bool(re.search(limits["document_id_pattern"], doc_id)) and (
        doc_id not in limits["reserved_ids"]
    )
    try:
        store.put(doc_id, body())
        accepted = True
    except Rejected as err:
        assert (err.status, err.field) == (422, "id")
        accepted = False
    assert accepted == allowed
