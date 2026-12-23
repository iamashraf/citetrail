"""Shared fixtures for the v0.4 retained-edition cases: documents A, B, C, a store, a server."""

from datetime import UTC, datetime, timedelta

import pytest

from citetrail.ingest import Rejected
from ingest_support import body, reject

A, B, C = "fees-a", "fees-b", "fees-c"
DATES = {A: "2025-01-01", B: "2026-01-01", C: "2026-12-01"}
TODAY = datetime.now(UTC).date()


def day(offset: int) -> str:
    return (TODAY + timedelta(days=offset)).isoformat()


def doc(name, *, text=None, labels=("public",), eff=None, revision=1, **kw):
    """One edition. The text names the id so a leak of it is easy to find."""
    marker = text or f"CANARY-{name} fee is {len(name)}."
    return body(
        f"# Fees {name}\n\n{marker}\n", revision, labels=list(labels),
        effective_date=eff or DATES.get(name, "2025-06-01"), **kw,
    )  # fmt: skip


def retain(name, *targets, **kw):
    return doc(name, supersedes=list(targets), keep_superseded=True, **kw)


def put(store, name, **kw):
    return store.put(name, doc(name, **kw))[0]


def put_retain(store, name, *targets, **kw):
    return store.put(name, retain(name, *targets, **kw))[0]


def failure(store, name, payload):
    """(status, error, field) of a PUT that must be refused."""
    return reject(store.put, name, payload)


def edition(store, name):
    return store.get(name)


@pytest.fixture
def ab(store):
    """E-03: A stored, then a retain PUT of B over it."""
    put(store, A)
    put_retain(store, B, A)
    return store


__all__ = ["A", "B", "C", "Rejected", "doc", "retain", "put", "put_retain", "failure", "day", "ab"]
