"""I8.7 to I8.7c: updated_since floors to the second and a stamp never goes back.

A fake clock stands in for the wall clock, so no case sleeps.
"""

from datetime import UTC, datetime, timedelta

import pytest

from citetrail import ingest_retain
from retain_support import A, B, put

T0 = datetime(2026, 6, 1, 12, 0, 0, 980_000, tzinfo=UTC)  # late in a second: the worst case


@pytest.fixture
def clock(monkeypatch):
    now = [T0]
    monkeypatch.setattr(ingest_retain, "_now", lambda: now[0])
    return now


def ids(store, since):
    return [d["id"] for d in store.list(since=since)[0]]


def test_i8_7_record_written_50ms_after_the_filter_is_listed(store, clock):
    since = clock[0]
    clock[0] += timedelta(milliseconds=50)  # crosses into the next second
    put(store, A)
    assert ids(store, since) == [A]


def test_i8_7b_equal_filters_give_equal_lists(store, clock):
    put(store, A)
    clock[0] += timedelta(seconds=3)
    put(store, B)
    since = clock[0] - timedelta(milliseconds=500)
    assert store.list(since=since) == store.list(since=since)
    assert ids(store, since) == [B]


def test_i8_7c_record_2s_older_than_the_filter_is_absent(store, clock):
    put(store, A)
    clock[0] += timedelta(seconds=2)
    assert ids(store, clock[0]) == []
    assert ids(store, clock[0] - timedelta(seconds=2)) == [A]  # floor never rounds up


def test_stamps_never_decrease_when_the_clock_goes_back(store, clock):
    clock[0] += timedelta(seconds=100)
    first = put(store, A)["updated_at"]
    clock[0] -= timedelta(seconds=60)  # wall clock steps back
    second = put(store, B)["updated_at"]
    withdrawn = store.withdraw(A)[0]["updated_at"]
    assert first <= second <= withdrawn
    assert ids(store, datetime.fromisoformat(first)) == [A, B]
