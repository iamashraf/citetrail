"""Rev 8 review r2 minors: late PUT after a failed commit, a lost outer ledger, ledger parse cost,
text that comes back while serving, a leftover tmp file's mode."""

import json
import os
import stat

import pytest
from test_v08_purge_kill import retry, seeded

from citetrail import purge_ledger as ledger
from citetrail.generations import Generations, write_file
from citetrail.ingest import Store
from ingest_support import reject
from purge_support import V1, V3, ZEROS, mark, purge_body, rb


def fail_commit(monkeypatch) -> None:
    def boom(self, gen):
        raise OSError("disk")

    monkeypatch.setattr(Generations, "commit", boom)


def test_r1_a_put_after_a_failed_purge_commit_is_refused(tmp_path, monkeypatch):
    store = seeded(tmp_path)
    sha = store.get(V1)["record_sha256"]
    fail_commit(monkeypatch)
    with pytest.raises(OSError):
        retry(store, sha)
    with pytest.raises(OSError):  # an id nobody ever wrote
        store.purger.purge("late-doc", ledger.parse(purge_body("pr-7f3a9c02", ZEROS)))
    monkeypatch.undo()
    assert reject(store.put, V1, rb(V1)) == (409, "purged", None)
    assert reject(store.put, "late-doc", rb(V1)) == (409, "purged", None)
    assert reject(store.put, V1, rb(V1), True) == (409, "purged", None)  # dry run too


def test_r2_start_rewrites_a_missing_outer_ledger(tmp_path):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    outer = ledger.outer_path(store.source)
    want = json.loads(outer.read_bytes())
    outer.unlink()
    Store(tmp_path / "source", tmp_path / "bundle").start()
    assert json.loads(outer.read_bytes()) == want
    assert stat.S_IMODE(outer.stat().st_mode) == 0o600


def test_r3_the_ledger_is_parsed_once_until_it_changes(tmp_path, monkeypatch):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    ledger.load(store.source)
    parses = []
    real = ledger._row
    monkeypatch.setattr(ledger, "_row", lambda r: parses.append(1) or real(r))
    for _ in range(5):
        assert store.purger.gone(V3) is None
        assert store.purger.gone(V1) is not None
    assert parses == []
    store.purger.purge(V3, ledger.parse(purge_body("pr-7f3a9c03", ZEROS)))
    assert V3 in ledger.load(store.source) and parses  # a write is seen


def test_r5_text_that_comes_back_while_serving_is_seen(tmp_path):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    assert store.purger.gone(V1)["stores"]["text"] == "erased"
    (store.source.resolve() / "runbook-v1.md").write_text(mark(V1))
    assert store.purger.gone(V1)["stores"]["text"] == "hidden"


def test_r6_an_unrouted_id_is_unknown_and_takes_zeros(tmp_path):
    store = seeded(tmp_path)
    store.put(V3, rb(V3))
    sha = store.get(V3)["record_sha256"]
    store.withdraw(V3, "unrouted")
    req = ledger.parse(purge_body(sha=sha))
    assert reject(store.purger.purge, V3, req) == (409, "sha_mismatch", "expected_record_sha256")
    assert store.purger.purge(V3, ledger.parse(purge_body(sha=ZEROS)))[1] is True


def test_r7_a_leftover_tmp_file_does_not_loosen_the_mode(tmp_path):
    tmp = tmp_path / "x.tmp"
    tmp.write_bytes(b"old")
    os.chmod(tmp, 0o644)
    write_file(tmp, b"new", 0o600)
    assert stat.S_IMODE(tmp.stat().st_mode) == 0o600 and tmp.read_bytes() == b"new"
