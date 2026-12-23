"""Rev 8 review fixes: a whole-source restore, the tombstone bound, dry runs, modes, id checks."""

import shutil
import stat

import pytest
from test_v08_purge_kill import retry, seeded

from citetrail import ingest_purge
from citetrail import purge_ledger as ledger
from citetrail.ingest import Store
from ingest_support import reject
from purge_support import V1, ZEROS, mark, purge_body, traces


def restart(root) -> Store:
    store = Store(root / "source", root / "bundle")
    store.start()
    return store


def restore_whole(root, backup, in_place: bool) -> None:
    """The operator puts the backed up source dir back (the ledger file beside it stays)."""
    live = root / "source"
    if in_place:  # rsync style: write over the live generation
        shutil.copytree(backup, live.resolve(), dirs_exist_ok=True)
        for extra in set(live.resolve().glob("*")) - set(backup.glob("*")):
            if extra.name != "manifest.json":
                extra.unlink()
        return
    live.unlink()
    for gen in root.glob("source.g-*"):
        shutil.rmtree(gen)
    shutil.copytree(backup, root / f"source.g-{'c' * 32}")
    (root / "source").symlink_to(f"source.g-{'c' * 32}")


@pytest.mark.parametrize("in_place", [False, True])
def test_p46_a_restore_of_the_whole_source_dir_cannot_lose_a_purge(tmp_path, in_place):
    store = seeded(tmp_path)
    sha = store.get(V1)["record_sha256"]
    backup = tmp_path.parent / f"backup-{in_place}"
    shutil.copytree(store.source.resolve(), backup)  # taken before the purge
    retry(store, sha)
    assert traces(tmp_path, mark(V1)) == []
    restore_whole(tmp_path, backup, in_place)
    again = restart(tmp_path)
    assert again.get(V1)["purged"] is True
    assert "products/runbook-v1.md" not in again.bundle.concepts
    assert traces(tmp_path, mark(V1)) == []


def test_p47_the_outer_ledger_is_private_and_a_corrupt_one_stops_start(tmp_path):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    outer = ledger.outer_path(store.source)
    assert stat.S_IMODE(outer.stat().st_mode) == 0o600
    assert stat.S_IMODE((store.source / ledger.LEDGER).stat().st_mode) == 0o600  # m4
    assert stat.S_IMODE((store.source / "manifest.json").stat().st_mode) == 0o600
    outer.write_bytes(b"{")
    with pytest.raises(ValueError, match="purge-ledger.json"):
        restart(tmp_path)


def test_p48_a_row_written_before_a_commit_that_never_landed_is_finished_at_start(tmp_path):
    store = seeded(tmp_path)
    sha = store.get(V1)["record_sha256"]
    rows = {
        V1: ledger.new_row(
            {}, V1, ledger.parse(purge_body(sha=sha)), "superseded", "2026-01-01T00:00:00+00:00"
        )
    }
    rows[V1]["index_version"] = "a" * 64
    ledger.save_outer(store.source, rows)  # the kill came between the sync and the commit
    again = restart(tmp_path)
    assert again.get(V1)["purged"] is True and traces(tmp_path, mark(V1)) == []


def test_p49_the_tombstones_are_bounded_before_anything_is_staged(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_purge, "MAX_TOMBSTONES", 2)
    store = seeded(tmp_path)
    for n in range(2):
        req = ledger.parse(purge_body(f"pr-0000000{n}", ZEROS))
        store.purger.purge(f"gone-{n}", req)
    before = store.source.resolve()
    req = ledger.parse(purge_body("pr-00000009", ZEROS))
    assert reject(store.purger.purge, "gone-9", req) == (413, "too_large", "documents")
    assert store.source.resolve() == before


def test_p50_a_dry_run_on_a_purged_id_changes_nothing(tmp_path):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    root = tmp_path
    (root / f"source.g-{'d' * 32}").mkdir()  # what a dry run must not clean up
    before = sorted(p.name for p in root.iterdir())
    dry = store.purger.purge(V1, ledger.parse(purge_body("pr-00000002", ZEROS, dry_run=True)))
    assert dry[1] is False and sorted(p.name for p in root.iterdir()) == before


def test_p51_an_unknown_id_needs_the_zero_hash(tmp_path):
    store = seeded(tmp_path)
    req = ledger.parse(purge_body(sha="f" * 64))
    assert reject(store.purger.purge, "never-seen", req) == (
        409,
        "sha_mismatch",
        "expected_record_sha256",
    )
    assert store.get("never-seen") is None
    assert store.purger.purge("never-seen", ledger.parse(purge_body(sha=ZEROS)))[1] is True


def test_p52_a_purged_receipt_does_not_search_the_disk_twice(tmp_path, monkeypatch):
    store = seeded(tmp_path)
    receipt, _ = retry(store, store.get(V1)["record_sha256"])
    assert receipt["stores"]["text"] == "erased"
    monkeypatch.setattr(store.purger, "counts", lambda _id: pytest.fail("searched again"))
    assert store.purger.gone(V1)["stores"]["text"] == "erased"
