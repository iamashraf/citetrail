"""A full disk at any step never loses a document: the rename is the commit point."""

import errno
import os

import pytest

from citetrail import bundle as okf
from citetrail import generations
from citetrail.ingest import Store
from ingest_support import body


def full(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


def concepts_match_manifest(fresh: Store) -> bool:
    """Every live document is served, and nothing else is."""
    live = {f"fees/{i['id']}.md" for i in fresh.list()[0] if i["state"] == "indexed"}
    return set(fresh.bundle.concepts) == live


STEPS = {
    "write_file": (generations, "write_file"),
    "fsync_dir": (generations, "fsync_dir"),
    "symlink": (os, "symlink"),
    "replace": (os, "replace"),
    "prepare": (okf, "prepare"),
    "publish": (okf, "publish"),
}


@pytest.mark.parametrize("step", STEPS)
def test_a_full_disk_at_one_step_loses_nothing(store, monkeypatch, step):
    store.put("fees-a", body("# A\n\nfee a\n"))
    owner, name = STEPS[step]
    monkeypatch.setattr(owner, name, full)
    with pytest.raises(OSError):
        store.put("fees-b", body("# B\n\nfee b\n"))
    monkeypatch.undo()
    fresh = Store(store.source, store.out)
    fresh.start()  # what a restart does
    assert fresh.get("fees-a")["state"] == "indexed" and "fees/fees-a.md" in fresh.bundle.concepts
    assert concepts_match_manifest(fresh)
    assert fresh.put("fees-b", body("# B\n\nfee b\n"))[1] in ("applied", "noop")  # the retry
    assert set(fresh.bundle.concepts) == {"fees/fees-a.md", "fees/fees-b.md"}


@pytest.mark.parametrize("op", ["put", "delete"])
def test_publish_fails_and_the_rollback_fails_too(store, monkeypatch, op):
    """After the commit, publish and the rollback both hit ENOSPC: the live server must serve
    what the manifest says, before any restart, and a retry is a noop."""
    store.put("fees-a", body("# A\n\nfee a\n"))
    new = body("# B\n\nfee b\n")
    call = (lambda: store.put("fees-b", new)) if op == "put" else (lambda: store.withdraw("fees-a"))

    def publish_then_no_more_links(*a, **k):
        monkeypatch.setattr(os, "symlink", full)
        full()

    monkeypatch.setattr(okf, "publish", publish_then_no_more_links)
    with pytest.raises(OSError):
        call()
    monkeypatch.undo()  # the disk has room again
    assert store.source.is_dir()  # not dangling: source still names a real generation
    assert concepts_match_manifest(store)  # served now == manifest, no restart yet
    assert call()[1] == "noop"
    assert concepts_match_manifest(store)
    want = {"fees/fees-a.md", "fees/fees-b.md"} if op == "put" else set()
    assert set(store.bundle.concepts) == want
    fresh = Store(store.source, store.out)
    fresh.start()
    assert set(fresh.bundle.concepts) == want and concepts_match_manifest(fresh)


def test_start_recovers_a_dangling_source_from_the_newest_generation(store):
    store.put("fees-a", body("# A\n\nfee a\n"))
    live = store.source.resolve()
    store.source.unlink()  # a dangling or missing source: what a lost link looks like
    fresh = Store(store.source, store.out)
    fresh.start()
    assert store.source.resolve() == live and "fees/fees-a.md" in fresh.bundle.concepts


def test_a_dangling_source_stops_a_write_instead_of_dropping_every_document(store):
    store.put("fees-a", body("# A\n\nfee a\n"))
    live = store.source.resolve()
    store.source.unlink()
    store.source.symlink_to("nowhere")
    with pytest.raises(OSError):
        store.put("fees-b", body("# B\n\nfee b\n"))
    assert live.is_dir()


def test_a_kill_inside_the_first_migration_of_a_plain_dir_keeps_it(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    (src / "fees-seed.md").write_text(
        "---\naudience: public\neffective_date: 2026-01-01\n---\n# Seed\n\nA seed paragraph.\n"
    )
    gen = tmp_path / "source.g-aaaa"
    os.replace(src, gen)  # the crash: moved, never linked
    s = Store(src, tmp_path / "bundle")
    s.start()
    assert "fees/fees-seed.md" in s.bundle.concepts and src.resolve() == gen.resolve()


def test_sweep_removes_a_link_left_by_a_kill_inside_point(store):
    store.put("fees-a", body("# A\n\nfee a\n"))
    link = store.out.parent / f"{store.out.name}.link-dead"
    link.symlink_to(os.readlink(store.out))  # to a version dir: is_dir() is true through it
    okf.sweep(store.out)
    assert not link.is_symlink() and store.out.resolve().is_dir()
