"""A write is one commit: a kill or a failure at any step leaves one coherent state."""

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from citetrail import bundle as okf
from citetrail import ingest
from citetrail.bundle import Bundle
from citetrail.generations import bundle_lock
from citetrail.ingest import Rejected, Store
from ingest_support import body, put_body, reject

HERE = Path(__file__).parent
OLD, NEW = "fees/fees-old.md", "fees/fees-new.md"
NEW_TEXT = "# New fees\n\nThe late payment fee is £12.\n"
KILL = HERE / "ingest_kill.py"


def gens(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("source.g-*"))


def versions(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("bundle.*") if len(p.suffix) == 65)


@pytest.mark.parametrize(
    "point,served",
    [("after_stage", OLD), ("after_prepare", OLD), ("after_commit", NEW), ("after_publish", NEW)],
)
def test_a_hard_kill_at_any_step_serves_exactly_one_edition(tmp_path, point, served):
    seed = Store(tmp_path / "source", tmp_path / "bundle")
    seed.start()
    seed.put("fees-old", body("# Old fees\n\nThe late payment fee was £15.\n"))
    run = subprocess.run(
        [sys.executable, str(KILL), str(tmp_path), point], capture_output=True,
        text=True,
        timeout=60,
    )  # fmt: skip
    assert run.returncode == 9, run.stderr

    fresh = Store(tmp_path / "source", tmp_path / "bundle")
    fresh.start()  # what a restarted server does before its first request
    assert set(fresh.bundle.concepts) == {served}
    old, new = fresh.get("fees-old"), fresh.get("fees-new")
    if served == OLD:
        assert old["state"] == "indexed" and new is None
    else:
        assert old["state"] == "withdrawn" and new["state"] == "indexed"
    assert len(gens(tmp_path)) == 1 and len(versions(tmp_path)) == 1  # nothing left behind
    assert not list(tmp_path.glob("*.tmp-*")) and not list(tmp_path.glob("*.link-*"))
    if served == OLD:  # the host's retry applies the whole edition
        assert fresh.put("fees-new", body(NEW_TEXT, supersedes=["fees-old"]))[1] == "applied"
    else:  # and here it is a no-op
        assert fresh.put("fees-new", body(NEW_TEXT, supersedes=["fees-old"]))[1] == "noop"
    assert set(fresh.bundle.concepts) == {NEW} and fresh.get("fees-old")["state"] == "withdrawn"
    assert "late payment fee was" not in "".join(
        p.read_text() for p in tmp_path.rglob("*.md")
    )  # the withdrawn text is gone from every directory


@pytest.mark.parametrize("fail", ["prepare", "publish"])
def test_a_failure_keeps_the_old_generation_and_the_old_bundle(store, monkeypatch, fail):
    store.put("fees-a", body())
    root, before = store.source.parent, store.bundle.index_version
    first = store.source.resolve()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(okf, fail, boom)
    with pytest.raises(OSError, match="disk full"):
        store.put("fees-b", body("# B\n\nb\n"))
    monkeypatch.undo()
    assert store.source.resolve() == first and gens(root) == [first.name]
    assert store.get("fees-b") is None and not (store.source / "fees-b.md").exists()
    assert Bundle(store.out).index_version == store.bundle.index_version == before
    assert versions(root) == [f"bundle.{before}"]
    assert store.put("fees-b", body("# B\n\nb\n"))[1] == "applied"


def test_dry_run_stores_nothing_and_leaves_no_directory(store):
    before = sorted(p.name for p in store.out.parent.iterdir())
    state, result = store.put("fees-a", body(), dry_run=True)
    assert result == "valid" and state["record_sha256"]
    assert sorted(p.name for p in store.out.parent.iterdir()) == before
    assert store.get("fees-a") is None


def test_dry_run_runs_the_build_and_load_check(store, monkeypatch):
    def refuses(*a, **k):
        raise ValueError("the build refuses this")

    monkeypatch.setattr(okf, "prepare", refuses)
    assert reject(store.put, "fees-a", body(), True) == (422, "invalid", "text")
    assert reject(store.put, "fees-a", body()) == (422, "invalid", "text")


def test_a_plain_source_dir_becomes_the_first_generation(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    seed = "---\naudience: public\neffective_date: 2026-01-01\n---\n# Seed\n\nA seed paragraph.\n"
    (src / "fees-seed.md").write_text(seed)
    (tmp_path / "source.g-stray").mkdir()  # what a write that never committed leaves
    (tmp_path / "source.link-stray").symlink_to("nowhere")
    s = Store(src, tmp_path / "bundle")
    s.start()
    assert src.is_symlink() and "fees/fees-seed.md" in s.bundle.concepts
    assert len(gens(tmp_path)) == 1 and not list(tmp_path.glob("*.link-*"))
    assert s.put("fees-a", body())[1] == "applied" and (src / "fees-seed.md").exists()


def test_restart_serves_what_the_manifest_says(store):
    store.put("fees-a", body())
    store.withdraw("fees-a")
    store.put("fees-b", body())
    fresh = Store(store.source, store.out)
    assert fresh.start().index_version == store.bundle.index_version


def test_two_threads_putting_the_same_id_apply_once(store):
    results = []

    def go():
        try:
            results.append(store.put("fees-a", body())[1])
        except Rejected as err:
            results.append(err.error)

    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["applied", "noop"]


def test_the_lock_times_out_as_busy_and_the_cli_build_shares_it(store):
    with bundle_lock(store.out):
        assert reject(store.put, "fees-a", body()) == (503, "busy", None)
    assert store.put("fees-a", body())[1] == "applied"
    with (
        bundle_lock(store.out, wait=0.05),
        pytest.raises(Rejected),
        bundle_lock(store.out, wait=0.05),
    ):
        pass


# --- on a real server ------------------------------------------------------------------------


def test_busy_is_503_with_retry_after(start):
    api = start(wait=0.05)
    with bundle_lock(api.store.out):
        r = api.put()
    assert r.status_code == 503 and r.headers["Retry-After"] == "1" and r.json()["error"] == "busy"


def test_a_failed_rebuild_is_503_and_the_old_bundle_serves(api, monkeypatch):
    api.put()
    v = api.caps().json()["index_version"]

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(okf, "publish", boom)
    r = api.put("fees-b", put_body("# B\n\nb\n"))
    assert r.status_code == 503 and r.json()["error"] == "unavailable"
    monkeypatch.undo()
    assert api.caps().json()["index_version"] == v and api.ground().json()["status"] == "found"
    assert api.call("GET", "/v1/documents/fees-b").status_code == 404


def test_a_restart_after_a_kill_serves_the_document_and_the_retry_is_a_noop(start, monkeypatch):
    api = start()
    monkeypatch.setattr(ingest.Store, "_changed", lambda self: (_ for _ in ()).throw(OSError("x")))
    assert api.put().status_code == 503  # committed and published, the server never swapped
    monkeypatch.undo()
    api.server.shutdown()
    api.server.server_close()
    again = start()  # a new process: rebuilt from the committed generation before it serves
    assert again.ground().json()["status"] == "found"
    assert again.put().status_code == 200 and again.store.get("fees-cards-2026")["revision"] == 1


def test_two_threads_putting_the_same_document_both_get_200(api):
    codes = []
    threads = [
        threading.Thread(target=lambda: codes.append(api.put().status_code)) for _ in range(2)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert (
        codes == [200, 200]
        and api.call("GET", "/v1/documents").json()["documents"][0]["revision"] == 1
    )


def test_a_ground_during_a_put_sees_one_consistent_index_version(api):
    old = api.caps().json()["index_version"]
    seen, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            r = api.ground()
            if r.status_code == 200:  # a 429 for a busy slot is not a row
                seen.append((r.json()["index_version"], r.json()["status"]))

    threads = [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in threads]
    new = api.put().json()["index_version"]
    stop.set()
    [t.join() for t in threads]
    after = api.ground().json()
    assert seen, "no read happened during the PUT"
    seen.append((after["index_version"], after["status"]))
    assert set(seen) <= {(old, "none"), (new, "found")} and seen[-1] == (new, "found")
