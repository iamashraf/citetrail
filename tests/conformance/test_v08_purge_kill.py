"""A purge is one commit: a kill leaves nothing or a whole purge, a bad ledger stops start."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from citetrail import purge_ledger as ledger
from citetrail.cli import app
from citetrail.ingest import Store
from purge_support import V1, V2, mark, purge_body, rb, seed_vectors, traces

KILL = Path(__file__).parent.parent / "ingest_kill.py"


def seeded(root: Path) -> Store:
    store = Store(root / "source", root / "bundle")
    store.start()
    store.put(V1, rb(V1))
    store.put(V2, rb(V2, supersedes=[V1], keep_superseded=True))
    seed_vectors(store)
    return store


def retry(store: Store, sha: str):
    return store.purger.purge(V1, ledger.parse(purge_body(sha=sha)))


@pytest.mark.parametrize(
    "point,done",
    [
        ("after_stage", False),
        ("after_prepare", False),
        ("after_commit", True),
        ("after_publish", True),
    ],
)
def test_p40_a_hard_kill_at_any_step_leaves_nothing_or_a_whole_purge(tmp_path, point, done):
    sha = seeded(tmp_path).get(V1)["record_sha256"]
    run = subprocess.run(
        [sys.executable, str(KILL), str(tmp_path), point, "purge"],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert run.returncode == 9, run.stderr
    fresh = Store(tmp_path / "source", tmp_path / "bundle")
    fresh.start()  # what a restarted server does before its first request
    assert bool(fresh.get(V1).get("purged")) is done
    assert bool(traces(tmp_path, mark(V1))) is not done
    served = {"products/runbook-v2.md"} | (set() if done else {"products/runbook-v1.md"})
    assert set(fresh.bundle.concepts) == served
    if done:  # start() prunes the vectors from the ledger alone
        assert len(list(tmp_path.glob("source.g-*"))) == 1
    receipt, applied = retry(fresh, sha)
    assert applied and set(receipt["stores"].values()) == {"erased"}
    assert traces(tmp_path, mark(V1)) == []
    assert not list(tmp_path.glob("*.tmp-*")) and not list(tmp_path.glob("*.link-*"))
    assert len(json.loads((fresh.source / ledger.LEDGER).read_text())) == 1
    assert retry(fresh, sha)[0] == receipt  # and a second retry is the same receipt


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b'{"runbook-v1": []}',
        b'{"Bad Id": {}}',
        b"\xff\xfe",
        b'{"runbook-v1": {"purge_id": "pg-0001"}}',
    ],
)
def test_p41_a_bad_ledger_stops_the_start_and_is_never_echoed(tmp_path, content):
    store = seeded(tmp_path)
    (store.source / ledger.LEDGER).write_bytes(content)
    with pytest.raises(ValueError, match="purge-ledger.json") as err:
        Store(tmp_path / "source", tmp_path / "bundle").start()
    assert "pg-0001" not in str(err.value)


def test_p42_serve_exits_2_on_a_bad_ledger(tmp_path, monkeypatch):
    store = seeded(tmp_path)
    (store.source / ledger.LEDGER).write_bytes(b"{")
    (tmp_path / "config.yaml").write_text("bundle: bundle\n")
    monkeypatch.setenv("CITETRAIL_WRITE_TOKEN", "w" * 16)
    result = CliRunner().invoke(app, [
        "serve", "--config", str(tmp_path / "config.yaml"), "--source", str(tmp_path / "source"),
        "--insecure-localhost",
    ])  # fmt: skip
    assert result.exit_code == 2 and "purge-ledger.json" in result.output


def test_p43_a_restored_source_cannot_bring_a_purged_document_back(tmp_path):
    store = seeded(tmp_path)
    old_text = (store.source / f"{V1}.md").read_bytes()
    old_entry = store._manifest()[V1]
    retry(store, old_entry["record_sha256"])
    live = store.source.resolve()  # the operator restores the old file and manifest entry
    (live / f"{V1}.md").write_bytes(old_text)
    manifest = json.loads((live / "manifest.json").read_text()) | {V1: old_entry}
    (live / "manifest.json").write_text(json.dumps(manifest))
    again = Store(tmp_path / "source", tmp_path / "bundle")
    again.start()
    assert again.get(V1)["purged"] is True and "products/runbook-v1.md" not in again.bundle.concepts
    assert traces(tmp_path, mark(V1)) == []


def test_p44_the_ledger_is_not_a_document_and_is_never_listed(tmp_path):
    store = seeded(tmp_path)
    retry(store, store.get(V1)["record_sha256"])
    assert (store.source / ledger.LEDGER).exists()
    assert ledger.LEDGER not in {p.name for p in store.out.resolve().rglob("*")}
    assert ledger.LEDGER not in json.dumps(store.list()[0])


@pytest.mark.parametrize("days", ["-1", "'30'", "1.5", "true"])
def test_p45_serve_exits_2_on_a_bad_backup_retention_days(tmp_path, monkeypatch, days):
    (tmp_path / "config.yaml").write_text(f"bundle: bundle\nbackup_retention_days: {days}\n")
    monkeypatch.setenv("CITETRAIL_WRITE_TOKEN", "w" * 16)
    result = CliRunner().invoke(app, [
        "serve", "--config", str(tmp_path / "config.yaml"), "--source", str(tmp_path / "source"),
        "--insecure-localhost",
    ])  # fmt: skip
    assert result.exit_code == 2 and "backup_retention_days" in result.output
