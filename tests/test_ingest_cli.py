"""Task 6: serve with a write token, the refusals, and a restart that rebuilds from source."""

import hashlib
import subprocess
import sys
from pathlib import Path

import httpx
from typer.testing import CliRunner

from citetrail import cli

READ, WRITE = "read-tok", "write-tok"
CANARY = "TEXTCANARY"


def run(*args, env=None):
    return CliRunner().invoke(cli.app, ["serve", *args], env=env or {})


def test_equal_tokens_are_refused_before_anything_starts():
    r = run(
        "--insecure-localhost", env={"CITETRAIL_TOKEN": "same", "CITETRAIL_WRITE_TOKEN": "same"}
    )
    assert r.exit_code == 2 and "must differ" in r.output


def test_ingest_flags_without_a_write_token_are_refused():
    for flag in (["--ingest-label", "public"], ["--tls-ingest-san", "spiffe://x"]):
        r = run("--insecure-localhost", *flag, env={"CITETRAIL_TOKEN": READ})
        assert r.exit_code == 2 and "CITETRAIL_WRITE_TOKEN" in r.output


def test_ingest_san_cannot_be_combined_with_insecure_localhost():
    r = run("--insecure-localhost", "--tls-ingest-san", "spiffe://x",
            env={"CITETRAIL_WRITE_TOKEN": WRITE})  # fmt: skip
    assert r.exit_code == 2 and "cannot be combined" in r.output


def start(config, source):
    exe = Path(sys.executable).parent / "citetrail"
    env = {"CITETRAIL_TOKEN": READ, "CITETRAIL_WRITE_TOKEN": WRITE, "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen(
        [exe, "serve", "--config", config, "--port", "0", "--insecure-localhost",
         "--source", source, "--ingest-label", "public"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )  # fmt: skip
    return proc, proc.stdout.readline().strip()


def call(method, url, token, **kw):
    return httpx.request(
        method, url, headers={"Authorization": f"Bearer {token}"}, trust_env=False, **kw
    )


def test_serve_ingests_and_a_restart_rebuilds_from_source(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "backend: okf\nbundle: bundle\nmodel: m\nbase_url: http://127.0.0.1:9\n"
        "num_ctx: 1\nmax_steps: 2\n"
    )
    source = tmp_path / "source"
    text = f"# Fees\n\nThe fee is £12 {CANARY}.\n"
    body = {"text": text, "labels": ["public"], "effective_date": "2026-01-01",
            "content_sha256": hashlib.sha256(text.encode()).hexdigest()}  # fmt: skip
    proc, url = start(config, source)
    try:
        assert url.startswith("http://127.0.0.1:")
        caps = call("GET", url + "/v1/capabilities", READ).json()
        assert caps["contract"] == "0.3" and caps["supports"]["ingest"] is True
        assert caps["ingest_labels"] == ["public"]
        r = call("PUT", url + "/v1/documents/fees-cards", WRITE, json=body)
        assert r.status_code == 200
        version = call("GET", url + "/v1/capabilities", READ).json()["index_version"]
        assert version == r.json()["index_version"]
        bad = call("PUT", url + "/v1/documents/fees-x", WRITE, json={**body, "labels": ["staff"]})
        assert bad.status_code == 403
    finally:
        proc.terminate()
        err = proc.communicate(timeout=10)[1]
    assert CANARY not in err and "audit op=put id=fees-cards" in err and "WRITE" not in err
    proc, url = start(config, source)  # a new process: rebuilt from source, same content
    try:
        assert call("GET", url + "/v1/capabilities", READ).json()["index_version"] == version
        assert call("GET", url + "/v1/documents/fees-cards", WRITE).json()["revision"] == 1
        assert call("GET", url + "/v1/documents", READ).status_code == 401
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


def test_build_takes_the_bundle_lock_and_swaps_atomically(tmp_path):
    import shutil

    shutil.copytree("corpus/synapse-docs", tmp_path / "docs")
    config = tmp_path / "config.yaml"
    config.write_text("backend: okf\nbundle: bundle\n")
    args = ["build", "--source", str(tmp_path / "docs"), "--config", str(config)]
    r = CliRunner().invoke(cli.app, args)
    assert r.exit_code == 0 and "33 concepts" in r.output
    assert (tmp_path / "bundle").is_symlink() and (tmp_path / ".bundle.lock").exists()
    assert not (tmp_path / "docs" / ".lock").exists()


def test_ingest_over_tls_needs_a_write_san_and_no_overlap(pki):
    tls = ["--tls-cert", str(pki.server.crt), "--tls-key", str(pki.server.key),
           "--tls-client-ca", str(pki.ca)]  # fmt: skip
    env = {"CITETRAIL_TOKEN": READ, "CITETRAIL_WRITE_TOKEN": WRITE}
    r = run(*tls, env=env)
    assert r.exit_code == 2 and "--tls-ingest-san" in r.output
    both = ["--tls-client-san", "spiffe://x", "--tls-ingest-san", "spiffe://x"]
    r = run(*tls, *both, env=env)
    assert r.exit_code == 2 and "both" in r.output
