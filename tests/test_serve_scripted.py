"""scripts/serve_scripted.py as a subprocess: real server, scripted model, no GPU or Ollama."""

import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from synapse_ground.scripted import PUBLIC_Q

SCRIPT = Path(__file__).parents[1] / "scripts/serve_scripted.py"
TOKEN = "serve-scripted-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def run(*args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=30, env={"PATH": "", **(env or {})},
    )  # fmt: skip


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    token_file = tmp_path_factory.mktemp("tok") / "token"
    token_file.write_text(TOKEN + "\n")
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--port", "0", "--token-file", str(token_file)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )  # fmt: skip
    try:
        base = proc.stdout.readline().strip()
        assert proc.stdout.readline().strip() == "SCRIPTED MODEL: answers are canned, not real"
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_healthz_and_capabilities(url):
    assert httpx.get(url + "/healthz").status_code == 200
    assert httpx.get(url + "/v1/capabilities").status_code == 401
    caps = httpx.get(url + "/v1/capabilities", headers=AUTH)
    assert caps.status_code == 200 and caps.json()["contract"] == "0.1"


def test_ground_needs_the_token_and_returns_the_canned_answer(url):
    body = {"query": PUBLIC_Q, "labels": ["public"], "deadline_ms": 10_000}
    assert httpx.post(url + "/v1/ground", json=body).status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert httpx.post(url + "/v1/ground", json=body, headers=wrong).status_code == 401
    ok = httpx.post(url + "/v1/ground", json=body, headers=AUTH, timeout=20)
    assert ok.status_code == 200 and "2.75%" in ok.text


def test_no_token_refuses():
    r = run()
    assert r.returncode == 2 and "refusing to start" in r.stderr


def test_insecure_localhost_needs_a_loopback_host():
    r = run("--insecure-localhost", "--host", "0.0.0.0", "--port", "0")
    assert r.returncode == 2 and "refusing to start" in r.stderr
