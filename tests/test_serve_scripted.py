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
        [sys.executable, str(SCRIPT), "--port", "0", "--token-file", str(token_file),
         "--insecure-localhost"],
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
    assert caps.status_code == 200 and caps.json()["contract"] == "0.5"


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


def test_tls_flags_must_come_together_and_not_with_insecure(pki, tmp_path):
    tok = tmp_path / "t"
    tok.write_text(TOKEN)
    base = ["--token-file", str(tok)]
    r = run(*base, "--tls-cert", pki.server.crt)
    assert r.returncode == 2 and "go together" in r.stderr
    allf = ["--tls-cert", pki.server.crt, "--tls-key", pki.server.key, "--tls-client-ca", pki.ca]
    r = run(*base, *allf, "--insecure-localhost")
    assert r.returncode == 2 and "cannot be combined" in r.stderr
    r = run(*base)
    assert r.returncode == 2 and "mTLS is required" in r.stderr
    r = run(*base, "--tls-cert", "/nope", "--tls-key", "/nope", "--tls-client-ca", "/nope")
    assert r.returncode == 2 and "TLS files" in r.stderr


def test_mtls_runner_serves_a_good_client_and_refuses_one_without_a_cert(pki, tmp_path):
    import ssl

    tok = tmp_path / "t"
    tok.write_text(TOKEN)
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--port", "0", "--token-file", str(tok),
         "--tls-cert", pki.server.crt, "--tls-key", pki.server.key, "--tls-client-ca", pki.ca],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )  # fmt: skip
    try:
        base = proc.stdout.readline().strip()
        assert base.startswith("https://")
        good = ssl.create_default_context(cafile=pki.ca)
        good.load_cert_chain(pki.client.crt, pki.client.key)
        with httpx.Client(verify=good, trust_env=False, timeout=5) as c:
            assert c.get(base + "/healthz").status_code == 200
        bare = ssl.create_default_context(cafile=pki.ca)
        with (
            httpx.Client(verify=bare, trust_env=False, timeout=5) as c,
            pytest.raises(httpx.HTTPError),
        ):
            c.get(base + "/healthz")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
