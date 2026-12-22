import json
import subprocess
import sys
from pathlib import Path

import httpx
from typer.testing import CliRunner

from citetrail import cli
from citetrail.contract import REFUSAL, Answer


class Backend:
    def __init__(self):
        self.tiers = []

    def answer(self, question, *, tier="unverified"):
        self.tiers.append(tier)
        return Answer("replaced", REFUSAL, failures=["model_declined"], trace=["opened index.md"])


def test_ask_and_eval_go_through_the_backend(monkeypatch, tmp_path):
    backend = Backend()
    monkeypatch.setattr(cli, "load_backend", lambda path: backend)
    monkeypatch.setattr(cli, "load_config", lambda path: {})
    runner = CliRunner()
    asked = runner.invoke(cli.app, ["ask", "q"])
    assert asked.exit_code == 0 and REFUSAL in asked.output and backend.tiers == ["unverified"]

    questions, out = tmp_path / "q.jsonl", tmp_path / "r.json"
    questions.write_text(
        json.dumps({"id": "1", "kind": "near_miss", "question": "q", "must_contain": []})
    )
    args = ["eval", "--no-judge", "--questions", str(questions), "--out", str(out)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())[0]["outcome"] == "declined"
    assert backend.tiers[-1] == "verified"


def test_serve_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.delenv("CITETRAIL_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_backend", lambda path: 1 / 0)  # never reached
    for env in ({}, {"CITETRAIL_TOKEN": ""}):
        result = CliRunner().invoke(cli.app, ["serve"], env=env)
        assert result.exit_code == 2 and "CITETRAIL_TOKEN" in result.output


def test_serve_without_a_token_is_loopback_only(monkeypatch):
    monkeypatch.delenv("CITETRAIL_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_backend", lambda path: object())
    result = CliRunner().invoke(cli.app, ["serve", "--insecure-localhost", "--host", "0.0.0.0"])
    assert result.exit_code == 2 and "loopback" in result.output


def test_serve_runs_the_real_server(make_bundle, tmp_path):
    root = make_bundle()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"backend: okf\nbundle: {root.name}\nmodel: m\nbase_url: http://127.0.0.1:9\n"
        "num_ctx: 1\nmax_steps: 2\n"
    )
    exe = Path(sys.executable).parent / "citetrail"
    env = {"CITETRAIL_TOKEN": "tok", "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen(
        [exe, "serve", "--config", config, "--port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )  # fmt: skip
    try:
        url = proc.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:")
        assert httpx.get(url + "/healthz", trust_env=False).status_code == 200
        assert httpx.get(url + "/v1/capabilities", trust_env=False).status_code == 401
        headers = {"Authorization": "Bearer tok"}
        caps = httpx.get(url + "/v1/capabilities", headers=headers, trust_env=False)
        assert caps.status_code == 200 and caps.json()["labels"]
        # the model is unreachable (port 9): one fixed 503, no detail
        body = {"query": "QUERYCANARY", "labels": ["public"], "deadline_ms": 2000}
        r = httpx.post(url + "/v1/ground", json=body, headers=headers, trust_env=False)
        assert r.status_code == 503 and r.json() == {"error": "unavailable", "retry_after_ms": 1000}
    finally:
        proc.terminate()
        err = proc.communicate(timeout=10)[1]
    assert "QUERYCANARY" not in err and "POST /v1/ground 503" in err
