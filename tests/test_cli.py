import json
import ssl
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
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


def tls_args(pki):
    return ["--tls-cert", pki.server.crt, "--tls-key", pki.server.key, "--tls-client-ca", pki.ca]


def test_serve_refuses_to_start_without_a_token(monkeypatch, pki):
    monkeypatch.delenv("CITETRAIL_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_backend", lambda path: 1 / 0)  # never reached
    for env in ({}, {"CITETRAIL_TOKEN": ""}):
        result = CliRunner().invoke(cli.app, ["serve", *tls_args(pki)], env=env)
        assert result.exit_code == 2 and "CITETRAIL_TOKEN" in result.output


def test_unit_serve_limits_come_from_the_config_and_the_flag_wins():
    from citetrail.cli import serve_limits

    assert serve_limits({}, None) == (
        1,
        {"queue_max": 32, "min_service_s": 1.0, "cache_ttl_s": 300.0, "service_s": None},
    )
    cfg = {"model_slots": 2, "queue_max": 5, "min_service_s": 0.5, "answer_ttl_s": 0}
    cfg["service_s"] = 2.5
    assert serve_limits(cfg, None) == (
        2,
        {"queue_max": 5, "min_service_s": 0.5, "cache_ttl_s": 0, "service_s": 2.5},
    )
    assert serve_limits(cfg, 4)[0] == 4


@pytest.mark.parametrize(
    "cfg",
    [{"model_slots": 0}, {"model_slots": "2"}, {"model_slots": True}, {"queue_max": -1},
     {"queue_max": 1.5}, {"min_service_s": 0}, {"answer_ttl_s": -1}, {"answer_ttl_s": "5"},
     {"service_s": 0}],
)  # fmt: skip
def test_edge_serve_limits_refuse_a_wrong_value(cfg):
    from citetrail.cli import serve_limits

    with pytest.raises(ValueError):
        serve_limits(cfg, None)


def test_serve_refuses_plain_http_by_default_and_names_the_missing_flags(monkeypatch, pki):
    monkeypatch.setattr(cli, "load_backend", lambda path: 1 / 0)  # never reached
    env = {"CITETRAIL_TOKEN": "tok"}
    result = CliRunner().invoke(cli.app, ["serve"], env=env)
    assert result.exit_code == 2 and "--tls-cert, --tls-key, --tls-client-ca" in result.output
    for keep in range(3):  # any one or two of the three flags is not enough
        args = tls_args(pki)
        some = [a for i, a in enumerate(args) if i // 2 == keep]
        result = CliRunner().invoke(cli.app, ["serve", *some], env=env)
        assert result.exit_code == 2 and "missing" in result.output
    for flags in (args[:4], args[2:]):
        assert CliRunner().invoke(cli.app, ["serve", *flags], env=env).exit_code == 2


def test_serve_refuses_unreadable_tls_files(monkeypatch, pki, tmp_path):
    monkeypatch.setattr(cli, "load_backend", lambda path: 1 / 0)  # never reached
    args = tls_args(pki)
    args[3] = str(tmp_path / "missing.key")
    result = CliRunner().invoke(cli.app, ["serve", *args], env={"CITETRAIL_TOKEN": "tok"})
    assert result.exit_code == 2 and "cannot load" in result.output


def test_insecure_localhost_cannot_be_mixed_with_tls_flags(monkeypatch, pki):
    monkeypatch.setattr(cli, "load_backend", lambda path: 1 / 0)  # never reached
    result = CliRunner().invoke(cli.app, ["serve", "--insecure-localhost", *tls_args(pki)[:2]])
    assert result.exit_code == 2 and "cannot be combined" in result.output


def test_serve_without_a_token_is_loopback_only(monkeypatch):
    monkeypatch.delenv("CITETRAIL_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_backend", lambda path: object())
    result = CliRunner().invoke(cli.app, ["serve", "--insecure-localhost", "--host", "0.0.0.0"])
    assert result.exit_code == 2 and "loopback" in result.output


def test_serve_runs_the_real_server_over_mutual_tls(make_bundle, tmp_path, pki):
    root = make_bundle()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"backend: okf\nbundle: {root.name}\nmodel: m\nbase_url: http://127.0.0.1:9\n"
        "num_ctx: 1\nmax_steps: 2\n"
    )
    exe = Path(sys.executable).parent / "citetrail"
    env = {"CITETRAIL_TOKEN": "tok", "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen(
        [exe, "serve", "--config", config, "--port", "0", *tls_args(pki)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )  # fmt: skip
    try:
        url = proc.stdout.readline().strip()
        assert url.startswith("https://127.0.0.1:")
        ctx = ssl.create_default_context(cafile=pki.ca)
        ctx.load_cert_chain(pki.client.crt, pki.client.key)
        get = httpx.Client(verify=ctx, trust_env=False)
        assert get.get(url + "/healthz").status_code == 200
        assert get.get(url + "/v1/capabilities").status_code == 401
        headers = {"Authorization": "Bearer tok"}
        caps = get.get(url + "/v1/capabilities", headers=headers)
        assert caps.status_code == 200 and caps.json()["labels"]
        # no client cert: the handshake fails
        with pytest.raises(httpx.TransportError):
            httpx.get(url + "/healthz", verify=ssl.create_default_context(cafile=pki.ca))
        # the model is unreachable (port 9): one fixed 503, no detail
        body = {"query": "QUERYCANARY", "labels": ["public"], "deadline_ms": 2000}
        r = get.post(url + "/v1/ground", json=body, headers=headers)
        assert r.status_code == 503
        assert r.json() == {"error": "unavailable", "retry_after_ms": 1000}
    finally:
        proc.terminate()
        err = proc.communicate(timeout=10)[1]
    assert "QUERYCANARY" not in err and "POST /v1/ground 503" in err


def test_insecure_localhost_serves_plain_http_with_a_loud_warning(make_bundle, tmp_path):
    root = make_bundle()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"backend: okf\nbundle: {root.name}\nmodel: m\nbase_url: http://127.0.0.1:9\n"
        "num_ctx: 1\nmax_steps: 2\n"
    )
    exe = Path(sys.executable).parent / "citetrail"
    proc = subprocess.Popen(
        [exe, "serve", "--config", config, "--port", "0", "--insecure-localhost"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={"PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    try:
        assert proc.stdout.readline().startswith("http://127.0.0.1:")
    finally:
        proc.terminate()
        err = proc.communicate(timeout=10)[1]
    assert "WARNING" in err and "Development only" in err
