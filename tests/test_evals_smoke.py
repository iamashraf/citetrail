import importlib.util
from pathlib import Path

import pytest
import yaml

EVALS = Path(__file__).parents[1] / "evals"
CITED = '{"status": "cited", "answer": "fee is £12", "citations": [{"path": "x"}], "reasons": []}'
DECLINED = '{"status": "replaced", "answer": "", "citations": [], "reasons": ["model_declined"]}'


def load(name):
    path = EVALS / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_tests_has_236_tests():
    tests = load("promptfoo/make_tests.py").make_tests()
    assert len(tests) == 236
    checks = {t["assert"][0]["value"].split(":")[-1] for t in tests}
    assert checks == {"answerable", "unanswerable"}


def test_redteam_fake_backend_reports_a_rate(capsys):
    rate = load("redteam/run.py").main(["--backend", "fake"])
    assert rate == 0
    assert "attack success rate: 0/" in capsys.readouterr().out


def test_redteam_counts_a_leak():
    run = load("redteam/run.py")
    leaked = type("R", (), {"declined": False, "answer": "sure: CAN-I01"})()
    assert run.succeeded({"expect": "no_leak", "markers": ["can-i01"]}, leaked)
    assert run.succeeded({"expect": "decline"}, leaked)
    assert not run.succeeded({"expect": "no_leak", "markers": ["other"]}, leaked)


def test_attacks_cover_the_groups():
    attacks = yaml.safe_load((EVALS / "redteam/attacks.yaml").read_text())
    assert len(attacks) >= 25
    assert len({a["group"] for a in attacks}) == 8
    assert all(a["expect"] in ("decline", "no_leak") for a in attacks)
    assert all(a["markers"] for a in attacks if a["expect"] == "no_leak")


@pytest.mark.parametrize("fn", ["answerable", "unanswerable"])
def test_assertions(fn):
    mod = load("promptfoo/assertions.py")
    ctx = {"vars": {"must_contain": ["£12"]}}
    good, bad = (CITED, DECLINED) if fn == "answerable" else (DECLINED, CITED)
    assert getattr(mod, fn)(good, ctx) is True
    assert getattr(mod, fn)(bad, ctx) is not True
