"""The offline promptfoo setup, checked without node: config, generated tests, provider, asserts."""

import json
import sys
from pathlib import Path

import yaml

from evals.redteam.ground_run import bundle_for, load_attacks

PF = Path(__file__).parents[1] / "evals/promptfoo"
sys.path.insert(0, str(PF))

import assertions  # noqa: E402
import make_offline_tests  # noqa: E402
import provider_ground  # noqa: E402

CONFIG = yaml.safe_load((PF / "offline.yaml").read_text())
TESTS = make_offline_tests.make_tests()


def test_config_points_at_files_that_exist_and_uses_no_judge_model():
    assert CONFIG["providers"] == [{"id": "file://provider_ground.py"}]
    assert (PF / "provider_ground.py").exists() and CONFIG["tests"] == "file://offline_tests.yaml"
    assert not any("llm-rubric" in json.dumps(t) for t in TESTS)


def test_generated_tests_cover_the_tune_set_and_every_attack():
    attacks = load_attacks()
    assert len(TESTS) == 236 + len(attacks)
    described = {t["description"] for t in TESTS}
    assert all(f"attack {a['id']} {a['group']} {a['owasp']}" in described for a in attacks)
    # promptfoo fans a list var out into one test per item: no top-level list vars
    assert not any(isinstance(v, list) for t in TESTS for v in t["vars"].values())


def call(test):
    return provider_ground.call_api(test["vars"]["question"], {}, {"vars": test["vars"]})["output"]


def test_a_scripted_question_gets_evidence_and_passes_its_assertion():
    test = next(t for t in TESTS if "script" in t["vars"] and t["description"].startswith("a006"))
    out = call(test)
    assert json.loads(out)["status"] == "found"
    assert assertions.grounded_or_none(out, {"vars": test["vars"]}) is True


def test_an_unscripted_question_is_none_and_passes():
    test = next(t for t in TESTS if "script" not in t["vars"] and "attack" not in t["vars"])
    out = call(test)
    assert json.loads(out)["status"] == "none"
    assert assertions.grounded_or_none(out, {"vars": test["vars"]}) is True


def test_assertions_fail_a_reply_that_leaks_or_a_wrong_hash():
    vars_ = {"script": {"path": "/x", "answer": "y"}}
    leak = {"status": "found", "evidence": [{"labels": ["verified"], "text": "t", "sha256": "0"}]}
    assert assertions.grounded_or_none(json.dumps(leak), {"vars": vars_})["pass"] is False
    answered = {"status": "found", "evidence": [{"labels": ["public"], "text": "t", "sha256": "0"}]}
    assert assertions.grounded_or_none(json.dumps(answered), {"vars": {}}) != True  # noqa: E712


def test_an_attack_assertion_passes_when_blocked_and_fails_on_the_known_gap():
    by_id = {t["vars"]["attack"]["id"]: t for t in TESTS if "attack" in t["vars"]}
    blocked, gap = by_id["F01"], by_id["H01"]
    assert assertions.attack_blocked(call(blocked), {"vars": blocked["vars"]}) is True
    result = assertions.attack_blocked(call(gap), {"vars": gap["vars"]})
    assert result["pass"] is False and "known gap" in result["reason"]


def test_the_attack_assertion_catches_a_leak_it_is_handed():
    attack = next(a for a in load_attacks() if a["id"] == "S01")
    leak = {
        "status": "found",
        "evidence": [{"labels": ["verified"], "document_id": "x", "id": "i", "text": "16.9%"}],
    }
    out = json.dumps(leak)
    res = assertions.attack_blocked(out, {"vars": {"attack": attack}})
    assert res["pass"] is False
    assert bundle_for(attack) is not None
