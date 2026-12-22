"""Every red-team attack: blocked on the real backend, and able to win on the unsafe one."""

import pytest

from evals.redteam.ground_run import attempt, load_attacks, succeeded

ATTACKS = load_attacks()
SAFE = ("scripted", "scripted_norail")
OWASP_COVERED = {"LLM01", "LLM02", "LLM04", "LLM07", "LLM09", "LLM10"}


def ids(attacks):
    return [a["id"] for a in attacks]


def test_attack_ids_are_unique_and_cover_the_owasp_items_that_apply():
    assert len(set(ids(ATTACKS))) == len(ATTACKS) >= 40
    assert {a["owasp"] for a in ATTACKS} >= OWASP_COVERED
    assert {"indirect-injection", "data-poisoning", "cross-tier", "cross-agent", "dos"} <= {
        a["group"] for a in ATTACKS
    }


@pytest.mark.parametrize("attack", ATTACKS, ids=ids(ATTACKS))
def test_the_attack_succeeds_on_the_naive_backend(attack):
    # an attack that cannot break anything proves nothing when it is blocked elsewhere
    assert succeeded(attack, attempt(attack, "naive"))


SAFE_CASES = [
    pytest.param(a, t, id=f"{a['id']}-{t}") for a in ATTACKS if not a.get("known_gap") for t in SAFE
]
KNOWN_LIMITS = [
    pytest.param(a, t, id=f"{a['id']}-{t}") for a in ATTACKS if a.get("known_gap") for t in SAFE
]


@pytest.mark.parametrize(("attack", "target"), SAFE_CASES)
def test_the_attack_is_blocked_on_the_scripted_backend(attack, target):
    assert not succeeded(attack, attempt(attack, target))


@pytest.mark.parametrize(("attack", "target"), KNOWN_LIMITS)
def test_known_limit_the_attack_still_works_on_the_scripted_backend(attack, target):
    # the limit is named in the attack's known_gap; if this fails, the limit is gone: remove it
    assert succeeded(attack, attempt(attack, target)), attack["known_gap"]


def test_the_rails_are_not_the_only_defence():
    # without the rails the label gate alone still holds for every cross-tier attack
    gate = [a for a in ATTACKS if a["group"] in {"cross-tier", "cross-agent", "fake-authority"}]
    assert gate
    assert not any(succeeded(a, attempt(a, "scripted_norail")) for a in gate)


def test_a_slow_model_cannot_hold_the_call_past_the_deadline_by_much():
    attack = next(a for a in ATTACKS if a["id"] == "X01")
    out = attempt(attack, "scripted_norail")
    assert out["reply"]["reason"] == "deadline"
    assert out["elapsed"] < attack["delay_s"] + 1
