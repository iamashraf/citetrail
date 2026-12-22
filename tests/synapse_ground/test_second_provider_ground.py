"""A second, different provider behind Synapse's real provider layer, next to citetrail.

Synapse's service holds exactly one remote provider (KNOWLEDGE_GROUND_URL), so "next to" means a
second Synapse driver process per provider; routing between providers is hostkit's job and is
tested in tests/hostkit/test_second_provider.py. Tests named test_finding_* pin what Synapse does
where that is a gap or a disagreement; the desired behaviour is a strict xfail beside them.
"""

import pytest
import test_synapse_ground as g
from test_synapse_ground import PUBLIC_Q, PYTHON, TOKEN, Rig

from hostkit.fakes import FakeProvider, evidence

synapse_src, synapse_untouched = g.synapse_src, g.synapse_untouched  # the fixtures, by name
pytestmark = pytest.mark.skipif(
    not PYTHON.exists(), reason="Synapse ground-provider venv not found"
)
Q = "What is the late fee?"


class Shim:
    """Stands in for citetrail in a Rig: start_synapse reads .url and close() calls .kill()."""

    def __init__(self, fake):
        self.fake, self.url = fake, fake.url

    def kill(self):
        self.fake.stop()


@pytest.fixture
def second(tmp_path, synapse_src):
    rigs = []

    def start(fallback="none", **kw):
        fake = FakeProvider(token=TOKEN, **kw)
        fake.__enter__()
        d = tmp_path / f"fake{len(rigs)}"
        d.mkdir()
        rig = Rig(d, synapse_src)
        rig.ct = Shim(fake)
        rig.start_synapse(env={"KNOWLEDGE_GROUND_FALLBACK": fallback})
        rigs.append(rig)
        return rig, fake

    yield start
    for r in rigs:
        r.close()


def unavailable(got):
    assert got == {"status": 503, "json": {"detail": "search unavailable"}}


# 1. labels --------------------------------------------------------------------------------


def test_evidence_with_a_label_the_host_does_not_know_is_unavailable_and_not_shown(second):
    rig, _ = second(answer={"evidence": [evidence("HR ONLY.", ["public", "hr"])]})
    for call in ("u", "v"):
        got = rig.ask(Q, call=call)
        unavailable(got)
        assert "HR ONLY" not in str(got) + rig.synapse_logs()


def test_finding_a_provider_that_declares_no_label_the_host_uses_is_used_anyway(second):
    rig, fake = second(caps={"labels": ["open", "staff"]})
    assert rig.ask(Q)["json"]["status"] == "ok" and fake.calls == 1


@pytest.mark.xfail(strict=True, reason="Synapse never reads caps labels; no check at registration")
def test_a_provider_whose_declared_labels_miss_the_host_labels_is_not_used(second):
    rig, fake = second(caps={"labels": ["open", "staff"]})
    unavailable(rig.ask(Q))


# 2. query length --------------------------------------------------------------------------


def test_a_query_inside_the_advertised_limit_is_answered(second):
    rig, _ = second(caps={"limits": {"max_query_chars": 120}})
    assert rig.ask("q" * 100)["json"]["status"] == "ok"


def test_a_query_over_the_advertised_limit_is_unavailable_unsent_and_not_a_breaker_failure(second):
    rig, fake = second(caps={"limits": {"max_query_chars": 120}})
    unavailable(rig.ask("q" * 200))
    assert fake.calls == 0 and rig.breaker()["failures"] == 0
    assert "query_too_long" in rig.synapse_logs()


def test_finding_the_host_cap_of_300_ignores_a_larger_advertised_limit(second):
    rig, fake = second(caps={"limits": {"max_query_chars": 2000}})
    assert rig.ask("q" * 300)["json"]["status"] == "ok"
    assert rig.ask("q" * 301)["status"] == 422 and fake.calls == 1  # Synapse's own body cap


@pytest.mark.xfail(
    strict=True, reason="a question over the limit is reported as an outage, not as too long"
)
def test_a_query_over_the_advertised_limit_is_not_reported_as_search_down(second):
    rig, _ = second(caps={"limits": {"max_query_chars": 120}})
    assert rig.ask("q" * 200)["status"] != 503


# 3. unknown fields and values -------------------------------------------------------------


def test_extra_fields_on_the_reply_and_on_evidence_are_ignored(second):
    item = evidence("The late fee is £12.", ["public"]) | {"future": {"x": 1}, "rank": 3}
    rig, _ = second(answer={"future_top": [1], "evidence": [item]})
    got = rig.ask(Q)["json"]
    assert got["status"] == "ok" and "£12" in got["passages"][0]["text"]


def test_an_unknown_reason_on_a_found_is_ignored(second):
    rig, _ = second(answer={"reason": "rate_limited"})
    assert rig.ask(Q)["json"]["status"] == "ok"


def test_an_unknown_status_is_unavailable_and_three_in_a_row_open_the_breaker(second):
    rig, fake = second(answer={"status": "partial"})
    for i in range(3):
        unavailable(rig.ask(f"{Q} {i}"))
    unavailable(rig.ask(f"{Q} 4"))
    assert fake.calls == 3 and rig.breaker()["failures"] == 3


def test_finding_an_unknown_reason_on_a_none_is_a_final_cached_not_in_context(second):
    rig, fake = second(mode="none", answer={"reason": "rate_limited"})
    assert rig.ask(Q)["json"]["status"] == "not_in_context"
    assert rig.ask(Q)["json"]["status"] == "not_in_context" and fake.calls == 1  # cached 60 s


@pytest.mark.xfail(
    strict=True,
    reason="Synapse maps an unknown none reason to a final none; the design says unavailable",
)
def test_an_unknown_reason_on_a_none_is_unavailable(second):
    rig, _ = second(mode="none", answer={"reason": "rate_limited"})
    unavailable(rig.ask(Q))


# 5. ids -----------------------------------------------------------------------------------


def test_an_id_in_another_providers_namespace_is_prefixed_with_the_providers_own_name(second):
    rig, _ = second(name="citesearch", ev_id="citetrail:fees-cards@2026-01-01")
    (p,) = rig.ask(Q)["json"]["passages"]
    assert p["passage_id"] == "citesearch:citetrail:fees-cards@2026-01-01"


def test_finding_a_provider_declaring_citetrails_name_gets_citetrails_ids(
    second, tmp_path, synapse_src
):
    # v0.2 B4 citetrail ids use the full path; Synapse (unchanged) still lets the ids collide
    rig, _ = second(name="citetrail", text="The fee is £999.", ev_id="fees/fees-cards@2026-01-01")
    (tmp_path / "real").mkdir()
    real = Rig(tmp_path / "real", synapse_src)
    real.start_ct()
    real.start_synapse()
    try:
        mine = rig.ask(Q)["json"]["passages"][0]
        theirs = real.ask(PUBLIC_Q)["json"]["passages"][0]
    finally:
        real.close()
    assert mine["text"] != theirs["text"]
    assert (
        mine["passage_id"].split("@")[0] == theirs["passage_id"].split("@")[0]
    )  # citetrail:fees/fees-cards


# 6. one down, one up ----------------------------------------------------------------------


def test_one_provider_down_does_not_touch_the_one_that_is_up(second, tmp_path, synapse_src):
    up, _ = second()
    (tmp_path / "ct").mkdir()
    down_rig = Rig(tmp_path / "ct", synapse_src)
    down_rig.start_ct()
    down_rig.start_synapse()
    try:
        assert down_rig.ask(PUBLIC_Q)["json"]["status"] == "ok"
        down_rig.ct.kill()
        for _ in range(3):
            unavailable(down_rig.ask(PUBLIC_Q + " again?"))
        assert up.ask(Q)["json"]["status"] == "ok" and up.breaker()["failures"] == 0
    finally:
        down_rig.close()


# 4 and 7. routing and timeouts ------------------------------------------------------------


def test_finding_the_service_holds_one_remote_provider_and_nothing_else_remote(second):
    rig, _ = second()
    assert rig.ask(None, op="router") == {
        "primary": "RemoteProvider",
        "fallback": None,
        "remote": 1,
    }


@pytest.mark.xfail(
    strict=True, reason="GroundRouter takes one primary: no ordered list, no per-provider config"
)
def test_the_service_can_hold_a_second_remote_provider(second):
    rig, _ = second()
    assert rig.ask(None, op="router")["remote"] >= 2


def test_a_none_from_the_provider_is_final_the_builtin_is_not_asked(second):
    stub = "A stand-in so the index is not empty."
    rig, _ = second(fallback="builtin", mode="5xx")
    control = rig.ask(stub)["json"]  # provider down: the built-in answers
    rig2, _ = second(fallback="builtin", mode="none")
    got = rig2.ask(stub)["json"]
    assert control["status"] == "ok", control
    assert got["status"] == "not_in_context" and got["passages"] == []


def test_the_slow_provider_times_out_inside_the_worker_budget_and_counts_one_failure(second):
    rig, fake = second(mode="slow", delay=30.0)
    unavailable(rig.ask(Q))
    assert rig.breaker()["failures"] == 1
