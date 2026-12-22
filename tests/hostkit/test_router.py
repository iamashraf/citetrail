import threading

import pytest

from hostkit.client import (
    ContractMismatch,
    GroundClient,
    ProviderRejected,
    ProviderUnavailable,
    Result,
)
from hostkit.fakes import FakeProvider
from hostkit.router import Breaker, Router

CANARY = "CANARY-QUESTION-TEXT-8841"


def res(status="found", reason=None, degraded=False, ids=("a",)):
    ev = (
        tuple({"id": i, "text": "t", "labels": ["public"]} for i in ids)
        if status == "found"
        else ()
    )
    return Result(status, reason, ev, "v1", {"name": "p", "version": "1"}, degraded)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Stub:
    """A client that plays back outcomes (a Result or an exception) and keeps what it was asked."""

    def __init__(self, *outcomes, provenance="quotable", clock=None, cost=0.0, gate=None):
        self.outcomes, self.calls = list(outcomes), []
        self.capabilities = {"provenance": provenance}
        self.clock, self.cost, self.gate = clock, cost, gate

    def ground(self, **kw):
        self.calls.append(kw)
        if self.gate:
            self.gate.wait(5)
        if self.clock:
            self.clock.t += self.cost
        out = self.outcomes.pop(0) if self.outcomes else res()
        if isinstance(out, Exception):
            raise out
        return out


def down(why="http_503"):
    return ProviderUnavailable(why)


def entry(name, client, role="primary", scope=()):
    return {"name": name, "client": client, "role": role, "scope": scope}


def ask(router, deadline_ms=1000, **kw):
    return router.ground(CANARY, ["public"], deadline_ms, **kw)


# --- unit: breaker ------------------------------------------------------------------------------


def test_unit_breaker_opens_at_the_threshold_and_blocks():
    b = Breaker(3, 10, Clock())
    for _ in range(2):
        b.failure()
        assert b.state == "closed" and b.allow()
    b.failure()
    assert b.state == "open" and not b.allow()


def test_unit_breaker_counts_consecutive_failures_only():
    b = Breaker(3, 10, Clock())
    b.failure(), b.failure(), b.success(), b.failure(), b.failure()
    assert b.state == "closed"


def test_unit_breaker_half_open_lets_exactly_one_probe_through():
    clock = Clock()
    b = Breaker(1, 10, clock)
    b.failure()
    clock.t = 9.99
    assert not b.allow()
    clock.t = 10
    assert b.allow() and b.state == "half_open"
    assert not b.allow()  # the probe is in flight


def test_unit_breaker_probe_success_closes_probe_failure_reopens_with_a_fresh_cooldown():
    clock = Clock()
    b = Breaker(1, 10, clock)
    b.failure()
    clock.t = 10
    assert b.allow()
    b.success()
    assert b.state == "closed" and b.allow()
    b.failure()
    clock.t = 20
    assert b.allow()
    b.failure()
    assert b.state == "open"
    clock.t = 29.9
    assert not b.allow()  # cooldown restarted at the failed probe
    clock.t = 30
    assert b.allow()


def test_edge_breaker_late_failures_do_not_extend_an_open_breaker():
    clock = Clock()
    b = Breaker(1, 10, clock)
    b.failure()
    clock.t = 5
    b.failure()  # a call that started before it opened
    clock.t = 10
    assert b.allow()


def test_edge_breaker_threshold_must_be_positive():
    with pytest.raises(ValueError):
        Breaker(0)


# --- unit: construction -------------------------------------------------------------------------


def test_unit_construction_rules():
    with pytest.raises(ValueError):
        Router([entry("a", Stub(), "fallback")])  # no primary
    with pytest.raises(ValueError):
        Router([entry("a", Stub()), entry("a", Stub(), "fallback")])  # duplicate name
    with pytest.raises(ValueError):
        Router([entry("a", Stub(), "boss")])
    with pytest.raises(ValueError):
        Router([])
    with pytest.raises(ValueError):  # ungrounded evidence is never released
        Router([entry("a", Stub(provenance="ungrounded"))])
    with pytest.raises(ValueError):
        Router([entry("a", Stub()), entry("b", Stub(provenance="ungrounded"), "fallback")])
    Router([entry("a", Stub()), entry("b", Stub(provenance="ungrounded"), "shadow")]).close()


def test_unit_construction_registers_clients_and_fails_closed():
    class Unregistered(Stub):
        def __init__(self, fail=None):
            super().__init__()
            self.capabilities, self.fail, self.registered = None, fail, 0

        def register(self):
            self.registered += 1
            if self.fail:
                raise self.fail
            self.capabilities = {"provenance": "quotable"}

    c = Unregistered()
    Router([entry("a", c)]).close()
    assert c.registered == 1
    with pytest.raises(ContractMismatch):
        Router(
            [entry("a", Stub()), entry("b", Unregistered(ContractMismatch("major")), "fallback")]
        )


# --- unit: policy -------------------------------------------------------------------------------


def test_unit_primary_found_is_returned_and_cacheable():
    p, f = Stub(res()), Stub(res())
    r = ask(Router([entry("p", p), entry("f", f, "fallback")]))
    assert (r.status, r.provider, r.cacheable, r.attempts) == ("found", "p", True, ())
    assert f.calls == []


def test_unit_primary_none_is_final_and_never_falls_through():
    p, f = Stub(res("none", "not_in_corpus")), Stub(res())
    r = ask(Router([entry("p", p), entry("f", f, "fallback")]))
    assert r.status == "none" and r.result.evidence == () and r.provider == "p"
    assert f.calls == []


def test_unit_a_none_that_is_only_a_timeout_is_final_but_not_cacheable():
    r = ask(Router([entry("p", Stub(res("none", "deadline"))), entry("f", Stub(), "fallback")]))
    assert r.status == "none" and not r.cacheable


def test_unit_unavailable_primary_falls_to_the_next_fallback_in_order():
    p, f1, f2 = Stub(down("timeout")), Stub(down("json")), Stub(res(ids=("z",)))
    r = ask(Router([entry("p", p), entry("f1", f1, "fallback"), entry("f2", f2, "fallback")]))
    assert r.status == "found" and r.provider == "f2"
    assert r.attempts == (("p", "timeout"), ("f1", "json"))
    assert not r.cacheable  # served by a fallback


def test_unit_a_fallback_none_is_final_too():
    f1 = Stub(res("none", "below_gate"))
    r = ask(
        Router(
            [entry("p", Stub(down())), entry("f1", f1, "fallback"), entry("f2", Stub(), "fallback")]
        )
    )
    assert r.status == "none" and r.provider == "f1"


def test_unit_all_unavailable_is_its_own_outcome_never_none():
    r = ask(
        Router([entry("p", Stub(down("timeout"))), entry("f", Stub(down("http_429")), "fallback")])
    )
    assert r.status == "unavailable" and r.result is None and r.provider is None
    assert r.reason == "http_429" and not r.cacheable
    assert r.attempts == (("p", "timeout"), ("f", "http_429"))


def test_unit_a_rejection_is_a_host_bug_and_is_not_masked_by_a_fallback():
    f = Stub()
    router = Router([entry("p", Stub(ProviderRejected(401))), entry("f", f, "fallback")])
    with pytest.raises(ProviderRejected):
        ask(router)
    assert f.calls == []


def test_unit_a_degraded_result_is_not_cacheable():
    assert not ask(Router([entry("p", Stub(res(degraded=True)))])).cacheable


def test_unit_unexpected_client_error_propagates_and_counts_as_a_failure():
    p = Stub(RuntimeError("bug"))
    router = Router([entry("p", p)], breaker_threshold=1)
    with pytest.raises(RuntimeError):
        ask(router)
    assert ask(router).attempts == (("p", "breaker_open"),)


def test_unit_each_call_gets_the_remaining_deadline():
    clock = Clock()
    p = Stub(down("timeout"), clock=clock, cost=0.3)
    f = Stub(res(), clock=clock, cost=0.1)
    ask(Router([entry("p", p), entry("f", f, "fallback")], clock=clock), deadline_ms=1000)
    assert p.calls[0]["deadline_ms"] == 1000 and f.calls[0]["deadline_ms"] == 700


def test_edge_no_fallback_is_called_once_the_deadline_is_spent():
    clock = Clock()
    p = Stub(down("timeout"), clock=clock, cost=1.0)
    f = Stub(res())
    r = ask(Router([entry("p", p), entry("f", f, "fallback")], clock=clock), deadline_ms=1000)
    assert r.status == "unavailable" and r.reason == "deadline" and f.calls == []


def test_edge_deadline_of_one_ms_reaches_the_primary_as_one():
    p = Stub(res())
    ask(Router([entry("p", p)]), deadline_ms=1)
    assert p.calls[0]["deadline_ms"] == 1


def test_edge_huge_deadline_passes_through():
    p = Stub(res())
    ask(Router([entry("p", p)]), deadline_ms=10**9)
    assert p.calls[0]["deadline_ms"] == 10**9


def test_unit_request_fields_reach_the_client():
    p = Stub(res())
    Router([entry("p", p)]).ground("q", ["public", "public"], 500, "2025-01-01", True, ["fees"])
    kw = p.calls[0]
    assert (kw["query"], kw["as_of"], kw["include_superseded"], kw["tags"]) == (
        "q", "2025-01-01", True, ["fees"],
    )  # fmt: skip


def test_unit_scope_tags_pick_the_providers():
    cards, other = Stub(res(ids=("cards",))), Stub(res(ids=("other",)))
    router = Router([entry("cards", cards, scope={"cards"}), entry("other", other, scope=())])
    assert ask(router, tags=["cards"]).provider == "cards"  # first primary in order
    assert ask(router).provider == "other"  # untagged: only unscoped providers
    assert ask(router, tags=["loans"]).provider == "other"


def test_edge_nothing_in_scope_is_unavailable_not_none():
    router = Router([entry("cards", Stub(), scope={"cards"})])
    r = ask(router, tags=["loans"])
    assert r.status == "unavailable" and r.reason == "no_provider"


def test_edge_duplicate_labels_reach_the_client_unchanged_for_it_to_normalise():
    p = Stub(res())
    Router([entry("p", p)]).ground("q", ["public", "public"], 500)
    assert p.calls[0]["labels"] == ["public", "public"]


# --- unit: breaker inside the router --------------------------------------------------------------


def test_unit_open_breaker_skips_the_provider_and_a_probe_closes_it():
    clock = Clock()
    p = Stub(down(), down(), res(), res())
    f = Stub(res(ids=("f",)))
    router = Router([entry("p", p), entry("f", f, "fallback")], breaker_threshold=2,
                    breaker_cooldown_s=30, clock=clock)  # fmt: skip
    ask(router), ask(router)
    assert len(p.calls) == 2
    r = ask(router)
    assert len(p.calls) == 2 and r.provider == "f" and r.attempts == (("p", "breaker_open"),)
    clock.t = 31
    assert ask(router).provider == "p" and len(p.calls) == 3  # the probe
    assert ask(router).provider == "p"


def test_unit_all_breakers_open_is_unavailable_without_calling_anyone():
    p = Stub(down())
    router = Router([entry("p", p)], breaker_threshold=1)
    ask(router)
    r = ask(router)
    assert r.status == "unavailable" and r.reason == "breaker_open" and len(p.calls) == 1


def test_unit_a_rejection_does_not_open_the_breaker():
    p = Stub(*[ProviderRejected(401)] * 5)
    router = Router([entry("p", p)], breaker_threshold=2)
    for _ in range(5):
        with pytest.raises(ProviderRejected):
            ask(router)
    assert len(p.calls) == 5


# --- unit: shadows --------------------------------------------------------------------------------


def test_unit_shadow_is_recorded_and_never_returned():
    p, s = Stub(res(ids=("real",))), Stub(res(ids=("shadow-1", "shadow-2")))
    router = Router([entry("p", p), entry("s", s, "shadow")])
    r = ask(router)
    assert router.wait_shadows(5)
    assert r.provider == "p" and [e["id"] for e in r.result.evidence] == ["real"]
    (rec,) = router.records
    assert (
        rec["provider"] == "s"
        and rec["status"] == "found"
        and rec["ids"] == ["shadow-1", "shadow-2"]
    )
    assert rec["reason"] is None and rec["latency_ms"] >= 0
    router.close()


def test_unit_shadow_record_has_no_query_text():
    s = Stub(
        res("none", "not_in_corpus"), down("timeout"), ProviderRejected(401), RuntimeError(CANARY)
    )
    router = Router([entry("p", Stub()), entry("s", s, "shadow")])
    for _ in range(4):
        ask(router)
        router.wait_shadows(5)
    assert CANARY not in repr(list(router.records))
    assert sorted(r["status"] for r in router.records) == [
        "error",
        "none",
        "rejected",
        "unavailable",
    ]
    router.close()


def test_unit_a_blocked_shadow_never_delays_the_reply():
    gate = threading.Event()
    s = Stub(gate=gate)
    router = Router([entry("p", Stub()), entry("s", s, "shadow")])
    r = ask(router)  # returns while the shadow is still blocked
    assert r.status == "found" and not router.records
    assert not router.wait_shadows(0.05)
    gate.set()
    assert router.wait_shadows(5) and len(router.records) == 1
    router.close()


def test_unit_shadow_failure_never_changes_the_reply():
    router = Router([entry("p", Stub(res(), res())), entry("s", Stub(RuntimeError("x")), "shadow")])
    assert ask(router).status == "found"
    router.wait_shadows(5)
    assert ask(router).status == "found"
    router.close()


def test_edge_shadow_pool_full_drops_silently():
    gate = threading.Event()
    s = Stub(gate=gate)
    router = Router([entry("p", Stub()), entry("s", s, "shadow")], shadow_slots=1)
    first, second, third = ask(router), ask(router), ask(router)
    assert [r.status for r in (first, second, third)] == ["found"] * 3
    assert router.shadow_dropped == 2 and len(s.calls) <= 1
    gate.set()
    assert router.wait_shadows(5) and len(router.records) == 1
    assert ask(router).status == "found"  # a freed slot takes the next shadow
    assert router.wait_shadows(5) and len(router.records) == 2
    router.close()


def test_unit_shadow_gets_the_full_deadline_and_its_own_breaker():
    s = Stub(down(), down())
    router = Router([entry("p", Stub()), entry("s", s, "shadow")], breaker_threshold=2)
    for _ in range(3):
        ask(router, deadline_ms=700)
        router.wait_shadows(5)
    assert [c["deadline_ms"] for c in s.calls] == [700, 700]
    assert [r["reason"] for r in router.records] == ["http_503", "http_503", "breaker_open"]
    router.close()


def test_unit_closed_router_still_replies():
    router = Router([entry("p", Stub()), entry("s", Stub(), "shadow")])
    router.close()
    assert ask(router).status == "found"


# --- integration: router over real HTTP and the fault fake ---------------------------------------


@pytest.fixture
def two():
    with FakeProvider(name="primary") as p, FakeProvider(name="second") as f:
        yield p, f


def http_router(two, **kw):
    p, f = two
    return Router([
        entry("primary", GroundClient(p.url, p.token, timeout_s=0.5)),
        entry("second", GroundClient(f.url, f.token, timeout_s=0.5), "fallback"),
    ], **kw)  # fmt: skip


@pytest.mark.parametrize(
    "mode",
    ["5xx", "429", "malformed", "empty_body", "oversize", "wrong_label", "unlabelled",
     "sha_mismatch", "bad_status", "found_no_evidence", "slow"],
)  # fmt: skip
def test_int_every_fault_falls_through_to_the_fallback(two, mode):
    p, f = two
    p.mode, p.delay = mode, 2.0
    r = ask(http_router(two))
    assert r.status == "found" and r.provider == "second" and r.attempts[0][0] == "primary"
    assert f.calls == 1


def test_int_primary_none_over_http_never_reaches_the_fallback(two):
    p, f = two
    p.mode = "none"
    r = ask(http_router(two))
    assert r.status == "none" and f.calls == 0


def test_int_unavailable_is_not_none_when_both_are_down(two):
    p, f = two
    p.mode = f.mode = "5xx"
    r = ask(http_router(two))
    assert r.status == "unavailable" and r.result is None


def test_int_wrong_label_evidence_never_leaves_the_router(two):
    p, f = two
    p.mode = f.mode = "wrong_label"
    r = ask(http_router(two))
    assert r.status == "unavailable" and r.result is None


def test_int_registration_refuses_a_provider_on_another_contract_major(two):
    p, _ = two
    p.contract = "1.0"
    with pytest.raises(ContractMismatch):
        http_router(two)
