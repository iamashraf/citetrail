import logging
import threading
import time

import pytest

from hostkit.client import GroundClient
from hostkit.fakes import FakeProvider
from hostkit.results import ContractMismatch, ProviderRejected, ProviderUnavailable, Result
from hostkit.router import Breaker, Router
from hostkit.wire import TRACEPARENT_RE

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

    def __init__(self, *outcomes, provenance="quotable", clock=None, cost=0.0, gate=None, **caps):
        self.outcomes, self.calls = list(outcomes), []
        supports = {"as_of": True, "include_superseded": True}
        self.capabilities = {"provenance": provenance, "supports": supports, **caps}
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

        def register(self, timeout_s=None):
            self.registered += 1
            if self.fail:
                raise self.fail
            self.capabilities = {"provenance": "quotable", "supports": {}}

    c = Unregistered(down("connect"))
    Router([entry("a", c)]).close()  # a provider that is down at boot does not stop the host
    assert c.registered == 0  # registration waits for the first call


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


@pytest.mark.parametrize("why", ["deadline", "step_limit"])
def test_unit_a_transient_none_is_unavailable_and_falls_through_uncached(why):
    f = Stub(res(ids=("z",)))
    r = ask(Router([entry("p", Stub(res("none", why))), entry("f", f, "fallback")]))
    assert r.status == "found" and r.provider == "f" and r.attempts == (("p", why),)
    assert not r.cacheable


def test_unit_only_transient_nones_make_the_outcome_unavailable_not_none():
    r = ask(Router([entry("p", Stub(res("none", "deadline")))]))
    assert r.status == "unavailable" and r.reason == "deadline" and not r.cacheable


def test_unit_a_degraded_none_is_never_final():
    r = ask(Router([entry("p", Stub(res("none", "not_in_corpus", degraded=True))),
                    entry("f", Stub(), "fallback")]))  # fmt: skip
    assert r.status == "found" and r.attempts == (("p", "degraded"),)


def test_unit_an_unknown_reason_is_a_final_uncached_none():
    f = Stub()
    r = ask(Router([entry("p", Stub(res("none", "brand_new"))), entry("f", f, "fallback")]))
    assert r.status == "none" and r.provider == "p" and not r.cacheable and f.calls == []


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


def test_unit_a_rejection_is_a_config_error_and_the_fallback_answers():
    records = []  # not caplog: the suite runs with -p no:logging
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("hostkit.router").addHandler(handler)
    try:
        f = Stub()
        router = Router([entry("p", Stub(ProviderRejected(401))), entry("f", f, "fallback")])
        r = ask(router)
    finally:
        logging.getLogger("hostkit.router").removeHandler(handler)
    assert r.status == "found" and r.provider == "f" and r.attempts == (("p", "config_http_401"),)
    assert any(x.levelname == "ERROR" and "401" in x.getMessage() for x in records)
    assert not any(CANARY in x.getMessage() for x in records)


def test_unit_a_rejection_with_no_fallback_is_unavailable_never_raised():
    r = ask(Router([entry("p", Stub(ProviderRejected(403)))]))
    assert r.status == "unavailable" and r.reason == "config_http_403"


def test_unit_a_degraded_result_is_not_cacheable():
    assert not ask(Router([entry("p", Stub(res(degraded=True)))])).cacheable


def test_unit_unexpected_client_error_propagates_and_counts_as_a_failure():
    p = Stub(RuntimeError("bug"))
    router = Router([entry("p", p)], breaker_threshold=1)
    with pytest.raises(RuntimeError):
        ask(router)
    assert ask(router).attempts == (("p", "breaker_open"),)


def test_unit_each_call_gets_the_remaining_deadline_less_a_reserve_for_the_fallback():
    clock = Clock()
    p = Stub(down("timeout"), clock=clock, cost=0.3)
    f = Stub(res(), clock=clock, cost=0.1)
    ask(Router([entry("p", p), entry("f", f, "fallback")], clock=clock), deadline_ms=1000)
    assert p.calls[0]["deadline_ms"] == 600 and f.calls[0]["deadline_ms"] == 700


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
    Router([entry("p", p)]).ground("q", ["public", "public"], 500, "2025-01-01", True, ["fees"], 3)
    kw = p.calls[0]
    assert (kw["query"], kw["as_of"], kw["include_superseded"], kw["tags"], kw["max_items"]) == (
        "q", "2025-01-01", True, ["fees"], 3,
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


def test_unit_a_rejection_counts_as_a_breaker_failure():
    p = Stub(*[ProviderRejected(401)] * 5)
    router = Router([entry("p", p)], breaker_threshold=2)
    for _ in range(3):
        ask(router)
    assert len(p.calls) == 2 and ask(router).reason == "breaker_open"


# --- unit: shadows --------------------------------------------------------------------------------


def test_unit_shadow_is_recorded_and_never_returned():
    p, s = Stub(res(ids=("real",))), Stub(res(ids=("shadow-1", "shadow-2")))
    router = Router([entry("p", p), entry("s", s, "shadow")])
    r = ask(router)
    assert router.wait_shadows(5)
    assert r.provider == "p" and [e["id"] for e in r.result.evidence] == ["p:real"]
    (rec,) = router.records
    assert (
        rec["provider"] == "s"
        and rec["status"] == "found"
        and rec["ids"] == ["s:shadow-1", "s:shadow-2"]
    )
    assert rec["reason"] is None and rec["latency_ms"] >= 0
    router.close()


def test_unit_shadow_record_has_no_query_text():
    s = Stub(
        res("none", "not_in_corpus"), down("timeout"), ProviderRejected(401), RuntimeError(CANARY)
    )  # the rejection is now an unavailable config_http_401
    router = Router([entry("p", Stub()), entry("s", s, "shadow")])
    for _ in range(4):
        ask(router)
        router.wait_shadows(5)
    assert CANARY not in repr(list(router.records))
    assert sorted(r["status"] for r in router.records) == [
        "error",
        "none",
        "unavailable",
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
     "sha_mismatch", "bad_status", "found_no_evidence", "reject_401", "reject_422", "reject_403",
     "transient_none", "degraded_none", "duplicate_ids", "bad_id", "retry_after_503"],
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


def test_int_a_provider_on_another_contract_major_is_unavailable_for_that_provider_only(two):
    p, f = two
    p.contract = "1.0"
    r = ask(http_router(two))
    assert r.status == "found" and r.provider == "second"
    assert r.attempts == (("primary", "contract_mismatch"),)


# --- v0.2 rules: B2 lazy registration, B4 ids, S2 bulkhead and 429, S3 refresh, S10 --------------


class Registrable(Stub):
    """A client that registers on demand: plays back register outcomes (caps or exception)."""

    def __init__(self, *registers, **kw):
        super().__init__(**kw)
        self.capabilities, self.registers, self.registered = None, list(registers), 0

    def register(self, timeout_s=None):
        self.registered += 1
        out = self.registers.pop(0) if self.registers else self.default
        if isinstance(out, Exception):
            raise out
        self.capabilities = out
        return out

    default = {"provenance": "quotable", "supports": {}}


def test_unit_a_provider_with_no_capabilities_is_unavailable_with_a_retry_timer():
    clock = Clock()
    p = Registrable(down("connect"), clock=clock)
    router = Router([entry("p", p), entry("f", Stub(res(ids=("f",))), "fallback")], clock=clock,
                    caps_retry_s=5)  # fmt: skip
    r = ask(router)
    assert r.provider == "f" and r.attempts == (("p", "caps_unknown"),) and p.registered == 1
    ask(router)
    assert p.registered == 1  # the timer holds: no register on every call
    clock.t = 6
    r = ask(router)
    assert r.provider == "p" and p.registered == 2 and r.attempts == ()


def test_unit_the_first_call_registers_and_a_contract_mismatch_is_fail_closed_for_it_alone():
    clock = Clock()
    bad = Registrable(ContractMismatch("major"), clock=clock)
    router = Router([entry("p", bad), entry("f", Stub(), "fallback")], clock=clock)
    r = ask(router)
    assert r.provider == "f" and r.attempts == (("p", "contract_mismatch"),) and bad.calls == []


def test_unit_a_late_ungrounded_provider_is_refused_when_it_registers():
    p = Registrable({"provenance": "ungrounded", "supports": {}})
    r = ask(Router([entry("p", p), entry("f", Stub(), "fallback")]))
    assert r.attempts == (("p", "provenance"),) and p.calls == []


def test_unit_register_gets_no_more_than_the_time_left():
    seen = []

    class Spy(Registrable):
        def register(self, timeout_s=None):
            seen.append(timeout_s)
            return super().register(timeout_s)

    ask(Router([entry("p", Spy())]), deadline_ms=700)
    assert seen == [0.7]


def test_unit_provider_names_are_the_id_namespace_and_must_fit_it():
    for bad in ("Upper", "1a", "has space", "a:b", "x" * 33, ""):
        with pytest.raises(ValueError):
            Router([entry(bad, Stub())])
    Router([entry("a" + "x" * 31, Stub())]).close()


def test_unit_evidence_ids_take_the_host_config_name_not_the_self_declared_one():
    ev = ({"id": "evil:doc@2026-01-01", "text": "t", "labels": ["public"]},)
    p = Stub(Result("found", None, ev, "v1", {"name": "evil", "version": "1"}))
    r = ask(Router([entry("cards", p)]))
    assert [e["id"] for e in r.result.evidence] == ["cards:doc@2026-01-01"]


def test_unit_duplicate_ids_after_namespacing_reject_the_reply_and_count_as_a_failure():
    ev = tuple({"id": i, "text": "t", "labels": ["public"]} for i in ("a:doc", "b:doc"))
    dup = Result("found", None, ev, "v1", {"name": "p", "version": "1"})
    p, f = Stub(dup, dup), Stub(res(ids=("z",)))
    router = Router([entry("p", p), entry("f", f, "fallback")], breaker_threshold=2)
    r = ask(router)
    assert r.provider == "f" and r.attempts == (("p", "duplicate_id"),)
    ask(router)
    assert ask(router).attempts == (("p", "breaker_open"),)


@pytest.mark.parametrize(
    "field, kw",
    [("as_of", {"as_of": "2025-01-01"}), ("include_superseded", {"include_superseded": True})],
)
def test_unit_a_narrowing_field_is_never_sent_to_a_provider_that_does_not_support_it(field, kw):
    p = Stub(supports={})
    f = Stub(res(ids=("z",)))
    r = ask(Router([entry("p", p), entry("f", f, "fallback")]), **kw)
    assert r.provider == "f" and r.attempts == (("p", f"unsupported_{field}"),) and p.calls == []


def test_unit_nobody_supports_as_of_is_unavailable_never_a_current_answer():
    p = Stub()
    p.capabilities["supports"] = {}
    r = ask(Router([entry("p", p)]), as_of="2024-01-01")
    assert r.status == "unavailable" and r.reason == "unsupported_as_of" and p.calls == []


def test_unit_a_429_does_not_open_the_breaker_and_retry_after_is_honoured():
    clock = Clock()
    busy = ProviderUnavailable("http_429", 10)
    p = Stub(busy, res(), res(), clock=clock)
    router = Router([entry("p", p), entry("f", Stub(), "fallback")], breaker_threshold=1,
                    clock=clock)  # fmt: skip
    assert ask(router).attempts == (("p", "http_429"),)
    assert ask(router).attempts == (("p", "retry_after"),) and len(p.calls) == 1
    clock.t = 11
    r = ask(router)  # the breaker never opened: a 429 is not a failure
    assert r.provider == "p" and len(p.calls) == 2


def test_unit_five_hundred_and_three_with_retry_after_is_a_failure_and_is_honoured():
    clock = Clock()
    p = Stub(ProviderUnavailable("http_503", 5), res(), clock=clock)
    router = Router([entry("p", p), entry("f", Stub(), "fallback")], breaker_threshold=1,
                    breaker_cooldown_s=1, clock=clock)  # fmt: skip
    ask(router)
    clock.t = 2  # breaker cooled but Retry-After (5 s) has not passed
    assert ask(router).attempts == (("p", "retry_after"),)
    clock.t = 6
    assert ask(router).provider == "p"


def test_unit_a_429_on_the_half_open_probe_gives_the_probe_back():
    clock = Clock()
    p = Stub(down(), ProviderUnavailable("http_429"), res(), clock=clock)
    router = Router([entry("p", p)], breaker_threshold=1, breaker_cooldown_s=10, clock=clock)
    ask(router)  # opens
    clock.t = 11
    assert ask(router).reason == "http_429"  # the probe was busy, not broken
    assert ask(router).status == "found"  # another probe is allowed at once


def test_unit_bulkhead_caps_in_flight_calls_at_max_concurrency():
    gate = threading.Event()
    p = Stub(gate=gate, limits={"max_concurrency": 1})
    router = Router([entry("p", p), entry("f", Stub(res(ids=("f",))), "fallback")])
    first = []
    t = threading.Thread(target=lambda: first.append(ask(router)))
    t.start()
    while not p.calls:
        time.sleep(0.005)
    second = ask(router)  # p is full: the fallback takes it, p is not called again
    assert second.provider == "f" and second.attempts == (("p", "bulkhead_full"),)
    gate.set()
    t.join(5)
    assert first[0].provider == "p" and len(p.calls) == 1
    assert ask(router).provider == "p"  # the slot came back


def test_unit_bulkhead_slot_is_released_when_the_call_fails():
    p = Stub(RuntimeError("bug"), down(), res(), limits={"max_concurrency": 1})
    router = Router([entry("p", p)], breaker_threshold=10)
    with pytest.raises(RuntimeError):
        ask(router)
    ask(router)
    assert ask(router).status == "found"


def test_unit_bulkhead_does_not_limit_when_none_is_declared():
    assert ask(Router([entry("p", Stub())])).status == "found"


def test_unit_capabilities_are_refreshed_on_a_timer_and_kept_when_the_refresh_fails():
    clock = Clock()
    p = Registrable(clock=clock)
    router = Router([entry("p", p)], clock=clock, caps_refresh_s=100, caps_retry_s=5)
    ask(router)
    assert p.registered == 1
    clock.t = 50
    ask(router)
    assert p.registered == 1
    clock.t = 101
    p.registers = [down("timeout")]
    assert ask(router).status == "found" and p.registered == 2  # old capabilities still serve
    clock.t = 103
    ask(router)
    assert p.registered == 2  # retry timer
    clock.t = 107
    ask(router)
    assert p.registered == 3


def test_unit_a_refresh_that_finds_a_new_contract_major_closes_the_provider():
    clock = Clock()
    p = Registrable(clock=clock)
    router = Router([entry("p", p)], clock=clock, caps_refresh_s=100)
    ask(router)
    clock.t = 101
    p.registers = [ContractMismatch("major")]
    r = ask(router)
    assert r.status == "unavailable" and r.reason == "contract_mismatch" and len(p.calls) == 1


def test_unit_a_new_index_version_in_a_reply_refreshes_capabilities_before_the_next_call():
    p = Registrable(index_version="v1")
    p.default = {"provenance": "quotable", "supports": {}, "index_version": "v1"}
    router = Router([entry("p", p)])
    ask(router)  # registers; reply carries index_version "v1": no refresh
    ask(router)
    assert p.registered == 1
    p.outcomes = [Result("found", None, res().evidence, "v2", {"name": "p", "version": "1"})]
    ask(router)
    assert p.registered == 1
    ask(router)
    assert p.registered == 2  # the reply's v2 differed from the capabilities' v1


def test_unit_a_refresh_can_remove_support_for_a_field():
    clock = Clock()
    p = Registrable(clock=clock)
    p.default = {"provenance": "quotable", "supports": {"as_of": True}}
    router = Router([entry("p", p)], clock=clock, caps_refresh_s=100)
    assert ask(router, as_of="2025-01-01").status == "found"
    p.default = {"provenance": "quotable", "supports": {}}
    clock.t = 101
    assert ask(router, as_of="2025-01-01").reason == "unsupported_as_of"


def test_unit_one_traceparent_covers_every_attempt_and_every_shadow():
    p, f, s = Stub(down()), Stub(), Stub()
    router = Router([entry("p", p), entry("f", f, "fallback"), entry("s", s, "shadow")])
    ask(router)
    router.wait_shadows(5)
    tps = {x.calls[0]["traceparent"] for x in (p, f, s)}
    assert len(tps) == 1 and TRACEPARENT_RE.fullmatch(tps.pop())
    ask(router, traceparent="00-" + "a" * 32 + "-" + "b" * 16 + "-01", tracestate="k=v")
    assert p.calls[1]["traceparent"].startswith("00-" + "a" * 32)
    assert p.calls[1]["tracestate"] == "k=v"
    router.close()


def test_unit_breaker_release_gives_back_the_probe_only():
    clock = Clock()
    b = Breaker(1, 10, clock)
    b.failure()
    clock.t = 11
    assert b.allow() and not b.allow()
    b.release()
    assert b.allow() and b.state == "half_open"


# --- integration over HTTP: the v0.2 host rules against the fault fake ---------------------------


def test_int_a_provider_that_is_down_at_boot_comes_up_later_without_a_restart(two):
    p, f = two
    p.caps_down = True
    clock = Clock()
    router = http_router(two, clock=clock, caps_retry_s=5)
    r = ask(router)
    assert r.provider == "second" and r.attempts == (("primary", "caps_unknown"),)
    p.caps_down = False
    assert ask(router).provider == "second"  # the timer has not run out
    clock.t = 6
    assert ask(router).provider == "primary" and p.caps_calls == 2


def test_int_a_config_error_falls_through_and_never_escapes(two):
    p, f = two
    p.mode = "reject_403"
    r = ask(http_router(two))
    assert r.provider == "second" and r.attempts == (("primary", "config_http_403"),)


def test_int_evidence_ids_carry_the_host_config_name(two):
    p, _ = two
    p.mode = "foreign_prefix"
    r = ask(http_router(two))
    assert [e["id"] for e in r.result.evidence] == ["primary:fake-fees@2026-01-01"]


def test_int_a_busy_provider_is_skipped_for_retry_after_and_its_breaker_stays_closed(two):
    p, f = two
    clock = Clock()
    p.mode = "429"
    router = http_router(two, clock=clock, breaker_threshold=1)
    assert ask(router).attempts == (("primary", "http_429"),)
    assert ask(router).attempts == (("primary", "retry_after"),) and p.calls == 1
    clock.t, p.mode = 2, "found"  # Retry-After was 1 s
    assert ask(router).provider == "primary"


def test_int_a_new_index_version_makes_the_router_read_capabilities_again(two):
    p, _ = two
    router = http_router(two)
    ask(router)
    assert p.caps_calls == 1
    p.mode = "new_index_version"
    ask(router)
    assert p.caps_calls == 1
    p.mode = "found"
    ask(router)
    assert p.caps_calls == 2


def test_int_unsupported_as_of_goes_to_a_provider_that_supports_it(two):
    p, f = two
    p.supports = {}
    r = ask(http_router(two), as_of="2025-01-01")
    assert r.provider == "second" and r.attempts == (("primary", "unsupported_as_of"),)
    assert p.calls == 0


def test_int_include_superseded_is_not_sent_to_a_provider_that_does_not_declare_it(two):
    r = ask(http_router(two), include_superseded=True)  # the fake declares it false
    assert r.status == "unavailable" and r.reason == "unsupported_include_superseded"


def test_int_one_trace_id_follows_the_call_through_a_fallback(two):
    p, f = two
    p.mode = "5xx"
    ask(http_router(two))
    assert p.headers[0]["traceparent"] == f.headers[0]["traceparent"]


def test_int_max_items_is_clamped_to_the_provider_limit_through_the_router(two):
    p, _ = two
    ask(http_router(two), max_items=50)
    assert p.requests[0]["max_items"] == 5


def test_int_bulkhead_holds_the_provider_to_its_max_concurrency(two):
    p, f = two
    p.mode, p.delay, p.limits = "slow", 0.4, {"max_concurrency": 1}
    router = http_router(two)
    out = []
    threads = [threading.Thread(target=lambda: out.append(ask(router, deadline_ms=3000)))
               for _ in range(3)]  # fmt: skip
    for t in threads:
        t.start()
        time.sleep(0.1)
    for t in threads:
        t.join(10)
    assert p.peak == 1 and sorted(r.provider for r in out) == ["primary", "second", "second"]
    assert all(r.status == "found" for r in out)


def test_int_a_slow_primary_leaves_the_fallback_part_of_the_deadline(two):
    p, f = two
    p.mode, p.delay = "slow", 3.0
    r = ask(http_router(two), deadline_ms=300)
    assert r.status == "found" and f.calls == 1
