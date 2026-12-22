"""The host router against two providers that differ on purpose.

A is a stand-in for citetrail (labels public and verified, limit 500). B is a stand-in for
citesearch or citemind: other name, other labels, other limit, replies with fields and values A
never sends. Tests named test_finding_* pin what the host does where that is a gap; the desired
behaviour is a strict xfail beside them.
"""

import pytest

from hostkit.client import GroundClient
from hostkit.fakes import FakeProvider, evidence
from hostkit.router import Router

LABELS = ["public"]
ASK = {"query": "What is the late fee?", "labels": LABELS, "deadline_ms": 3000}


@pytest.fixture
def fakes():
    made = []

    def make(**kw):
        kw.setdefault("token", "t")
        f = FakeProvider(**kw)
        f.__enter__()
        made.append(f)
        return f

    yield make
    for f in made:
        f.stop()


def entry(fake, role="primary", scope=(), timeout_s=5.0):
    return {
        "name": fake.name, "client": GroundClient(fake.url, "t", timeout_s=timeout_s),
        "role": role, "scope": scope,
    }  # fmt: skip


def router(*entries, **kw):
    r = Router(list(entries), **kw)
    return r


def ask(r, **over):
    return r.ground(**(ASK | over))


# 1. labels --------------------------------------------------------------------------------


def test_evidence_with_a_label_the_host_does_not_know_is_unavailable_and_the_chain_moves_on(fakes):
    b = fakes(name="citesearch", answer={"evidence": [evidence("HR ONLY.", ["public", "hr"])]})
    a = fakes(name="citetrail", text="The late fee is £12.")
    reply = ask(router(entry(b), entry(a, "fallback")))
    assert reply.status == "found" and reply.provider == "citetrail"
    assert reply.attempts == (("citesearch", "labels"),)
    assert "HR ONLY" not in str(reply)


def test_finding_a_provider_that_declares_no_label_the_host_uses_is_registered_anyway(fakes):
    b = fakes(name="citesearch", caps={"labels": ["open", "staff"]})
    reply = ask(router(entry(b)))  # the host asks for "public", which B never declared
    assert reply.status == "found" and b.calls == 1


@pytest.mark.xfail(strict=True, reason="no host checks declared labels against the labels it sends")
def test_a_provider_whose_declared_labels_miss_the_host_labels_is_refused_at_registration(fakes):
    b = fakes(name="citesearch", caps={"labels": ["open", "staff"]})
    with pytest.raises(ValueError):
        router(entry(b))


# 2. query length --------------------------------------------------------------------------


def test_a_query_inside_the_providers_limit_is_answered(fakes):
    b = fakes(name="citesearch", caps={"limits": {"max_query_chars": 120}})
    assert ask(router(entry(b)), query="q" * 100).status == "found"


def test_finding_a_query_over_the_providers_limit_is_sent_and_comes_back_as_a_final_none(fakes):
    b = fakes(name="citesearch", caps={"limits": {"max_query_chars": 120}})
    a = fakes(name="citetrail")  # would take 200 characters
    reply = ask(router(entry(b), entry(a, "fallback")), query="q" * 200)
    assert (reply.status, reply.result.reason, reply.provider) == (
        "none",
        "input_too_long",
        "citesearch",
    )
    assert b.calls == 1 and a.calls == 0 and reply.cacheable


@pytest.mark.xfail(
    strict=True, reason="hostkit never reads limits.max_query_chars; input_too_long is final"
)
def test_a_query_too_long_for_the_primary_but_not_the_fallback_is_answered_by_the_fallback(fakes):
    b = fakes(name="citesearch", caps={"limits": {"max_query_chars": 120}})
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")), query="q" * 200)
    assert reply.status == "found" and reply.provider == "citetrail"


# 3. unknown fields and values -------------------------------------------------------------


def test_extra_fields_on_the_reply_and_on_evidence_are_ignored(fakes):
    item = evidence("The late fee is £12.", ["public"]) | {"future": {"x": 1}, "rank": 3}
    b = fakes(name="citesearch", answer={"future_top": [1], "evidence": [item]})
    reply = ask(router(entry(b)))
    assert reply.status == "found" and reply.provider == "citesearch"


@pytest.mark.parametrize("mode", ["found", "none"])
def test_an_unknown_status_is_unavailable_and_the_chain_moves_on(fakes, mode):
    b = fakes(name="citesearch", mode=mode, answer={"status": "partial"})  # not in the contract
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")))
    assert reply.status == "found" and reply.provider == "citetrail"
    assert reply.attempts == (("citesearch", "schema"),)


# v0.1 made an unknown reason unavailable too. v0.2 B3: on a none it is a final none that is
# never cached; on a found it is an unknown field and is ignored.
def test_an_unknown_reason_on_a_none_is_final_and_not_cached(fakes):
    b = fakes(name="citesearch", mode="none", answer={"reason": "rate_limited"})
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")))
    assert (reply.status, reply.provider, reply.cacheable) == ("none", "citesearch", False)
    assert reply.result.reason == "rate_limited" and a.calls == 0


def test_a_reason_on_a_found_is_ignored(fakes):
    b = fakes(name="citesearch", answer={"reason": "rate_limited"})
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")))
    assert (reply.status, reply.provider) == ("found", "citesearch") and a.calls == 0


# 4. latency -------------------------------------------------------------------------------


def test_a_slow_provider_opens_its_own_breaker_and_not_the_others(fakes):
    b = fakes(name="citesearch", mode="slow", delay=0.6)
    a = fakes(name="citetrail")
    r = router(entry(b, scope={"b"}), entry(a, scope={"a"}), breaker_cooldown_s=60.0)
    # v0.2 S9: the socket timeout comes from deadline_ms, not timeout_s, so the deadline is short
    for _ in range(3):
        assert ask(r, tags=["b"], deadline_ms=100).status == "unavailable"
    assert ask(r, tags=["b"], deadline_ms=100).reason == "breaker_open" and b.calls == 3
    assert ask(r, tags=["a"]).status == "found"  # A: own breaker, still closed
    breakers = {p["name"]: p["breaker"].state for p in r.providers}
    assert breakers == {"citesearch": "open", "citetrail": "closed"}


def test_finding_one_slow_primary_uses_the_whole_deadline_and_the_fallback_gets_none_of_it(fakes):
    b = fakes(name="citesearch", mode="slow", delay=1.5)
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")), deadline_ms=500)
    assert reply.status == "unavailable" and a.calls == 0
    assert reply.attempts[-1] == ("citetrail", "deadline")


@pytest.mark.xfail(
    strict=True, reason="no time is kept back for the fallback (Synapse keeps 0.4 s)"
)
def test_a_slow_primary_leaves_the_fallback_time_to_answer(fakes):
    b = fakes(name="citesearch", mode="slow", delay=1.5)
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")), deadline_ms=500)
    assert reply.status == "found" and reply.provider == "citetrail"


# 5. ids -----------------------------------------------------------------------------------


# Finding in v0.1: B's id came back as sent, in citetrail's namespace, so two providers' ids for
# different text collided. v0.2 B4: the host-config name is the namespace and the host rewrites it.
def test_a_providers_ids_are_put_in_its_own_host_config_namespace(fakes):
    a = fakes(name="citetrail", ev_id="citetrail:fees-cards@2026-01-01")
    b = fakes(name="citesearch", ev_id="citetrail:fees-cards@2026-01-01", text="Another fee.")
    ra, rb = ask(router(entry(a))), ask(router(entry(b)))
    assert ra.result.evidence[0]["id"] == "citetrail:fees-cards@2026-01-01"
    assert rb.result.evidence[0]["id"] == "citesearch:fees-cards@2026-01-01"


@pytest.mark.xfail(
    strict=True, reason="v0.2 B4 allows rewrite or check: hostkit rewrites the prefix instead"
)
def test_an_id_outside_the_providers_own_namespace_is_unavailable(fakes):
    b = fakes(name="citesearch", ev_id="citetrail:fees-cards@2026-01-01")
    assert ask(router(entry(b))).status == "unavailable"


def test_two_providers_declared_under_one_name_are_refused(fakes):
    a, b = fakes(name="citetrail"), fakes(name="citetrail")
    with pytest.raises(ValueError):
        router(entry(a), entry(b, "fallback"))


# 6. one down, one up ----------------------------------------------------------------------


def down_entry(name):
    dead = FakeProvider()  # a port that was open and is closed
    url = dead.url
    return {"name": name, "client": GroundClient(url, "t", timeout_s=0.5), "role": "fallback"}


# Finding in v0.1: a fallback down at start raised ProviderUnavailable from Router.__init__.
# v0.2 B2: registration is lazy; the down provider is unavailable with reason caps_unknown.
def test_a_fallback_that_is_down_at_start_is_caps_unknown_when_asked(fakes):
    a = fakes(name="citetrail")
    r = router(entry(a), down_entry("citesearch"))
    a.mode = "5xx"
    reply = ask(r)
    assert reply.status == "unavailable"
    assert reply.attempts == (("citetrail", "http_503"), ("citesearch", "caps_unknown"))


def test_a_fallback_that_is_down_at_start_does_not_stop_the_primary(fakes):
    a = fakes(name="citetrail")
    r = router(entry(a), down_entry("citesearch"))
    assert ask(r).status == "found"


def test_a_provider_that_goes_down_after_start_is_skipped_and_the_other_answers(fakes):
    a, b = fakes(name="citetrail"), fakes(name="citesearch")
    r = router(entry(a), entry(b, "fallback"))
    a.mode = "5xx"
    reply = ask(r)
    assert reply.provider == "citesearch" and reply.attempts == (("citetrail", "http_503"),)
    b.mode = "5xx"
    assert ask(r).status == "unavailable"  # both down: never "none"


# 7. routing -------------------------------------------------------------------------------


def test_a_none_from_the_primary_is_final_and_the_fallback_is_never_asked(fakes):
    b = fakes(name="citesearch", mode="none")
    a = fakes(name="citetrail")
    reply = ask(router(entry(b), entry(a, "fallback")))
    assert (reply.status, reply.provider, reply.cacheable) == ("none", "citesearch", True)
    assert a.calls == 0


def test_a_none_for_one_scope_does_not_reach_the_other_providers_scope(fakes):
    b = fakes(name="citesearch", mode="none")
    a = fakes(name="citetrail")
    r = router(entry(b, scope={"b"}), entry(a, scope={"a"}))
    assert ask(r, tags=["b"]).status == "none" and a.calls == 0
    assert ask(r, tags=["a"]).provider == "citetrail"
