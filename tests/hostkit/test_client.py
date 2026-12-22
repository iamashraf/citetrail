import datetime
import hashlib
import json
import re
import socket
import threading
import time

import pytest

from hostkit.client import GroundClient, _ConnectError
from hostkit.fakes import FakeProvider, evidence
from hostkit.results import ContractMismatch, ProviderRejected, ProviderUnavailable
from hostkit.wire import TRACEPARENT_RE, parse_capabilities, parse_response

TOKEN = "fake-token"
PUBLIC = {"public"}


def body(**over) -> bytes:
    ok = {"status": "found", "index_version": "v1", "provider": {"name": "p", "version": "1"},
          "evidence": [evidence("The fee is £12.", ["public"])]}  # fmt: skip
    return json.dumps({**ok, **over}).encode()


def none(**over) -> bytes:
    return body(**{"status": "none", "reason": "not_in_corpus", "evidence": [], **over})


def good(**over):
    return json.loads(body(**over))


@pytest.fixture
def fake():
    with FakeProvider() as f:
        yield f


def client(fake, **kw):
    return GroundClient(fake.url, kw.pop("token", TOKEN), **kw)


def ground(c, labels=("public",), deadline_ms=2000, **kw):
    return c.ground("late fee?", list(labels), deadline_ms, **kw)


def reason(call):
    with pytest.raises(ProviderUnavailable) as err:
        call()
    return err.value.reason


# --- unit: response schema -------------------------------------------------------------------


def test_unit_parse_found_and_none():
    got = parse_response(body(), PUBLIC, False)
    assert got.status == "found" and got.evidence[0]["id"] == "fake:fake-fees@2026-01-01"
    assert got.cacheable and not got.degraded
    gone = parse_response(none(), PUBLIC, False)
    assert gone.status == "none" and gone.reason == "not_in_corpus" and gone.evidence == ()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(status="maybe"),
        lambda b: b.pop("status"),
        lambda b: b.pop("provider"),
        lambda b: b.update(provider={"name": "p"}),
        lambda b: b.pop("index_version"),
        lambda b: b.update(index_version=3),
        lambda b: b.pop("evidence"),
        lambda b: b.update(evidence="x"),
        lambda b: b.update(evidence=[]),  # found with nothing to quote
        lambda b: b.update(evidence=["x"]),
        lambda b: b.update(degraded="yes"),
        lambda b: b.update(low_confidence=1),
        lambda b: b.update(reason=7),
        lambda b: b["evidence"][0].update(id="Not A Valid Id"),
        lambda b: b["evidence"][0].update(id="nocolon"),
        lambda b: b.update(status="none", evidence=[]),  # none without a reason
        lambda b: b.update(status="none", reason="not_in_corpus"),  # none that carries evidence
        lambda b: b["evidence"][0].pop("text"),
        lambda b: b["evidence"][0].update(text=""),
        lambda b: b["evidence"][0].update(id=""),
        lambda b: b["evidence"][0].pop("document_id"),
        lambda b: b["evidence"][0].update(labels="public"),
        lambda b: b["evidence"][0].update(labels=[1]),
        lambda b: b["evidence"][0].update(score=True),
        lambda b: b["evidence"][0].update(superseded_by=3),
        lambda b: b["evidence"][0].update(tags="x"),
        lambda b: b["evidence"][0].update(sha256="0" * 64),
        lambda b: b["evidence"][0].update(text="The fee is £13."),  # text changed, sha kept
    ],
)
def test_unit_schema_violations_are_unavailable(mutate):
    b = good()
    mutate(b)
    with pytest.raises(ProviderUnavailable):
        parse_response(json.dumps(b).encode(), PUBLIC, False)


@pytest.mark.parametrize(
    "raw", [b"", b"null", b"[]", b"42", b'"x"', b"{", b"\xff\xfe", b"[" * 100000]
)
def test_edge_unparseable_bodies_are_unavailable(raw):
    assert reason(lambda: parse_response(raw, PUBLIC, False)) in ("json", "schema")


def test_edge_lone_surrogate_in_text_is_unavailable_not_a_crash():
    b = good()
    b["evidence"][0]["text"] = "bad " + chr(0xD800) + " text"
    assert reason(lambda: parse_response(json.dumps(b).encode(), PUBLIC, False)) == "schema"


def test_edge_unicode_evidence_verifies_by_utf8_sha():
    text = "Gebühr £12 – 手数料 ✓ e" + chr(0x301) + " 🙂"
    b = good(evidence=[evidence(text, ["public"])])
    got = parse_response(json.dumps(b, ensure_ascii=False).encode(), PUBLIC, False)
    assert got.evidence[0]["text"] == text
    assert got.evidence[0]["sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_edge_uppercase_sha_hex_is_accepted():
    b = good()
    b["evidence"][0]["sha256"] = b["evidence"][0]["sha256"].upper()
    assert parse_response(json.dumps(b).encode(), PUBLIC, False).status == "found"


def test_edge_empty_evidence_is_fine_for_none_only():
    assert parse_response(none(), PUBLIC, False).evidence == ()
    assert reason(lambda: parse_response(body(evidence=[]), PUBLIC, False)) == "schema"


@pytest.mark.parametrize(
    "labels, allowed",
    [
        (["verified"], PUBLIC),  # another document's label
        (["public", "verified"], PUBLIC),  # ALL labels must be allowed
        ([], PUBLIC),  # unlabelled is visible to nobody
        (["Public"], PUBLIC),  # labels are exact
        (["public"], set()),
    ],
)
def test_unit_evidence_outside_the_requested_labels_is_refused(labels, allowed):
    b = good(evidence=[evidence("x y", labels)])
    assert reason(lambda: parse_response(json.dumps(b).encode(), allowed, False)) == "labels"


def test_unit_all_labels_inside_the_request_pass():
    b = good(evidence=[evidence("x y", ["public", "verified"])])
    assert parse_response(json.dumps(b).encode(), {"public", "verified", "x"}, False)


def test_unit_superseded_evidence_only_when_the_host_asked():
    item = {**evidence("old fee £10", ["public"]), "superseded_by": "fees-cards"}
    raw = json.dumps(good(evidence=[item])).encode()
    assert reason(lambda: parse_response(raw, PUBLIC, False)) == "currency"
    assert parse_response(raw, PUBLIC, True).status == "found"


def test_unit_degraded_and_transient_results_are_not_cacheable():
    assert not parse_response(body(degraded=True), PUBLIC, False).cacheable
    assert not parse_response(none(reason="deadline"), PUBLIC, False).cacheable
    assert not parse_response(none(reason="step_limit"), PUBLIC, False).cacheable
    assert parse_response(none(reason="below_gate"), PUBLIC, False).cacheable


CAPS = {"contract": "0.2", "provider": {"name": "p"}, "provenance": "quotable",
        "labels": ["public"], "limits": {}, "index_version": "v1", "supports": {}}  # fmt: skip


@pytest.mark.parametrize(
    "caps",
    [
        {**CAPS, "contract": "1.0"}, {**CAPS, "contract": "1"}, {**CAPS, "contract": "v0.1"},
        {**CAPS, "contract": 0.1}, {k: v for k, v in CAPS.items() if k != "contract"},
        {**CAPS, "provenance": "maybe"}, {**CAPS, "labels": "public"}, {**CAPS, "limits": []},
        {**CAPS, "provider": None}, [], None, {**CAPS, "contract": "0.2.1"},
        {k: v for k, v in CAPS.items() if k != "index_version"}, {**CAPS, "index_version": ""},
        {k: v for k, v in CAPS.items() if k != "supports"}, {**CAPS, "supports": []},
    ],
)  # fmt: skip
def test_unit_capabilities_fail_closed(caps):
    with pytest.raises(ContractMismatch):
        parse_capabilities(json.dumps(caps).encode())


def test_unit_capabilities_accept_a_later_minor_and_ungrounded():
    assert parse_capabilities(json.dumps({**CAPS, "contract": "0.9"}).encode())["contract"] == "0.9"
    assert parse_capabilities(json.dumps({**CAPS, "provenance": "ungrounded"}).encode())
    with pytest.raises(ContractMismatch):
        parse_capabilities(b"not json")


# --- unit: arguments --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ("", ["public"], 1000), ("  \n", ["public"], 1000), (None, ["public"], 1000),
        ("q", [], 1000), ("q", None, 1000), ("q", [""], 1000), ("q", [1], 1000),
        ("q", ["public"], 0), ("q", ["public"], -5), ("q", ["public"], True),
        ("q", ["public"], 1.5), ("q", ["public"], "1000"), ("q", ["public"], None),
    ],
)  # fmt: skip
def test_unit_bad_arguments_fail_before_any_network_call(args):
    c = GroundClient("http://127.0.0.1:9", TOKEN)
    c._send = lambda *a: pytest.fail("no call may be made")
    with pytest.raises(ValueError):
        c.ground(*args)


@pytest.mark.parametrize("url", ["ftp://x", "127.0.0.1:80", "http://", "", "file:///etc/passwd"])
def test_unit_url_must_be_http(url):
    with pytest.raises(ValueError):
        GroundClient(url, TOKEN)


@pytest.mark.parametrize("status", [404, 413, 415, 400, 403])
def test_unit_other_4xx_is_a_host_bug(status):
    with pytest.raises(ProviderRejected):
        GroundClient("http://x", None)._checked(status, b"")


@pytest.mark.parametrize("status", [408, 429, 500, 503, 302, 204, 100])
def test_unit_other_statuses_are_outages(status):
    with pytest.raises(ProviderUnavailable):
        GroundClient("http://x", None)._checked(status, b"")


# --- unit: retry budget, with the transport and clock scripted ----------------------------------


class Scripted(GroundClient):
    """_send plays back outcomes; the clock moves by step on every send."""

    def __init__(self, outcomes, step=0.0):
        self.now = 0.0
        super().__init__("http://x", TOKEN, clock=self._tick)
        self.outcomes, self.step, self.sent, self.extra = list(outcomes), step, [], []
        self.bodies = []

    def _tick(self):
        return self.now

    def _send(self, method, path, body, timeout, extra=None):
        self.sent.append((json.loads(body)["deadline_ms"], timeout))
        self.extra.append(extra)
        self.bodies.append(body)
        self.now += self.step
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return 200, out


def test_unit_one_retry_on_connect_error_with_the_remaining_deadline():
    c = Scripted([_ConnectError(), body()], step=0.1)
    assert c.ground("q", ["public"], 1000).status == "found"
    assert len(c.sent) == 2 and c.sent[1][0] < c.sent[0][0]


def test_unit_no_retry_when_the_deadline_is_spent():
    c = Scripted([_ConnectError(), body()], step=2.0)
    assert reason(lambda: c.ground("q", ["public"], 1000)) == "deadline"
    assert len(c.sent) == 1


def test_unit_retry_budget_is_one():
    c = Scripted([_ConnectError(), _ConnectError(), body()])
    assert reason(lambda: c.ground("q", ["public"], 1000)) == "connect"
    assert len(c.sent) == 2


@pytest.mark.parametrize("why", ["timeout", "transport", "oversize"])
def test_unit_only_a_connect_error_is_retried(why):
    c = Scripted([ProviderUnavailable(why), body()])
    assert reason(lambda: c.ground("q", ["public"], 1000)) == why
    assert len(c.sent) == 1


def test_unit_socket_timeout_comes_from_the_deadline_not_the_client_cap():
    c = Scripted([body(), body()])
    c.timeout_s = 0.05
    c.ground("q", ["public"], 100)
    c.ground("q", ["public"], 60_000)
    assert c.sent[0][1] == pytest.approx(0.2) and c.sent[1][1] == pytest.approx(60.1)


def test_unit_socket_timeout_is_bounded_by_the_providers_max_deadline():
    c = Scripted([body()])
    c.capabilities = {**CAPS, "limits": {"max_deadline_ms": 2000}}
    c.ground("q", ["public"], 60_000)
    assert c.sent[0][0] == 60_000 and c.sent[0][1] == pytest.approx(2.1)


# --- integration: real HTTP against the fault-injecting fake -----------------------------------


def test_int_found_and_none_over_http(fake):
    got = ground(client(fake))
    assert got.status == "found" and got.evidence[0]["text"] == "The late fee is £12."
    fake.mode = "none"
    assert ground(client(fake)).status == "none"


def test_int_request_is_minimal_sorted_and_deduplicated(fake):
    ground(client(fake), labels=["verified", "public", "public", "verified"], deadline_ms=1234)
    assert fake.requests == [
        {"query": "late fee?", "labels": ["public", "verified"], "deadline_ms": 1234}
    ]


def test_int_undeclared_tags_are_not_sent_once_capabilities_are_known(fake):
    c = client(fake)
    c.capabilities = {"tags": ["fees"]}
    ground(c, tags=["fees", "loans"])
    c.capabilities = {"tags": []}
    ground(c, tags=["fees"])
    c.capabilities = {}  # no declared tags at all
    ground(c, tags=["fees"])
    assert fake.requests[0]["tags"] == ["fees"]
    assert "tags" not in fake.requests[1] and "tags" not in fake.requests[2]


def test_int_optional_fields_are_sent_only_when_set(fake):
    ground(client(fake), as_of=datetime.date(2025, 6, 1), include_superseded=True, tags=["fees"])
    r = fake.requests[0]
    assert r["as_of"] == "2025-06-01" and r["include_superseded"] is True and r["tags"] == ["fees"]


@pytest.mark.parametrize(
    "mode, why",
    [
        ("5xx", "http_503"), ("429", "http_429"), ("malformed", "json"), ("empty_body", "json"),
        ("oversize", "oversize"), ("oversize_nolength", "oversize"), ("bad_status", "schema"),
        ("found_no_evidence", "schema"), ("sha_mismatch", "sha256"),
        ("wrong_label", "labels"), ("unlabelled", "labels"),
    ],
)  # fmt: skip
def test_int_every_fault_is_unavailable_never_none_or_evidence(fake, mode, why):
    fake.mode = mode
    assert reason(lambda: ground(client(fake))) == why


def test_int_slow_provider_times_out(fake):
    fake.mode, fake.delay = "slow", 2.0
    assert reason(lambda: ground(client(fake), deadline_ms=200)) == "timeout"


def test_int_provider_slower_than_the_deadline_does_not_hold_the_host(fake):
    fake.mode, fake.delay = "slow", 2.0
    start = time.monotonic()
    assert reason(lambda: ground(client(fake, timeout_s=30), deadline_ms=100)) == "timeout"
    assert time.monotonic() - start < 1.5  # deadline plus grace, not the 30 s cap


def test_edge_deadline_of_one_ms_is_sent_as_one(fake):
    assert ground(client(fake), deadline_ms=1).status == "found"
    assert fake.requests[0]["deadline_ms"] == 1


def test_edge_huge_deadline_is_sent_and_waits_no_longer_than_the_provider_max(fake):
    fake.mode, fake.delay, fake.limits = "slow", 2.0, {"max_deadline_ms": 300}
    c = client(fake, timeout_s=0.2)
    c.register()
    start = time.monotonic()
    assert reason(lambda: ground(c, deadline_ms=10**9)) == "timeout"
    assert fake.requests[0]["deadline_ms"] == 10**9 and time.monotonic() - start < 1.5


def test_int_bad_token_and_invalid_request_are_rejected_not_unavailable(fake):
    with pytest.raises(ProviderRejected) as err:
        ground(client(fake, token="wrong"))
    assert err.value.status == 401
    fake.mode = "reject_422"
    with pytest.raises(ProviderRejected) as err:
        ground(client(fake))
    assert err.value.status == 422 and "fee" not in str(err.value)


def test_int_missing_token_is_rejected(fake):
    with pytest.raises(ProviderRejected):
        ground(client(fake, token=None))


def test_int_a_degraded_reply_is_marked_not_cacheable(fake):
    fake.mode = "degraded"
    got = ground(client(fake))
    assert got.status == "found" and got.degraded and not got.cacheable


def test_int_refused_connection_is_retried_once_then_unavailable(fake):
    fake.stop()
    c = client(fake)
    real, sends = c._send, []
    c._send = lambda *a: (sends.append(1), real(*a))[1]  # positional: extra headers too
    assert reason(lambda: ground(c)) == "connect"
    assert len(sends) == 2


def test_int_5xx_is_not_retried(fake):
    fake.mode = "5xx"
    reason(lambda: ground(client(fake)))
    assert fake.calls == 1


def test_int_register_reads_capabilities(fake):
    c = client(fake)
    assert c.capabilities is None and c.register()["provenance"] == "quotable"
    assert c.capabilities["contract"] == "0.2" and c.capabilities["index_version"] == "fake-1"


def test_int_register_fails_closed_on_another_major_and_on_a_bad_token(fake):
    fake.contract = "1.0"
    c = client(fake)
    with pytest.raises(ContractMismatch):
        c.register()
    assert c.capabilities is None
    with pytest.raises(ProviderRejected):
        client(fake, token="wrong").register()


def test_int_register_on_a_dead_provider_is_unavailable(fake):
    fake.stop()
    with pytest.raises(ProviderUnavailable):
        client(fake).register()


# --- wall-clock deadline: a slow drip cannot outlast it ----------------------------------------


class Drip:
    """Accepts one request, then sends a valid reply one byte per gap, headers included."""

    def __init__(self, gap=0.1, header_only=False):
        self.gap, self.header_only = gap, header_only
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._drip, args=(conn,), daemon=True).start()

    def _drip(self, conn):
        try:
            conn.recv(65536)
            payload = b"x" * 5000
            reply = b"HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\n" + payload
            for i in range(len(reply)):
                conn.sendall(reply[i : i + 1])
                time.sleep(self.gap)
        except OSError:
            pass
        finally:
            conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sock.close()


@pytest.mark.parametrize("deadline_ms", [300, 1000])
def test_int_slow_drip_server_fails_within_the_deadline(deadline_ms):
    with Drip() as drip:
        start = time.monotonic()
        # the client cap is far above the deadline: only the wall clock can stop the drip
        assert reason(lambda: GroundClient(drip.url, TOKEN, timeout_s=30).ground(
            "q", ["public"], deadline_ms)) == "timeout"  # fmt: skip
        assert time.monotonic() - start < deadline_ms / 1000 + 0.15


def test_int_slow_drip_on_register_is_bounded_by_the_client_cap():
    with Drip() as drip:
        start = time.monotonic()
        with pytest.raises(ProviderUnavailable) as err:
            GroundClient(drip.url, TOKEN, timeout_s=0.3).register()
        assert err.value.reason == "timeout" and time.monotonic() - start < 0.45


def test_int_fast_server_is_unaffected_by_the_deadline(fake):
    start = time.monotonic()
    assert ground(client(fake), deadline_ms=2000).status == "found"
    assert time.monotonic() - start < 1.0


# --- max_items -----------------------------------------------------------------------------


def test_int_max_items_is_sent_when_given_and_absent_otherwise(fake):
    ground(client(fake), max_items=3)
    ground(client(fake))
    assert fake.requests[0]["max_items"] == 3 and "max_items" not in fake.requests[1]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_edge_bad_max_items_is_refused_before_any_request(fake, bad):
    with pytest.raises(ValueError):
        ground(client(fake), max_items=bad)
    assert fake.calls == 0


# --- v0.2 rules: B3 reasons, B4 ids, S1 Retry-After, S2 clamp, S9, S10 -------------------------


def test_unit_unknown_reason_is_a_final_none_that_is_never_cached():
    got = parse_response(none(reason="rate_limited"), PUBLIC, False)
    assert got.status == "none" and got.reason == "rate_limited"
    assert not got.cacheable and not got.transient


@pytest.mark.parametrize("reason", ["deadline", "step_limit"])
def test_unit_transient_none_is_marked_for_fall_through(reason):
    got = parse_response(none(reason=reason), PUBLIC, False)
    assert got.transient and not got.cacheable


def test_unit_degraded_none_is_transient_but_a_degraded_found_is_not():
    assert parse_response(none(degraded=True), PUBLIC, False).transient
    assert not parse_response(body(degraded=True), PUBLIC, False).transient
    assert not parse_response(none(), PUBLIC, False).transient


def test_unit_final_reasons_are_cacheable_and_unknown_reply_fields_are_ignored():
    for why in ("not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"):
        assert parse_response(none(reason=why), PUBLIC, False).cacheable
    got = parse_response(body(notes=["rerank_skipped"], future=1, request_id="r-1"), PUBLIC, False)
    assert got.status == "found" and got.request_id == "r-1"
    assert parse_response(body(request_id=7), PUBLIC, False).request_id is None


@pytest.mark.parametrize(
    "bad", ["", "x", "Upper:a", "1a:b", "a:", "a:b c", "a:" + "x" * 201, "a" * 33 + ":b", "a:b\n"]
)
def test_unit_evidence_id_must_match_the_namespace_pattern(bad):
    item = {**evidence("The fee is £12.", ["public"]), "id": bad}
    assert reason(lambda: parse_response(body(evidence=[item]), PUBLIC, False)) in ("id", "schema")


def test_edge_evidence_id_at_the_pattern_limits_is_accepted():
    item = {**evidence("The fee is £12.", ["public"]), "id": "a:" + "x" * 200}
    assert parse_response(body(evidence=[item]), PUBLIC, False).status == "found"


@pytest.mark.parametrize("status", [429, 503])
def test_unit_retry_after_is_kept_on_429_and_503(status):
    with pytest.raises(ProviderUnavailable) as err:
        GroundClient("http://x", None)._checked(status, b"", 3)
    assert err.value.reason == f"http_{status}" and err.value.retry_after_s == 3


def test_unit_retry_after_ms_in_the_error_body_is_read_and_the_larger_wins():
    c = GroundClient("http://x", None)
    for raw, header, want in [
        (b'{"error":"busy","retry_after_ms":2500}', None, 2.5),
        (b'{"error":"busy","retry_after_ms":2500}', 4, 4),
        (b'{"error":"busy","retry_after_ms":9999999}', None, 60),
        (b'{"error":"busy","retry_after_ms":-1}', None, None),
        (b'{"error":"busy","retry_after_ms":"soon"}', None, None),
        (b"not json", None, None),
        (b"[1]", None, None),
        (b"", 5, 5),
    ]:
        with pytest.raises(ProviderUnavailable) as err:
            c._checked(429, raw, header)
        assert err.value.retry_after_s == want, raw


def test_unit_other_errors_carry_no_retry_after():
    with pytest.raises(ProviderUnavailable) as err:
        GroundClient("http://x", None)._checked(500, b'{"retry_after_ms":1000}', None)
    assert err.value.retry_after_s is None


def test_unit_max_items_is_clamped_to_the_declared_limit():
    c = Scripted([body(), body(), body(), body()])
    c.capabilities = {**CAPS, "limits": {"max_items": 3}}
    c.ground("q", ["public"], 1000, max_items=8)
    c.ground("q", ["public"], 1000, max_items=2)
    c.ground("q", ["public"], 1000)
    c.capabilities = {**CAPS, "limits": {}}
    c.ground("q", ["public"], 1000, max_items=8)
    sent = [json.loads(b).get("max_items") for b in c.bodies]
    assert sent == [3, 2, None, 8]


TP = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"


def test_unit_a_traceparent_is_sent_and_a_fresh_one_is_made_when_absent():
    c = Scripted([body(), body(), body()])
    c.ground("q", ["public"], 1000)
    c.ground("q", ["public"], 1000, traceparent=TP, tracestate="a=b")
    c.ground("q", ["public"], 1000)
    first, second, third = c.extra
    assert re.fullmatch(r"00-[0-9a-f]{32}-[0-9a-f]{16}-01", first["traceparent"])
    assert second == {"traceparent": TP, "tracestate": "a=b"}
    assert "tracestate" not in first and third["traceparent"] != first["traceparent"]


@pytest.mark.parametrize(
    "kw",
    [{"traceparent": "garbage"}, {"traceparent": TP + "\r\nX: y"}, {"tracestate": "a=b\r\nX: y"},
     {"tracestate": ""}, {"tracestate": "x" * 513}],
)  # fmt: skip
def test_edge_a_bad_trace_header_fails_before_any_request(kw):
    c = Scripted([body()])
    with pytest.raises(ValueError):
        c.ground("q", ["public"], 1000, **kw)
    assert c.sent == []


def test_int_traceparent_reaches_the_provider(fake):
    ground(client(fake), traceparent=TP)
    ground(client(fake))
    assert fake.headers[0]["traceparent"] == TP
    assert TRACEPARENT_RE.fullmatch(fake.headers[1]["traceparent"])


def test_int_max_items_is_clamped_by_the_declared_limit(fake):
    c = client(fake)
    c.register()
    ground(c, max_items=50)
    assert fake.requests[0]["max_items"] == 5


@pytest.mark.parametrize("mode, want", [("5xx", None), ("retry_after_503", 2), ("429", 1),
                                        ("retry_after_body", 2.5)])  # fmt: skip
def test_int_retry_after_travels_from_the_provider(fake, mode, want):
    fake.mode = mode
    with pytest.raises(ProviderUnavailable) as err:
        ground(client(fake))
    assert err.value.retry_after_s == want


def test_int_other_4xx_is_a_config_error_for_the_router(fake):
    fake.mode = "reject_403"
    with pytest.raises(ProviderRejected) as err:
        ground(client(fake))
    assert err.value.status == 403


def test_int_unknown_reason_and_transient_none_over_http(fake):
    fake.mode = "unknown_reason"
    got = ground(client(fake))
    assert got.status == "none" and not got.cacheable and not got.transient
    fake.mode = "transient_none"
    got = ground(client(fake))
    assert got.transient and not got.cacheable


@pytest.mark.parametrize("mode", ["bad_id"])
def test_int_a_bad_evidence_id_is_unavailable(fake, mode):
    fake.mode = mode
    assert reason(lambda: ground(client(fake))) == "id"


def test_int_register_refuses_a_provider_without_index_version_or_supports(fake):
    fake.index_version, fake.supports = "", {}
    with pytest.raises(ContractMismatch):
        client(fake).register()
    fake.index_version, fake.supports = "v1", []
    with pytest.raises(ContractMismatch):
        client(fake).register()
