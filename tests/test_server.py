import json
import threading
import time

import httpx
import pytest

from citetrail import server as srv
from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle
from citetrail.llm import OllamaClient
from citetrail.server import MAX_BODY_BYTES, Invalid, make_server, validate
from conftest import opened, said

TOKEN = "s3cret-token"
CARDS = "/docs/fees-cards.md"
GOOD = {"query": "late fee?", "labels": ["public"], "deadline_ms": 5000}


class Model:
    """Stateless fake model: opens one file, then answers from it. Safe across threads."""

    model = "fake"

    def __init__(self, path=CARDS, text="The fee is £12.", hold=None, delay=0.0, fail=None):
        self.path, self.text, self.hold, self.delay, self.fail = path, text, hold, delay, fail
        self.entered = threading.Semaphore(0)
        self.shown = []

    def chat(self, messages, json_mode=False, **opts):
        self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
        if self.fail:
            raise ValueError(self.fail)
        self.entered.release()
        if self.hold:
            self.hold.wait(10)
        time.sleep(self.delay)
        return json.dumps(opened(self.path) if len(messages) == 2 else said(self.text, self.path))


@pytest.fixture
def serve(make_bundle):
    started = []

    def start(model=None, token=TOKEN, cap=2, host="127.0.0.1"):
        model = model or Model()
        server = make_server(OKFBackend(Bundle(make_bundle()), model), token, host, 0, cap)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        return model, server, f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


def post(url, body=GOOD, token=TOKEN, **kw):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.post(url + "/v1/ground", json=body, headers=headers, trust_env=False, **kw)


def get(url, path, token=TOKEN, **kw):
    headers = kw.pop("headers", {}) | ({"Authorization": f"Bearer {token}"} if token else {})
    return httpx.get(url + path, headers=headers, trust_env=False, **kw)


# --- unit: validate ------------------------------------------------------------------------


def test_unit_validate_accepts_the_minimum_and_normalises_labels():
    got = validate({**GOOD, "labels": ["b", "a", "b", "A"]})
    assert got["labels"] == ["A", "a", "b"] and got["deadline_ms"] == 5000


def test_unit_validate_accepts_every_optional_field():
    body = {**GOOD, "as_of": "2025-06-01", "include_superseded": True, "max_items": 3,
            "want_draft": True, "tags": []}  # fmt: skip
    assert validate(body)["as_of"] == "2025-06-01"


@pytest.mark.parametrize(
    "body, field",
    [
        (None, "body"), ([], "body"), ("x", "body"), (1, "body"), ([GOOD], "body"),
        ({**GOOD, "extra": 1}, "unknown_field"),
        ({**GOOD, "Query": "x"}, "unknown_field"),
        ({k: v for k, v in GOOD.items() if k != "query"}, "query"),
        ({**GOOD, "query": None}, "query"), ({**GOOD, "query": 5}, "query"),
        ({**GOOD, "query": ["a"]}, "query"), ({**GOOD, "query": ""}, "query"),
        ({**GOOD, "query": "   \t\n "}, "query"), ({**GOOD, "query": "a" * 501}, "query"),
        ({**GOOD, "query": "\x00\x01"}, "query"), ({**GOOD, "query": chr(0xD800) + "x"}, "query"),
        ({k: v for k, v in GOOD.items() if k != "labels"}, "labels"),
        ({**GOOD, "labels": []}, "labels"), ({**GOOD, "labels": ""}, "labels"),
        ({**GOOD, "labels": "public"}, "labels"), ({**GOOD, "labels": [""]}, "labels"),
        ({**GOOD, "labels": ["  "]}, "labels"), ({**GOOD, "labels": [1]}, "labels"),
        ({**GOOD, "labels": [None]}, "labels"), ({**GOOD, "labels": [["a"]]}, "labels"),
        ({**GOOD, "labels": ["public", ""]}, "labels"), ({**GOOD, "labels": {"a": 1}}, "labels"),
        ({**GOOD, "labels": ["a"] * 33}, "labels"), ({**GOOD, "labels": ["a" * 65]}, "labels"),
        ({k: v for k, v in GOOD.items() if k != "deadline_ms"}, "deadline_ms"),
        ({**GOOD, "deadline_ms": 0}, "deadline_ms"), ({**GOOD, "deadline_ms": -1}, "deadline_ms"),
        ({**GOOD, "deadline_ms": 1.5}, "deadline_ms"),
        ({**GOOD, "deadline_ms": 1000.0}, "deadline_ms"),
        ({**GOOD, "deadline_ms": "100"}, "deadline_ms"),
        ({**GOOD, "deadline_ms": True}, "deadline_ms"),
        ({**GOOD, "deadline_ms": None}, "deadline_ms"),
        ({**GOOD, "deadline_ms": float("inf")}, "deadline_ms"),
        ({**GOOD, "as_of": "2026-13-01"}, "as_of"), ({**GOOD, "as_of": "20260101"}, "as_of"),
        ({**GOOD, "as_of": "2026-1-1"}, "as_of"), ({**GOOD, "as_of": 20260101}, "as_of"),
        ({**GOOD, "as_of": "2026-02-30"}, "as_of"), ({**GOOD, "as_of": ""}, "as_of"),
        ({**GOOD, "include_superseded": "yes"}, "include_superseded"),
        ({**GOOD, "include_superseded": 1}, "include_superseded"),
        ({**GOOD, "want_draft": "false"}, "want_draft"),
        ({**GOOD, "max_items": 0}, "max_items"), ({**GOOD, "max_items": 6}, "max_items"),
        ({**GOOD, "max_items": "2"}, "max_items"), ({**GOOD, "max_items": True}, "max_items"),
        ({**GOOD, "max_items": 1.0}, "max_items"),
        ({**GOOD, "tags": ["x"]}, "tags"), ({**GOOD, "tags": "x"}, "tags"),
    ],
)  # fmt: skip
def test_unit_validate_rejects(body, field):
    with pytest.raises(Invalid) as err:
        validate(body)
    assert str(err.value) == field


# --- boundary: validate --------------------------------------------------------------------


@pytest.mark.parametrize("n, ok", [(1, True), (499, True), (500, True), (501, False)])
def test_edge_query_length_boundary(n, ok):
    body = {**GOOD, "query": "q" * n}
    if ok:
        assert validate(body)["query"] == "q" * n
    else:
        with pytest.raises(Invalid):
            validate(body)


@pytest.mark.parametrize(
    "query",
    [
        "مرحبا بالعالم، ما هي الرسوم؟",  # right to left
        "late fee" + chr(0x202E) + "?",  # an RTL override inside real text
        "fee" + chr(0x200B) + "s",  # a zero-width space inside real text
        "😀" * 500,  # 500 code points, 2000 bytes
        "é" + chr(0x301) + "?",  # combining mark
        "a" + chr(0),  # a NUL inside text
    ],
)
def test_edge_unusual_text_is_a_valid_query(query):
    assert validate({**GOOD, "query": query})["query"] == query


@pytest.mark.parametrize(
    "query", [chr(0x200B), chr(0x200B) * 5, chr(0x202E), chr(0xFEFF) + " ", chr(0xA0), chr(0x2028)]
)
def test_edge_blank_looking_queries_are_empty(query):
    with pytest.raises(Invalid):
        validate({**GOOD, "query": query})


def test_edge_labels_keep_case_and_duplicates_collapse():
    got = validate({**GOOD, "labels": ["Public", "public", "public", "PUBLIC"]})
    assert got["labels"] == ["PUBLIC", "Public", "public"]
    assert len(validate({**GOOD, "labels": [f"l{i}" for i in range(32)]})["labels"]) == 32
    assert validate({**GOOD, "labels": ["x" * 64]})["labels"] == ["x" * 64]


@pytest.mark.parametrize(
    "ms, want",
    [(1, 1), (2, 2), (600_000, 600_000), (600_001, 600_000), (10**30, 600_000)],
)
def test_edge_deadline_is_clamped_not_rejected(ms, want):
    assert validate({**GOOD, "deadline_ms": ms})["deadline_ms"] == want


@pytest.mark.parametrize("day", ["0001-01-01", "9999-12-31", "2024-02-29"])
def test_edge_as_of_extremes(day):
    assert validate({**GOOD, "as_of": day})["as_of"] == day


def test_edge_leap_day_that_does_not_exist():
    with pytest.raises(Invalid):
        validate({**GOOD, "as_of": "2025-02-29"})


# --- integration: live server on an ephemeral port -----------------------------------------


def test_int_binds_loopback_by_default_and_refuses_open_tokenless(serve, make_bundle):
    _, server, _ = serve()
    assert server.server_address[0] == "127.0.0.1"
    backend = OKFBackend(Bundle(make_bundle()), Model())
    with pytest.raises(ValueError):
        make_server(backend, None, "0.0.0.0")  # noqa: S104
    make_server(backend, None, "127.0.0.1").server_close()


def test_int_health_and_ready_need_no_token(serve):
    _, _, url = serve()
    for path in ("/healthz", "/readyz", "/healthz?x=1"):
        r = get(url, path, token=None)
        assert r.status_code == 200 and r.headers["content-type"] == "application/json"


def test_int_capabilities(serve):
    _, _, url = serve(cap=3)
    caps = get(url, "/v1/capabilities").json()
    assert caps["contract"] == "0.1" and caps["provenance"] == "quotable"
    assert caps["labels"] == ["Public", "public", "verified"] and caps["tags"] == []
    assert caps["supports"] == {"draft": False, "as_of": True} and caps["p95_ms"] is None
    limits = caps["limits"]
    assert limits["max_query_chars"] == 500 and limits["max_concurrency"] == 3
    assert limits["max_item_chars"] > 0 and limits["max_body_bytes"] == MAX_BODY_BYTES
    assert caps["provider"]["name"] == "citetrail" and len(caps["index_version"]) == 64


def test_int_ground_found(serve):
    _, _, url = serve()
    r = post(url)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "found"
    assert body["evidence"][0]["id"] == "citetrail:fees-cards@2026-01-01"
    assert body["index_version"] == get(url, "/v1/capabilities").json()["index_version"]


def test_int_ground_none_is_a_200(serve):
    _, _, url = serve(Model(path="/docs/nothing.md"))
    r = post(url)
    assert r.status_code == 200 and r.json()["status"] == "none" and r.json()["evidence"] == []


def test_int_same_request_same_sha(serve):
    _, _, url = serve()
    a, b = post(url).json(), post(url).json()
    assert a["evidence"][0]["sha256"] == b["evidence"][0]["sha256"]


def test_int_verified_only_docs_never_reach_a_public_caller(serve):
    for path in ("/docs/staff-rates.md", "/docs/staff-more.md", "/docs/both.md"):
        model, _, url = serve(Model(path=path, text="£500"))
        r = post(url)
        assert r.json()["status"] == "none" and "CANARY" not in r.text
        assert all("CANARY" not in s for s in model.shown)
    _, _, url = serve(Model(path="/docs/both.md", text="£7"))
    assert post(url, {**GOOD, "labels": ["public", "verified"]}).json()["status"] == "found"


def test_int_editions_over_http(serve):
    old = "/docs/fees-cards-2025.md"
    _, _, url = serve(Model(path=old, text="£15"))
    assert post(url).json()["status"] == "none"
    assert post(url, {**GOOD, "include_superseded": True}).json()["status"] == "found"
    assert post(url, {**GOOD, "as_of": "2025-06-01"}).json()["status"] == "found"
    assert post(url, {**GOOD, "as_of": "2024-06-01"}).json()["status"] == "none"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer"},
        {"Authorization": TOKEN},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": f"Bearer {TOKEN}x"},
        {"Authorization": f"Bearer {TOKEN[:-1]}"},
        {"Authorization": f"Bearer  {TOKEN}"},
        {"Authorization": f"Bearer {TOKEN.upper()}"},
        {"X-Authorization": f"Bearer {TOKEN}"},
    ],
)
def test_int_wrong_or_missing_token_is_401(serve, headers):
    _, _, url = serve()
    for r in (
        httpx.post(url + "/v1/ground", json=GOOD, headers=headers, trust_env=False),
        httpx.get(url + "/v1/capabilities", headers=headers, trust_env=False),
    ):
        assert r.status_code == 401 and r.json() == {"error": "unauthorized"}
        assert r.headers["www-authenticate"] == "Bearer"


def test_int_non_ascii_token_header_is_401_not_a_crash(serve):
    _, _, url = serve()
    headers = {b"Authorization": b"Bearer t" + bytes([0xC3, 0xB8]) + b"ken"}
    r = httpx.get(url + "/v1/capabilities", headers=headers, trust_env=False)
    assert r.status_code == 401


def test_int_token_is_compared_in_constant_time(serve, monkeypatch):
    calls = []
    real = srv.hmac.compare_digest
    monkeypatch.setattr(srv.hmac, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    _, _, url = serve()
    assert get(url, "/v1/capabilities").status_code == 200
    assert get(url, "/v1/capabilities", token="nope").status_code == 401
    assert calls == [(TOKEN.encode(), TOKEN.encode()), (b"nope", TOKEN.encode())]


def test_int_insecure_localhost_needs_no_token_but_a_local_host_header(serve):
    _, server, url = serve(token=None)
    assert get(url, "/v1/capabilities", token=None).status_code == 200
    assert post(url, token=None).status_code == 200
    port = server.server_address[1]
    foreign = get(url, "/v1/capabilities", token=None, headers={"Host": "evil.example"})
    assert foreign.status_code == 401
    local = get(url, "/v1/capabilities", token=None, headers={"Host": f"localhost:{port}"})
    assert local.status_code == 200


@pytest.mark.parametrize(
    "body, field",
    [
        ({**GOOD, "labels": []}, "labels"),
        ({**GOOD, "unknown": 1}, "unknown_field"),
        ({**GOOD, "query": "a" * 501}, "query"),
        ({**GOOD, "query": "  "}, "query"),
        ({**GOOD, "deadline_ms": 0}, "deadline_ms"),
        ({**GOOD, "deadline_ms": "5"}, "deadline_ms"),
        ([1, 2], "body"),
    ],
)
def test_int_bad_bodies_are_422(serve, body, field):
    _, _, url = serve()
    r = post(url, body)
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": field}


def test_int_not_json_wrong_type_and_huge_bodies(serve):
    _, _, url = serve()
    auth = {"Authorization": f"Bearer {TOKEN}"}
    json_type = {**auth, "Content-Type": "application/json"}

    def send(**kw):
        return httpx.post(url + "/v1/ground", trust_env=False, **kw).status_code

    assert send(content=b"{nope", headers=json_type) == 422
    assert send(content=b"", headers=json_type) == 422
    assert send(content=bytes([0xFF, 0xFE]) + b"{}", headers=json_type) == 422
    assert send(content=b'{"query":', headers=json_type) == 422
    assert send(content=b"x" * 100, headers=json_type) == 422
    assert send(content=b'{"query":"x"}', headers={**auth, "Content-Type": "text/plain"}) == 415
    assert send(content=b"{}", headers=auth) == 415
    charset = {**auth, "Content-Type": "application/json; charset=utf-8"}
    assert send(content=b"{}", headers=charset) == 422
    big = b'{"query":"' + b"a" * (MAX_BODY_BYTES + 1) + b'"}'
    assert send(content=big, headers=json_type) == 413
    exact = b'{"query":"' + b"a" * (MAX_BODY_BYTES - 12) + b'"}'
    assert len(exact) == MAX_BODY_BYTES
    assert send(content=exact, headers=json_type) == 422  # in size, but fields missing


def test_int_a_body_without_content_length_is_refused(serve):
    _, _, url = serve()
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
    r = httpx.post(url + "/v1/ground", content=iter([b"{}"]), headers=headers, trust_env=False)
    assert r.status_code == 422


def test_int_deep_json_nesting_is_a_422_not_a_crash(serve):
    _, _, url = serve()
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
    r = httpx.post(url + "/v1/ground", content=b"[" * 5000 + b"]" * 5000, headers=headers)
    assert r.status_code == 422


def test_int_methods_and_paths(serve):
    _, _, url = serve()
    paths = ["/", "/v1", "/v1/", "/v2/ground", "/healthz/", "/v1/ground/", "/../etc/passwd",
             "/v1/%2e%2e/healthz", "/%2e%2e/etc/passwd", "/v1/ground%20"]  # fmt: skip
    for path in paths:
        assert get(url, path).status_code == 404, path
    assert httpx.head(url + "/healthz", trust_env=False).status_code == 405
    assert httpx.head(url + "/v1/ground", trust_env=False).status_code == 405
    assert get(url, "/v1/ground").status_code == 405
    assert get(url, "/v1/ground").headers["allow"] == "POST"
    assert httpx.post(url + "/healthz", trust_env=False).status_code == 405
    for method in ("PUT", "DELETE", "PATCH", "OPTIONS"):
        r = httpx.request(method, url + "/v1/ground", trust_env=False)
        assert r.status_code == 405, method
    assert httpx.request("TRACE", url + "/healthz", trust_env=False).status_code == 501


def test_int_model_failure_is_a_fixed_503_with_no_detail(serve, capsys):
    secret = "SECRETCANARY /etc/shadow http://ollama.internal:11434 salary"
    _, _, url = serve(Model(fail=secret))
    r = post(url, {**GOOD, "query": "QUERYCANARY"})
    assert r.status_code == 503 and r.json() == {"error": "unavailable"}
    err = capsys.readouterr().err
    assert "CANARY" not in r.text + err and "ollama" not in r.text + err and "/etc" not in err


def test_int_nothing_about_the_question_is_logged_or_echoed(serve, capsys):
    _, _, url = serve()
    responses = [
        post(url, {**GOOD, "query": "QUERYCANARY"}),
        post(url, {**GOOD, "query": "QUERYCANARY", "labels": []}),
        post(url, {**GOOD, "query": "QUERYCANARY"}, params={"q": "QUERYCANARY"}),
        post(url, {**GOOD, "query": "QUERYCANARY"}, token="wrong"),
        post(url, {**GOOD, "query": "QUERYCANARY", "extra": "QUERYCANARY"}),
        get(url, "/healthz?q=QUERYCANARY"),
        get(url, "/nothing?q=QUERYCANARY"),
    ]
    err = capsys.readouterr().err
    assert all("QUERYCANARY" not in r.text for r in responses) and "QUERYCANARY" not in err
    lines = err.strip().splitlines()
    assert len(lines) == len(responses)
    assert lines[0].startswith("POST /v1/ground 200 ") and lines[0].endswith("ms")
    assert lines[2].startswith("POST /v1/ground 200 ") and "?" not in lines[2]
    assert lines[5].startswith("GET /healthz 200 ") and lines[6].startswith("GET /nothing 404 ")


def test_int_unicode_question_reaches_the_model_unchanged(serve):
    model, _, url = serve()
    for query in ("مرحبا؟", "fee" + chr(0x200B) + "s?", "😀 fee?", "late" + chr(0x202E) + "fee"):
        r = post(url, {**GOOD, "query": query})
        assert r.status_code == 200
        assert any(query in s for s in model.shown)
    assert post(url, {**GOOD, "query": chr(0x200B) * 3}).status_code == 422


def test_int_query_of_exactly_500_and_501_chars(serve):
    _, _, url = serve()
    assert post(url, {**GOOD, "query": "x" * 500}).status_code == 200
    assert post(url, {**GOOD, "query": "x" * 501}).status_code == 422
    assert post(url, {**GOOD, "query": "ü" * 500}).status_code == 200  # code points, not bytes


@pytest.mark.parametrize("ms", [1, 2])
def test_int_tiny_deadline_is_none_deadline(serve, ms):
    _, _, url = serve(Model(delay=0.05))
    r = post(url, {**GOOD, "deadline_ms": ms})
    assert r.status_code == 200 and r.json()["reason"] == "deadline"


def test_int_huge_and_odd_deadlines_over_http(serve):
    _, _, url = serve()
    assert post(url, {**GOOD, "deadline_ms": 10**30}).status_code == 200
    assert post(url, {**GOOD, "deadline_ms": 1e3}).status_code == 422
    assert post(url, {**GOOD, "deadline_ms": "1000"}).status_code == 422


def test_int_deadline_bounds_a_slow_model(serve):
    _, _, url = serve(Model(delay=0.4))
    start = time.monotonic()
    r = post(url, {**GOOD, "deadline_ms": 150})
    assert r.json()["reason"] == "deadline" and time.monotonic() - start < 0.4 + 0.5


def test_int_three_requests_with_a_cap_of_two(serve):
    gate = threading.Event()
    model, _, url = serve(Model(hold=gate), cap=2)
    results = []
    first = [threading.Thread(target=lambda: results.append(post(url))) for _ in range(2)]
    for t in first:
        t.start()
    assert model.entered.acquire(timeout=5) and model.entered.acquire(timeout=5)
    third = post(url)  # both slots are held by requests parked inside the model
    assert third.status_code == 429 and third.headers["retry-after"] == "1"
    assert third.json() == {"error": "busy"}
    assert get(url, "/healthz", token=None).status_code == 200  # health is not capped
    gate.set()
    for t in first:
        t.join(10)
    assert sorted(r.status_code for r in results) == [200, 200]
    assert post(url).status_code == 200  # the slots came back


def test_int_slots_are_released_after_failures(serve):
    _, _, url = serve(Model(fail="x"), cap=1)
    assert [post(url).status_code for _ in range(4)] == [503] * 4
    _, _, url = serve(Model(), cap=1)
    assert [post(url, {**GOOD, "labels": []}).status_code for _ in range(3)] == [422] * 3
    assert post(url).status_code == 200


def test_int_a_burst_never_exceeds_the_cap_inside_the_model(serve):
    active, peak, lock = [0], [0], threading.Lock()

    class Counting(Model):
        def chat(self, messages, json_mode=False, **opts):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            try:
                time.sleep(0.05)
                return super().chat(messages, json_mode, **opts)
            finally:
                with lock:
                    active[0] -= 1

    _, _, url = serve(Counting(), cap=2)
    codes = []

    def one():
        codes.append(post(url).status_code)

    threads = [threading.Thread(target=one) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert peak[0] <= 2 and set(codes) <= {200, 429} and codes.count(200) >= 2


# --- /readyz -------------------------------------------------------------------------------


def ollama(handle, calls):
    def run(request):
        calls.append(request.url.path)
        return handle(request)

    return OllamaClient("m", transport=httpx.MockTransport(run))


def ready_server(make_bundle, llm):
    server = make_server(OKFBackend(Bundle(make_bundle()), llm), TOKEN)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def ready_up(make_bundle):
    started = []

    def start(llm):
        server, url = ready_server(make_bundle, llm)
        started.append(server)
        return server, url

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


UP = lambda request: httpx.Response(200, json={"models": []})  # noqa: E731
DOWN = lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused /secret/path"))  # noqa: E731


def test_int_readyz_is_ready_with_a_fake_model_that_cannot_be_pinged(serve):
    _, _, url = serve()
    r = get(url, "/readyz", token=None)
    assert r.status_code == 200 and r.json() == {"status": "ready"}


def test_int_readyz_pings_ollama_and_never_generates(ready_up):
    calls = []
    _, url = ready_up(ollama(UP, calls))
    assert get(url, "/readyz", token=None).status_code == 200
    assert calls == ["/api/tags"]  # no /api/chat, no /api/generate


def test_int_readyz_503_when_the_model_is_unreachable(ready_up):
    _, url = ready_up(ollama(DOWN, []))
    r = get(url, "/readyz", token=None)
    assert r.status_code == 503 and r.json() == {"error": "unavailable"}
    assert "secret" not in r.text and "refused" not in r.text


def test_int_readyz_503_when_ollama_answers_an_error(ready_up):
    _, url = ready_up(ollama(lambda request: httpx.Response(500, text="/etc/leak"), []))
    r = get(url, "/readyz", token=None)
    assert r.status_code == 503 and r.json() == {"error": "unavailable"}


def test_int_readyz_503_when_the_bundle_is_missing(serve):
    _, server, url = serve()
    server.backend.bundle = None  # a backend that lost its bundle
    r = get(url, "/readyz", token=None)
    assert r.status_code == 503 and r.json() == {"error": "unavailable"}


def test_int_readyz_503_when_the_index_version_is_empty(serve, tmp_path):
    _, server, url = serve()
    server.backend.bundle.index_version = ""
    assert get(url, "/readyz", token=None).status_code == 503
    assert str(tmp_path) not in get(url, "/readyz", token=None).text


def test_int_readyz_caches_the_model_check_for_five_seconds(ready_up):
    calls = []
    server, url = ready_up(ollama(UP, calls))
    now = [100.0]
    server.clock = lambda: now[0]
    for _ in range(3):
        assert get(url, "/readyz", token=None).status_code == 200
    assert len(calls) == 1
    now[0] += srv.READY_TTL_S - 0.1
    get(url, "/readyz", token=None)
    assert len(calls) == 1
    now[0] += 0.2  # past the TTL
    get(url, "/readyz", token=None)
    assert len(calls) == 2


def test_int_readyz_a_cached_failure_recovers_after_the_ttl(ready_up):
    state = {"up": False}
    server, url = ready_up(ollama(lambda r: UP(r) if state["up"] else DOWN(r), []))
    now = [0.0]
    server.clock = lambda: now[0]
    assert get(url, "/readyz", token=None).status_code == 503
    state["up"] = True
    assert get(url, "/readyz", token=None).status_code == 503  # still cached
    now[0] += srv.READY_TTL_S + 0.1
    assert get(url, "/readyz", token=None).status_code == 200


def test_int_readyz_needs_no_token_and_ping_sends_no_question(ready_up):
    seen = []
    _, url = ready_up(ollama(lambda r: (seen.append(r.content), UP(r))[1], []))
    get(url, "/readyz?q=QUERYCANARY", token=None)
    assert seen == [b""]
