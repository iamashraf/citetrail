import json

import httpx
import pytest

from citetrail.llm import OllamaClient
from citetrail.prompts import TOOLS


def test_tool_call_reply_is_read_as_the_action():
    call = {"function": {"name": "assistant", "arguments": {"action": "decline"}}}
    reply = {"message": {"content": "", "tool_calls": [call]}, "done_reason": "stop"}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    llm = OllamaClient("m", transport=transport)
    assert json.loads(llm.chat([])) == {"action": "decline"}


def test_declared_tools_are_sent_and_the_called_tool_becomes_the_action():
    sent = {}

    def handle(request):
        sent.update(json.loads(request.content))
        call = {"function": {"name": "open", "arguments": {"path": "/fees/index.md"}}}
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [call]}})

    llm = OllamaClient("m", transport=httpx.MockTransport(handle))
    reply = llm.chat([], json_mode=True, tools=TOOLS)
    assert json.loads(reply) == {"action": "open", "path": "/fees/index.md"}
    assert sent["tools"] == TOOLS and "format" not in sent and "tools" not in sent["options"]


def test_unit_timeout_is_the_http_timeout_and_not_a_model_option():
    seen = {}

    def handle(request):
        seen["read"] = request.extensions["timeout"]["read"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "{}"}})

    llm = OllamaClient("m", transport=httpx.MockTransport(handle))
    llm.chat([], timeout=1.5)
    assert seen["read"] == 1.5 and "timeout" not in seen["body"]["options"]
    llm.chat([])
    assert seen["read"] == 600.0  # the default when no deadline is given


def test_int_a_read_timeout_is_a_deadline_decline_through_the_backend(backend_for):
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    llm = OllamaClient("m", transport=httpx.MockTransport(slow))
    a = backend_for(llm).answer("q", labels=frozenset({"public"}), deadline_ms=2000)
    assert a.declined and a.failures == ["deadline"]
    import pytest

    from citetrail.contract import KnowledgeUnavailable

    with pytest.raises(KnowledgeUnavailable):  # no deadline: a timeout is an outage
        backend_for(llm).answer("q", labels=frozenset({"public"}))


def test_int_a_read_timeout_over_http_is_none_deadline_not_503(make_bundle):
    import threading

    from citetrail.backend import OKFBackend
    from citetrail.bundle import Bundle
    from citetrail.server import make_server

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    llm = OllamaClient("m", transport=httpx.MockTransport(slow))
    server = make_server(OKFBackend(Bundle(make_bundle()), llm), "t", port=0)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        body = {"query": "q", "labels": ["public"], "deadline_ms": 2000}
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/ground"
        r = httpx.post(url, json=body, headers={"Authorization": "Bearer t"}, trust_env=False)
    finally:
        server.shutdown()
        server.server_close()
    assert r.status_code == 200
    assert (r.json()["status"], r.json()["reason"]) == ("none", "deadline")


def test_unit_chat_keeps_the_ollama_timing_split_for_the_stage_log():
    reply = {
        "message": {"content": "{}", "thinking": "abc"},
        "load_duration": 2_000_000_000, "prompt_eval_duration": 300_000_000,
        "eval_duration": 1_200_000_000, "prompt_eval_count": 900, "eval_count": 40,
    }  # fmt: skip
    llm = OllamaClient(
        "m", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    )
    assert llm.split() == {}
    llm.chat([])
    assert llm.split() == {
        "load": 2000,
        "prompt": 300,
        "decode": 1200,
        "in": 900,
        "out": 40,
        "think": 3,
    }


def test_unit_a_failed_chat_does_not_keep_the_previous_calls_split():
    replies = [
        httpx.Response(200, json={"message": {"content": "{}"}, "eval_count": 7}),
        httpx.Response(500),
    ]
    llm = OllamaClient("m", transport=httpx.MockTransport(lambda _: replies.pop(0)))
    llm.chat([])
    assert llm.split()["out"] == 7
    with pytest.raises(httpx.HTTPStatusError):
        llm.chat([])
    assert llm.split() == {}
