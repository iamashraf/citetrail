import json

import httpx

from citetrail.backend import TOOLS
from citetrail.llm import OllamaClient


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
