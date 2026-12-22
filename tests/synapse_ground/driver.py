"""Runs under SYNAPSE's interpreter, never citetrail's. Starts Synapse's real knowledge service
(create_app) with the provider layer on (KNOWLEDGE_GROUND_URL, set by the test) and answers one
JSON command per stdin line with one JSON line on the protocol channel:
  {"op": "http", "call": "u", "agent": "a", "query": "...", "tags": [..]}  -> {"status", "json"}
  {"op": "client", ...same}  -> {"ok": <answer>} or {"raised": "<ExceptionType>"}
    (the worker's own client)
  {"op": "quit"}
Logs (INFO, root) go to $DRIVER_LOG. Everything is written under tmp paths from the environment.
The index is a one-document stand-in: with the fallback off it is never searched.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import sys
from pathlib import Path

import httpx
import numpy as np
from synapse.knowledge.answerlog import AnswerLog
from synapse.knowledge.app import create_app
from synapse.knowledge.index import Index
from synapse.knowledge.passages import load_corpus
from synapse.workers.knowledge import KnowledgeClient

TOKENS = {"u": "tok-u", "u2": "tok-u2", "v": "tok-v"}
STATES = {"u": "unverified", "u2": "unverified", "v": "verified"}


class FakeEmbedder:  # hashed bag of words, as in Synapse's own tests
    dim = 64

    def embed(self, texts, *, query=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[
                    row, int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "little") % 64
                ] += 1
        return out / np.where((n := np.linalg.norm(out, axis=1, keepdims=True)) == 0, 1, n)


class CallState:
    def get_state(self, call_id, token, caller_sid=""):
        if call_id not in TOKENS or not hmac.compare_digest(
            token.encode(), TOKENS[call_id].encode()
        ):
            raise PermissionError
        return {"state": STATES[call_id]}


def main() -> None:
    proto, sys.stdout = sys.stdout, sys.stderr  # nothing but protocol lines on the channel
    logging.basicConfig(level=logging.INFO, filename=os.environ["DRIVER_LOG"])
    tmp = Path(os.environ["KNOWLEDGE_DOCS"])
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "stub.md").write_text(
        "---\naudience: public\napproved_by: compliance\neffective_date: 2026-01-01\n---\n"
        "# Stub\n## Part\nA stand-in so the index is not empty.",
        encoding="utf-8",
    )
    index = Index.build(load_corpus(tmp, lambda t: len(t.split())), FakeEmbedder())
    app = create_app(
        index=index, callstate=CallState(), answer_log=AnswerLog(tmp.parent / "answers.db")
    )
    loop = (
        asyncio.new_event_loop()
    )  # one loop for the whole run: the provider's background fetch needs it

    async def handle(cmd):
        call, agent = cmd["call"], cmd.get("agent", "general_help")
        transport = httpx.ASGITransport(app=app)
        if cmd["op"] == "client":
            client = KnowledgeClient(
                call, TOKENS[call], agent=agent, base_url="http://k", transport=transport
            )
            try:
                return {"ok": await client.search(cmd["query"], tags=tuple(cmd.get("tags", ())))}
            except Exception as e:
                return {"raised": type(e).__name__}
            finally:
                await client.aclose()
        body = {"call_id": call, "query": cmd["query"], "tier": "verified"}
        if cmd.get("tags"):
            body["tags"] = cmd["tags"]
        headers = {
            "Authorization": f"Bearer {cmd.get('bearer', TOKENS[call])}",
            "X-Synapse-Agent": agent,
        }
        async with httpx.AsyncClient(transport=transport, base_url="http://k") as http:
            r = await http.post("/search", json=body, headers=headers)
        return {"status": r.status_code, "json": r.json()}

    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "quit":
            break
        out = loop.run_until_complete(handle(cmd))
        loop.run_until_complete(asyncio.sleep(0.1))  # let a background capabilities fetch finish
        print(json.dumps(out), file=proto, flush=True)


main()
