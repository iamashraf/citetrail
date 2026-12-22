"""Runs under SYNAPSE's interpreter, never citetrail's. Starts Synapse's real knowledge service
(create_app) with the provider layer on (KNOWLEDGE_GROUND_URL, set by the test) and answers one
JSON command per stdin line with one JSON line on the protocol channel:
  {"op": "http", "call": "u", "agent": "a", "state_agent": "s", "query": "...", "tags": [..]}
    -> {"status", "json"}
    ("agent" is the X-Synapse-Agent header, "state_agent" what call state names)
  {"op": "client", ...same}  -> {"ok": <answer>} or {"raised": "<ExceptionType>"}
    (the worker's own client)
  {"op": "burst", "call": "u", "queries": [..]}  -> [{"status", "json"}, ..] (sent concurrently)
  {"op": "breaker"}  -> {"failures", "left"}: the primary's breaker, seconds until it may probe
  {"op": "router"}  -> {"primary", "fallback", "remote"}: type names, count of remote providers
  {"op": "quit"}
Env DRIVER_BREAKER_COOLDOWN_S / DRIVER_CAPS_REFRESH_S shorten Synapse's module constants
(BREAKER_COOLDOWN_S, CAPS_REFRESH_S):
not configurable in Synapse, so the driver patches them.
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
from synapse.knowledge.ground import router as ground_router
from synapse.knowledge.index import Index
from synapse.knowledge.passages import load_corpus
from synapse.workers.knowledge import KnowledgeClient

for _env, _const in (
    ("DRIVER_BREAKER_COOLDOWN_S", "BREAKER_COOLDOWN_S"),
    ("DRIVER_CAPS_REFRESH_S", "CAPS_REFRESH_S"),
):
    if _env in os.environ:
        setattr(ground_router, _const, float(os.environ[_env]))
ROUTER = {}  # the service builds its router inside create_app; keep a handle to read the breaker
_from_env = ground_router.from_env
ground_router.from_env = lambda *a, **k: ROUTER.setdefault("r", _from_env(*a, **k))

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


STATE_AGENT = {}  # call -> the agent the call state names; set per command with "state_agent"


class CallState:
    def get_state(self, call_id, token, caller_sid=""):
        if call_id not in TOKENS or not hmac.compare_digest(
            token.encode(), TOKENS[call_id].encode()
        ):
            raise PermissionError
        return {"state": STATES[call_id]} | (
            {"agent": a} if (a := STATE_AGENT.get(call_id)) else {}
        )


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
        call, agent = cmd.get("call", "u"), cmd.get("agent", "general_help")
        STATE_AGENT[call] = cmd.get("state_agent")
        transport = httpx.ASGITransport(app=app)
        if cmd["op"] == "breaker":
            b = ROUTER["r"].primary.breaker
            return {"failures": b.failures, "left": b.open_until - b.clock()}
        if cmd["op"] == "router":  # what the service's router holds: how many remote providers
            r = ROUTER["r"]
            return {
                "primary": type(r.primary).__name__,
                "fallback": type(r.fallback).__name__ if r.fallback else None,
                "remote": sum(
                    isinstance(v, ground_router.RemoteProvider) for v in vars(r).values()
                ),
            }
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
        headers = {
            "Authorization": f"Bearer {cmd.get('bearer', TOKENS[call])}",
            "X-Synapse-Agent": agent,
        }

        async def post(query):
            body = {"call_id": call, "query": query, "tier": "verified"}
            if cmd.get("tags"):
                body["tags"] = cmd["tags"]
            async with httpx.AsyncClient(transport=transport, base_url="http://k") as http:
                r = await http.post("/search", json=body, headers=headers)
            return {"status": r.status_code, "json": r.json()}

        if cmd["op"] == "burst":
            return await asyncio.gather(*(post(q) for q in cmd["queries"]))
        return await post(cmd["query"])

    async def settle():
        """Wait for every task the request left behind, such as a capabilities refresh."""
        later = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if later:
            await asyncio.wait(later, timeout=10)

    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "quit":
            break
        out = loop.run_until_complete(handle(cmd))
        loop.run_until_complete(settle())  # let a background capabilities fetch finish
        print(json.dumps(out), file=proto, flush=True)


main()
