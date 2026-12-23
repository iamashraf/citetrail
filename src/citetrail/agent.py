"""The agent loop: the model opens files one at a time until it answers or declines."""

from typing import Any

from citetrail import grounding, telemetry
from citetrail.bundle import Concept
from citetrail.contract import Answer
from citetrail.llm import LLMClient
from citetrail.prompts import LOOK_FURTHER, MAX_NUDGES, MIN_DOCUMENTS, SYSTEM, TOOLS
from citetrail.reader import Reader
from citetrail.support import Query, chat, citation, declined, parse_reply, time_left


class Agent:
    def __init__(self, reader: Reader, llm: LLMClient, max_steps: int, q: Query):
        self.reader, self.llm, self.max_steps, self.q = reader, llm, max_steps, q
        self.read: dict[str, Concept] = {}
        self.trace = ["opened index.md"]
        self.reasoning: list[str] = []
        self.nudges = 0
        self.root = reader.listing(
            reader.bundle.indexes["index.md"], "index.md", q.labels, q.past_ok, q.as_of
        )
        telemetry.record({"citetrail.offered": reader.offered(self.root, "index.md")})
        self.messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Today is {q.today}.\nQuestion: {q.question}\n\n"
                f"File /index.md:\n{self.root}",
            },
        ]

    def run(self) -> Answer:
        for _ in range(self.max_steps):
            got = self._chat()
            if isinstance(got, Answer):
                return got
            raw, reply, action = got
            if action == "decline" and (
                len(self.read) >= MIN_DOCUMENTS or self.nudges >= MAX_NUDGES
            ):
                return self._decline("model_declined")
            if action == "answer":
                return self._answer(reply)
            self.messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": self._observe(action, reply)},
            ]
        return self._decline("step_limit")

    def _decline(self, reason: str) -> Answer:
        return declined(reason, self.trace, self.reasoning)

    def _chat(self) -> Answer | tuple[str, dict, Any]:
        """One model call: its raw reply, parsed reply and action, or a deadline decline."""
        left = time_left(self.q.end)  # the call may not outlive the host's deadline
        if left and left["timeout"] <= 0:
            return self._decline("deadline")
        with telemetry.span("chat"):
            raw = chat(
                self.llm,
                self.messages,
                self.q.end,
                tools=TOOLS,
                thinking=self.reasoning,
                temperature=0,
                **left,
            )
            if raw is None:
                return self._decline("deadline")
            reply, action = parse_reply(raw)
            known = action in ("open", "answer", "decline")
            telemetry.record({"citetrail.action": action if known else "unusable"})
        return raw, reply, action

    def _answer(self, reply: dict) -> Answer:
        text = str(reply.get("answer") or "").strip()
        cited, reason = grounding.check(
            text,
            reply.get("sources"),
            self.read,
            self.q.years,
            self.q.past,
            lambda s: self.reader.find(s, self.read),
        )
        if reason:
            return self._decline(reason)
        self.trace.append("answered from " + ", ".join(c.path for c in cited))
        return Answer(
            "cited",
            text,
            [citation(c, self.reader.end(c)) for c in cited],
            trace=self.trace,
            reasoning=self.reasoning,
        )

    def _observe(self, action: Any, reply: dict) -> str:
        """What the model is told after a decline it must reconsider, an open, or a bad reply."""
        if action == "decline":
            self.nudges += 1
            self.trace.append("asked to look further")
            return LOOK_FURTHER + self.root
        if action == "open" and isinstance(reply.get("path"), str):
            q = self.q
            with telemetry.span("knowledge.open"):
                return self.reader.open(
                    reply["path"],
                    q.labels,
                    q.past_ok,
                    self.read,
                    self.trace,
                    q.as_of,
                )
        self.trace.append("unusable model reply")
        return "Reply with one JSON object in one of the three forms."
