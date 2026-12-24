"""Retrieve-first: search, then ONE model call that quotes shown text word for word or declines."""

import hashlib
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from citetrail import grounding, latency, scope_gate, span_judge, telemetry
from citetrail.bundle import Concept
from citetrail.contract import Answer
from citetrail.llm import LLMClient
from citetrail.prompts import MAX_QUOTE_TOKENS, RETRIEVE_SYSTEM
from citetrail.reader import Reader
from citetrail.retrieve import QUERY_TIMEOUT, Retriever, excerpt
from citetrail.support import Query, chat, citation, declined, parse_reply, time_left


@dataclass
class Pending:
    """Search and reading are done; only the model call is left. run() is what needs a slot."""

    reader: Reader
    q: Query
    messages: list[dict[str, str]]
    read: dict[str, Concept]
    trace: list[str]
    gate: bool = False  # config scope_gate: one short call on the question first
    judge: bool = False  # config span_judge: one short call on an accepted answer
    retrieve_ms: int = 0  # search and file reads, for the stage log
    ready_at: float = 0.0  # when prepare ended: the wait for a model slot starts here

    def run(self, llm: LLMClient, end: float | None) -> Answer:
        """end is the latest deadline of the callers waiting (time.monotonic())."""
        queue_ms = round((time.monotonic() - self.ready_at) * 1000)
        added = 0  # ms the optional side calls cost this request
        if self.gate:
            label, ms = scope_gate.classify(llm, self.q.question, end)
            added += ms
            self.trace.append(f"scope_gate: {label} {ms} ms")
            if scope_gate.declines(label):
                telemetry.record({"citetrail.added_ms": added})
                return declined("out_of_scope", self.trace)
        left = time_left(end)
        if left and left["timeout"] <= 0:  # the queue ate the time: the model is never asked
            return declined("deadline", self.trace)
        model_start = time.monotonic()
        with telemetry.span("chat"):
            raw = chat(llm, self.messages, end, temperature=0, num_predict=MAX_QUOTE_TOKENS, **left)
        model_ms = round((time.monotonic() - model_start) * 1000)
        split = getattr(llm, "split", dict)()  # fakes and other clients have none
        if raw is None:
            _log_stages(self.q, self.retrieve_ms, queue_ms, model_ms, split=split)
            return declined("deadline", self.trace)
        check_start = time.monotonic()
        answer = _check(self.reader, self.q, raw, self.read, self.trace)
        verify_ms = round((time.monotonic() - check_start) * 1000)
        _log_stages(
            self.q, self.retrieve_ms, queue_ms, model_ms, verify_ms,
            [c.document for c in answer.citations], split,
        )  # fmt: skip
        if self.judge and answer.status == "cited":
            answer, ms = self._judged(llm, answer, end)
            added += ms
        if added:
            telemetry.record({"citetrail.added_ms": added})
        return answer

    def _judged(self, llm: LLMClient, answer: Answer, end: float | None) -> tuple[Answer, int]:
        """Drop the answer when the blind judge names a question part the quote cannot answer.
        A judge that is late, skipped or unusable keeps it."""
        title = "; ".join(c.heading_path for c in answer.citations)
        label, ms = span_judge.judge(llm, self.q.question, title, answer.answer, end)
        self.trace.append(f"span_judge: {label} {ms} ms")
        return (declined("unanswered", self.trace) if label == "rejected" else answer), ms


def retrieve_first(
    reader: Reader,
    llm: LLMClient,
    retriever: Retriever,
    k: int,
    q: Query,
    gate: bool = False,
    judge: bool = False,
) -> Answer:
    got = prepare(reader, retriever, k, q, gate, judge)
    return got if isinstance(got, Answer) else got.run(llm, q.end)


def prepare(
    reader: Reader,
    retriever: Retriever,
    k: int,
    q: Query,
    gate: bool = False,
    judge: bool = False,
) -> Answer | Pending:
    """Everything before the model call: search (and the query embedding) and the file reads.
    An Answer when the question is settled without the model."""
    past = q.past_ok
    read: dict[str, Concept] = {}
    trace: list[str] = []
    started = time.monotonic()
    shown = _shown(reader, retriever, k, q, past, read, trace)
    retrieve_ms = round((time.monotonic() - started) * 1000)
    telemetry.record({"citetrail.offered": list(read)})
    if not shown:
        _log_stages(q, retrieve_ms)
        return declined("model_declined", trace)
    left = time_left(q.end)
    if left and left["timeout"] <= 0:
        _log_stages(q, retrieve_ms)
        return declined("deadline", trace)
    messages = [
        {"role": "system", "content": RETRIEVE_SYSTEM},
        {
            "role": "user",
            "content": f"Today is {q.today}.\nQuestion: {q.question}\n\n" + "\n\n".join(shown),
        },
    ]
    return Pending(reader, q, messages, read, trace, gate, judge, retrieve_ms, time.monotonic())


def _log_stages(
    q: Query,
    retrieve_ms: int,
    queue_ms: int = 0,
    model_ms: int = 0,
    verify_ms: int = 0,
    docs: list[str] | None = None,
    split: dict[str, int] | None = None,
) -> None:
    """One log line per answered question: where its time went, which question (hash and length)
    and which documents it cited. The question text is logged only with CITETRAIL_LOG_QUERY=1,
    for a named debug window: callers may put personal data in it."""
    digest = hashlib.sha256(q.question.encode()).hexdigest()[:12]
    times = f"retrieve={retrieve_ms}ms queue={queue_ms}ms model={model_ms}ms verify={verify_ms}ms"
    stamp = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    line = f"stages ts={stamp} trace={latency.TRACE.get()} q={digest}/{len(q.question)} {times}"
    line += f" docs={','.join(docs or [])}"
    if split:  # Ollama's own account of the model step
        line += (
            f" ollama load={split['load']}ms prompt={split['prompt']}ms/{split['in']}tok"
            f" decode={split['decode']}ms/{split['out']}tok think={split['think']}ch"
        )
    if os.environ.get("CITETRAIL_LOG_QUERY") == "1":
        line += f" query={q.question!r}"
    latency.record_stages(retrieve=retrieve_ms, queue=queue_ms, model=model_ms, verify=verify_ms)
    print(line, file=sys.stderr)


def _shown(
    reader: Reader,
    retriever: Retriever,
    k: int,
    q: Query,
    past: bool,
    read: dict[str, Concept],
    trace: list[str],
) -> list[str]:
    """The top k search hits as the model sees them, each cut to its best excerpt."""
    pool = [
        c for c in reader.bundle.concepts.values() if reader.servable(c, q.labels, past, q.as_of)
    ]
    shown = []
    left = time_left(q.end).get("timeout", QUERY_TIMEOUT)
    for c in retriever.search(pool, q.question, k, left):
        before = set(read)
        text = reader.open(c.path, q.labels, past, read, trace, q.as_of)
        if new := set(read) - before:  # a refused or repeated file adds nothing
            body = read[next(iter(new))].body
            head = text.split("\nRelated:\n")[0]  # the Related list only costs prompt tokens
            shown.append(head.replace(body, excerpt(body, q.question), 1))
    return shown


def _check(
    reader: Reader, q: Query, raw: str, read: dict[str, Concept], trace: list[str]
) -> Answer:
    """Accept the quote only when it is cited, current, and copied from a cited file."""
    reply, action = parse_reply(raw)
    telemetry.record(
        {"citetrail.action": action if action in ("answer", "decline") else "unusable"}
    )
    if action == "decline":
        return declined("model_declined", trace)
    text = str(reply.get("quote") or "").strip() if action == "answer" else ""
    cited, reason = grounding.check(
        text, reply.get("sources"), read, q.years, q.past, lambda s: reader.find(s, read)
    )
    if not reason and not grounding.quoted_from(text, cited):
        reason = "quote"
    if reason:
        return declined(reason, trace)
    trace.append("quoted from " + ", ".join(c.path for c in cited))
    return Answer("cited", text, [citation(c, reader.end(c)) for c in cited], trace=trace)
