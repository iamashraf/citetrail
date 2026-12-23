"""Retrieve-first: search, then ONE model call that quotes shown text word for word or declines."""

from dataclasses import dataclass

from citetrail import grounding, telemetry
from citetrail.bundle import Concept, edition_date
from citetrail.contract import Answer
from citetrail.llm import LLMClient
from citetrail.prompts import MAX_QUOTE_TOKENS, RETRIEVE_SYSTEM
from citetrail.reader import Reader, visible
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

    def run(self, llm: LLMClient, end: float | None) -> Answer:
        """end is the latest deadline of the callers waiting (time.monotonic())."""
        left = time_left(end)
        if left and left["timeout"] <= 0:  # the queue ate the time: the model is never asked
            return declined("deadline", self.trace)
        with telemetry.span("chat"):
            raw = chat(llm, self.messages, end, temperature=0, num_predict=MAX_QUOTE_TOKENS, **left)
        if raw is None:
            return declined("deadline", self.trace)
        return _check(self.reader, self.q, raw, self.read, self.trace)


def retrieve_first(
    reader: Reader, llm: LLMClient, retriever: Retriever, k: int, q: Query
) -> Answer:
    got = prepare(reader, retriever, k, q)
    return got if isinstance(got, Answer) else got.run(llm, q.end)


def prepare(reader: Reader, retriever: Retriever, k: int, q: Query) -> Answer | Pending:
    """Everything before the model call: search (and the query embedding) and the file reads.
    An Answer when the question is settled without the model."""
    past = q.past or q.include_superseded
    read: dict[str, Concept] = {}
    trace: list[str] = []
    shown = _shown(reader, retriever, k, q, past, read, trace)
    telemetry.record({"citetrail.offered": list(read)})
    if not shown:
        return declined("model_declined", trace)
    left = time_left(q.end)
    if left and left["timeout"] <= 0:
        return declined("deadline", trace)
    messages = [
        {"role": "system", "content": RETRIEVE_SYSTEM},
        {
            "role": "user",
            "content": f"Today is {q.today}.\nQuestion: {q.question}\n\n" + "\n\n".join(shown),
        },
    ]
    return Pending(reader, q, messages, read, trace)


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
        c
        for c in reader.bundle.concepts.values()
        if visible(c, q.labels)
        and (past or c.meta.get("status") != "deprecated" or _in_force(reader, c, q))
        and not (q.as_of and ((s := edition_date(c)) is None or s > q.as_of))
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


def _in_force(reader: Reader, c: Concept, q: Query) -> bool:
    return q.as_of is not None and reader.in_force(c, q.as_of, q.labels)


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
    return Answer("cited", text, [citation(c) for c in cited], trace=trace)
