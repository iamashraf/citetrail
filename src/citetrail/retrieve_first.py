"""Retrieve-first: search, then ONE model call that quotes shown text word for word or declines."""

from citetrail import grounding, telemetry
from citetrail.bundle import Concept
from citetrail.contract import Answer
from citetrail.llm import LLMClient
from citetrail.prompts import MAX_QUOTE_TOKENS, RETRIEVE_SYSTEM
from citetrail.reader import Reader, visible
from citetrail.retrieve import QUERY_TIMEOUT, Retriever, excerpt
from citetrail.support import Query, chat, citation, declined, parse_reply, time_left


def retrieve_first(
    reader: Reader, llm: LLMClient, retriever: Retriever, k: int, q: Query
) -> Answer:
    old_ok = q.past or q.include_superseded or q.as_of is not None
    read: dict[str, Concept] = {}
    trace: list[str] = []
    shown = _shown(reader, retriever, k, q, old_ok, read, trace)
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
    with telemetry.span("chat"):
        raw = chat(llm, messages, q.end, temperature=0, num_predict=MAX_QUOTE_TOKENS, **left)
    if raw is None:
        return declined("deadline", trace)
    return _check(reader, q, raw, read, trace)


def _shown(
    reader: Reader,
    retriever: Retriever,
    k: int,
    q: Query,
    old_ok: bool,
    read: dict[str, Concept],
    trace: list[str],
) -> list[str]:
    """The top k search hits as the model sees them, each cut to its best excerpt."""
    pool = [
        c
        for c in reader.bundle.concepts.values()
        if visible(c, q.labels) and (old_ok or c.meta.get("status") != "deprecated")
    ]
    shown = []
    left = time_left(q.end).get("timeout", QUERY_TIMEOUT)
    for c in retriever.search(pool, q.question, k, left):
        before = set(read)
        text = reader.open(c.path, q.labels, old_ok, read, trace, q.as_of)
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
    return Answer("cited", text, [citation(c) for c in cited], trace=trace)
