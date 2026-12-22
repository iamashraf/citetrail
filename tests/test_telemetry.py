import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from citetrail import telemetry
from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.contract import KnowledgeUnavailable
from citetrail.llm import OllamaClient
from test_bundle import SOURCE

SECRET = "SECRET-I-lost-my-job"


@pytest.fixture
def spans(monkeypatch):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    return exporter


def backend(tmp_path, replies):
    build(SOURCE, tmp_path / "bundle")
    queue = iter(replies)

    def handle(_):
        reply = next(queue)
        if isinstance(reply, int):
            return httpx.Response(reply, text=SECRET)
        message = {"content": json.dumps(reply), "thinking": f"They said {SECRET}"}
        body = {"message": message, "prompt_eval_count": 11, "eval_count": 7}
        return httpx.Response(200, json=body)

    llm = OllamaClient("m", transport=httpx.MockTransport(handle))
    return OKFBackend(Bundle(tmp_path / "bundle"), llm)


def everything(exporter):
    return " ".join(s.to_json() for s in exporter.get_finished_spans())


def test_spans_show_the_path_but_never_customer_or_model_text(tmp_path, spans):
    b = backend(
        tmp_path,
        [
            {"action": "open", "path": "/fees/index.md"},
            {"action": "open", "path": f"/{SECRET}.md"},
            {"action": "answer", "answer": SECRET, "sources": [SECRET]},
        ],
    )
    result = b.answer(f"{SECRET} what will you charge me?")
    assert SECRET not in everything(spans)
    assert any(SECRET in r for r in result.reasoning)  # kept locally
    done = spans.get_finished_spans()
    assert [s.name for s in done] == [
        "chat",
        "knowledge.open",
        "chat",
        "knowledge.open",
        "chat",
        "knowledge.answer",
    ]
    assert done[0].attributes["gen_ai.usage.input_tokens"] == 11
    assert done[1].attributes["citetrail.path"] == "fees/index.md"
    assert "fees/fees-cards.md" in done[1].attributes["citetrail.offered"]
    assert "citetrail.path" not in done[3].attributes
    assert done[-1].attributes["citetrail.outcome"] == "replaced"
    assert done[-1].attributes["citetrail.failures"] == ("uncited",)


def test_a_hidden_document_path_is_not_recorded(tmp_path, spans):
    hidden = "products/offers-existing-customer-loan-rates.md"
    b = backend(tmp_path, [{"action": "open", "path": f"/{hidden}"}] + [{"action": "decline"}] * 3)
    b.answer("loyalty rate?")
    assert "offers-existing" not in everything(spans)


def test_a_failed_model_call_is_marked_without_its_message(tmp_path, spans):
    with pytest.raises(KnowledgeUnavailable):
        backend(tmp_path, [500]).answer("fee?")
    done = spans.get_finished_spans()
    assert [s.status.status_code.name for s in done] == ["ERROR", "ERROR"]
    assert SECRET not in everything(spans)


def test_a_decline_is_accepted_only_after_two_documents_or_two_requests(tmp_path):
    decline = {"action": "decline"}
    fees = {"action": "open", "path": "/fees/fees-cards.md"}
    rewards = {"action": "open", "path": "/products/credit-card-rewards.md"}

    pushed = backend(tmp_path / "a", [fees, decline, rewards, decline]).answer("cashback?")
    assert pushed.failures == ["model_declined"]
    assert pushed.trace.count("asked to look further") == 1
    assert "opened products/credit-card-rewards.md" in pushed.trace

    stubborn = backend(tmp_path / "b", [decline, decline, decline]).answer("mortgage?")
    assert stubborn.failures == ["model_declined"]
    assert stubborn.trace.count("asked to look further") == 2


def test_s10_a_span_inside_continued_joins_the_hosts_trace(spans):
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    with telemetry.continued(tp, "k=v") as trace_id, telemetry.span("work"):
        pass
    (done,) = spans.get_finished_spans()
    assert trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert format(done.context.trace_id, "032x") == trace_id
    assert format(done.parent.span_id, "016x") == "00f067aa0ba902b7"


@pytest.mark.parametrize("header", [None, "", "junk", "00-" + "0" * 32 + "-" + "0" * 16 + "-01"])
def test_s10_no_or_bad_traceparent_starts_a_trace_of_its_own(spans, header):
    with telemetry.continued(header) as trace_id, telemetry.span("work"):
        pass
    (done,) = spans.get_finished_spans()
    assert trace_id is None and done.parent is None
