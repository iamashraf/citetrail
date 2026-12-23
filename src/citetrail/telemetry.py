"""OpenTelemetry spans for operators. Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set.

Only the attributes below leave the app, and callers pass only file paths from the bundle, fixed
codes, the model name and token counts: never the question, the answer or the model's reasoning.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import context, trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

ALLOWED = frozenset(
    {
        "citetrail.action",
        "citetrail.added_ms",
        "citetrail.cited",
        "citetrail.failures",
        "citetrail.offered",
        "citetrail.outcome",
        "citetrail.path",
        "citetrail.tier",
        "gen_ai.request.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
    }
)

tracer = trace.get_tracer("citetrail")
_configured = False


def setup() -> None:
    """Export spans if an endpoint is configured. Safe to call more than once."""
    global _configured
    if _configured or not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": "citetrail"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True


def record(values: dict, span: Span | None = None) -> None:
    span = span or trace.get_current_span()
    for key, value in values.items():
        if key in ALLOWED and value is not None:
            span.set_attribute(key, value)


@contextmanager
def span(name: str) -> Iterator[Span]:
    # exception messages can quote model output, so only the fact of an error is recorded
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as current:
        try:
            yield current
        except Exception:
            current.set_status(StatusCode.ERROR)
            raise


@contextmanager
def continued(traceparent: str | None, tracestate: str | None = None) -> Iterator[str | None]:
    """Run inside the caller's W3C trace. Yields its trace id, or None when the header is absent
    or malformed (then spans start a trace of their own)."""
    carrier = {"traceparent": traceparent or "", "tracestate": tracestate or ""}
    ctx = TraceContextTextMapPropagator().extract(carrier)
    sc = trace.get_current_span(ctx).get_span_context()
    token = context.attach(ctx)
    try:
        yield format(sc.trace_id, "032x") if sc.is_valid else None
    finally:
        context.detach(token)
