# citetrail

Grounded-only answers about a fictional bank from an Open Knowledge Format (OKF v0.3) bundle.

```
uv sync
uv run citetrail build            # corpus/synapse-docs -> bundle/
uv run citetrail ask "..."        # needs Ollama; add --verified for existing-customer documents
uv run citetrail serve            # provider API, see below
uv run citetrail eval             # tune questions -> reports/eval.json
uv run pytest && uv run ruff check
```

## Provider API

`citetrail serve` exposes the bundle as a grounding provider: a host sends a question and the
labels it may read, and gets back verbatim evidence (no prose). Documents are visible only when
all their labels are in the request. Superseded editions stay hidden unless the host sets
`as_of` or `include_superseded`.

```
export CITETRAIL_TOKEN=$(openssl rand -hex 16)    # or: --insecure-localhost
uv run citetrail serve --port 8765                # 127.0.0.1, 2 requests at once, 429 beyond
curl -s -H "Authorization: Bearer $CITETRAIL_TOKEN" -H "Content-Type: application/json" \
  -d @examples/ground_request.json http://127.0.0.1:8765/v1/ground
```

Also `GET /v1/capabilities`, `/healthz`, `/readyz`. A model failure is a fixed 503, never `none`.

A query over `max_query_chars` (500) is a 422 `{"error":"invalid","field":"query"}`, not a `none`. That is the contract behaviour. The `none` reason `input_too_long` is used only by the navigator path (`backend.answer` called directly), never by `/v1/ground`.
