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
export CITETRAIL_TOKEN=$(openssl rand -hex 16)
uv run citetrail serve --port 8765 --tls-cert server.crt --tls-key server.key --tls-client-ca ca.crt \
  --tls-client-san spiffe://example.org/ns/synapse/sa/host
curl -s --cacert ca.crt --cert client.crt --key client.key -H "Authorization: Bearer $CITETRAIL_TOKEN" \
  -H "Content-Type: application/json" -d @examples/ground_request.json https://127.0.0.1:8765/v1/ground
```

The server needs mutual TLS (TLS 1.2 or newer) and the bearer token together. A client without a certificate from `--tls-client-ca` fails the handshake, on `/healthz` and `/readyz` too. `serve` exits 2 unless all three `--tls-*` flags and the token are set. `--tls-client-san URI` (repeatable) also requires the client cert to carry a URI SAN equal to one of the values. The match is exact: no case folding, wildcard or prefix. A cert with another URI, no URI SAN or the URI only in the CN is closed without a response, and the log holds only `connection failed: IdentityRefused`. Without `--tls-client-san` any cert from the client CA is accepted and the server prints a startup warning. `--insecure-localhost` serves plain HTTP on a loopback host for development and prints a warning. `hostkit.client.GroundClient` takes `ssl_context=` or `cert_files=(cert, key, ca)`.

Also `GET /v1/capabilities`, `/healthz`, `/readyz`. A model failure is a fixed 503, never `none`.

Contract v0.2 (DRAFT): `reports/contract-v0.2.openapi.yaml`, a copy in `tests/contract-v0.2.openapi.yaml`, conformance cases in `tests/conformance/CASES.md`.

| Rule | Provider behaviour |
|---|---|
| Request | Unknown fields are ignored. A narrowing field the provider does not support is 422 `unsupported_field`. |
| `max_items`, `deadline_ms` | Clamped to `limits`, never rejected. |
| Reply | `status` is `found` or `none`. `reason` is open. `deadline` and `step_limit` are transient. |
| Ids | `<provider>:<path>@<date>[#s<n>]`, unique per reply. |
| Errors | `{error, field?, retry_after_ms?}`. Retry-After on 429 and 503. |
| Version | `/v1`. `capabilities.contract` is `"0.2"`. `index_version` and `supports` are required. |

The server code follows v0.1 until the provider work for v0.2 lands. v0.1 is still tested via `tests/contract-v0.1.openapi.yaml`.

## Ingest (contract v0.3, optional)

Set `CITETRAIL_WRITE_TOKEN` (it must differ from `CITETRAIL_TOKEN`) and the server also takes `PUT`, `DELETE` and `GET` on `/v1/documents/{id}` and `GET /v1/documents`. Documents live in `--source` (default `data/source`, not in git) and the bundle is rebuilt from them at start and after each write. `--tls-ingest-san` limits the write routes to one client identity. `--ingest-label` (repeatable) limits the labels a document may carry. Without the write token the routes are 404 and `supports.ingest` is absent. Contract: `tests/contract-v0.3.openapi.yaml`, rules I1 to I8 in `tests/conformance/CASES.md`.

```
export CITETRAIL_WRITE_TOKEN=$(openssl rand -hex 16)
uv run citetrail serve --source data/source --tls-ingest-san spiffe://example.org/ns/synapse/sa/ingest ...
```

A query over `max_query_chars` (500) is a 422 `{"error":"invalid","field":"query"}`, not a `none`. That is the contract behaviour. The `none` reason `input_too_long` is used only by the navigator path (`backend.answer` called directly), never by `/v1/ground`.

## Modes

`mode` in `config.yaml` picks how the backend finds evidence. It is a config setting, not a request field, so contract v0.1 is unchanged.

- `agent` (default): the model opens index and concept files over several calls.
- `retrieve_first`: word search over the files the caller may see, then one model call that quotes a shown file word for word or declines. `retrieve_k` (default 4) sets how many files are searched in. Faster, but exact words only: a question that shares no word with the file ("penalty" for "fee") declines.
