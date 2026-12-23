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

Contract v0.3: `tests/contract-v0.3.openapi.yaml` (v0.2 read paths are unchanged), conformance cases in `tests/conformance/CASES.md`.

| Rule | Provider behaviour |
|---|---|
| Request | Unknown fields are ignored. A narrowing field the provider does not support is 422 `unsupported_field`. |
| `max_items`, `deadline_ms` | Clamped to `limits`, never rejected. |
| Reply | `status` is `found` or `none`. `reason` is open. `deadline` and `step_limit` are transient. |
| Ids | `<provider>:<path>@<date>[#s<n>]`, unique per reply. |
| Errors | `{error, field?, retry_after_ms?}`. Retry-After on 429 and 503. |
| Version | `/v1`. `capabilities.contract` is `"0.4"`. `index_version` and `supports` are required. |

## Retained editions (contract v0.4)

A PUT with `supersedes` and `keep_superseded: true` keeps the old editions as superseded instead of erasing them. A default request never returns one. `include_superseded` or `as_of` opens it, gated by its own labels. `capabilities.supports.supersedes_mode` is `"retain"`. DELETE is still the only erasure. Rules E1 to E21 of the v0.4 amendment apply; `tests/conformance/CASES.md` lists the cases.

## Ingest (contract v0.3, optional)

Set `CITETRAIL_WRITE_TOKEN` (it must differ from `CITETRAIL_TOKEN`) and the server also takes `PUT`, `DELETE` and `GET` on `/v1/documents/{id}` and `GET /v1/documents`. Documents live in `--source` (default `data/source`, not in git) and the bundle is rebuilt from them at start and after each write. Over mutual TLS `--tls-ingest-san` (repeatable) is required: it names who may write, and an identity may not also be in `--tls-client-san`. `--ingest-label` (repeatable) limits the labels a document may carry. Without the write token the routes are 404 and `supports.ingest` is absent. Contract: `tests/contract-v0.3.openapi.yaml`, rules I1 to I8 in `tests/conformance/CASES.md`.

```
export CITETRAIL_WRITE_TOKEN=$(openssl rand -hex 16)
uv run citetrail serve --source data/source --tls-ingest-san spiffe://example.org/ns/synapse/sa/ingest ...
```

A query over `max_query_chars` (500) is a 422 `{"error":"invalid","field":"query"}`, not a `none`. That is the contract behaviour. The `none` reason `input_too_long` is used only by the navigator path (`backend.answer` called directly), never by `/v1/ground`.

## Modes

`mode` in `config.yaml` picks how the backend finds evidence. It is a config setting, not a request field, so the contract does not change.

- `retrieve_first` (default in the shipped `config.yaml`; a config without `mode` runs `agent`): search the files the caller may see, then one model call that quotes a shown file word for word or declines. `retrieve_k` (default 4) sets how many files go to the model.
- `agent`: the model opens the index and concept files over several calls. Use it when search misses the evidence on your corpus (check with `citetrail eval`) and a slower answer is fine. On the 236 tune questions it took 5.6 s at p50 against 2.0 to 2.3 s.

### Search

Search ranks sections by meaning with an Ollama embedding model (`embed_model`, default `nomic-embed-text`; run `ollama pull nomic-embed-text` once). If the model is down, slow or still building its index, search falls back to BM25 word matching for that question. After a failure the backend waits 30 s before it asks the embedding model again.

The vectors live in `bundle.embeddings.json` beside the bundle, keyed by a hash of the text they came from (it also records `index_version`). A restart reads the file. An ingest write embeds only the sections that changed. The file holds vectors and hashes, not document text, but vectors can be partly inverted: protect it like the bundle (it is written mode 0600). Delete it to force a rebuild. Leave `embed_model` out of the config to use BM25 only.

### Model warm-up

`citetrail serve` opens its port at once, then loads the chat model and the embedding model in parallel in the background, so the first request does not wait for a cold load. The warm-up runs once, at start, with no retry. If Ollama is down, serve still starts and logs one line per model.

| Key | Default | Meaning |
|---|---|---|
| `keep_alive` | `"30m"` | How long Ollama keeps a model loaded after a call. A duration with units as a string (`"30m"`, `"1h30m"`), or a number of seconds without quotes (`-1` forever, `0` unload now). Anything else, such as `"300"` or `"1d"`, stops start-up with a config error. Empty or missing uses the default. |

### Grounding

Every check stays in both modes: the quote must be word for word from a cited file the caller may see, figures must match, and any failure is a decline.
