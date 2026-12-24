# Run the provider

How to start `citetrail serve` over mutual TLS and how to turn on document ingest. For a quick start see the [README](../README.md).

## Start with mutual TLS

```bash
export CITETRAIL_TOKEN=$(openssl rand -hex 16)
uv run citetrail serve --port 8765 --tls-cert server.crt --tls-key server.key --tls-client-ca ca.crt \
  --tls-client-san spiffe://example.org/ns/synapse/sa/host
curl -s --cacert ca.crt --cert client.crt --key client.key -H "Authorization: Bearer $CITETRAIL_TOKEN" \
  -H "Content-Type: application/json" -d @examples/ground_request.json https://127.0.0.1:8765/v1/ground
```

The server needs mutual TLS (TLS 1.2 or newer) and the bearer token together. A client without a certificate from `--tls-client-ca` fails the handshake, on `/healthz` and `/readyz` too. `serve` exits 2 unless all three `--tls-*` flags and the token are set.

| Flag | Effect |
|---|---|
| `--tls-cert`, `--tls-key` | Server certificate and key (PEM). |
| `--tls-client-ca` | CA that signs client certificates. |
| `--tls-client-san URI` (repeatable) | The client certificate must carry a URI SAN equal to one value. |
| `--insecure-localhost` | Plain HTTP on a loopback host, for development. Prints a warning. Cannot combine with `--tls-*`. |
| `--max-concurrency N` | Requests in the model at once. Default 2. |

## Client identity

`--tls-client-san` matches exactly: no case folding, wildcard or prefix. A certificate with another URI, no URI SAN, or the URI only in the CN is closed without a response. The log holds only `connection failed: IdentityRefused`. Without `--tls-client-san`, any certificate from the client CA is accepted and the server prints a startup warning.

`hostkit.client.GroundClient` takes `ssl_context=` or `cert_files=(cert, key, ca)`.

## Other routes

`GET /v1/capabilities`, `/healthz` and `/readyz`. A model failure is a fixed 503, never `none`. A query over `max_query_chars` (500) is a 422 `{"error":"invalid","field":"query"}`. The `none` reason `input_too_long` is used only when `backend.answer` is called directly, never by `/v1/ground`.

| Rule | Provider behaviour |
|---|---|
| Request | Unknown fields are ignored. A narrowing field the provider does not support is 422 `unsupported_field`. |
| `max_items`, `deadline_ms` | Clamped to `limits`, never rejected. |
| Reply | `status` is `found` or `none`. `reason` is open. `deadline` and `step_limit` are transient. |
| Ids | `<provider>:<path>@<date>[#s<n>]`, unique per reply. |
| Errors | `{error, field?, retry_after_ms?}`. Retry-After on 429 and 503. |

## Ingest

Set `CITETRAIL_WRITE_TOKEN` (it must differ from `CITETRAIL_TOKEN`). The server then also takes `PUT`, `DELETE` and `GET` on `/v1/documents/{id}` and `GET /v1/documents`. Without the token the routes are 404 and `supports.ingest` is absent.

```bash
export CITETRAIL_WRITE_TOKEN=$(openssl rand -hex 16)
uv run citetrail serve --source data/source --tls-ingest-san spiffe://example.org/ns/synapse/sa/ingest ...
```

- Documents live in `--source` (default `data/source`, not in git). The bundle rebuilds from them at start and after each write. Back up `seed-links.json` together with `manifest.json`: it keeps an unrouted seed from coming back current.
- Over mutual TLS, `--tls-ingest-san` (repeatable) is required. It names who may write. An identity may not be in both `--tls-client-san` and `--tls-ingest-san`.
- `--ingest-label` (repeatable) limits the labels a document may carry.
- `updated_since` is floored to the second, never up, so a list may hold records up to 1000 ms older than the filter. `updated_at` never goes back, even if the clock does. A provider that stamps whole seconds still lists a record for a filter at its stamp + 0.5 s.
- A host upserts list results by id and uses one fixed filter value for a whole pass.
- A host dedupes by id + state + updated_at, never by `record_sha256` alone: a state change can keep the hash.
- Rules I1 to I8: `tests/conformance/CASES.md`. Contract: `tests/contract-v0.3.openapi.yaml`.

## Retained editions (contract v0.4)

A `PUT` with `supersedes` and `keep_superseded: true` keeps the old editions as superseded. A default request never returns one. `include_superseded` or `as_of` opens it, gated by its own labels. `capabilities.supports.supersedes_mode` is `"retain"`. Rules E1 to E21 of the v0.4 amendment apply.

## Tags

- A `PUT` may carry `tags`: up to 32 strings of 1 to 64 characters, no whitespace or commas. Anything else is 422, field `tags`. Tags are a sorted set, hashed in `record_sha256` (empty or absent is left out), and returned by `GET` and the list. They live in the source front matter, so a restart keeps them.
- `/v1/ground` `tags` is a topic filter, not access. A document matches when it has any one requested tag, and labels still apply. It narrows before search, also for superseded editions and `as_of`. An unknown tag gives `none`, not an error.
- `capabilities.supports.tags` is `true` and `tags` lists the corpus tags, sorted, at most 256. A corpus with no tags builds the same files as before, so its `index_version` does not change.

## Purge (contract v0.4 rev 8)

Withdraw stops serving. Purge destroys. Set `CITETRAIL_PURGE_TOKEN` (it needs a write token, and must differ from it and the read token) to turn on `POST /v1/documents/{id}/purge`. That token opens this route and `GET /v1/documents/{id}` only. The write token is refused on it. Over mutual TLS the caller must be in `--tls-ingest-san`.

- Only a withdrawn or superseded document may go. A current edition is 409 `current_edition`.
- One commit removes the source file, the bundle text, the old generations and bundle versions, the vectors in `bundle.embeddings.json`, and the answer and query caches. A repeat with the same `purge_request_id` finishes a purge a crash cut short.
- The id stays as a tombstone: GET is 410, PUT is 409 `purged`, DELETE is a 200 no-op (`withdrawn`, `purged: true`). `purge-ledger.json` in the source generation records it. A bad ledger stops `serve` at start (exit 2).
- **Outer ledger.** Every row is also kept in `<source>.purge-ledger.json`, beside the `source` symlink and outside the generations (0600, append-only, synced before the commit). Restoring the whole source dir cannot lose a purge: `start()` replays the union. Exclude this file from data-root backups: a backup of the parent dir that holds it brings back an old copy without the newest purges. When you restore a data root, keep the current file and do not restore this one. Back it up on its own. **Never restore it from an older backup**, and never delete it (a deleted file is rewritten from the generation ledger at start). A corrupt file stops `serve` (exit 2).
- At most 10 000 purged ids (`limits.max_tombstones`). More is 413 `too_large`, field `documents`.
- **Operator backups of the source or bundle are not covered by purge.** Set `backup_retention_days` in the config to the days they live. The receipt then reports `backups` as `hidden` until that date (`backups_expire_on`) and the purge answers 202 until then, because 200 means every store is erased. `limits.purge_complete_days` equals `backup_retention_days`, so the host does not alarm early. If you restore a backup, both ledgers are replayed before the first request, and the host sends a new purge for any purged id that answers 200.

## Search index and warm-up

- Vectors live in `bundle.embeddings.json` beside the bundle, keyed by a hash of the source text. A restart reads the file. An ingest write embeds only changed sections.
- The file holds vectors and hashes, not text, but vectors can be partly inverted. It is written mode 0600. Protect it like the bundle. Delete it to force a rebuild.
- If the embedding model is down or slow, search falls back to BM25 for that question. The backend waits 30 s before asking it again.
- `serve` opens its port at once, then loads the chat and embedding models in parallel. The warm-up runs once, with no retry.
- `keep_alive` is a duration string (`"30m"`, `"1h30m"`) or a number of seconds without quotes (`-1` forever, `0` unload now). Anything else, such as `"300"` or `"1d"`, stops start-up with a config error.
