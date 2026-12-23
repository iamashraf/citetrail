# Conformance cases (contract v0.3 draft; v0.4 cases at the end)

One row per rule in `contract-v0.3.openapi.yaml` (`x-rules`). Rules B1 to S10 are unchanged from v0.2. I1 to I8 are the optional write path. Each row has a provider-side check and a host-side check.
A provider passes when every provider-side check passes. A host library passes when every host-side check passes against a fake provider.
The runner does not exist yet (review item S12). Do not freeze 1.0 until it passes with two different providers.

| Rule | Provider-side check | Host-side check |
|---|---|---|
| B1 | Send an unknown request field: reply is 200, field ignored. Send as_of to a provider with supports.as_of false: 422 unsupported_field with field. | Host omits as_of/include_superseded/tags when the flag is false. On 422 unsupported_field it routes to the next provider and never retries without the field. |
| B2 | n/a | Provider down at start: host starts, provider unavailable with caps_unknown, retried on a timer. Declared labels that miss the labels sent: unavailable `labels_mismatch`, unsent. Query over limits.max_query_chars: unavailable `query_too_long`, unsent, the next provider is tried. 401 or 422 from a provider: attempt fails with config_http_<n>, error log, breaker failure, next fallback is called, no exception reaches the caller. Contract major mismatch: only that provider is fail-closed. |
| B3 | Replies use only found|none. A none carries reason. deadline and step_limit are used only for time or step overruns. | Unknown reason with none: final, not cached. deadline or step_limit none: unavailable, falls through, not cached. Unknown provenance: no active role. Unknown reply fields ignored. |
| B4 | Every id matches the id pattern. Ids are unique in a response. Same index_version and content give the same id. Files cards/fees.md and loans/fees.md with one date give two ids. | Id with a prefix other than the host-config name is rewritten or rejected. Duplicate ids: reply rejected. Two providers with the same self-declared name keep separate namespaces. |
| B5 | capabilities.contract matches ^\d+\.\d+$ ("0.2"). Path is /v1. | Same MAJOR accepted whatever the minor. Other MAJOR: that provider fail-closed. Features read from supports, not the minor. |
| S1 | Error bodies match Error. Statuses used: 400,401,403,404,413,415,422,429,500,502,503,504. Retry-After on 429 and 503. | 408, 429, 5xx, timeout, transport: unavailable. Other 4xx: config error (see B2). Retry-After read from header, then retry_after_ms. |
| S2 | max_items above limits.max_items is clamped, never a 422. Over max_concurrency: 429 with Retry-After. | Host clamps max_items to limits. Bulkhead of max_concurrency in flight per provider. 429 does not count toward the breaker. Retry-After is honoured. |
| S3 | Capabilities contain index_version and supports. A reply carries index_version. | Capabilities refreshed on a timer and when a reply carries a new index_version. Missing field: provider unavailable. |
| S8 | Reply with notes: list of strings. degraded is true when rerank is skipped. | Unknown notes ignored. degraded reply not cached and not a final none. |
| S9 | Reply arrives by deadline_ms (none/deadline or 503). deadline_ms above limits.max_deadline_ms is clamped. Queue time counts. | deadline_ms sent is time left at send. Socket timeout is derived from it, not from timeout_s. timeout_s used only for capabilities. |
| S10 | traceparent in: trace id appears in the provider log. request_id may be in the reply. | traceparent sent on every call. Reply request_id logged with the attempt. |
| I1 | PUT, DELETE, GET on /v1/documents with the read token: 401. The write token on /v1/ground and /v1/capabilities: 401. Under mTLS a read identity on a write route and a write identity on a read route: 403. Equal tokens, or mutual TLS with no write identity, or one identity in both lists: the provider refuses to start. A write-only identity on a read route is 403 even with no read list. Ingest off: the routes are 404 and supports.ingest is absent. | The host sends the write token only on a connection pinned to the provider identity. 401 or 403 on a write marks that provider's ingest down and alerts once. 409, 413, 422 are stored on the document row and never count as a read breaker failure. |
| I2 | revision absent is 1. Live doc: lower revision 409 stale_revision, equal with another record 409 revision_conflict, equal with the same record 200 with the same index_version. A label change with the same text and revision is 409, not a no-op. record_sha256 of {id fees-cards-2026, text "# Card fees\n\nThe late payment fee is £12.\n", labels [verified, public], effective_date 2026-01-01} is 2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb (canonical JSON `{"effective_date":"2026-01-01","id":"fees-cards-2026","labels":["public","verified"],"text":"# Card fees\n\nThe late payment fee is £12.\n"}`; empty tags, approved_by, source and supersedes are omitted). | On 409 the host GETs the document and compares. It never marks done silently. |
| I3 | DELETE twice: 200 both, same state. After a withdrawn DELETE any PUT of the id is 409 withdrawn at any revision. A ground request received after the DELETE reply never cites it. withdrawn_index_version is set. reason=unrouted lets the id return. DELETE of an unknown id is a tombstone. | The host drops evidence whose document_id is a withdrawn id, with an alert, and drops cached ground results of the provider on a new index_version. |
| I4 | PUT with supersedes [old]: one 200, one new index_version, old is withdrawn, ground cites only the new. A repeat is a no-op. A bad PUT with supersedes changes nothing. supersedes naming the document itself or a bad id is 422 field supersedes. | One request per edition. The console says the old edition is withdrawn for good. |
| I5 | An id outside limits.document_id_pattern or in limits.reserved_ids: 422 field id. Text without a title, blank line and paragraph, with leading front matter, a Related marker, CR, a BOM or a lone surrogate: 422 field text. Wrong content_sha256: 422 sha_mismatch. effective_date two days ahead of the provider UTC date, or in week form: 422 field effective_date. max_document_bytes passes, one byte more is 413. max_documents plus one is 413. ?dry_run=true returns valid and stores nothing. | The host runs dry_run for every routed provider at upload and shows the refusal before approval. content_sha256 is over the body only. |
| I6 | Empty labels: 422. A label outside ingest_labels: 403 label_not_allowed. A document is visible only to a caller holding ALL its labels. | Audience maps to one label, plus the scope label. The host refuses a label outside ingest_labels at approval time. |
| I7 | A synchronous provider answers 200. An async provider (supports.ingest_async) answers 202 pending and GET /v1/documents/{id} reaches indexed or failed with error. A read never returns two revisions of one document. A no-op never changes index_version. | The host polls GET until revision and record_sha256 match. A provider backend 5xx is retried with the same revision. It treats index_version as opaque. |
| I8 | GET /v1/documents lists id, revision, state, content_sha256, record_sha256, labels, supersedes, never text, with cursor, state and updated_since. Each write logs one audit line with ids, counts and hashes and never text, title or label values. The provider compares at whole-second precision: updated_since is floored to the second, so the list may include records up to one second older than the filter; a host upserts by id, uses one fixed filter per pass and never dedups by record_sha256 alone (use id + state + updated_at). Checks: I8.7, I8.7b, I8.7c in test_i8_updated_since.py. | A reconciler diffs desired against the list and acts. It writes a document.sync audit row per document and provider. |

## Not covered in v0.3

| Item | Reason |
|---|---|
| S4 multi-provider Synapse router | Synapse side |
| S5 per-provider TLS identity | Host config. The contract only declares the schemes |
| S6 label ceiling per credential | Later |
| S7 label model | Later |
| S11, S12, N1 to N7 | Later |
| Partial success across providers | Host side: one row per (document, provider), a console status per provider, a warning when a routed provider has no supports.ingest |
| Two write paths | A provider that ingests by this API does not also read an export folder. citetrail reads only its own source dir |
| Batch PUT | Not needed: an edition is one PUT with supersedes |
| supersedes_mode (keep the old edition as deprecated) | Later, additive |

## Contract v0.4 rev 7: retained editions (E-01 to E-74)

Hash vector with keep_superseded true: the v0.3 record of I2 (labels sorted) plus supersedes [fees-cards-2025] and keep_superseded true has record_sha256 2851ed56c2cceba91d6d4b468c0a8a6cd27d6a293a56d60b34057fe0b8d9df58 (canonical JSON `{"effective_date":"2026-01-01","id":"fees-cards-2026","keep_superseded":true,"labels":["public","verified"],"supersedes":["fees-cards-2025"],"text":"# Card fees\n\nThe late payment fee is £12.\n"}`). With keep_superseded false or absent the hash is the v0.3 one.

Run by `tests/conformance/test_v04_*.py`. Each pytest name starts with its case id (`test_e24b_...`).

| Files | Cases | Result for citetrail |
|---|---|---|
| `test_v04_write.py` | E-01, E-03, E-11 to E-29, E-36, E-39, E-40 | pass |
| `test_v04_restore.py` | E-45, E-48 to E-54, E-62, E-63, E-65, E-66 | pass |
| `test_v04_read.py` | E-04 to E-10, E-15, E-21 to E-27, E-34, E-35, E-38, E-46, E-49, E-66, evidence fields | pass |
| `test_v04_rev7.py` | E-69, E-73, E-74, S12 (not score gated) | pass |
| `test_v04_seed.py` | S-7 (seed fixture for the E-38 note: a PUT of a seed that front matter supersedes is 409 `superseded`, an exact repeat is 200 noop) | pass |
| `test_v04_skipped.py` | E-02, E-30, E-31, E-37, E-72 (async or no pending revisions); E-32, E-33, E-42 to E-44, E-56 to E-61, E-70 (host); E-41, E-64, E-67 (optional); E-47, E-55, E-68 (no queue, so S11 never triggers; not score gated) | skipped, each with its reason |

E-71 is in `test_v04_restore.py`. A seed edition whose successor is in the bundle reports a derived `valid_until` and is returned for `as_of` (E13 allows a seed a known end); E-38's "valid_until null" row holds when the successor is gone. E-38 seed fixture caveat: a seed has no manifest entry, so `GET /v1/documents/{id}` is 404 for it, a retain PUT naming a seed is 422 (adoption waits for rev 8), and a PUT of a seed that front matter supersedes is 409 `superseded` unless it repeats the seed exactly (revision 1, same labels, date, tags, approved_by, source and text, and no `supersedes`: 200 noop, nothing changes; a PUT with `supersedes` is 409). A hand-written seed (`audience` key, unquoted date, unsorted labels) never matches, so its repeat is 409, which fails closed. The noop state is not stored: GET stays 404. DELETE `?unrouted` of such a seed writes a hidden `seed-links.json` ({id: superseded_by}) in the same generation as the unroute, so a later PUT is 409 `superseded`, also after a restart. GET and list never show it, an older generation without the file works as before, a withdrawn successor leaves it in place (the contract does not end it), and `DELETE` (withdrawn) of the id replaces it with the tombstone. Evidence for `include_superseded` is sorted newest first by the provider as well (E21 is a host rule; this is extra and harmless).

## Contract v0.4 rev 8: purge (P-1 to P-45)

Run by `tests/conformance/test_v08_purge*.py`. Each pytest name starts with its case id. The purge token is a third secret (`CITETRAIL_PURGE_TOKEN`, needs a write token, differs from both). It turns on `supports.purge`, `limits.purge_complete_days` (= `backup_retention_days`), `limits.max_tombstones` (10 000) and `limits.backup_retention_days` (the `backup_retention_days` config key, default 0).

| Case | Rule | Result for citetrail |
|---|---|---|
| P-1 | A dry run changes nothing (every file and the index version) and lists artifacts, editions (old bundle versions too) and caches | pass |
| P-2, P-3 | A real purge: source, bundle, every old generation and version, vectors and caches hold no trace. `index_version` changes once. Orphaned vectors are pruned | pass |
| P-4, P-5 | A withdrawn id is purged (the index does not move: its text was already gone). An unknown id gets a text-free tombstone, so a late PUT is 409 `purged` | pass |
| P-6 | Retry with the same `purge_request_id` and body: same receipt. Same key, other body or other id: 409 `purge_conflict`. A new key for a purged id: the same receipt | pass |
| P-7, P-8 | `expected_record_sha256` that differs: 409 `sha_mismatch` (a withdrawn tombstone keeps the hash, an old one with none is not checked). A current edition: 409 `current_edition` | pass |
| P-9 to P-11 | GET is 410 `purged`. PUT (any content, dry run, after restart) is 409 `purged`. DELETE is a 200 no-op (`withdrawn`, `purged: true`). A list shows `withdrawn` and `purged: true`. A later revision of a retain record may still name it. E17 never restores it | pass |
| P-12, P-13 | Ground never returns it. The answer cache is flushed | pass |
| P-14 | The ledger is carried into every later generation, across PUT, DELETE and a restart | pass |
| P-15, P-16 | `erasure` keeps no hash in the ledger or the manifest. Other reasons keep it in the ledger only | pass |
| P-17 | With `backup_retention_days` above 0 the receipt says `backups` is `hidden` until `backups_expire_on` and answers 202 (200 means every store is erased) | pass |
| P-18 | A store that is not erased makes the reply 202, and a retry finishes it | pass |
| P-20 to P-22 | The write token on the purge route is 403 `forbidden`. The purge token elsewhere is 403, except GET of one document. Only POST is allowed on the route | pass |
| P-23, P-24 | Without a purge token: no `supports.purge`, and 422 `unsupported` on the route. With it: the capabilities above | pass |
| P-25 | Over mutual TLS the caller must be in `--tls-ingest-san` | pass |
| P-26 to P-28 | Null, wrong type, missing or malformed fields: 422 `invalid` with the field. `%2Fpurge` is no route | pass |
| P-29 | The audit line holds ids and hashes only: no text, no `audit_id`, no `approved_by`, no token | pass |
| P-30 | `make_server` refuses a purge token that is empty, equal to another token, or without a write token | pass |
| P-40 | A hard kill after stage, prepare, commit and publish leaves nothing changed or the whole purge. A retry finishes it | pass |
| P-46 to P-52 | A restore of the whole source dir cannot lose a purge (outer ledger, 0600, synced before the commit; corrupt file stops start; a row whose commit never landed is finished at start). Tombstones are bounded (413 `too_large` `documents`). A dry run on a purged id touches nothing. An unknown id needs the zero hash (else 409 `sha_mismatch`). A clean id is not searched again | pass |
| P-41 to P-45 | A bad ledger stops `start()` and `serve` (exit 2) without echoing it. A restored source cannot bring a purged id back. The ledger is never listed or built. A bad `backup_retention_days` stops `serve` | pass |

Decisions the contract text leaves open (see `citetrail-rev8-contract-questions.md`): a withdrawn tombstone now keeps `record_sha256` so `sha_mismatch` can be checked; `index_version` is a digest of the bundle, so it does not change for a withdrawn or unknown id; the rest follow the contract after review (DELETE 200, 202 while backups are hidden, `purge_complete_days` = `backup_retention_days`, a tombstone bound). Cross-provider alignment: see open.md. The outer ledger `<source>.purge-ledger.json` is what survives a whole-source restore: back it up separately, never restore it from an older backup.
