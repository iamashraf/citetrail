# Conformance cases (contract v0.2 draft)

One row per rule in `contract-v0.2.openapi.yaml` (`x-rules`). Each row has a provider-side check and a host-side check.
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

## Not covered in v0.2

| Item | Reason |
|---|---|
| S4 multi-provider Synapse router | Synapse side |
| S5 per-provider TLS identity | Host config. The contract only declares the schemes |
| S6 label ceiling per credential | Later |
| S7 label model | Later |
| S11, S12, N1 to N7 | Later |
