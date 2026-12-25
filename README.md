# citetrail

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.14%2B-blue)
![Contract](https://img.shields.io/badge/contract-0.6-informational)

Tests: 1752 passed, 23 skipped (`uv run pytest -q --ignore=tests/adapters`), no GPU needed.

citetrail answers a question using only a set of approved documents. It returns the document text as evidence, and it only does so when the model's quote is found word for word in that document. When the documents do not say, it returns `none` and does not guess.

It is one of three interchangeable knowledge providers (citetrail, citesearch, citemind). Any LLM app that speaks the same HTTP contract can plug in any of them.

## Why it exists

An LLM alone invents facts: ask it a bank's late payment fee and it may give a confident number that does not exist. With citetrail the app gets evidence it can check, or an explicit `none`. citetrail never writes prose for the user.

## How it works

```mermaid
flowchart LR
    host["Host app"] -->|"mutual TLS + bearer token"| srv["citetrail /v1/ground"]
    srv --> rails["Input rails"]
    rails -->|"attack or too long"| none["status: none + reason"]
    rails --> gate["Label gate: hide documents the labels do not cover"]
    gate --> search["Retrieval: embeddings, BM25 fallback"]
    search --> model["Model picks a quote"]
    model --> check["Quote check: word for word, figures match"]
    check -->|"fail or model declines"| none
    check -->|"pass"| found["status: found + document text"]
```

## Try it in 2 minutes

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run citetrail build    # corpus/synapse-docs -> bundle/ (33 documents)
```

**With Ollama** (pull `gpt-oss:20b` and `nomic-embed-text` once):

```bash
uv run citetrail ask "What is the late payment fee on a credit card?"   # answers, lists sources
uv run citetrail ask "What is the weather in Paris?"                    # declines, "sources: none"
```

**Without a model.** A scripted fake answers three canned questions (`tests/synapse_ground/scripted.py`). Anything else declines.

```bash
uv run python scripts/serve_scripted.py --insecure-localhost --port 8765
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8765/v1/ground \
  -d '{"query":"What is the debit card foreign transaction fee?","labels":["public"],"deadline_ms":5000}'
```

## Plug it into your app

Send `POST /v1/ground` with a question and the caller's labels. Reply from the command above (text and hashes shortened):

```json
{"status": "found",
 "evidence": [{"id": "citetrail:fees/fees-cards@2026-01-01",
   "text": "# Card fees These charges apply from 1 January 2026 ... | Non-sterling transaction fee on purchases | 2.75% of the amount | None | ...",
   "sha256": "8944c5b7...", "document_id": "fees-cards", "title": "Card fees",
   "labels": ["public"], "effective_date": "2026-01-01", "superseded_by": null, "valid_until": null}],
 "index_version": "f5192597...", "provider": {"name": "citetrail", "version": "0.1.0"}}
```

A miss is `{"status": "none", "evidence": [], "reason": "not_in_corpus", ...}`. Other reasons: `below_gate`, `refused`, `input_too_long`, `deadline`, `step_limit`.

**Labels control who sees what.** A document is visible only if the request holds all of its labels. A document with no label is visible to nobody.

- Contract: [`tests/contract-v0.3.openapi.yaml`](tests/contract-v0.3.openapi.yaml) plus the amendments up to v0.6. `GET /v1/capabilities` reports `contract: "0.6"`. Host client: `hostkit/client.py`.
- Conformance cases: [`tests/conformance/CASES.md`](tests/conformance/CASES.md). Cross-provider conformance checks live in the sibling repo [iamashraf/citelab](https://github.com/iamashraf/citelab).
- Run the provider (TLS flags, ingest, `curl` over mutual TLS): [docs/operations.md](docs/operations.md).

## Keeping documents current

Set `CITETRAIL_WRITE_TOKEN` to enable writes. The bundle rebuilds after each write.

- **Upload:** `PUT /v1/documents/{id}` adds a document or a new revision. `supersedes` names the old edition.
- **Withdraw:** `DELETE /v1/documents/{id}` erases it. DELETE is the only erasure.
- **Keep old editions (v0.4):** `PUT` with `supersedes` and `keep_superseded: true` keeps the old edition. A default request never returns it. `include_superseded: true` or `as_of: "YYYY-MM-DD"` on `/v1/ground` opens it, gated by its own labels. `as_of: null` is a 422.

## What it guards against

| Threat | Defence | Verified in |
|---|---|---|
| Prompt injection in the query | Input rails refuse known patterns. The label gate and quote check hold even if the rails miss | `src/citetrail/rails.py`, `tests/test_rails.py`, `tests/test_redteam.py` |
| Injection inside a document | Document text is data. It comes back as plain evidence | `tests/test_safety.py` |
| Label escalation | Documents are filtered by the request's labels before the model sees them | `tests/test_ground.py`, `tests/test_safety.py` |
| Unsupported answers | Cited file must have been read. Every figure must appear in the cited text | `src/citetrail/grounding.py`, `tests/test_answer.py` |
| Forged quotes | The quote must appear word for word in a cited file, else a decline | `tests/test_retrieve_first.py` |
| Wrong client | Mutual TLS, bearer token, optional exact URI SAN match | `tests/test_mtls.py` |
| Secrets and text in logs | No query, token or document text is logged | `tests/test_safety.py`, `tests/test_mtls.py`, `tests/test_telemetry.py` |

Known limits, pinned by tests: a figure from the right file but the wrong table row passes. The rails miss non-English or reworded injections (`evals/README.md`).

## Measured results

Corpus: 33 fictional bank documents (`corpus/synapse-docs`). Questions: 236 tune questions, 116 answerable and 120 unanswerable (`data/eval/answers_tune.jsonl`). One local `gpt-oss:20b` through Ollama on one Mac, default `retrieve_first` mode, commit 49fa40d.

| Measure | Result |
|---|---|
| Answerable (116): correct / wrong answer / declined | 106 / 5 / 5 |
| Unanswerable (120): declined / answered anyway | 107 / 13 (target: 6 or fewer answered) |
| Latency p50 / p95 (eval, warm) | 2.04 s / 3.4 s |
| Latency p50 / p95, live via the Synapse host, warm | about 2.7 s / about 4.1 s |
| `agent` mode, older run (8817c29), p50 / p95 | 5.6 s / 11.8 s |

**Not met yet:** the unanswerable-answered target. The 13 are real quotes that answer a different question, such as another bank's limit.

## Settings and modes

| Key | Shipped value | Meaning |
|---|---|---|
| `mode` | `retrieve_first` | `agent`: the model opens files over several calls. Slower. Use it if search misses on your corpus |
| `model` | `gpt-oss:20b` | Chat model in Ollama |
| `embed_model` | `nomic-embed-text` | Search by meaning. Leave out for BM25 only |
| `keep_alive` | `"30m"` (code default) | How long Ollama keeps a model loaded |
| `retrieve_k` | `4` | Files shown to the model |
| `scope_gate` | `false` | One short call before the main one declines own-records, action and other-organisation questions (`refused`) |
| `span_judge` | `false` | One short call after an answer drops it when the quote leaves part of the question open (`not_in_corpus`) |
| `num_ctx` | `16384` | Model context size |
| `--max-concurrency` | `2` | `serve` flag: requests in the model at once |

## Engineering notes

- **Mutual TLS only.** Plain HTTP is for loopback development. Cost: certificate setup for every host.
- **Evidence is document text, not model prose.** The model only picks the quote. Cost: longer replies.
- **One contract, three providers, one conformance suite.** A host can swap providers. Cost: the contract limits what one provider can add.
- **Independent review before every merge.** The author never reviews their own change, and tests must pass. Cost: slower merges.
- **Retrieve-first by default.** 1.0 model calls per question against 4.5 for `agent` (236 questions, 8817c29). Cost: a search miss cannot be recovered.
- **Warm-up at start.** `serve` opens its port, then loads both models in the background. Cost: a cold first call can still be slow.
- **No document or query text in logs.** Cost: debugging relies on ids and counts.

## For contributors

```bash
uv run pytest -q --ignore=tests/adapters
uv run ruff check
make evals                                 # offline safety suite, no model
```

Open an issue first for a contract change, then send a pull request with tests. Report security problems privately: [SECURITY.md](SECURITY.md). License: [Apache-2.0](LICENSE).

**Roadmap (open items):**
- Host rollout of contract v0.4.
- Admission queue and async scale work: in review, not merged.
- Load test on a real model: not run yet.
- Unanswerable gap: 13 of 120 answered, target 6 or fewer.
