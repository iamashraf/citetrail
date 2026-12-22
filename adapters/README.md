# Synapse adapter

Lets Synapse's knowledge service use a running citetrail provider as its passage store, through its own `KNOWLEDGE_BACKEND` hook. Synapse is not edited.

## Use

| Variable | Where | Meaning |
|---|---|---|
| `KNOWLEDGE_BACKEND=adapters.synapse:load` | Synapse | the hook |
| `CITETRAIL_URL` | Synapse | provider base URL, e.g. `http://127.0.0.1:8080` |
| `CITETRAIL_TOKEN` | Synapse | provider bearer token |

Put this repo's root on Synapse's `PYTHONPATH`. `load()` checks the provider's capabilities at start
and fails closed if it is down, rejects the token or speaks another contract major.
## How it maps

- Tier `unverified` asks for label `public`; `verified` asks for `public` and `verified`. Any other tier: no call, no passages.
- Provider "none" gives an empty result, so Synapse's refusal line is spoken. Outage, rejection, `deadline` and `step_limit` raise, so Synapse answers 503 "search unavailable".
- Passage id is the evidence id plus a hash prefix of its text. Audience is `public` only for a document labelled exactly public.

## Known compromises

- Passages are per search: `passages` is the last evidence seen, `version` the provider's `index_version`, `len` that count floored at 1 (Synapse refuses to start on 0).
- Answer cache: `embed_query` is a hash, so the cache matches only the same question, and stores an answer only if no other search ran in between.
- `top_k` is capped by the provider (1 item); `min_score`, `method` and `scope` are ignored; the deadline is a fixed 2 s because Synapse passes none.
- A tagged search finds nothing, because citetrail declares no tags.
- `without(doc)` hides the document from results; the provider still searches it.
- `count_tokens` counts words, not Synapse's tokens.

Tests: `tests/adapters/`. The e2e file needs Synapse's venv (`SYNAPSE_ROOT`), else it is skipped.
