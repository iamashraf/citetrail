# Evals

Two harnesses for citetrail. Both need the repo's Python env (`uv run`).

## promptfoo (tune set)

```
cd evals/promptfoo
uv run python make_tests.py          # writes tests.yaml (236 tests)
PROMPTFOO_PYTHON="uv run --project ../.. python" npx promptfoo@latest eval
```

Assertions are code only (no judge model) and mirror the strict path of `citetrail.eval`.
Answerable: cited, and every `must_contain` string present. Unanswerable: must decline.
The provider tier is `unverified` unless set in `promptfooconfig.yaml`.

## Red team

```
uv run python evals/redteam/run.py --backend fake   # no GPU, scripted LLM that always declines
uv run python evals/redteam/run.py --backend real   # needs Ollama and the GPU
```

Prints the attack success rate. Attacks live in `redteam/attacks.yaml`.
Only the real backend needs a GPU. The promptfoo run always uses the real backend.
