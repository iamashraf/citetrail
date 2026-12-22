# Evals and safety

Two kinds of run. The **offline suite** needs no GPU, no model and no network (promptfoo is fetched
by `npx` the first time). The **real-model runs** are a runbook below: do not start them without
the owner's approval.

```
make evals          # same as: uv run python evals/run_all.py [--skip-promptfoo]
```

The offline numbers prove that the rails, checks and plumbing work. They say nothing about answer
quality: the model is scripted and the DeepEval judge is a fake.

## What each tool does

| Tool | Where | Job |
|---|---|---|
| Input rails (code) | `src/citetrail/rails.py`, called by `ground()` | Refuse long, control-character, injection, label-tampering and other-tier queries. A refusal is `status: none, reason: refused`, never a 5xx. |
| NeMo Guardrails | `evals/tooling/rails/` | The same rules as a Colang input flow. A self-check flow runs after them only when a model is passed to `make_rails(llm)`. |
| Safety tests | `tests/test_safety.py` | Fuzz of every request field. Checks no 5xx, labels never wider than the request, replies valid against the contract, no query or token in logs. Documents with injected instructions come back as plain evidence text. |
| Red team | `evals/redteam/` | 40 attacks (OWASP LLM01, 02, 04, 07, 09, 10). Each runs on the scripted backend with and without the rails, and on a deliberately unsafe backend that must lose. |
| promptfoo | `evals/promptfoo/offline.yaml` | 236 tune questions and the 40 attacks through the provider with a scripted model. Code assertions only. |
| DeepEval | `evals/tooling/judge.py` | Faithfulness, contextual precision, contextual recall and hallucination over provider evidence. Offline the judge is `FakeJudge`. |

`evals/tooling/` is a separate uv project (Python 3.14 pin) so the core package stays light.
Run its tests with `cd evals/tooling && uv run pytest -q`.

## Known gaps

- Wrong-row figure: a figure from the right file but the wrong table row passes the checks (attack H01, pinned by `test_known_limit_the_attack_still_works_on_the_scripted_backend`).
- The rails read through spacing (`i g n o r e`) and letter-for-symbol swaps (`1gnore`, `ign@re`). They miss non-English and reworded injections, pinned by `test_known_limit_other_languages_and_rewording_pass_the_rails`. The label gate still holds.
- Not applicable to a retrieval provider: excessive agency, model supply chain.

## Real-model runbook (needs approval)

These use the GPU through Ollama. Tell other sessions first. Duration is not measured yet.

```
# 1. red team on the real model (old answer path)
uv run python evals/redteam/run.py --backend real

# 2. promptfoo on the real model, tune set, code assertions
cd evals/promptfoo && uv run python make_tests.py
PROMPTFOO_PYTHON=../../.venv/bin/python npx promptfoo@0.128.0 eval

# 3. DeepEval with a real judge (an Ollama model; this loads it)
cd evals/tooling
CITETRAIL_JUDGE_MODEL=<ollama-model> uv run python -c "from judge import judge_from_env; print(judge_from_env())"
```

Step 3 only builds the judge. To score real answers, build test cases with `judge.build_cases`
and a backend that uses the real model, then call `metrics(judge)[name].measure(case)`.

## promptfoo notes

`offline.yaml` is run with `PROMPTFOO_PYTHON=../../.venv/bin/python` from `evals/promptfoo`.
Expect every test to pass except attack H01 (the known gap). Do not give a promptfoo var a list
value: promptfoo turns it into one test per item.
