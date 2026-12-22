# citetrail

Grounded-only answers about a fictional bank from an Open Knowledge Format (OKF v0.3) bundle.

```
uv sync
uv run citetrail build            # corpus/synapse-docs -> bundle/
uv run citetrail ask "..."        # needs Ollama; add --verified for existing-customer documents
uv run citetrail web              # http://127.0.0.1:8765
uv run citetrail eval             # tune questions -> reports/eval.json
uv run pytest && uv run ruff check
```
