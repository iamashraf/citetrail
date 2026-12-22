# Offline safety and eval suite: no GPU, no model. See evals/README.md.
.PHONY: evals
evals:
	uv run python evals/run_all.py
