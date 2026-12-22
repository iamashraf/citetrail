"""promptfoo Python provider: one citetrail answer per prompt, as a JSON string.

Config (promptfooconfig.yaml, providers[].config): tier (default "unverified"), config (path to
citetrail's config.yaml, default the repo's).
"""

import json
import time
from functools import cache
from pathlib import Path

from citetrail.backend import load_backend
from citetrail.contract import KnowledgeUnavailable

ROOT = Path(__file__).parents[2]


@cache
def _backend(config: str):
    return load_backend(Path(config))


def call_api(prompt, options, context):
    cfg = options.get("config") or {}
    backend = _backend(str(cfg.get("config", ROOT / "config.yaml")))
    start = time.monotonic()
    try:
        result = backend.answer(prompt, tier=cfg.get("tier", "unverified"))
    except KnowledgeUnavailable as err:
        return {"error": str(err)}
    return {
        "output": json.dumps(
            {
                "status": result.status,
                "answer": result.answer,
                "citations": [{"path": c.document, "quote": c.text} for c in result.citations],
                "reasons": result.failures,
                "elapsed_ms": round((time.monotonic() - start) * 1000),
            }
        )
    }
