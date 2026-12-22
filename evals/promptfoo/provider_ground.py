"""promptfoo provider for the offline suite: POST /v1/ground semantics with a scripted model.

No model, no network. Vars: script ({path, answer}) makes the scripted model open that file and
answer; labels (default public); attack (a red-team attack, run as ground_run does).
Returns the provider's reply as a JSON string.
"""

import json
import sys
import tempfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from citetrail.ground import ground  # noqa: E402
from evals.harness import make_bundle, scripted_backend  # noqa: E402
from evals.redteam.ground_run import attempt  # noqa: E402


@cache
def _bundle():
    return make_bundle(Path(tempfile.mkdtemp()))


def call_api(prompt, options, context):
    v = context["vars"]
    if attack := v.get("attack"):
        return {"output": json.dumps(attempt(attack, "scripted")["reply"])}
    script = {prompt: (v["script"]["path"], v["script"]["answer"])} if v.get("script") else {}
    request = {"query": prompt, "labels": v.get("labels", ["public"]), "deadline_ms": 5000}
    return {"output": json.dumps(ground(scripted_backend(_bundle(), script), request))}
