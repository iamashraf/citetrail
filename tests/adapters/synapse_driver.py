"""Runs under SYNAPSE's interpreter, never citetrail's. Starts Synapse's real knowledge app with
KNOWLEDGE_BACKEND=adapters.synapse:load and answers JSON requests from stdin, one per line:
  {"path": "/search", "json": {...}} -> {"status": 200, "json": {...}}
Everything it writes goes to the KNOWLEDGE_* paths (a tmp dir). No models, no network.
"""

import dataclasses
import json
import sys

from fastapi.testclient import TestClient
from synapse.knowledge import search
from synapse.knowledge.app import create_app
from synapse.knowledge.passages import Passage


class CallState:
    """Call ids starting with "v" are verified callers; anything else is unverified."""

    def get_state(self, call_id, token, caller_sid=""):
        return {"state": "verified" if call_id.startswith("v") else "unverified"}


def main() -> None:
    app = create_app(callstate=CallState(), settings={}, read_token="r" * 40)
    client = TestClient(app, raise_server_exceptions=False)
    types = {
        "Passage": [f.name for f in dataclasses.fields(Passage)],
        "SearchResult": [f.name for f in dataclasses.fields(search.SearchResult)],
        "threshold": search.effective_threshold(),
    }
    print(json.dumps({"ready": True, "types": types}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        headers = {"Authorization": "Bearer " + "r" * 40}
        if "json" in req:
            got = client.post(req["path"], json=req["json"], headers=headers)
        else:
            got = client.get(req["path"], headers=headers)
        print(json.dumps({"status": got.status_code, "json": got.json()}), flush=True)


main()
