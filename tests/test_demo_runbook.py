"""The demo corpus in examples/demo_runbook loads, supersedes in order, and purges."""

import importlib.util
import json
from pathlib import Path

from purge_support import PURGE, purge

DIR = Path(__file__).parent.parent / "examples" / "demo_runbook"
spec = importlib.util.spec_from_file_location("demo_load", DIR / "load.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
V1, V2, V3, CASE = "demo-runbook-v1", "demo-runbook-v2", "demo-runbook-v3", "demo-erasure-case"


class Opens:
    """Opens the edition in .doc, then answers from it."""

    model = "fake"
    doc = V3

    def chat(self, messages, json_mode=False, **opts):
        path = f"/products/{self.doc}.md"
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": path})
        return json.dumps(
            {"action": "answer", "answer": "Restart after a wait.", "sources": [path]}
        )


def loaded(start):
    model = Opens()
    api = start(purge_token=PURGE, model=model)
    for path in demo.files():
        doc_id, body = demo.parse(path)
        assert api.put(doc_id, body).status_code == 200, doc_id
    return api, model


def found(api, model, doc, **kw):
    model.doc = doc
    # a fresh query each time, so the answer cache cannot speak for the edition
    return api.ground(query=f"restart wait {doc} {kw}?", **kw).json()["status"] == "found"


def test_v3_is_current_and_older_editions_are_superseded(start):
    api, model = loaded(start)
    listed = {d["id"]: d for d in api.call("GET", "/v1/documents").json()["documents"]}
    assert listed[V3].get("superseded_by") is None
    assert (listed[V1]["superseded_by"], listed[V1]["valid_until"]) == (V2, "2025-06-01")
    assert (listed[V2]["superseded_by"], listed[V2]["valid_until"]) == (V3, "2026-01-01")
    assert found(api, model, V3)
    assert not found(api, model, V1) and not found(api, model, V2)


def test_superseded_editions_open_with_as_of_or_include_superseded(start):
    api, model = loaded(start)
    assert found(api, model, V1, as_of="2025-03-01")
    assert found(api, model, V2, as_of="2025-09-01")
    assert found(api, model, V1, include_superseded=True)
    assert found(api, model, V2, include_superseded=True)


def test_purge_leaves_a_tombstone(start):
    api, _ = loaded(start)
    assert api.delete(CASE).status_code == 200
    res = purge(api, CASE, reason="erasure")
    assert res.status_code == 200, res.text
    assert api.call("GET", f"/v1/documents/{CASE}", token=PURGE).status_code == 410
    _, body = demo.parse(DIR / f"{CASE}.md")
    assert api.put(CASE, body).status_code == 409
