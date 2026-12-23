"""Shared helpers for the rev 8 purge tests: runbook documents v1 to v3 and a purge server."""

import json
import shutil

import pytest

from citetrail import embeddings
from ingest_support import body

PURGE = "purge-token"
ZEROS = "0" * 64
V1, V2, V3 = "runbook-v1", "runbook-v2", "runbook-v3"
PATH_V1 = "/products/runbook-v1.md"
ANSWER = "Restart the queue worker after 30 seconds."
DATES = {V1: "2025-01-01", V2: "2025-06-01", V3: "2026-01-01"}


def mark(name: str) -> str:
    """The word only this document holds, so a leak of it is easy to find."""
    return "ZANZIBAR" + name[-1]


def rb(name: str, **kw) -> dict:
    text = f"# Runbook {name}\n\n{ANSWER} Marker {mark(name)}.\n"
    return body(text, effective_date=DATES[name], **kw)


class RunbookModel:
    """Opens runbook-v1, then answers from it."""

    model = "fake"

    def chat(self, messages, json_mode=False, **opts):
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": PATH_V1})
        return json.dumps({"action": "answer", "answer": ANSWER, "sources": [PATH_V1]})


def purge_body(request_id="pr-7f3a9c01", sha=ZEROS, **kw) -> dict:
    return {
        "purge_request_id": request_id, "expected_record_sha256": sha, "reason": "retention",
        "audit_id": "aud-2291", "approved_by": "jsmith", **kw,
    }  # fmt: skip


def purge(api, doc_id, token=PURGE, sha=None, **kw):
    """POST a purge. The hash is the one the store holds for the id, as the host last saw it, and
    stays the same for a retry (a purged id holds none)."""
    seen = api.__dict__.setdefault("shas", {})
    sha = sha or seen.setdefault(doc_id, (api.store.get(doc_id) or {}).get("record_sha256", ZEROS))
    body = purge_body(sha=sha, **kw)
    return api.call("POST", f"/v1/documents/{doc_id}/purge", token=token, json=body)


def traces(root, word: str) -> list:
    """Every file under root that holds word. The source and bundle links are not followed, so
    the stale generations and versions beside them are what this finds."""
    return [p for p in root.rglob("*") if p.is_file() and word.encode() in p.read_bytes()]


def seed_vectors(store) -> None:
    """A vector file for every section of the live bundle, plus one nobody owns."""
    keys = embeddings.keys(store.bundle.concepts.values()) | {"orphan" + "0" * 58}
    embeddings.save(embeddings.cache_path(store.out), "iv", "m", {k: [1.0, 0.0] for k in keys})


def plant_stale_copies(store) -> None:
    """What a crash or a failed cleanup leaves: an old bundle version and an old generation."""
    shutil.copytree(store.out.resolve(), store.out.parent / f"bundle.{'a' * 64}")
    shutil.copytree(store.source.resolve(), store.source.parent / f"source.g-{'b' * 32}")


@pytest.fixture
def papi(start):
    return start(purge_token=PURGE, model=RunbookModel())


@pytest.fixture
def held(papi):
    """v1 kept as a superseded edition by v2, its vectors on disk, stale copies beside the live."""
    assert papi.put(V1, rb(V1)).status_code == 200
    assert papi.put(V2, rb(V2, supersedes=[V1], keep_superseded=True)).status_code == 200
    seed_vectors(papi.store)
    plant_stale_copies(papi.store)
    assert papi.ground(include_superseded=True).json()["status"] == "found"
    return papi
