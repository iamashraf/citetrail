"""Synapse's real knowledge app (create_app via KNOWLEDGE_BACKEND=adapters.synapse:load) in a
child process on Synapse's own interpreter, talking to a live citetrail server.

Lightest start: with KNOWLEDGE_BACKEND set, create_app skips its embedding model, so nothing is
downloaded; it only needs a call-state stand-in and tmp data paths. Synapse is read-only: the child
writes nothing under it (no bytecode, cwd and KNOWLEDGE_* in tmp) and the test checks that.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from standins import THRESHOLD, Passage, SearchResult
from test_synapse_integration import PUBLIC_Q, STAFF_Q, TOKEN, Citetrail, bundle  # noqa: F401

SYNAPSE = Path(os.environ.get("SYNAPSE_ROOT", "/Users/<you>/github_space/synapse"))
PYTHON = SYNAPSE / ".venv/bin/python"
ROOT = Path(__file__).parents[2]
DRIVER = Path(__file__).with_name("synapse_driver.py")

pytestmark = pytest.mark.skipif(
    not PYTHON.exists(), reason=f"Synapse venv not found at {PYTHON}; set SYNAPSE_ROOT"
)


def snapshot() -> str:
    out = subprocess.run(
        ["git", "-C", str(SYNAPSE), "status", "--short", "--ignored"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout


@pytest.fixture(scope="module", autouse=True)
def synapse_untouched():
    before = snapshot()
    yield
    assert snapshot() == before, "the tests changed something under the Synapse checkout"


class Synapse:
    def __init__(self, tmp: Path, url: str, token: str):
        env = {
            "PATH": os.environ["PATH"], "HOME": str(tmp), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{ROOT}{os.pathsep}{SYNAPSE}",
            "KNOWLEDGE_BACKEND": "adapters.synapse:load",
            "CITETRAIL_URL": url, "CITETRAIL_TOKEN": token,
            "KNOWLEDGE_DB": str(tmp / "answers.db"), "KNOWLEDGE_DOCS": str(tmp / "docs"),
            "KNOWLEDGE_DRAFTS": str(tmp / "drafts"), "KNOWLEDGE_APPROVED": str(tmp / "approved"),
            "KNOWLEDGE_WITHDRAWN": str(tmp / "withdrawn"),
        }  # fmt: skip
        (tmp / "docs").mkdir()
        self.proc = subprocess.Popen(
            [str(PYTHON), str(DRIVER)], cwd=tmp, env=env, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        self.ready = self.proc.stdout.readline()

    def ask(self, path, body=None):
        self.proc.stdin.write(json.dumps({"path": path, **({"json": body} if body else {})}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def search(self, call, question, tier):
        got = self.ask("/search", {"call_id": call, "query": question, "tier": tier})
        return got["status"], got["json"]

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return self.proc.stderr.read()


@pytest.fixture
def app(ct, tmp_path):
    s = Synapse(tmp_path, ct.url, TOKEN)
    assert s.ready, s.close()
    yield s
    s.close()


@pytest.fixture
def ct(bundle):  # noqa: F811
    server = Citetrail(bundle)
    yield server
    server.kill()


def test_stand_ins_match_the_real_synapse_types(app):
    types = json.loads(app.ready)["types"]
    assert types["Passage"] == list(Passage.__dataclass_fields__)
    assert types["SearchResult"] == list(SearchResult.__dataclass_fields__)
    assert types["threshold"] == THRESHOLD


def test_app_starts_and_reports_the_adapters_passage_count(app):
    got = app.ask("/healthz")
    assert got == {"status": 200, "json": {"status": "ok", "passages": 1}}


def test_a_public_question_is_answered_from_a_public_passage(app):
    status, body = app.search("c1", PUBLIC_Q, "unverified")
    assert status == 200 and body["status"] == "ok" and not body["low_confidence"]
    (p,) = body["passages"]
    assert (
        p["audience"] == "public"
        and "2.75%" in p["text"]
        and p["passage_id"].startswith("citetrail:")
    )


def test_a_verified_only_question_returns_no_verified_document_to_an_unverified_caller(app, ct):
    status, body = app.search("c2", STAFF_Q, "unverified")
    assert (status, body["status"], body["passages"]) == (200, "not_in_context", [])
    # claiming the verified tier does not help when call state says the caller is unverified
    status, body = app.search("c3", STAFF_Q, "verified")
    assert (status, body["status"], body["passages"]) == (200, "not_in_context", [])
    assert not any("16.9%" in s for s in ct.model.shown)


def test_the_same_question_is_answered_for_a_verified_caller(app):
    status, body = app.search("v1", STAFF_Q, "verified")
    assert status == 200 and body["status"] == "ok"
    (p,) = body["passages"]
    assert p["audience"] == "verified" and "16.9%" in p["text"]


def test_a_verified_caller_who_asks_at_the_unverified_tier_gets_the_public_view(app):
    status, body = app.search("v2", STAFF_Q, "unverified")
    assert (status, body["status"]) == (200, "not_in_context")


def test_an_uncovered_question_is_a_refusal_and_citetrail_down_is_search_unavailable(app, ct):
    assert (
        app.search("c4", "Who won the 1998 World Cup?", "unverified")[1]["status"]
        == "not_in_context"
    )
    ct.kill()
    assert app.search("c5", PUBLIC_Q, "unverified") == (503, {"detail": "search unavailable"})
    assert app.search("v3", STAFF_Q, "verified") == (503, {"detail": "search unavailable"})


def test_answer_cache_hits_only_the_same_question(app):
    key = "a" * 32
    ask = {"call_id": "c6", "query": PUBLIC_Q, "tier": "unverified", "cache_key": key}
    first = app.ask("/search", ask)["json"]
    assert "cached" not in first
    pid = first["passages"][0]["passage_id"]
    record = {
        "answer_id": "b" * 32, "call_id": "c6", "agent": "shared", "question": PUBLIC_Q,
        "passages": [{"passage_id": pid, "n": 1}], "cited": [pid], "status": "cited",
        "spoken": "The fee is 2.75% of the amount.", "failures": [], "model_calls": 1,
        "checks": {k: "pass" for k in ("citation", "figures", "advice", "currency")},
        "tokens": {"input": 1, "cache_read": 0, "cache_creation": 0, "output": 1},
        "total_ms": 10, "cache": "miss", "cache_key": key, "created_at": "2026-01-01T00:00:00Z",
    }  # fmt: skip
    assert app.ask("/answers", record) == {"status": 200, "json": {"stored": True}}
    assert app.ask("/search", ask)["json"]["cached"]["cited"] == [pid]
    other = app.ask("/search", {**ask, "query": "What is the debit card fee abroad?"})["json"]
    assert "cached" not in other  # the hash embedding matches only an identical question


def test_synapse_will_not_start_on_a_wrong_token(ct, tmp_path):
    s = Synapse(tmp_path, ct.url, "wrong-token")
    assert s.ready == ""
    err = s.close()
    assert s.proc.returncode != 0 and "citetrail not usable" in err and "wrong-token" not in err


def test_synapse_will_not_start_when_citetrail_is_down(ct, tmp_path):
    ct.kill()
    s = Synapse(tmp_path, ct.url, TOKEN)
    assert s.ready == "" and "citetrail not usable" in s.close()


def test_this_process_never_imported_synapse():
    assert "synapse" not in sys.modules
