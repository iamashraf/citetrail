"""Synapse's real provider layer (branch feat/ground-provider) against a live citetrail server.

Synapse's knowledge service runs in a child process on Synapse's own interpreter (driver.py). The
citetrail server runs here, on an ephemeral port, with a token file, a scripted model and a bundle
built in tmp. Nothing needs a GPU or Ollama. Synapse is read-only: bytecode, cwd and every data
path go to tmp, and a session fixture checks the worktree's git state before and after.

Tests named test_finding_* pin what Synapse and citetrail actually do where that is a gap or a
disagreement. They do not claim it is right; the desired behaviour is a strict xfail beside them.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.server import Handler, make_server

SYNAPSE = Path(os.environ.get("SYNAPSE_GROUND_ROOT", "/Users/<you>/github_space/synapse-wt-ground"))
PYTHON = SYNAPSE / ".venv/bin/python"
DRIVER = Path(__file__).with_name("driver.py")
CORPUS = Path(__file__).parents[2] / "corpus/synapse-docs"
TOKEN = "ct-secret-token-0123456789"
WRONG = "wrong-secret-token-9876543210"

PUBLIC_Q = "What is the debit card foreign transaction fee?"
PUBLIC_Q2 = "What is the Premier monthly account fee?"
STAFF_Q = "What is the loyalty loan rate?"
STAFF_FIGURE = "16.9%"
CARDS = "/fees/fees-cards.md"
SCRIPT = {  # question -> (file to open, sentence to answer with); any other question: decline
    PUBLIC_Q: (CARDS, "The fee is 2.75% of the amount."),
    PUBLIC_Q2: ("/fees/fees-current-accounts.md", "The Premier monthly fee is £12."),
    STAFF_Q: (
        "/products/offers-existing-customer-loan-rates.md",
        "The loyalty rate is 16.9% for £1,000 to £4,999.",
    ),
}
SCOPED_Q, OPEN_Q = "What is the lost card replacement fee?", "What is the card freeze fee?"
SCOPED_SCRIPT = {
    SCOPED_Q: ("/docs/scoped.md", "The lost card fee is £9."),
    OPEN_Q: ("/docs/open.md", "The card freeze fee is £5."),
}

pytestmark = pytest.mark.skipif(
    not PYTHON.exists(),
    reason=f"Synapse ground-provider worktree or its venv not found at {PYTHON}",
)


def git_state() -> str:
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(SYNAPSE), "--no-optional-locks", *args],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip

    return git("rev-parse", "HEAD") + git("status", "--porcelain", "--ignored")


@pytest.fixture(scope="module", autouse=True)
def synapse_untouched():
    before = git_state()
    yield
    assert git_state() == before, "the tests changed something under the Synapse worktree"


@pytest.fixture(scope="session")
def synapse_src(tmp_path_factory):
    """A copy of the worktree's synapse/ package, so a Synapse session editing it mid-run (it was
    doing so while this was written) cannot change the code between two tests. Nothing under
    the worktree is written."""
    dst = tmp_path_factory.mktemp("synapse_src")
    shutil.copytree(
        SYNAPSE / "synapse", dst / "synapse", ignore=shutil.ignore_patterns("__pycache__")
    )
    return dst


class Model:
    """Scripted model: open the file for the question, then answer from it. Records what it saw."""

    model = "fake"

    def __init__(self, script):
        self.script, self.shown, self.fail, self.delay = script, [], False, 0.0
        self.entered = threading.Event()  # set when a request reaches the model

    def chat(self, messages, json_mode=False, **opts):
        self.entered.set()
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model down")
        self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
        path, text = self.script.get(
            messages[1]["content"].split("Question: ")[1].split("\n")[0], (None, None)
        )
        if path is None:
            return json.dumps({"action": "decline"})
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": path})
        return json.dumps({"action": "answer", "answer": text, "sources": [path]})


class Recording(Handler):
    def _read_json(self):
        body = super()._read_json()
        self.server.seen.append(body)
        return body

    def _route(self):
        status = super()._route()
        self.server.requests.append((self.command, self.path.split("?")[0], status))
        return status


class LongRetryAfter(Recording):
    """citetrail's real 429 (its slots are full), with Retry-After 120 where it sends 1: to see
    Synapse's 30 s cap. Only the header value differs."""

    def _send(self, status, payload, headers=None):
        if status == 429:
            headers = {**(headers or {}), "Retry-After": "120"}
        return super()._send(status, payload, headers)


class Citetrail:
    def __init__(
        self, bundle, script, requests, port=0, token=TOKEN, max_concurrency=2, handler=Recording,
        tls=None,
    ):  # fmt: skip
        self.model = Model(script)
        self.server = make_server(
            OKFBackend(bundle, self.model), token, "127.0.0.1", port, max_concurrency, tls
        )
        self.server.seen = self.seen = []  # every valid, authorised /v1/ground body
        self.server.requests = requests  # (method, path, status) of every request, in order
        self.server.RequestHandlerClass = handler
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.index_version = bundle.index_version

    def kill(self):
        self.server.shutdown()
        self.server.server_close()

    def ground(self, labels, query):
        return httpx.post(
            self.url + "/v1/ground",
            json={"query": query, "labels": labels, "deadline_ms": 10_000},
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=10,
        ).json()


def write_scoped_bundle(root: Path) -> Bundle:
    docs = {
        "scoped": (
            'x-synapse-labels: [public, "agent:lost_card"]',
            "# Scoped\n\nThe lost card fee is £9.\n",
        ),
        "open": ("x-synapse-audience: public", "# Open\n\nThe card freeze fee is £5.\n"),
    }  # fmt: skip
    (root / "docs").mkdir(parents=True)
    (root / "index.md").write_text(
        '---\nokf_version: "0.3"\ntitle: t\n---\n# Sections\n* [Docs](/docs/index.md) - d\n'
    )
    (root / "docs/index.md").write_text(
        "# Docs\n\n" + "".join(f"* [{n}](/docs/{n}.md) - the {n} fee\n" for n in docs)
    )
    for name, (labels, body) in docs.items():
        (root / f"docs/{name}.md").write_text(
            f"---\ntype: Policy\ntitle: {name}\n{labels}\n"
            f'x-synapse-effective_date: "2026-01-01"\n---\n{body}'
        )
    return Bundle(root)


class Rig:
    def __init__(self, tmp: Path, synapse_src: Path):
        self.tmp, self.synapse_src, self.requests = tmp, synapse_src, []
        self.ct = self.proc = None
        (tmp / "pyc").mkdir()

    def start_ct(self, bundle=None, script=SCRIPT, **kw):
        if bundle is None:
            build(CORPUS, self.tmp / "bundle")
            bundle = Bundle(self.tmp / "bundle")
        self.ct = Citetrail(bundle, script, self.requests, **kw)
        return self.ct

    def start_synapse(self, token=TOKEN, mode=0o600, settings=None, env=None):
        tmp = self.tmp / "synapse"
        tmp.mkdir()
        token_file = tmp / "ground-token"
        token_file.write_text(token)
        token_file.chmod(mode)
        env = {
            "PATH": "/usr/bin:/bin", "HOME": str(tmp), "PYTHONPATH": str(self.synapse_src),
            "PYTHONPYCACHEPREFIX": str(self.tmp / "pyc"), "XDG_CACHE_HOME": str(tmp),
            "HF_HOME": str(tmp), "DRIVER_LOG": str(tmp / "synapse.log"),
            "KNOWLEDGE_DB": str(tmp / "answers.db"), "KNOWLEDGE_DOCS": str(tmp / "docs"),
            "KNOWLEDGE_DRAFTS": str(tmp / "drafts"), "KNOWLEDGE_APPROVED": str(tmp / "approved"),
            "KNOWLEDGE_WITHDRAWN": str(tmp / "withdrawn"),
            "KNOWLEDGE_GROUND_URL": self.ct.url, "KNOWLEDGE_GROUND_TOKEN_FILE": str(token_file),
            "KNOWLEDGE_GROUND_FALLBACK": "none",
        } | (env or {})  # fmt: skip
        if settings:
            (tmp / "settings.json").write_text(json.dumps(settings))
            env["KNOWLEDGE_SETTINGS"] = str(tmp / "settings.json")
        self.err = (tmp / "child.err").open("w")
        self.proc = subprocess.Popen(
            [str(PYTHON), "-B", "-P", str(DRIVER)], cwd=tmp, env=env, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
        )  # fmt: skip

    def ask(self, query, call="u", op="http", **extra):
        cmd = {"op": op, "call": call, "query": query} | extra
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, "the Synapse driver died: " + (self.tmp / "synapse/child.err").read_text()
        return json.loads(line)

    def breaker(self) -> dict:
        return self.ask(None, op="breaker")

    @property
    def hits(self) -> int:
        """Requests that reached citetrail's /v1/ground, authorised or not."""
        return sum(m == "POST" and p == "/v1/ground" for m, p, _ in self.requests)

    def count(self, method, path, status) -> int:
        return self.requests.count((method, path, status))

    def synapse_logs(self) -> str:
        self.err.flush()
        return "".join(
            (self.tmp / "synapse" / n).read_text() for n in ("synapse.log", "child.err")
        )  # fmt: skip

    def close(self):
        if self.proc:
            if self.proc.poll() is None:
                self.proc.stdin.write('{"op": "quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(10)
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.err.close()
        if self.ct:
            self.ct.kill()


@pytest.fixture
def rig(tmp_path, synapse_src):
    r = Rig(tmp_path, synapse_src)
    yield r
    r.close()


@pytest.fixture
def up(rig):
    rig.start_ct()
    rig.start_synapse()
    return rig


def test_case_a_public_question_is_ok_with_a_namespaced_passage_from_a_public_doc(up):
    got = up.ask(PUBLIC_Q, op="client")["ok"]  # the worker's own client, which checks the shape
    assert got["status"] == "ok"
    (p,) = got["passages"]
    assert p["passage_id"].startswith("citetrail:fees-cards@")
    assert "2.75%" in p["text"] and p["superseded_by"] is None
    (sent,) = up.ct.seen
    assert set(sent["labels"]) == {"public"} and sent["max_items"] == 3  # top_k default
    # the client's agent header (general_help) names no label: only call state does
    assert sent["deadline_ms"] <= 2300 and "tags" not in sent
    assert up.count("GET", "/v1/capabilities", 200) == 1  # Synapse reads them before the first use


def test_case_b_verified_only_question_as_unverified_caller_is_not_in_context(up, capsys):
    got = up.ask(STAFF_Q, call="u")
    assert got["status"] == 200 and got["json"]["status"] == "not_in_context"
    assert got["json"]["passages"] == []
    assert "verified" not in up.ct.seen[0]["labels"]
    everything = json.dumps(got) + up.synapse_logs() + capsys.readouterr().err  # citetrail's log
    assert STAFF_FIGURE not in everything and "loyalty rate" not in everything
    assert all(STAFF_FIGURE not in s for s in up.ct.model.shown)  # the model never saw it


def test_case_c_verified_caller_gets_the_verified_passage(up):
    got = up.ask(STAFF_Q, call="v")["json"]
    assert got["status"] == "ok"
    (p,) = got["passages"]
    assert p["audience"] == "verified" and STAFF_FIGURE in p["text"]
    assert set(up.ct.seen[0]["labels"]) == {"public", "verified"}


def test_case_j_a_verified_answer_is_never_served_to_an_unverified_caller_from_the_cache(up):
    assert up.ask(STAFF_Q, call="v")["json"]["status"] == "ok"
    got = up.ask(STAFF_Q, call="u")["json"]
    assert got["status"] == "not_in_context" and got["passages"] == []
    assert ["verified" in s["labels"] for s in up.ct.seen] == [True, False]


class TestAgentScope:
    @pytest.fixture
    def scoped(self, rig):
        rig.start_ct(write_scoped_bundle(rig.tmp / "scoped"), SCOPED_SCRIPT)
        rig.start_synapse()
        return rig

    def test_the_scoped_agent_reads_its_own_doc_and_others_do_not(self, scoped):
        own = scoped.ask(SCOPED_Q, state_agent="lost_card")["json"]
        assert own["status"] == "ok" and own["passages"][0]["passage_id"].startswith(
            "citetrail:scoped@"
        )
        for named in (
            "other_agent",
            "LOST_CARD",
            None,
        ):  # LOST_CARD is no valid label; None: no agent
            hidden = scoped.ask(SCOPED_Q, state_agent=named)["json"]
            assert hidden["status"] == "not_in_context" and hidden["passages"] == []
        for named in ("lost_card", "other_agent"):  # the unscoped doc is open to every agent
            assert scoped.ask(OPEN_Q, state_agent=named)["json"]["status"] == "ok"

    def test_a_header_naming_the_agent_gets_no_scoped_doc_and_no_label(self, scoped):
        """The agent label is access, so only call state may name it (the tree's newest edit; before
        it the header X-Synapse-Agent could, to anyone holding a worker token)."""
        got = scoped.ask(SCOPED_Q, agent="lost_card")["json"]  # header only, call state silent
        assert got["status"] == "not_in_context" and got["passages"] == []
        assert [set(s["labels"]) for s in scoped.ct.seen] == [{"public"}]

    def test_labels_sent_are_the_tier_plus_the_agents_own(self, scoped):
        for named in (
            "lost_card",
            "other_agent",
            "LOST_CARD",
            None,
        ):  # the last two: same key, one call
            scoped.ask(SCOPED_Q, state_agent=named)
        assert [set(s["labels"]) for s in scoped.ct.seen] == [
            {"public", "agent:lost_card"}, {"public", "agent:other_agent"}, {"public"}
        ]  # fmt: skip


def test_case_e_killed_citetrail_is_503_search_unavailable_and_never_not_in_context(up):
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok"
    up.ct.kill()
    assert up.ask(PUBLIC_Q2) == {"status": 503, "json": {"detail": "search unavailable"}}
    assert up.ask(PUBLIC_Q2, op="client") == {"raised": "KnowledgeUnavailable"}
    assert "unavailable code=transport" in up.synapse_logs()
    # a result already cached (60 s) is still served: bounded staleness, not an outage answer
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok"


def test_case_e_down_from_the_start_is_503_because_the_capabilities_cannot_load(rig):
    rig.start_ct()
    rig.start_synapse()
    rig.ct.kill()
    assert rig.ask(PUBLIC_Q) == {"status": 503, "json": {"detail": "search unavailable"}}
    logs = rig.synapse_logs()
    assert (
        "capabilities unavailable code=transport" in logs
        and "unavailable code=caps_unknown" in logs
    )


def test_case_f_wrong_bearer_is_503_with_config_http_401_in_the_log_and_no_token_anywhere(
    rig, capsys
):
    rig.start_ct()
    rig.start_synapse(token=WRONG)
    got = [rig.ask(f"question {i}") for i in range(3)]
    assert all(g == {"status": 503, "json": {"detail": "search unavailable"}} for g in got)
    logs = rig.synapse_logs()
    assert "capabilities unavailable code=config_http_401" in logs
    assert rig.hits == 0 and rig.count("GET", "/v1/capabilities", 401) == 1  # retried after 10 s
    for secret in (TOKEN, WRONG):
        assert secret not in logs + capsys.readouterr().err + json.dumps(got)


def test_a_token_file_open_to_others_stops_the_service_at_start_without_the_token(rig):
    rig.start_ct()
    rig.start_synapse(token=WRONG, mode=0o644)
    assert rig.proc.wait(30) != 0
    logs = rig.synapse_logs()
    assert "SecretFileError" in logs and WRONG not in logs


@pytest.mark.parametrize(
    "n, reaches", [(1, True), (300, True), (301, False), (500, False), (501, False)]
)
def test_case_g_query_limit_is_300_at_synapse_not_citetrails_500(up, n, reaches):
    got = up.ask("q" * n)
    if reaches:
        assert got["status"] == 200 and got["json"]["status"] == "not_in_context"
        assert len(up.ct.seen[0]["query"]) == n
    else:
        assert got == {"status": 422, "json": {"detail": "invalid request"}}
        assert up.requests == []  # not even the capabilities: citetrail's own 422 is out of reach


def test_case_g_the_workers_client_raises_value_error_for_an_over_long_query(up):
    assert up.ask("q" * 301, op="client") == {"raised": "ValueError"} and up.requests == []


def test_case_h_three_failures_open_the_breaker_and_calls_stop_reaching_citetrail(up):
    up.ct.model.fail = True  # citetrail answers a fixed 503
    for i in range(3):
        assert up.ask(f"question {i}")["status"] == 503
    assert up.hits == 3 and up.count("POST", "/v1/ground", 503) == 3
    for i in range(3, 6):
        assert up.ask(f"question {i}")["status"] == 503
    assert up.hits == 3 and "unavailable code=breaker_open" in up.synapse_logs()
    up.ct.model.fail = False  # healthy again, but the breaker holds for its 10 s cooldown
    assert up.ask(PUBLIC_Q)["status"] == 503 and up.hits == 3


def test_case_j_identical_query_hits_citetrail_once(up):
    first = up.ask(PUBLIC_Q)
    assert up.ask(PUBLIC_Q) == first
    assert up.ask("  " + PUBLIC_Q.upper() + " ") == first  # case and spacing are normalised
    assert up.hits == 1


def test_case_j_identical_query_from_another_caller_of_the_same_tier_shares_the_entry(up):
    assert up.ask(PUBLIC_Q, call="u")["json"]["status"] == "ok"
    assert up.ask(PUBLIC_Q, call="u2")["json"]["status"] == "ok" and up.hits == 1


def test_case_j_other_labels_or_agent_miss(up):
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok" and up.hits == 1
    assert up.ask(PUBLIC_Q, call="v")["json"]["status"] == "ok" and up.hits == 2  # tier labels
    assert (
        up.ask(PUBLIC_Q, state_agent="other_agent")["json"]["status"] == "ok" and up.hits == 3
    )  # agent label


def test_case_j_tags_citetrail_does_not_declare_are_not_sent_so_they_do_not_miss(up):
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok" and up.hits == 1
    assert up.ask(PUBLIC_Q, tags=["fees"])["json"]["status"] == "ok" and up.hits == 1
    assert all("tags" not in s for s in up.ct.seen)


def test_case_j_a_different_top_k_misses(rig):
    rig.start_ct()
    rig.start_synapse(settings={"general_help": {"top_k": 3}, "tight": {"top_k": 1}})
    assert rig.ask(PUBLIC_Q)["json"]["status"] == "ok"
    assert rig.ask(PUBLIC_Q, agent="tight")["json"]["status"] == "ok"
    assert [s["max_items"] for s in rig.ct.seen] == [3, 1] and rig.hits == 2


class TestIndexVersionChange:
    @pytest.fixture
    def restarted(self, rig):
        return self.restart(rig)

    @pytest.fixture
    def restarted_fast_caps(self, rig):
        return self.restart(rig, {"DRIVER_CAPS_REFRESH_S": "0.5"})

    @staticmethod
    def restart(rig, env=None):
        """Q1 cached from server one; the bundle changes and it restarts on the same port."""
        first = rig.start_ct()
        rig.start_synapse(env=env)
        assert rig.ask(PUBLIC_Q)["json"]["status"] == "ok"
        port = first.server.server_address[1]
        first.kill()
        shutil.copytree(rig.tmp / "bundle", rig.tmp / "bundle2")
        with (rig.tmp / "bundle2/fees/fees-cards.md").open("a") as f:
            f.write("\nThis table was reissued.\n")
        second = rig.start_ct(Bundle(rig.tmp / "bundle2"), port=port)
        assert second.index_version != first.index_version
        rig.mark = rig.hits
        return rig

    def test_finding_the_cache_serves_the_old_answer_until_another_call_shows_the_new_version(
        self, restarted
    ):
        r = restarted
        assert r.ask(PUBLIC_Q)["json"]["status"] == "ok" and r.hits == r.mark  # stale, from cache
        assert r.ask(PUBLIC_Q2)["json"]["status"] == "ok" and r.hits == r.mark + 1  # learns it
        assert r.ask(PUBLIC_Q)["json"]["status"] == "ok" and r.hits == r.mark + 2  # now a miss

    @pytest.mark.xfail(strict=True, reason="the version is learned only from a provider reply")
    def test_desired_the_first_query_after_a_bundle_change_reaches_citetrail(self, restarted):
        restarted.ask(PUBLIC_Q)
        assert restarted.hits == restarted.mark + 1

    def test_a_capabilities_refresh_ends_the_staleness_but_not_for_the_call_that_triggers_it(
        self, restarted_fast_caps
    ):
        """The tree's newest edit: capabilities (with index_version) are re-read every
        CAPS_REFRESH_S (5 s; 0.5 s in the child), cache hits included. Stale for a bounded time."""
        r = restarted_fast_caps
        caps = r.count("GET", "/v1/capabilities", 200)
        time.sleep(0.7)  # the refresh is now due
        assert (
            r.ask(PUBLIC_Q)["json"]["status"] == "ok" and r.hits == r.mark
        )  # still the OLD answer
        time.sleep(0.3)  # the refresh it kicked off ran in the background
        assert r.count("GET", "/v1/capabilities", 200) == caps + 1
        assert r.ask(PUBLIC_Q)["json"]["status"] == "ok" and r.hits == r.mark + 1  # now a miss


class TestBreakerHalfOpen:
    """Synapse's cooldown is a module constant (10 s), so the child driver patches it to 2 s."""

    COOLDOWN = 2.0

    @pytest.fixture
    def opened(self, rig):
        """Three failures open the breaker; citetrail is restarted (healthy) while it is open."""
        rig.start_ct()
        rig.start_synapse(env={"DRIVER_BREAKER_COOLDOWN_S": str(self.COOLDOWN)})
        rig.ct.model.fail = True
        assert [rig.ask(f"question {i}")["status"] for i in range(3)] == [503] * 3
        assert rig.hits == 3 and rig.breaker()["failures"] == 3
        port = rig.ct.server.server_address[1]
        rig.ct.kill()
        rig.start_ct(Bundle(rig.tmp / "bundle"), port=port)
        rig.mark = rig.hits
        assert 0 < rig.breaker()["left"] <= self.COOLDOWN, "the machine was too slow for this test"
        assert rig.ask(PUBLIC_Q)["status"] == 503 and rig.hits == rig.mark  # still closed off
        return rig

    def wait_out(self, rig):
        time.sleep(max(0, rig.breaker()["left"]) + 0.2)

    def test_after_the_cooldown_exactly_one_probe_reaches_citetrail_and_success_closes_it(
        self, opened
    ):
        r = opened
        self.wait_out(r)
        r.ct.model.delay = 0.4  # keeps the probe in flight while the others arrive
        out = r.ask(None, op="burst", queries=[PUBLIC_Q, PUBLIC_Q2, STAFF_Q, "another question"])
        assert sorted(o["status"] for o in out) == [200, 503, 503, 503]
        assert r.hits == r.mark + 1  # the probe, and only it
        assert r.breaker()["failures"] == 0  # the probe answered: closed
        r.ct.model.delay = 0
        assert r.ask("fresh one")["status"] == 200 and r.ask("fresh two")["status"] == 200
        assert r.hits == r.mark + 3  # closed: every new question goes through again

    def test_a_failing_probe_reopens_it_for_a_whole_new_cooldown(self, opened):
        r = opened
        self.wait_out(r)
        r.ct.model.fail = True
        assert r.ask(PUBLIC_Q)["status"] == 503 and r.hits == r.mark + 1  # the probe failed
        assert self.COOLDOWN - 1 < r.breaker()["left"] <= self.COOLDOWN  # a fresh cooldown
        assert r.ask(PUBLIC_Q2)["status"] == 503 and r.hits == r.mark + 1  # shut again
        r.ct.model.fail = False
        self.wait_out(r)
        assert r.ask(PUBLIC_Q2)["json"]["status"] == "ok" and r.hits == r.mark + 2  # next probe
        assert r.breaker()["failures"] == 0


def hold_the_only_slot(rig, seconds):
    """One slow request straight to citetrail holds its only slot (two model calls this long)."""
    rig.breaker()  # the child takes seconds to start: do that before the clock runs
    rig.ct.model.delay = seconds
    rig.ct.model.entered.clear()
    t = threading.Thread(target=rig.ct.ground, args=(["public"], PUBLIC_Q2))
    t.start()
    assert rig.ct.model.entered.wait(5)
    return t


class Test429:
    def test_busy_citetrail_is_503_at_once_and_the_breaker_keeps_to_retry_after_capped_at_30(
        self, rig
    ):
        rig.start_ct(max_concurrency=1, handler=LongRetryAfter)  # sends Retry-After: 120
        rig.start_synapse()
        held = hold_the_only_slot(rig, 1.0)
        t0 = time.monotonic()
        got = rig.ask(PUBLIC_Q)
        took = time.monotonic() - t0
        b = rig.breaker()
        held.join()
        assert got == {"status": 503, "json": {"detail": "search unavailable"}}  # no fallback
        assert took < 1.5, "Synapse waited instead of falling through"  # 120 s asked, no sleep
        assert rig.count("POST", "/v1/ground", 429) == 1
        assert "unavailable code=http_429" in rig.synapse_logs()
        assert b["failures"] == 3 and 29 < b["left"] <= 30  # open, and 120 s was cut to 30
        seen = len(rig.requests)  # the slot is free now, but the breaker holds
        assert rig.ask(PUBLIC_Q)["status"] == 503 and len(rig.requests) == seen
        assert "unavailable code=breaker_open" in rig.synapse_logs()

    def test_with_citetrails_own_retry_after_of_1_the_breaker_lets_one_probe_through_after_it(
        self, rig
    ):
        rig.start_ct(max_concurrency=1)
        rig.start_synapse()
        held = hold_the_only_slot(rig, 1.0)
        assert rig.ask(PUBLIC_Q)["status"] == 503 and rig.count("POST", "/v1/ground", 429) == 1
        left = rig.breaker()["left"]
        assert 0 < left <= 1.0
        assert rig.ask(PUBLIC_Q)["status"] == 503 and rig.count("POST", "/v1/ground", 429) == 1
        held.join()
        rig.ct.model.delay = 0
        time.sleep(left + 0.2)
        assert rig.ask(PUBLIC_Q)["json"]["status"] == "ok"  # the probe, answered
        assert rig.breaker()["failures"] == 0


def test_401_on_the_ground_path_after_capabilities_loaded_is_503_with_the_config_code(up, capsys):
    rotated = "rotated-secret-token-5555555555"
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok"
    assert up.count("GET", "/v1/capabilities", 200) == 1
    up.ct.server.token = rotated  # the server's token changes while Synapse still holds the old one
    got = up.ask(PUBLIC_Q2)
    assert got == {"status": 503, "json": {"detail": "search unavailable"}}  # never an answer
    assert up.count("POST", "/v1/ground", 401) == 1
    assert up.count("GET", "/v1/capabilities", 401) == 0  # the capabilities were not asked again
    logs = up.synapse_logs()
    assert "unavailable code=config_http_401" in logs
    for secret in (TOKEN, rotated):
        assert secret not in logs + capsys.readouterr().err + json.dumps(got)
    # an answer cached before the rotation is still served (bounded staleness, as for an outage)
    assert up.ask(PUBLIC_Q)["json"]["status"] == "ok"
    up.ct.server.token = (
        TOKEN  # the 401 was not cached: with the token back, the question is answered
    )
    assert up.ask(PUBLIC_Q2)["json"]["status"] == "ok"
