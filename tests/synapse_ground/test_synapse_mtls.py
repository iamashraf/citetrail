"""Synapse's knowledge service (its own interpreter, driver.py) against the mutual-TLS citetrail
server. SYNAPSE_REQUIRE_TLS=1 and TLS_CLIENT_DIR are the only TLS settings Synapse needs here:
KNOWLEDGE_GROUND_URL is https and Synapse's client presents the certificate in TLS_CLIENT_DIR
(tls.crt, tls.key, ca.crt). There is no plaintext listener anywhere in these tests. Synapse is
read-only: see test_synapse_ground.py for how.
"""

import json
import shutil
import ssl

import pytest
from test_synapse_ground import (
    PUBLIC_Q,
    PUBLIC_Q2,
    PYTHON,
    STAFF_FIGURE,
    STAFF_Q,
    TOKEN,
    Rig,
    git_state,
    synapse_src,  # noqa: F401  (a fixture)
)

from citetrail.server import tls_context

UNAVAILABLE = {"status": 503, "json": {"detail": "search unavailable"}}
pytestmark = pytest.mark.skipif(not PYTHON.exists(), reason=f"Synapse venv not found at {PYTHON}")


@pytest.fixture(scope="module", autouse=True)
def synapse_untouched():
    before = git_state()
    yield
    assert git_state() == before, "the tests changed something under the Synapse worktree"


def folder(tmp, name, cert, ca, with_cert=True):
    """A TLS_CLIENT_DIR in the cert-manager layout."""
    path = tmp / name
    path.mkdir()
    shutil.copy(ca, path / "ca.crt")
    if with_cert:
        shutil.copy(cert.crt, path / "tls.crt")
        shutil.copy(cert.key, path / "tls.key")
    return path


@pytest.fixture
def rig(tmp_path, synapse_src, pki):  # noqa: F811
    r = Rig(tmp_path, synapse_src)
    r.pki = pki
    r.env = lambda client_dir: {"SYNAPSE_REQUIRE_TLS": "1", "TLS_CLIENT_DIR": str(client_dir)}
    yield r
    r.close()


def start(rig, client_dir=None, server_cert=None):
    pki = rig.pki
    server_cert = server_cert or pki.server
    rig.start_ct(tls=tls_context(server_cert.crt, server_cert.key, pki.ca))
    rig.start_synapse(env=rig.env(client_dir or folder(rig.tmp, "good", pki.client, pki.ca)))


@pytest.fixture
def up(rig):
    start(rig)
    return rig


def test_a_public_question_is_ok_over_mutual_tls(up):
    got = up.ask(PUBLIC_Q, op="client")["ok"]
    assert got["status"] == "ok" and "2.75%" in got["passages"][0]["text"]
    assert up.ct.url.startswith("https://")
    assert up.count("GET", "/v1/capabilities", 200) == 1 and up.hits == 1


def test_a_verified_only_question_as_an_unverified_caller_is_refused(up, capsys):
    got = up.ask(STAFF_Q, call="u")
    assert got["status"] == 200 and got["json"] == {**got["json"], "status": "not_in_context"}
    assert got["json"]["passages"] == [] and "verified" not in up.ct.seen[0]["labels"]
    everything = json.dumps(got) + up.synapse_logs() + capsys.readouterr().err
    assert STAFF_FIGURE not in everything
    assert up.ask(STAFF_Q, call="v")["json"]["status"] == "ok"  # the same stack serves verified


def test_finding_no_client_cert_in_synapse_is_unavailable_but_logged_as_code_json(rig, capsys):
    """TLS_CLIENT_DIR holds only ca.crt, so Synapse cannot build a client context. It answers
    503 as it should, but the log code is "json" (the ValueError lands in the capabilities
    parse handler): Synapse has no TLS-specific code, so the cause is not visible in the code."""
    start(rig, folder(rig.tmp, "nocert", None, rig.pki.ca, with_cert=False))
    got = rig.ask(PUBLIC_Q)
    logs = rig.synapse_logs()
    assert got == UNAVAILABLE, logs
    assert rig.requests == []  # nothing reached citetrail
    assert "capabilities unavailable code=json" in logs
    secrets = [TOKEN, "PRIVATE KEY", rig.pki.client.key]
    assert not any(s in logs + capsys.readouterr().err + json.dumps(got) for s in secrets)


def test_a_synapse_client_cert_from_another_ca_is_refused_at_the_handshake(rig, capsys):
    pki = rig.pki
    start(rig, folder(rig.tmp, "stranger", pki.other_client, pki.ca))
    got = rig.ask(PUBLIC_Q)
    assert got == UNAVAILABLE and rig.requests == []  # the handshake failed: no route was reached
    # TLS 1.3: the client finishes its handshake before the server drops the unknown cert, so
    # Synapse sees the failure at capabilities (code=transport) or at the first search (SSLError)
    logs = rig.synapse_logs()
    assert "capabilities unavailable code=transport" in logs or "search failed: SSLError" in logs
    assert TOKEN not in logs + capsys.readouterr().err


def test_a_server_cert_from_an_untrusted_ca_is_unavailable(rig, capsys):
    start(rig, server_cert=rig.pki.other_server)  # Synapse trusts pki.ca only
    got = rig.ask(PUBLIC_Q)
    assert got == UNAVAILABLE and rig.requests == []
    assert "unavailable code=transport" in rig.synapse_logs()
    assert TOKEN not in rig.synapse_logs() + capsys.readouterr().err
    assert rig.ask(PUBLIC_Q2, op="client") == {"raised": "KnowledgeUnavailable"}


def test_a_plain_http_ground_url_is_refused_under_require_tls(rig):
    rig.start_ct(tls=tls_context(rig.pki.server.crt, rig.pki.server.key, rig.pki.ca))
    client_dir = folder(rig.tmp, "good", rig.pki.client, rig.pki.ca)
    plain = rig.ct.url.replace("https://", "http://")
    rig.ct.url = plain  # the URL Synapse is given; the server stays TLS-only
    rig.start_synapse(env=rig.env(client_dir))
    assert rig.proc.wait(30) != 0  # the service refuses to start
    logs = rig.synapse_logs()
    assert "SYNAPSE_REQUIRE_TLS" in logs and TOKEN not in logs and plain not in logs
    assert rig.requests == []


def test_the_server_end_of_these_tests_is_tls_only(up):
    ctx = ssl.create_default_context(cafile=up.pki.ca)
    assert up.ct.server.tls.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
