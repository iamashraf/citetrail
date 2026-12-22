"""Mutual TLS on the provider server: what is refused, and that a refused peer reaches no route."""

import socket
import ssl
import subprocess
import threading

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle
from citetrail.server import Handler, make_server, tls_context
from test_server import GOOD, TOKEN, Model

HEADERS = {"Authorization": f"Bearer {TOKEN}"}
ROUTES = ["/healthz", "/readyz", "/v1/capabilities"]


def client_context(trust, cert=None) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cafile=trust)
    if cert:
        ctx.load_cert_chain(cert.crt, cert.key)
    return ctx


class Mtls:
    def __init__(self, url, pki, hits):
        self.url, self.pki, self.hits = url, pki, hits

    def get(self, path, *, cert="good", trust=None, headers=HEADERS):
        cert = {"good": self.pki.client, "none": None}.get(cert, cert)
        ctx = client_context(trust or self.pki.ca, cert)
        with httpx.Client(verify=ctx, trust_env=False, timeout=5) as http:
            return http.get(self.url + path, headers=headers)

    def post(self, body=GOOD, *, cert="good", headers=HEADERS):
        cert = {"good": self.pki.client, "none": None}.get(cert, cert)
        with httpx.Client(verify=client_context(self.pki.ca, cert), trust_env=False) as http:
            return http.post(self.url + "/v1/ground", json=body, headers=headers, timeout=5)


@pytest.fixture
def mtls(make_bundle, pki):
    started = []

    def start(server_cert=None):
        hits = []

        class Counting(Handler):
            def _route(self):
                hits.append(self.path)
                return super()._route()

        ctx = tls_context((server_cert or pki.server).crt, (server_cert or pki.server).key, pki.ca)
        server = make_server(OKFBackend(Bundle(make_bundle()), Model()), TOKEN, tls=ctx)
        server.RequestHandlerClass = Counting
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        return Mtls(f"https://127.0.0.1:{server.server_address[1]}", pki, hits)

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


# --- unit: the context ---------------------------------------------------------------------


def test_context_demands_a_client_cert_and_tls_1_2_or_better(pki):
    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2


@pytest.mark.parametrize("bad", ["missing_key", "key_of_another_cert", "ca_is_not_a_cert"])
def test_context_refuses_unusable_files(pki, tmp_path, bad):
    junk = tmp_path / "junk"
    junk.write_text("not pem")
    args = {
        "missing_key": (pki.server.crt, str(tmp_path / "none.key"), pki.ca),
        "key_of_another_cert": (pki.server.crt, pki.client.key, pki.ca),
        "ca_is_not_a_cert": (pki.server.crt, pki.server.key, str(junk)),
    }[bad]
    with pytest.raises((OSError, ssl.SSLError)):
        tls_context(*args)


def test_tls_without_a_token_is_refused(make_bundle, pki):
    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    with pytest.raises(ValueError, match="second factor"):
        make_server(OKFBackend(Bundle(make_bundle()), Model()), None, tls=ctx)


# --- integration: real handshakes ------------------------------------------------------------


def test_a_client_with_a_good_cert_and_token_is_served(mtls):
    m = mtls()
    assert m.get("/healthz").json() == {"status": "ok"}
    assert m.get("/readyz").status_code == 200
    assert m.get("/v1/capabilities").status_code == 200
    r = m.post()
    assert r.status_code == 200 and r.json()["status"] == "found"


@pytest.mark.parametrize("path", ROUTES)
def test_no_client_cert_fails_the_handshake_and_reaches_no_route(mtls, path):
    m = mtls()
    with pytest.raises(httpx.TransportError):
        m.get(path, cert="none")
    with pytest.raises(httpx.TransportError):
        m.post(cert="none")
    assert m.hits == []


@pytest.mark.parametrize("which", ["other_client", "expired_client"])
def test_a_cert_from_another_ca_or_an_expired_one_is_refused(mtls, pki, which):
    m = mtls()
    stranger = getattr(pki, which)
    for path in ROUTES:
        with pytest.raises(httpx.TransportError):
            m.get(path, cert=stranger)
    with pytest.raises(httpx.TransportError):
        m.post(cert=stranger)
    assert m.hits == []


def test_the_expired_cert_really_is_expired(pki):
    cmd = ["openssl", "x509", "-checkend", "0", "-noout", "-in", pki.expired_client.crt]
    run = subprocess.run(cmd)
    assert run.returncode == 1


def test_a_client_that_does_not_trust_the_server_cert_refuses_it(mtls, pki):
    m = mtls()
    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        m.get("/healthz", trust=pki.other_ca)
    m2 = mtls(server_cert=pki.other_server)  # a server cert from a CA the client does not trust
    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        m2.get("/healthz")


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_a_good_cert_with_a_missing_or_wrong_token_is_401(mtls, headers):
    m = mtls()
    assert m.get("/v1/capabilities", headers=headers).status_code == 401
    assert m.post(headers=headers).status_code == 401


def test_plain_http_to_the_tls_port_fails_and_reaches_no_route(mtls):
    m = mtls()
    with pytest.raises(httpx.TransportError):
        httpx.get(m.url.replace("https", "http") + "/healthz", trust_env=False, timeout=5)
    assert m.hits == []


# --- boundary --------------------------------------------------------------------------------


def test_a_peer_that_never_handshakes_does_not_block_the_others(mtls):
    m = mtls()
    port = int(m.url.rsplit(":", 1)[1])
    with socket.create_connection(("127.0.0.1", port)) as stalled:  # connects, then says nothing
        assert m.get("/healthz").status_code == 200
        stalled.sendall(b"GET /healthz HTTP/1.1\r\n\r\n")  # plain bytes inside the TLS port
    assert m.get("/healthz").status_code == 200
    assert len(m.hits) == 2  # only the two TLS requests reached a route


def test_nothing_secret_reaches_the_log(mtls, pki, capsys):
    m = mtls()
    m.get("/healthz")
    m.post()
    with pytest.raises(httpx.TransportError):
        m.get("/healthz", cert="none")
    with pytest.raises(httpx.TransportError):
        m.get("/healthz", cert=pki.expired_client)
    err = capsys.readouterr().err
    assert "GET /healthz 200" in err and "connection failed" in err
    assert TOKEN not in err and "PRIVATE KEY" not in err and "BEGIN" not in err
    assert pki.client.key not in err and pki.server.key not in err
