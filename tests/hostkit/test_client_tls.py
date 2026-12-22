"""GroundClient over mutual TLS, against the real citetrail server."""

import ssl
import threading

import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle
from citetrail.server import make_server, tls_context
from hostkit.client import GroundClient
from hostkit.results import ProviderUnavailable
from test_server import TOKEN, Model


@pytest.fixture
def url(make_bundle, pki):
    ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
    server = make_server(OKFBackend(Bundle(make_bundle()), Model()), TOKEN, tls=ctx)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield f"https://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def context(trust, cert=None):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=trust)
    if cert:
        ctx.load_cert_chain(cert.crt, cert.key)
    return ctx


def fails(client) -> ProviderUnavailable:
    with pytest.raises(ProviderUnavailable) as err:
        client.register()
    return err.value


def test_cert_paths_and_a_context_both_work(url, pki):
    paths = GroundClient(url, TOKEN, cert_files=(pki.client.crt, pki.client.key, pki.ca))
    assert paths.register()["contract"] == "0.2"
    ctx = GroundClient(url, TOKEN, ssl_context=context(pki.ca, pki.client))
    result = ctx.register() and ctx.ground("late fee?", ["public"], 5000)
    assert result.status == "found"


def test_no_client_cert_is_unavailable_not_a_none(url, pki):
    err = fails(GroundClient(url, TOKEN, ssl_context=context(pki.ca)))
    assert err.reason == "tls"


def test_a_cert_from_another_ca_or_expired_is_unavailable(url, pki):
    for cert in (pki.other_client, pki.expired_client):
        assert fails(GroundClient(url, TOKEN, ssl_context=context(pki.ca, cert))).reason == "tls"


def test_an_untrusted_server_cert_is_unavailable_and_the_message_holds_no_secret(url, pki):
    err = fails(GroundClient(url, TOKEN, ssl_context=context(pki.other_ca, pki.client)))
    assert err.reason == "tls" and TOKEN not in str(err) and "BEGIN" not in str(err)


def test_https_without_any_client_cert_is_refused_by_the_server(url):
    assert fails(GroundClient(url, TOKEN)).reason == "tls"  # system trust: the test CA is unknown


def test_a_wrong_token_over_good_tls_is_a_rejection_not_an_outage(url, pki):
    from hostkit.results import ProviderRejected

    c = GroundClient(url, "wrong", ssl_context=context(pki.ca, pki.client))
    with pytest.raises(ProviderRejected):
        c.register()


def test_tls_settings_need_https_and_one_source():
    with pytest.raises(ValueError, match="https"):
        GroundClient("http://127.0.0.1:1", None, ssl_context=ssl.create_default_context())
    with pytest.raises(ValueError, match="not both"):
        GroundClient("https://h", None, ssl_context=ssl.create_default_context(),
                     cert_files=("a", "b", "c"))  # fmt: skip
