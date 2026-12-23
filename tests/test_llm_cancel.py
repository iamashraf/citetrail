"""Aborting a model call closes its connection to Ollama, and the caller returns at once."""

import json
import socket
import threading
import time

import pytest

from citetrail import cancel
from citetrail.llm import OllamaClient


class Stub:
    """A TCP server that reads the request and never answers. eof is set when the peer closes."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.got_request, self.eof = threading.Event(), threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.sock.getsockname()[1]}"

    def _serve(self):
        try:
            conn, _ = self.sock.accept()
        except OSError:  # the fixture closed the socket: no call was made
            return
        conn.recv(65536)
        self.got_request.set()
        conn.settimeout(10)
        try:
            while conn.recv(1024):
                pass
            self.eof.set()  # recv returned b"": the client closed
        except OSError:
            pass


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.sock.close()


def test_int_abort_closes_the_connection_and_chat_raises_cancelled(stub):
    llm = OllamaClient("m", stub.url)
    scope, out = cancel.Scope(), {}

    def call():
        token = cancel.activate(scope)
        try:
            llm.chat([{"role": "user", "content": "x"}])
        except cancel.Cancelled:
            out["cancelled"] = time.monotonic()
        finally:
            cancel.deactivate(token)

    t = threading.Thread(target=call)
    t.start()
    assert stub.got_request.wait(5)
    start = time.monotonic()
    scope.abort()
    t.join(5)
    assert not t.is_alive() and out["cancelled"] - start < 1.0
    assert stub.eof.wait(5)  # Ollama sees the connection close, so it can stop generating


def test_unit_a_scope_aborted_before_the_call_never_connects(stub):
    scope = cancel.Scope()
    scope.abort()
    token = cancel.activate(scope)
    try:
        with pytest.raises(cancel.Cancelled):
            OllamaClient("m", stub.url).chat([])
    finally:
        cancel.deactivate(token)
    assert not stub.got_request.wait(0.2)


def test_unit_a_call_without_a_scope_still_answers():
    import httpx

    reply = {"message": {"content": json.dumps({"a": 1})}}
    llm = OllamaClient(
        "m", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    )
    assert json.loads(llm.chat([])) == {"a": 1}
