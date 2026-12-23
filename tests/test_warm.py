import json
import threading

import httpx
import pytest
from typer.testing import CliRunner

from citetrail import cli
from citetrail.backend import OKFBackend, load_config
from citetrail.bundle import Bundle
from citetrail.llm import DEFAULT_KEEP_ALIVE, OllamaClient, OllamaEmbedder, keep_alive

OK = {"message": {"content": "{}"}}


def recorder(reply=OK):
    seen = []

    def handle(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=reply)

    return seen, httpx.MockTransport(handle)


def test_keep_alive_is_in_every_chat_and_embed_body_default_and_override():
    seen, transport = recorder(OK | {"embeddings": [[1.0]]})
    OllamaClient("m", transport=transport).chat([])
    OllamaClient("m", transport=transport, keep_alive="2h").chat([])
    OllamaEmbedder("e", transport=transport).embed(["x"], 1.0)
    OllamaEmbedder("e", transport=transport, keep_alive="5m").embed(["x"], 1.0)
    assert [b["keep_alive"] for _, b in seen] == [
        DEFAULT_KEEP_ALIVE,
        "2h",
        DEFAULT_KEEP_ALIVE,
        "5m",
    ]
    assert DEFAULT_KEEP_ALIVE == "30m"


def test_warm_is_one_token_with_the_normal_num_ctx():
    seen, transport = recorder()
    llm = OllamaClient("m", num_ctx=1234, transport=transport)
    assert llm.warm() is True
    llm.chat([])
    (path, warm), (_, normal) = seen
    assert path == "/api/chat" and warm["options"]["num_predict"] == 1
    assert warm["options"]["num_ctx"] == normal["options"]["num_ctx"] == 1234
    assert warm["keep_alive"] == normal["keep_alive"] and warm["model"] == normal["model"]


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("down"), httpx.ReadTimeout("slow"), httpx.Response(500)]
)
def test_warm_swallows_connection_errors_timeouts_and_http_errors(error, caplog):
    def handle(request):
        if isinstance(error, httpx.Response):
            return error
        raise error

    llm = OllamaClient("m", transport=httpx.MockTransport(handle))
    assert llm.warm() is False
    assert [r.getMessage() for r in caplog.records] == [
        "ollama warm-up failed: "
        + ("HTTPStatusError" if isinstance(error, httpx.Response) else type(error).__name__)
    ]


def test_warm_swallows_invalid_url(caplog):
    def bad(request):
        raise httpx.InvalidURL("bad")

    llm = OllamaClient("m", transport=httpx.MockTransport(bad))
    assert llm.warm() is False
    assert [r.getMessage() for r in caplog.records] == ["ollama warm-up failed: InvalidURL"]


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_or_empty_keep_alive_is_the_default(value):
    assert keep_alive(value) == DEFAULT_KEEP_ALIVE


@pytest.mark.parametrize(
    "value, sent",
    [("30m", "30m"), ("1h30m", "1h30m"), (" 2h ", "2h"), ("0", "0"), ("-1m", "-1m"),
     ("1.5h", "1.5h"), (".5h", ".5h"), ("10µs", "10µs"), (300, 300), (-1, -1), (0, 0)],
)  # fmt: skip
def test_what_ollama_parses_passes_and_ints_stay_numbers(value, sent):
    assert keep_alive(value) == sent and type(keep_alive(value)) is type(sent)


@pytest.mark.parametrize(
    "value", ["300", "-1", "1d", "30 min", "m30", "soon", "1h-30m", True, False, 1.5, ["30m"]]
)
def test_what_ollama_would_reject_is_a_clear_config_error(value, tmp_path):
    with pytest.raises(ValueError, match="keep_alive"):
        keep_alive(value)
    config = tmp_path / "config.yaml"
    config.write_text(f"backend: okf\nkeep_alive: {json.dumps(value)}\n")
    with pytest.raises(ValueError, match="keep_alive"):
        load_config(config)


def test_int_keep_alive_is_a_json_number_in_the_body():
    seen, transport = recorder(OK | {"embeddings": [[1.0]]})
    OllamaClient("m", transport=transport, keep_alive=-1).chat([])
    OllamaEmbedder("e", transport=transport, keep_alive=0).embed(["x"], 1.0)
    assert [b["keep_alive"] for _, b in seen] == [-1, 0]


def test_an_empty_config_file_is_not_a_type_error(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("")
    assert load_config(config) == {"keep_alive": DEFAULT_KEEP_ALIVE}


def test_load_config_reads_keep_alive(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("backend: okf\n")
    assert load_config(config)["keep_alive"] == "30m"
    config.write_text("backend: okf\nkeep_alive: 1h\n")
    assert load_config(config)["keep_alive"] == "1h"


class FakeServer:
    server_address = ("127.0.0.1", 1)

    def serve_forever(self):
        pass


def serve(monkeypatch, backend):
    monkeypatch.setattr(cli, "load_backend", lambda path: backend)
    monkeypatch.setattr(cli.webserver, "make_server", lambda *a, **k: FakeServer())
    return CliRunner().invoke(cli.app, ["serve", "--insecure-localhost"])


def test_serve_does_not_wait_for_warm_and_runs_it_once(monkeypatch):
    release, started, calls = threading.Event(), threading.Event(), []

    class Backend:
        def warm(self):
            calls.append(1)
            started.set()
            release.wait(10)

    result = serve(monkeypatch, Backend())  # returns while warm is still blocked
    assert result.exit_code == 0 and not release.is_set()
    assert started.wait(5) and calls == [1]
    release.set()


def test_embedder_warms_in_parallel_not_behind_the_chat_load(make_bundle):
    embedded = threading.Event()
    chat_saw_embed = []

    class Llm:
        model = "m"

        def warm(self):  # a chat load that only ends once the embed warm ran
            chat_saw_embed.append(embedded.wait(5))

    class Embedder:
        model = "e"

        def embed(self, texts, timeout):
            if texts == ["warm"]:
                embedded.set()
            return [[1.0] for _ in texts]

    backend = OKFBackend(Bundle(make_bundle()), Llm(), mode="retrieve_first", embedder=Embedder())
    backend.warm()
    assert chat_saw_embed == [True]


def test_serve_starts_and_warms_once_when_ollama_is_down(monkeypatch, make_bundle, caplog):
    seen = []

    def down(request):
        seen.append(request.url.path)
        raise httpx.ConnectError("down", request=request)

    transport = httpx.MockTransport(down)
    backend = OKFBackend(
        Bundle(make_bundle()),
        OllamaClient("m", transport=transport),
        mode="retrieve_first",
        embedder=OllamaEmbedder("e", transport=transport),
    )
    seen.clear()  # index building may have used the embedder already
    done = threading.Event()
    real = backend.warm
    monkeypatch.setattr(backend, "warm", lambda: (real(), done.set()))
    result = serve(monkeypatch, backend)
    assert result.exit_code == 0 and "http://127.0.0.1:" in result.output
    assert done.wait(5)
    assert seen.count("/api/chat") == 1 and seen.count("/api/embed") == 1
    assert sorted(r.getMessage() for r in caplog.records) == [
        "embedding warm-up failed: ConnectError",
        "ollama warm-up failed: ConnectError",
    ]
