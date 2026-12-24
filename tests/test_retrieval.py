"""Search for retrieve_first: BM25 words, embeddings, the fallback between them, the index file."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from citetrail import embeddings
from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, Concept
from citetrail.lexical import tokens
from citetrail.llm import EmbeddingUnavailable, OllamaEmbedder
from citetrail.retrieve import COOLDOWN, Retriever
from citetrail.server import make_server
from conftest import Scripted
from ingest_support import READ, WRITE, Model, body

FEE = Concept(
    "docs/fee.md",
    {"title": "Card fees", "description": "charges"},
    "# Card fees\n\nA fee of £12 applies.\n",
)
HOURS = Concept("docs/hours.md", {"title": "Opening hours"}, "# Hours\n\nWe open at nine.\n")
CANARY = "CANARYTEXT"


def bundle_of(*concepts, version="v1"):
    return SimpleNamespace(concepts={c.path: c for c in concepts}, index_version=version)


class Fake:
    """Embeds by word counts, and knows "penalty" means "fee". Counts what it was asked."""

    model = "fake-embed"

    def __init__(self):
        self.texts: list[str] = []
        self.down = False
        self.extra: list[float] = []  # lets a test change the vector size

    def embed(self, texts, timeout):
        if self.down:
            raise EmbeddingUnavailable("down")
        self.texts += texts
        return [self._vector(t) for t in texts]

    def _vector(self, text):
        words = [("fee" if w == "penalty" else w) for w in text.lower().replace(".", " ").split()]
        return [
            float(words.count(w)) for w in ("fee", "charges", "hours", "nine", "open", "card")
        ] + [0.01, *self.extra]


def retriever(*concepts, fake=None, cache=None, clock=None, **kw):
    r = Retriever(bundle_of(*concepts, **kw), fake, cache, clock=clock or (lambda: 0.0))
    assert r.ready.wait(5)
    return r


# --- unit: words ------------------------------------------------------------------------


def test_unit_stemmer_joins_word_forms_and_drops_stop_words():
    assert tokens("What charges were charged?") == ["charg", "were", "charg"]
    assert tokens("the of a") == []


def test_unit_bm25_ranks_by_words_and_finds_nothing_without_a_shared_word():
    r = retriever(FEE, HOURS)
    assert [c.path for c in r.search([FEE, HOURS], "late card fee", 2)] == ["docs/fee.md"]
    assert r.search([FEE, HOURS], "penalty", 2) == []
    assert r.search([FEE, HOURS], "", 2) == []
    assert r.search([], "fee", 2) == []


def test_unit_a_rare_word_match_is_found_when_the_embeddings_rank_it_low():
    """The embedder does not know the rare word, so it ranks the blank document first. A dense-only
    search then missed the document that holds the word."""
    blank = Concept("docs/blank.md", {"title": "Blank"}, "# Blank\n\nNothing here.\n")
    rare = Concept(
        "docs/rare.md", {"title": "Probe note"},
        "# Probe note\n\nThe fee card fee hours zxqvrare rule applies.\n",
    )  # fmt: skip
    r = retriever(FEE, HOURS, blank, rare, fake=Fake())
    assert [c.path for c in r.search([FEE, HOURS, blank, rare], "zxqvrare", 1)] == ["docs/rare.md"]


def test_unit_a_rare_word_is_found_after_a_write_once_the_new_index_is_ready():
    """A write makes a new Retriever (for_bundle). Once its dense index is ready the new document
    must still be found by its rare word, not only through the BM25 fallback while it builds."""
    blank = Concept("docs/blank.md", {"title": "Blank"}, "# Blank\n\nNothing here.\n")
    rare = Concept(
        "docs/rare.md", {"title": "Probe note"},
        "# Probe note\n\nThe fee card fee hours zxqvrare rule applies.\n",
    )  # fmt: skip
    first = retriever(FEE, HOURS, blank, fake=Fake())
    after = first.for_bundle(bundle_of(FEE, HOURS, blank, rare, version="v2"))
    assert after.ready.wait(5) and not after.degraded()
    pool = [FEE, HOURS, blank, rare]
    assert [c.path for c in after.search(pool, "zxqvrare", 1)] == ["docs/rare.md"]


# --- unit: embeddings -------------------------------------------------------------------


def test_unit_embeddings_find_what_words_cannot():
    r = retriever(FEE, HOURS, fake=Fake())
    assert [c.path for c in r.search([FEE, HOURS], "is there a penalty", 1)] == ["docs/fee.md"]


def test_unit_search_only_returns_concepts_of_the_pool():
    r = retriever(FEE, HOURS, fake=Fake())
    assert [c.path for c in r.search([HOURS], "is there a penalty", 4)] == ["docs/hours.md"]


def test_unit_k_caps_the_result():
    r = retriever(FEE, HOURS, fake=Fake())
    assert len(r.search([FEE, HOURS], "fee", 1)) == 1


# --- fallback ---------------------------------------------------------------------------


def test_edge_backend_down_at_query_time_falls_back_to_bm25_then_waits_out_the_cooldown():
    fake, now = Fake(), [0.0]
    r = retriever(FEE, HOURS, fake=fake, clock=lambda: now[0])
    fake.down = True
    assert [c.path for c in r.search([FEE, HOURS], "card fee", 1)] == ["docs/fee.md"]
    fake.down, fake.texts = False, []
    r.search([FEE, HOURS], "card fee", 1)
    assert fake.texts == []  # cooling down: the backend is not asked again
    now[0] = COOLDOWN + 1
    r.search([FEE, HOURS], "card fee", 1)
    assert fake.texts == ["search_query: card fee"]


def test_edge_backend_down_at_start_serves_bm25_and_builds_the_index_when_it_returns():
    fake, now = Fake(), [0.0]
    fake.down = True
    r = retriever(FEE, HOURS, fake=fake, clock=lambda: now[0])
    assert r.search([FEE, HOURS], "penalty", 2) == []  # words only, no synonym
    fake.down, now[0] = False, COOLDOWN + 1
    r.search([FEE, HOURS], "penalty", 2)  # starts the build again
    assert r.ready.wait(5)
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


def test_unit_each_search_records_whether_it_used_embeddings_or_the_fallback(monkeypatch):
    seen = []
    monkeypatch.setattr("citetrail.retrieve.telemetry.record", seen.append)
    fake = Fake()
    r = retriever(FEE, HOURS, fake=fake)
    r.search([FEE, HOURS], "card fee", 1)
    fake.down = True
    r.search([FEE, HOURS], "card fee", 1)
    assert seen == [{"citetrail.search": "dense"}, {"citetrail.search": "bm25"}]


def test_unit_two_builds_at_once_leave_one_valid_file(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    vectors = {"k": [1.0, 0.0]}
    threads = [
        threading.Thread(target=embeddings.save, args=(cache, f"v{i}", "m", vectors))
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert embeddings.load(cache, "m") == vectors
    assert [p.name for p in tmp_path.iterdir()] == ["bundle.embeddings.json"]


def test_integration_a_question_by_meaning_puts_the_answer_section_in_front_of_the_model(
    make_bundle,
):
    extra = {
        "dormant": (
            'x-synapse-audience: public\nx-synapse-effective_date: "2026-01-01"',
            "# Dormant\n\nintro\n\n## Dormant account\nA fee of £12 applies.\n\n"
            "## Hours\nopen nine\n",
        )
    }
    llm = Scripted({"action": "decline"})
    backend = OKFBackend(
        Bundle(make_bundle(extra)), llm, mode="retrieve_first", embedder=Fake(), k=4
    )
    assert backend.retriever.ready.wait(5)
    backend.answer("is there a penalty", labels=frozenset({"public"}))
    assert "A fee of £12 applies." in " ".join(llm.shown)  # no word of the question is in it


def test_edge_spent_deadline_skips_the_embedding_call():
    fake = Fake()
    r = retriever(FEE, HOURS, fake=fake)
    fake.texts.clear()
    assert [c.path for c in r.search([FEE, HOURS], "card fee", 1, timeout=0)] == ["docs/fee.md"]
    assert fake.texts == []


class Ollama(BaseHTTPRequestHandler):
    delay = 0.0

    def do_POST(self):
        texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        threading.Event().wait(self.delay)
        out = json.dumps({"embeddings": [Fake()._vector(t) for t in texts]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    server = HTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_integration_killed_backend_falls_back_to_bm25_quickly(ollama, monkeypatch):
    seen = []
    monkeypatch.setattr("citetrail.retrieve.telemetry.record", seen.append)
    embedder = OllamaEmbedder("fake-embed", f"http://127.0.0.1:{ollama.server_address[1]}")
    r = retriever(FEE, HOURS, fake=embedder)
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]
    ollama.shutdown()
    ollama.server_close()  # the backend is gone: connection refused
    assert [c.path for c in r.search([FEE, HOURS], "card fee", 1)] == ["docs/fee.md"]
    assert seen == [{"citetrail.search": "dense"}, {"citetrail.search": "bm25"}]


def test_integration_slow_backend_times_out_to_bm25(ollama, monkeypatch):
    seen = []
    monkeypatch.setattr("citetrail.retrieve.telemetry.record", seen.append)
    embedder = OllamaEmbedder("fake-embed", f"http://127.0.0.1:{ollama.server_address[1]}")
    r = retriever(FEE, HOURS, fake=embedder)
    Ollama.delay = 2.0
    try:
        start = time.monotonic()
        assert [c.path for c in r.search([FEE, HOURS], "card fee", 1, timeout=0.1)] == [
            "docs/fee.md"
        ]
        assert time.monotonic() - start < 1.0 and seen == [{"citetrail.search": "bm25"}]
    finally:
        Ollama.delay = 0.0


@pytest.mark.parametrize(
    "reply",
    [{"embeddings": []}, {"nope": 1}, {"embeddings": [[]]}],
    ids=["short", "no key", "empty"],
)
def test_boundary_unusable_embedding_replies_are_unavailable(reply):
    import httpx

    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    with pytest.raises(EmbeddingUnavailable):
        OllamaEmbedder("m", transport=transport).embed(["x"], 1.0)


def test_boundary_http_error_is_unavailable():
    import httpx

    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    with pytest.raises(EmbeddingUnavailable):
        OllamaEmbedder("m", transport=transport).embed(["x"], 1.0)


# --- the index file ---------------------------------------------------------------------


def test_unit_restart_reads_the_file_and_embeds_nothing_but_the_query(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    first = Fake()
    retriever(FEE, HOURS, fake=first, cache=cache)
    assert first.texts and json.loads(cache.read_text())["index_version"] == "v1"
    second = Fake()
    r = retriever(FEE, HOURS, fake=second, cache=cache)
    assert second.texts == []
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


def test_unit_the_file_holds_no_document_text(tmp_path):
    secret = Concept("docs/s.md", {"title": "s"}, f"# S\n\n{CANARY} fee\n")
    cache = tmp_path / "bundle.embeddings.json"
    retriever(secret, fake=Fake(), cache=cache)
    assert CANARY not in cache.read_text()


def test_unit_new_version_embeds_only_the_changed_sections(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    first = Fake()
    r = retriever(FEE, HOURS, fake=first, cache=cache)
    changed = Concept("docs/hours.md", {"title": "Opening hours"}, "# Hours\n\nWe open at ten.\n")
    second = Fake()
    assert r.ready.is_set()
    nxt = Retriever(bundle_of(FEE, changed, version="v2"), second, cache)  # reads the file
    assert nxt.ready.wait(5)
    assert len(second.texts) == 1  # the changed section; the title chunk is the same text
    assert json.loads(cache.read_text())["index_version"] == "v2"


def test_edge_writes_during_a_running_build_embed_each_text_once_and_save_the_newest(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    gate = threading.Event()

    class Slow(Fake):
        def embed(self, texts, timeout):
            gate.wait(5)
            return super().embed(texts, timeout)

    slow = Slow()
    first = Retriever(bundle_of(FEE, HOURS, version="v1"), slow, cache)
    second = first.for_bundle(bundle_of(FEE, HOURS, version="v2"))
    third = second.for_bundle(bundle_of(FEE, HOURS, version="v3"))
    gate.set()
    assert all(r.ready.wait(5) for r in (first, second, third))
    assert len(slow.texts) == len(set(slow.texts))  # nothing embedded twice
    assert json.loads(cache.read_text())["index_version"] == "v3"
    assert [c.path for c in third.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


def test_edge_a_query_vector_of_another_size_drops_the_index_and_rebuilds():
    fake, now = Fake(), [0.0]
    r = retriever(FEE, HOURS, fake=fake, clock=lambda: now[0])
    fake.extra = [0.5]  # the model now answers with one more number per vector
    assert [c.path for c in r.search([FEE, HOURS], "card fee", 1)] == ["docs/fee.md"]
    assert r._dense is None  # the old index does not fit
    r.search([FEE, HOURS], "card fee", 1)  # restarts the build with the new size
    assert r.ready.wait(5)
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


def test_unit_withdrawn_document_leaves_the_file(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    r = retriever(FEE, HOURS, fake=Fake(), cache=cache)
    gone = r.for_bundle(bundle_of(FEE, version="v2"))
    assert gone.ready.wait(5)
    keys = json.loads(cache.read_text())["vectors"]
    assert len(keys) == len(embeddings.chunks(FEE))


@pytest.mark.parametrize(
    "damage",
    [
        "not json",
        "{}",
        '{"model": "other", "vectors": {}}',
        '{"model": "fake-embed", "vectors": {"a": ["x"]}}',
        '{"model": "fake-embed", "vectors": {"a": [1.0], "b": [1.0, 2.0]}}',
    ],
)
def test_boundary_damaged_or_foreign_file_is_rebuilt(tmp_path, damage):
    cache = tmp_path / "bundle.embeddings.json"
    cache.write_text(damage)
    fake = Fake()
    r = retriever(FEE, HOURS, fake=fake, cache=cache)
    assert fake.texts
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


def test_boundary_a_removed_document_drops_its_vectors_from_memory_and_the_file(tmp_path):
    cache = tmp_path / "bundle.embeddings.json"
    both = retriever(FEE, HOURS, fake=Fake(), cache=cache)
    assert len(both._shared.vectors) == len(embeddings.stored(cache)) == 4
    only = both.for_bundle(bundle_of(FEE, version="v2"))
    assert only.ready.wait(5)
    assert len(only._shared.vectors) == len(embeddings.stored(cache)) == 2


def test_boundary_unwritable_cache_still_serves(tmp_path):
    cache = tmp_path / "missing-dir" / "bundle.embeddings.json"
    r = retriever(FEE, HOURS, fake=Fake(), cache=cache)
    assert [c.path for c in r.search([FEE, HOURS], "penalty", 1)] == ["docs/fee.md"]


# --- integration: an ingest write rebuilds the index -------------------------------------


def test_integration_ingest_write_swaps_in_a_new_index_with_the_new_document(store, tmp_path):
    fake = Fake()
    backend = OKFBackend(
        store.bundle, Model(), mode="retrieve_first", embedder=fake,
        embeddings_cache=tmp_path / "bundle.embeddings.json",
    )  # fmt: skip
    server = make_server(backend, READ, write_token=WRITE, store=store)  # wires store.on_change
    try:
        old = server.backend.retriever
        assert old.ready.wait(5)
        fake.texts.clear()
        store.put("fees-cards-2026", body("# Card fees\n\nThe late payment penalty is £12.\n"))
        live = server.backend
        assert live.retriever is not old and live.retriever.ready.wait(5)
        pool = list(live.bundle.concepts.values())
        assert 0 < len(fake.texts) <= len(embeddings.chunks(pool[0]))  # the new document only
        assert [c.path for c in live.retriever.search(pool, "late fee", 1)] == [pool[0].path]
    finally:
        server.server_close()
