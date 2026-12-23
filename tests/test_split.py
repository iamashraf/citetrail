"""retrieve_first: search and the query embedding run outside the model slot."""

import threading
import time

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle
from citetrail.llm import EmbeddingUnavailable
from load_support import QuoteModel, body
from test_load_server import caps, in_threads, post


class SlowEmbedder:
    """Every text gets the same vector. A query that holds SLOWQ takes a second to embed."""

    model = "e"

    def __init__(self):
        self.embedding = threading.Event()

    def embed(self, texts, timeout):
        if len(texts) == 1 and "SLOWQ" in texts[0]:
            self.embedding.set()
            time.sleep(1.0)
        return [[1.0, 0.0] for _ in texts]


def backend_for(make_bundle, model, embedder):
    b = OKFBackend(Bundle(make_bundle()), model, mode="retrieve_first", embedder=embedder)
    assert b.retriever.ready.wait(10)  # the meaning index is built: queries now embed
    return b


def test_int_a_slow_query_embedding_does_not_hold_the_only_slot(serve, make_bundle):
    embedder, model = SlowEmbedder(), QuoteModel()
    # no queue: if the slow question held the slot, the next one would get 429 busy
    _, _, url = serve(backend=backend_for(make_bundle, model, embedder), slots=1, queue_max=0)
    threads, out = in_threads(lambda i: post(url, body(0, query="SLOWQ late payment fee?")), 1)
    assert embedder.embedding.wait(5)
    start = time.monotonic()
    fast = post(url, body(1, query="late payment fee?"))
    assert fast.status_code == 200 and fast.json()["status"] == "found"
    assert time.monotonic() - start < 0.8 and out[0] is None  # the slow one is still embedding
    threads[0].join(10)
    assert out[0].status_code == 200 and out[0].json()["status"] == "found"
    assert model.requests == 2 and model.peak == 1


def test_int_the_slot_time_is_the_model_call_not_the_search(serve, make_bundle):
    model = QuoteModel(delay=0.05)
    _, _, url = serve(backend=backend_for(make_bundle, model, SlowEmbedder()), slots=1)
    assert post(url, body(0, query="SLOWQ late payment fee?")).status_code == 200
    p50 = caps(url).json()["load"]["p50_ms"]
    assert p50 is not None and p50 < 500  # the 1 s embedding is not in the service time


def test_int_a_question_settled_without_the_model_never_takes_a_slot(serve, make_bundle):
    model = QuoteModel()
    words_only = OKFBackend(Bundle(make_bundle()), model, mode="retrieve_first")
    _, _, url = serve(backend=words_only, slots=1)
    r = post(url, body(0, query="zebra giraffe okapi?"))  # nothing in the bundle matches
    assert r.status_code == 200 and r.json()["status"] == "none" and model.requests == 0
    assert caps(url).json()["load"]["p50_ms"] is None  # no run was timed


def test_unit_prepare_gives_the_same_answer_as_answer(make_bundle):
    model = QuoteModel()
    b = backend_for(make_bundle, model, SlowEmbedder())
    labels = frozenset({"public"})
    finish = b.prepare("late payment fee?", labels=labels, deadline_ms=5000)
    assert callable(finish) and model.requests == 0  # search done, no model yet
    got = finish(5000)
    want = b.answer("late payment fee?", labels=labels, deadline_ms=5000)
    assert (got.status, got.answer, got.citations) == (want.status, want.answer, want.citations)


def test_unit_agent_mode_cannot_be_split(make_bundle):
    b = OKFBackend(Bundle(make_bundle()), QuoteModel())  # agent mode
    assert b.prepare("late payment fee?", labels=frozenset({"public"})) is None


class FailingEmbedder:
    model = "e"

    def __init__(self):
        self.fail = False

    def embed(self, texts, timeout):
        if self.fail and len(texts) == 1:
            raise EmbeddingUnavailable
        return [[1.0, 0.0] for _ in texts]


def test_int_an_answer_from_a_degraded_search_is_not_cached_when_the_cooldown_ends_in_the_run(
    serve, make_bundle
):
    embedder = FailingEmbedder()

    class EndsCooldown(QuoteModel):
        def chat(self, messages, json_mode=False, **opts):
            self.backend.retriever._retry_at = 0.0  # the 30 s cooldown ends during the run
            return super().chat(messages, json_mode, **opts)

    model = EndsCooldown()
    model.backend = backend_for(make_bundle, model, embedder)
    embedder.fail = True  # the query embedding fails: this search is words only, cooldown starts
    _, _, url = serve(backend=model.backend, slots=1, cache_ttl_s=60)
    first = post(url, body(0))
    assert first.json()["status"] == "found" and not model.backend.retriever.degraded()
    post(url, body(0))
    assert model.requests == 2  # the words-only answer was not kept for answer_ttl_s
