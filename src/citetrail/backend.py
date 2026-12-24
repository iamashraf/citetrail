"""The OKF knowledge backend: a model walks the index and links, then code checks its answer."""

import copy
import logging
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import yaml

from citetrail import embeddings, telemetry
from citetrail.agent import Agent
from citetrail.bundle import Bundle
from citetrail.contract import REFUSAL, Answer, Tier
from citetrail.embeddings import CachedEmbedder, Embedder
from citetrail.llm import (
    WARM_TIMEOUT,
    EmbeddingUnavailable,
    LLMClient,
    OllamaClient,
    OllamaEmbedder,
    keep_alive,
)
from citetrail.prompts import MAX_QUESTION, MODES, TIER_LABELS
from citetrail.reader import Reader
from citetrail.retrieve import Retriever
from citetrail.retrieve_first import prepare as prepare_first
from citetrail.retrieve_first import retrieve_first
from citetrail.support import Query, period

log = logging.getLogger(__name__)
WARM_WAIT = 60.0  # seconds a start waits for the search index; after that BM25 serves meanwhile


class OKFBackend:
    def __init__(
        self,
        bundle: Bundle,
        llm: LLMClient,
        max_steps: int = 8,
        today: date | None = None,
        mode: str = "agent",
        k: int = 4,
        embedder: Embedder | None = None,
        embeddings_cache: Path | None = None,
        scope_gate: bool = False,
        span_judge: bool = False,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.bundle = bundle
        self.retriever = Retriever(
            bundle, embedder if mode == "retrieve_first" else None, embeddings_cache
        )
        self.llm = llm
        self.max_steps = max_steps
        self.today = today
        self.mode = mode
        self.k = k
        self.scope_gate = scope_gate
        self.span_judge = span_judge
        self.embedder = embedder if mode == "retrieve_first" else None

    def warm(self) -> None:
        """Load the models now so the first request is not a cold start. Never raises.

        The embedding model loads in parallel: a query embeds with a 1.5 s limit, so it must
        not queue behind the chat model's long cold load.
        """
        embed = threading.Thread(target=self._warm_embedder, daemon=True)
        embed.start()
        # the LLMClient protocol has no warm(): fakes and other clients simply skip it
        getattr(self.llm, "warm", lambda: None)()
        embed.join()

    def _warm_embedder(self) -> None:
        if self.embedder is not None:
            try:
                self.embedder.embed(["warm"], WARM_TIMEOUT)
            except EmbeddingUnavailable as err:
                log.warning("embedding warm-up failed: %s", err)

    def with_bundle(self, bundle: Bundle) -> OKFBackend:
        """The same backend over a new bundle (a write swapped it): its search index follows."""
        swapped = copy.copy(self)
        swapped.bundle = bundle
        swapped.retriever = self.retriever.for_bundle(bundle)
        return swapped

    def answer(
        self,
        question: str,
        *,
        tier: Tier = "unverified",
        labels: frozenset[str] | None = None,
        as_of: date | None = None,
        include_superseded: bool = False,
        tags: frozenset[str] = frozenset(),
        deadline_ms: int | None = None,
    ) -> Answer:
        with telemetry.span("knowledge.answer") as span:
            if len(question) > MAX_QUESTION:
                result = Answer("replaced", REFUSAL, failures=["input_too_long"])
            else:
                query = self._query(
                    question,
                    TIER_LABELS.get(tier, frozenset()) if labels is None else labels,
                    labels is not None,
                    as_of,
                    include_superseded,
                    deadline_ms,
                    tags,
                )
                result = self._run(query)
            self._record(result, None if labels is not None else tier, span)
            return result

    @staticmethod
    def _record(result: Answer, tier: str | None, span) -> None:
        telemetry.record(
            {
                "citetrail.tier": tier,
                "citetrail.outcome": result.status,
                "citetrail.failures": result.failures,
                "citetrail.cited": [c.passage_id for c in result.citations],
            },
            span,
        )

    def prepare(
        self,
        question: str,
        *,
        labels: frozenset[str],
        as_of: date | None = None,
        include_superseded: bool = False,
        tags: frozenset[str] = frozenset(),
        deadline_ms: int | None = None,
    ) -> Answer | Callable[[int], Answer] | None:
        """The same question as answer(), split: search, the query embedding and the file reads
        run now, and the model call is returned as finish(deadline_ms) for a model slot. An Answer
        when no model is needed. None in agent mode: its reads and chat calls alternate, so
        it cannot be split and answer() must run whole."""
        if self.mode != "retrieve_first":
            return None
        if len(question) > MAX_QUESTION:
            return Answer("replaced", REFUSAL, failures=["input_too_long"])
        query = self._query(question, labels, True, as_of, include_superseded, deadline_ms, tags)
        pending = prepare_first(
            Reader(self.bundle, tags),
            self.retriever,
            self.k,
            query,
            self.scope_gate,
            self.span_judge,
        )
        if isinstance(pending, Answer):
            return pending

        def finish(ms: int) -> Answer:
            with telemetry.span("knowledge.answer") as span:
                result = pending.run(self.llm, time.monotonic() + ms / 1000)
                self._record(result, None, span)
                return result

        return finish

    def _query(
        self,
        question: str,
        labels: frozenset[str],
        host: bool,
        as_of: date | None,
        include_superseded: bool,
        deadline_ms: int | None,
        tags: frozenset[str] = frozenset(),
    ) -> Query:
        today = as_of or self.today or date.today()
        end = None if deadline_ms is None else time.monotonic() + deadline_ms / 1000
        # the host decided the edition need; no text rules
        years, past = (frozenset(), False) if host else period(question, today)
        return Query(question, labels, past, years, as_of, include_superseded, end, today, tags)

    def _run(self, query: Query) -> Answer:
        reader = Reader(self.bundle, query.tags)
        if self.mode == "retrieve_first":
            return retrieve_first(
                reader, self.llm, self.retriever, self.k, query, self.scope_gate, self.span_judge
            )
        return Agent(reader, self.llm, self.max_steps, query).run()


def flag(cfg: dict, name: str) -> bool:
    """A config switch: only a real true or false, so "false" in quotes is an error, not on."""
    value = cfg.get(name, False)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, not {value!r}")
    return value


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    cfg["keep_alive"] = keep_alive(cfg.get("keep_alive"))
    return cfg


def load_backend(path: Path = Path("config.yaml")) -> OKFBackend:
    """The single entry point: config in, a KnowledgeBackend out."""
    cfg = load_config(path)
    if cfg.get("backend") != "okf":
        raise ValueError(f"unknown backend: {cfg.get('backend')}")
    telemetry.setup()
    llm = OllamaClient(cfg["model"], cfg["base_url"], cfg["num_ctx"], keep_alive=cfg["keep_alive"])
    root = path.parent / cfg["bundle"]
    mode = cfg.get("mode", "agent")
    if mode != "retrieve_first" and (cfg.get("scope_gate") or cfg.get("span_judge")):
        log.warning("scope_gate and span_judge only apply in mode retrieve_first: ignored")
    embedder = None
    if mode == "retrieve_first" and cfg.get("embed_model"):
        embedder = CachedEmbedder(
            OllamaEmbedder(cfg["embed_model"], cfg["base_url"], keep_alive=cfg["keep_alive"])
        )
    backend = OKFBackend(
        Bundle(root),
        llm,
        cfg["max_steps"],
        cfg.get("today"),
        mode,
        cfg.get("retrieve_k", 4),
        embedder,
        embeddings.cache_path(root),
        flag(cfg, "scope_gate"),
        flag(cfg, "span_judge"),
    )
    backend.retriever.ready.wait(WARM_WAIT)  # a cold start builds the index once, then it is a file
    return backend
