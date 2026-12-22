"""The OKF knowledge backend: a model walks the index and links, then code checks its answer."""

import time
from datetime import date
from pathlib import Path

import yaml

from citetrail import telemetry
from citetrail.agent import Agent
from citetrail.bundle import Bundle
from citetrail.contract import REFUSAL, Answer, KnowledgeBackend, Tier
from citetrail.llm import LLMClient, OllamaClient
from citetrail.prompts import MAX_QUESTION, MODES, TIER_LABELS
from citetrail.reader import Reader
from citetrail.retrieve_first import retrieve_first
from citetrail.support import Query, period


class OKFBackend:
    def __init__(
        self,
        bundle: Bundle,
        llm: LLMClient,
        max_steps: int = 8,
        today: date | None = None,
        mode: str = "agent",
        k: int = 4,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.bundle = bundle
        self.llm = llm
        self.max_steps = max_steps
        self.today = today
        self.mode = mode
        self.k = k

    def answer(
        self,
        question: str,
        *,
        tier: Tier = "unverified",
        labels: frozenset[str] | None = None,
        as_of: date | None = None,
        include_superseded: bool = False,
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
                )
                result = self._run(query)
            telemetry.record(
                {
                    "citetrail.tier": None if labels is not None else tier,
                    "citetrail.outcome": result.status,
                    "citetrail.failures": result.failures,
                    "citetrail.cited": [c.passage_id for c in result.citations],
                },
                span,
            )
            return result

    def _query(
        self,
        question: str,
        labels: frozenset[str],
        host: bool,
        as_of: date | None,
        include_superseded: bool,
        deadline_ms: int | None,
    ) -> Query:
        today = as_of or self.today or date.today()
        end = None if deadline_ms is None else time.monotonic() + deadline_ms / 1000
        # the host decided the edition need; no text rules
        years, past = (frozenset(), False) if host else period(question, today)
        return Query(question, labels, past, years, as_of, include_superseded, end, today)

    def _run(self, query: Query) -> Answer:
        reader = Reader(self.bundle)
        if self.mode == "retrieve_first":
            return retrieve_first(reader, self.llm, self.k, query)
        return Agent(reader, self.llm, self.max_steps, query).run()


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_backend(path: Path = Path("config.yaml")) -> KnowledgeBackend:
    """The single entry point: config in, a KnowledgeBackend out."""
    cfg = load_config(path)
    if cfg.get("backend") != "okf":
        raise ValueError(f"unknown backend: {cfg.get('backend')}")
    telemetry.setup()
    llm = OllamaClient(cfg["model"], cfg["base_url"], cfg["num_ctx"])
    bundle = Bundle(path.parent / cfg["bundle"])
    return OKFBackend(
        bundle,
        llm,
        cfg["max_steps"],
        cfg.get("today"),
        cfg.get("mode", "agent"),
        cfg.get("retrieve_k", 4),
    )
