"""A fake model with a delay, a gate and an abort hook. The server around it is conftest.serve."""

import json
import threading
import time

import httpx

from citetrail import cancel
from conftest import opened, said

TOKEN = "load-test-token"
CARDS = "/docs/fees-cards.md"


def body(i=0, **kw):
    return {"query": f"late fee {i}?", "labels": ["public"], "deadline_ms": 5000, **kw}


class FakeModel:
    """Opens one file, then answers from it. Each call waits delay seconds (and the gate, if any).

    Like the Ollama client it stops at once when its job is aborted, and then sets aborted.
    requests counts the model runs (the first call of each); peak is the most calls at once.
    """

    model = "fake"

    def __init__(
        self, delay=0.0, hold=None, path=CARDS, text="The fee is £12.", honour_timeout=False
    ):
        self.delay, self.hold, self.path, self.text = delay, hold, path, text
        self.honour_timeout = honour_timeout  # like Ollama: a call longer than its timeout fails
        self.requests, self.active, self.peak, self.busy_s = 0, 0, 0, 0.0
        self.aborted = threading.Event()
        self.lock = threading.Lock()

    def chat(self, messages, json_mode=False, **opts):
        stop = threading.Event()
        if scope := cancel.current():
            scope.on_abort(stop.set)
        first = len(messages) == 2
        began = time.monotonic()
        with self.lock:
            self.requests += first
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            while self.hold is not None and not self.hold.is_set() and not stop.is_set():
                self.hold.wait(0.01)
            timeout = opts.get("timeout") if self.honour_timeout else None
            if timeout is not None and timeout < self.delay:
                stop.wait(max(timeout, 0))
                raise httpx.ReadTimeout("slow")
            stop.wait(self.delay)
            if stop.is_set():
                self.aborted.set()
                raise cancel.Cancelled
            return json.dumps(opened(self.path) if first else said(self.text, self.path))
        finally:
            with self.lock:
                self.active -= 1
                self.busy_s += time.monotonic() - began


class QuoteModel(FakeModel):
    """The model of retrieve_first mode: one call, and it quotes the file."""

    def chat(self, messages, json_mode=False, **opts):
        super().chat(messages[:2], json_mode, **opts)  # the delay, the gate, the abort
        return json.dumps(
            {"action": "answer", "quote": "The late payment fee is £12.", "sources": [CARDS]}
        )
