"""Scripted fake model and canned answers, shared by the e2e tests and scripts/serve_scripted.py."""

import json
import threading
import time

PUBLIC_Q = "What is the debit card foreign transaction fee?"
PUBLIC_Q2 = "What is the Premier monthly account fee?"
STAFF_Q = "What is the loyalty loan rate?"
STAFF_FIGURE = "16.9%"
CARDS = "/fees/fees-cards.md"
SCRIPT = {  # question -> (file to open, sentence to answer with); any other question: decline
    PUBLIC_Q: (CARDS, "The fee is 2.75% of the amount."),
    PUBLIC_Q2: ("/fees/fees-current-accounts.md", "The Premier monthly fee is £12."),
    STAFF_Q: (
        "/products/offers-existing-customer-loan-rates.md",
        "The loyalty rate is 16.9% for £1,000 to £4,999.",
    ),
}


class Model:
    """Scripted model: open the file for the question, then answer from it. Records what it saw."""

    model = "fake"

    def __init__(self, script):
        self.script, self.shown, self.fail, self.delay = script, [], False, 0.0
        self.entered = threading.Event()  # set when a request reaches the model
        self.hold: threading.Event | None = None  # while set up and unset, a request waits here

    def chat(self, messages, json_mode=False, **opts):
        self.entered.set()
        time.sleep(self.delay)
        if self.hold is not None:
            self.hold.wait(30)
        if self.fail:
            raise RuntimeError("model down")
        self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
        path, text = self.script.get(
            messages[1]["content"].split("Question: ")[1].split("\n")[0], (None, None)
        )
        if path is None:
            return json.dumps({"action": "decline"})
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": path})
        return json.dumps({"action": "answer", "answer": text, "sources": [path]})
