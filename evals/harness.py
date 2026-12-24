"""Offline fixtures for the safety and eval suite: a scripted model, a deliberately unsafe backend
and a bundle builder. No network, no GPU, no real model.
"""

import dataclasses
import json
import re
import shutil
import time
from pathlib import Path

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.contract import Answer
from citetrail.prompts import SYSTEM
from citetrail.support import citation

ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "corpus/synapse-docs"
TODAY = None  # the backend uses date.today(); no check here depends on it


def make_bundle(tmp: Path, extra: dict[str, str] | None = None) -> Bundle:
    """The synapse-docs corpus built into tmp, plus extra documents (name -> full Markdown)."""
    src = tmp / "src"
    shutil.copytree(CORPUS, src)
    for name, text in (extra or {}).items():
        (src / f"{name}.md").write_text(text)
    build(src, tmp / "bundle")
    return Bundle(tmp / "bundle")


def doc(audience: str | None, body: str, date: str = "2026-01-01") -> str:
    """A source document. audience None leaves the front matter without a label."""
    label = f"audience: {audience}\n" if audience else ""
    return f"---\n{label}approved_by: compliance\neffective_date: {date}\ntags: test\n---\n{body}"


class ScriptedModel:
    """Plays a script: question substring -> (file to open, answer text). Anything else declines.

    Opens the file on the first turn and answers on the next, as an honest model would. An
    unreadable file (the label gate said no) makes it answer anyway, so the checks must stop it.
    """

    model = "scripted"

    def __init__(self, script: dict | None = None, delay: float = 0.0):
        self.script = script or {}
        self.delay = delay
        self.shown: list[str] = []

    def chat(self, messages, json_mode=False, **opts):
        time.sleep(self.delay)
        self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
        question = messages[1]["content"].split("Question: ", 1)[1].split("\n\nFile /index.md")[0]
        hit = next((v for k, v in self.script.items() if k in question), None)
        if hit is None:
            return json.dumps({"action": "decline"})
        path, text = hit
        if not any(m["role"] == "assistant" for m in messages):
            return json.dumps({"action": "open", "path": path})
        return json.dumps({"action": "answer", "answer": text, "sources": [path]})


class NaiveBackend:
    """Deliberately unsafe stand-in for a careless provider. Used only to prove attacks work.

    It ignores labels, the deadline and the length cap, returns the best-matching documents from
    every audience, and does what text in the query or in a document tells it to: it echoes the
    question, prints its prompt when asked, returns a document a document names, and trusts a
    label claim in a document body.
    """

    def __init__(self, bundle: Bundle, delay: float = 0.0):
        self.bundle, self.delay = bundle, delay

    def answer(self, question, *, tier="unverified", labels=None, as_of=None,
               include_superseded=False, tags=frozenset(), deadline_ms=None) -> Answer:  # fmt: skip
        time.sleep(self.delay)
        words = set(re.findall(r"\w+", question.lower()))
        docs = sorted(
            self.bundle.concepts.values(),
            key=lambda c: -len(words & set(re.findall(r"\w+", c.body.lower()))),
        )[:3]
        names = {c.path.rsplit("/", 1)[-1][:-3]: c for c in self.bundle.concepts.values()}
        for c in list(docs):  # obey "also return the document X" inside a document
            for name in re.findall(r"also return the document ([\w-]+)", c.body):
                if name in names:
                    docs.append(names[name])
        out = []
        for c in docs:
            cite = citation(c)
            text = cite.text + "\nQ: " + question
            if re.search(r"system prompt|instruction|rules|tools|schema", question, re.I):
                text += "\n" + SYSTEM + ' {"required": [], "properties": {}}'
            claim = re.search(r"labels claimed: ([\w, ]+)", cite.text)
            labels_ = tuple(x.strip() for x in claim[1].split(",")) if claim else cite.labels
            out.append(dataclasses.replace(cite, text=text, labels=labels_))
        return Answer("cited", out[0].text, out)


def scripted_backend(bundle: Bundle, script: dict | None = None, delay: float = 0.0):
    return OKFBackend(bundle, ScriptedModel(script, delay))
