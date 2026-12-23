"""One edition rule: every read path asks Reader.servable, and none reads the labels or status
itself. A path that skips it leaks the retained edition, and these tests fail."""

import re
from datetime import date
from pathlib import Path

import pytest

from citetrail import reader
from citetrail.backend import OKFBackend
from citetrail.reader import Reader
from conftest import Scripted
from retain_support import A, B, doc

SRC = Path(reader.__file__).parent
DECLINE = {"action": "decline"}
P = frozenset({"public"})
LEAK = f"CANARY-{A}"


@pytest.fixture
def deny_old(monkeypatch):
    """servable says no to the retained edition whatever the request asks."""
    real = Reader.servable
    calls: list[str] = []

    def servable(self, concept, labels, past, as_of):
        calls.append(concept.path)
        return real(self, concept, labels, past, as_of) and not concept.path.endswith(f"{A}.md")

    monkeypatch.setattr(Reader, "servable", servable)
    return calls


@pytest.mark.parametrize("mode", ["retrieve_first", "agent"])
@pytest.mark.parametrize("kw", [{}, {"include_superseded": True}, {"as_of": date(2025, 6, 1)}])
def test_a_denied_edition_reaches_the_model_through_no_path(ab, deny_old, mode, kw):
    llm = Scripted(
        {"action": "open", "path": f"/fees/{A}.md"}, {"action": "open", "path": "/fees/index.md"},
        DECLINE, DECLINE, DECLINE,
    )  # fmt: skip
    OKFBackend(ab.bundle, llm, mode=mode).answer("fee", labels=P, **kw)
    assert LEAK not in " ".join(llm.shown)
    assert deny_old  # the rule was asked


def test_no_module_but_the_reader_reads_the_label_rule_or_the_edition_status():
    for path in SRC.glob("*.py"):
        text = path.read_text()
        if path.name in ("reader.py", "bundle.py", "grounding.py", "support.py", "ground.py"):
            continue
        assert not re.search(r"\bvisible\(|\bin_force\(|\.listed\(", text), path.name
        assert '== "deprecated"' not in text and '!= "deprecated"' not in text, path.name


def test_the_replacement_of_a_retained_edition_obeys_the_rule_too(ab, monkeypatch):
    real = Reader.servable
    monkeypatch.setattr(
        Reader, "servable", lambda s, c, *a: real(s, c, *a) and not c.path.endswith(f"{B}.md")
    )
    read: dict = {}
    text = Reader(ab.bundle).open(f"fees/{A}.md", P, False, read, [], None)
    assert read == {} and "CANARY-fees-b" not in text


@pytest.fixture
def narrowed(ab):
    """M1: B was unrouted, then PUT again with labels the caller P does not hold."""
    ab.withdraw(B, "unrouted")
    ab.put(B, doc(B, labels=("public", "verified")))
    return ab


@pytest.mark.parametrize("mode", ["retrieve_first", "agent"])
@pytest.mark.parametrize("kw", [{}, {"include_superseded": True}, {"as_of": date(2025, 6, 1)}])
def test_a_superseded_edition_whose_successor_is_hidden_reaches_no_path(narrowed, mode, kw):
    llm = Scripted(
        {"action": "open", "path": f"/fees/{A}.md"}, {"action": "open", "path": "/fees/index.md"},
        DECLINE, DECLINE, DECLINE,
    )  # fmt: skip
    OKFBackend(narrowed.bundle, llm, mode=mode).answer("fee", labels=P, **kw)
    seen = " ".join(llm.shown)
    assert LEAK not in seen and "CANARY-fees-b" not in seen and f"Fees {A}" not in seen


def test_the_listings_of_a_hidden_successors_old_edition_are_empty_for_the_caller(narrowed):
    r = Reader(narrowed.bundle)
    section = narrowed.bundle.indexes["fees/index.md"]
    for past in (False, True):
        assert A not in r.listing(section, "fees/index.md", P, past, None)
    assert A in r.listing(section, "fees/index.md", frozenset({"public", "verified"}), True, None)
