"""as_of: an old edition opens only when in force then; a stale hit resolves to its successor."""

import re
from datetime import date

import pytest

from citetrail.bundle import Bundle
from citetrail.reader import Reader
from conftest import Scripted
from test_retrieve_first import DECLINE, ask, backend

ALL = frozenset({"public"})
CYCLE = {
    n: (
        f'x-synapse-audience: public\nx-synapse-effective_date: "2020-01-01"\nstatus: deprecated\n'
        f"superseded_by: /docs/{o}.md",
        f"# Loop {n}\n\nLOOPCANARY {n}.\n",
    )
    for n, o in (("loop-a", "loop-b"), ("loop-b", "loop-a"))
}


@pytest.mark.parametrize(
    "kw, shown",
    [
        ({"as_of": date(2025, 6, 1)}, {"fees-cards-2025"}),
        ({"as_of": date(2026, 6, 1)}, {"fees-cards"}),
        ({"as_of": date(2026, 1, 1)}, {"fees-cards"}),  # the new edition's own start date
        ({"as_of": date(2023, 6, 1)}, set()),  # before every edition
        ({}, {"fees-cards"}),
        ({"include_superseded": True}, {"fees-cards", "fees-cards-2025", "fees-cards-2024"}),
    ],
)
def test_edge_as_of_opens_only_editions_in_force_then(make_bundle, kw, shown):
    llm = Scripted(DECLINE)
    ask(make_bundle, llm, question="late payment fee", **kw)
    assert set(re.findall(r"File /docs/([\w-]+)\.md", " ".join(llm.shown))) == shown


def open_old(make_bundle, path, as_of=None, extra=None, labels=ALL):
    read, trace = {}, []
    text = Reader(Bundle(make_bundle(extra))).open(path, labels, False, read, trace, as_of)
    return text, list(read), trace


def test_edge_stale_hit_resolves_through_the_chain_to_the_current_edition(make_bundle):
    _, read, _ = open_old(make_bundle, "docs/fees-cards-2024.md", date(2026, 6, 1))
    assert read == ["docs/fees-cards.md"]


def test_edge_agent_open_of_a_2024_edition_without_as_of_reaches_the_current_one(make_bundle):
    _, read, _ = open_old(make_bundle, "docs/fees-cards-2024.md")
    assert read == ["docs/fees-cards.md"]  # not 2025: that one is superseded too


def test_edge_chain_stops_at_the_edition_in_force_on_as_of(make_bundle):
    _, read, _ = open_old(make_bundle, "docs/fees-cards-2024.md", date(2025, 6, 1))
    assert read == ["docs/fees-cards-2025.md"]


def test_edge_a_superseded_by_cycle_refuses_without_looping(make_bundle):
    for as_of in (None, date(2026, 6, 1)):
        text, read, trace = open_old(make_bundle, "docs/loop-a.md", as_of, CYCLE)
        assert read == [] and "superseded" in text and "refused superseded" in trace[-1]


def test_edge_a_hop_the_caller_cannot_see_refuses(make_bundle):
    hidden = {
        "fees-cards": (
            'x-synapse-audience: verified\nx-synapse-effective_date: "2026-01-01"',
            "# Card fees\n\nThe late payment fee is £12.\n",
        )
    }
    _, read, trace = open_old(make_bundle, "docs/fees-cards-2024.md", None, hidden)
    assert read == [] and "refused superseded" in trace[-1]


@pytest.mark.parametrize("as_of", [None, date(2026, 6, 1)])
def test_edge_top_1_for_a_2024_question_shows_the_current_edition(make_bundle, as_of):
    llm = Scripted(DECLINE)
    q = "Card fees 2024 late payment fee was £10"
    backend(make_bundle, llm, k=1).answer(q, labels=ALL, as_of=as_of)
    assert re.findall(r"File /docs/([\w-]+)\.md", " ".join(llm.shown)) == ["fees-cards"]


def test_edge_editions_not_in_force_do_not_use_up_top_k(make_bundle):
    # on 2025-06-01 the current edition is not yet effective and 2024 is already replaced
    llm = Scripted(DECLINE)
    backend(make_bundle, llm, k=1).answer("late payment fee", labels=ALL, as_of=date(2025, 6, 1))
    assert re.findall(r"File /docs/([\w-]+)\.md", " ".join(llm.shown)) == ["fees-cards-2025"]


def test_edge_as_of_2025_01_01_is_the_boundary_between_2024_and_2025(make_bundle):
    _, read, _ = open_old(make_bundle, "docs/fees-cards-2024.md", date(2025, 1, 1))
    assert read == ["docs/fees-cards-2025.md"]
    llm = Scripted(DECLINE)
    backend(make_bundle, llm).answer("late payment fee", labels=ALL, as_of=date(2025, 1, 1))
    assert set(re.findall(r"File /docs/([\w-]+)\.md", " ".join(llm.shown))) == {"fees-cards-2025"}


HIDDEN_CURRENT = {
    "fees-cards": (
        'x-synapse-audience: verified\nx-synapse-effective_date: "2026-01-01"',
        "# Card fees\n\nThe late payment fee is £12.\n",
    )
}


@pytest.mark.parametrize("as_of", [date(2025, 12, 1), date(2026, 6, 1)])
def test_edge_a_hidden_successor_date_cannot_be_probed(make_bundle, as_of):
    text, read, trace = open_old(make_bundle, "docs/fees-cards-2025.md", as_of, HIDDEN_CURRENT)
    assert read == [] and "refused superseded" in trace[-1] and "2026-01-01" not in text


@pytest.mark.parametrize("as_of", [date(2025, 12, 1), date(2026, 6, 1)])
def test_edge_label_gated_current_edition_shows_nothing_through_retrieve_first(make_bundle, as_of):
    llm = Scripted(DECLINE)
    r = backend(make_bundle, llm, HIDDEN_CURRENT).answer(
        "late payment fee", labels=ALL, as_of=as_of
    )
    assert r.declined and llm.opts == [] and "£12" not in " ".join(llm.shown)
