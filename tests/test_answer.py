import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from citetrail.backend import OKFBackend, load_backend, past_years
from citetrail.bundle import Bundle, build
from citetrail.contract import REFUSAL, KnowledgeUnavailable
from citetrail.figures import figures
from citetrail.llm import OllamaClient

SOURCE = Path(__file__).parents[1] / "corpus/synapse-docs"
CARDS = "/fees/fees-cards.md"
OLD = "/fees/fees-cards-2025.md"


class Fake:
    model = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, json_mode=False, **opts):
        self.seen.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("b") / "bundle"
    build(SOURCE, out)
    return Bundle(out)


def opened(path):
    return {"action": "open", "path": path}


def said(text, *sources):
    return {"action": "answer", "answer": text, "sources": list(sources)}


def run(bundle, question, *replies, tier="unverified"):
    fake = Fake(*replies)
    backend = OKFBackend(bundle, fake, today=date(2026, 12, 3))
    return backend.answer(question, tier=tier), fake


def test_grounded_answer_with_citation_and_path(bundle):
    a, _ = run(
        bundle,
        "late fee?",
        opened("/fees/index.md"),
        opened("fees-cards.md"),
        said("The late payment fee is £12.", CARDS),
    )
    assert not a.declined and a.answer == "The late payment fee is £12."
    assert [c.document for c in a.citations] == ["fees-cards"]
    assert a.trace[:3] == ["opened index.md", "opened fees/index.md", "opened fees/fees-cards.md"]


@pytest.mark.parametrize(
    "text",
    [
        "Urgent delivery costs £20.",  # only in the 2025 edition
        "The fee is twenty pounds.",
        "The fee is 12%.",  # £12 is stated, 12% is not
        "The late fee is £12 and interest is 39.9%.",
    ],
)
def test_unsupported_figure_declines(bundle, text):
    a, _ = run(bundle, "late fee?", opened(CARDS), said(text, CARDS))
    assert a.declined and a.answer == REFUSAL and a.failures == ["figures"] and not a.citations


@pytest.mark.parametrize("sources", [[], [CARDS], ["/fees/index.md"], [None]])
def test_citing_nothing_read_declines(bundle, sources):
    a, _ = run(bundle, "q", said("Yes.", *sources))
    assert a.failures == ["uncited"]


def test_known_limit_a_figure_from_the_wrong_row_passes(bundle):
    # £15 is the urgent card delivery charge, not the late payment fee (£12).
    a, _ = run(bundle, "late fee?", opened(CARDS), said("The late fee is £15.", CARDS))
    assert not a.declined


def test_model_decline_bad_replies_and_step_limit(bundle):
    assert run(bundle, "q", *[{"action": "decline"}] * 3)[0].failures == ["model_declined"]
    a, _ = run(bundle, "q", *["not json", "[1]", opened("/nope.md"), {"action": "x"}] * 2)
    assert a.failures == ["step_limit"]


def test_superseded_edition_redirects_without_a_year(bundle):
    a, fake = run(bundle, "late fee?", opened(OLD), said("£20", OLD))
    assert "replacement" in fake.seen[-1] and "£20" not in fake.seen[-1]
    assert a.failures == ["uncited"]


@pytest.mark.parametrize("question", ["late fee in 2025?", "what was the late fee last year"])
def test_past_question_needs_the_past_edition(bundle, question):
    good, _ = run(bundle, question, opened(OLD), said("It was £15.", OLD))
    assert good.citations[0].superseded_by == "fees-cards"
    bad, _ = run(bundle, question, opened(CARDS), said("It was £12.", CARDS))
    assert bad.failures == ["currency"]


@pytest.mark.parametrize(
    "question",
    [
        "when did the old card fee table stop applying",
        "which dates did the old overseas payment fees cover",
        "late fee in 2025?",
        "what was the late fee last year",
    ],
)
def test_past_question_never_answered_from_a_current_edition(bundle, question):
    a, _ = run(bundle, question, opened(CARDS), said("From 1 January 2026.", CARDS))
    assert a.failures == ["currency"]


def test_relative_or_single_citation_is_accepted(bundle):
    replies = (opened("/fees/index.md"), opened("fees-cards.md"))
    assert not run(bundle, "q", *replies, said("£12", "fees-cards.md"))[0].declined
    answer = {"action": "answer", "answer": "£12", "sources": CARDS}
    assert not run(bundle, "q", opened(CARDS), answer)[0].declined


def test_related_links_hide_verified_titles(bundle):
    path = "/products/personal-loan.md"
    hidden = "offers-existing-customer-loan-rates.md"
    replies = (opened(path), *[{"action": "decline"}] * 3)
    _, public = run(bundle, "q", *replies)
    _, verified = run(bundle, "q", *replies, tier="verified")
    assert hidden in verified.seen[1] and hidden not in public.seen[1]
    assert all(hidden not in message for message in public.seen)


def test_year_with_no_edition_declines(bundle):
    a, _ = run(bundle, "late fee in 2023?", opened(OLD), said("£15", OLD))
    assert a.failures == ["currency"]
    assert past_years("can I borrow £2000", date(2026, 1, 1)) == set()


def test_verified_documents_are_hidden_from_unverified_callers(bundle):
    path = "/products/offers-existing-customer-loan-rates.md"
    replies = (opened("/products/index.md"), opened(path), said("16.9%", path))
    a, fake = run(bundle, "loyalty rate?", *replies)
    assert a.declined and "Existing customer loan offers" not in fake.seen[1]
    assert fake.seen[2].startswith("No such file")
    assert not run(bundle, "loyalty rate?", *replies, tier="verified")[0].declined


@pytest.mark.parametrize(
    "a, b",
    [
        ("£1,000.00", "1000 pounds"),
        ("two months", "2 months"),
        ("twenty-five pounds", "£25"),
        ("2.75 per cent", "2.75%"),
        ("a thousand pound fee", "£1,000"),
        ("£5k", "£5,000"),
    ],
)
def test_figures_match_across_spellings(a, b):
    assert figures(a) & figures(b) == figures(a)


def test_figures_keep_units_and_phone_numbers_whole():
    assert figures("£18") != figures("18 months")
    assert figures("call 020 7946 0199") == {("tel", "02079460199")}
    assert figures("one of our cards\n1. Open the app") == set()


def test_model_failure_is_unavailable_not_a_decline(bundle):
    llm = OllamaClient("m", transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(KnowledgeUnavailable):
        OKFBackend(bundle, llm).answer("q")


def test_load_backend_reads_config(tmp_path):
    build(SOURCE, tmp_path / "kb")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "backend: okf\nbundle: kb\nmodel: m\nbase_url: http://x\nnum_ctx: 1\nmax_steps: 2\n"
    )
    backend = load_backend(cfg)
    assert backend.llm.model == "m" and backend.max_steps == 2
    cfg.write_text("backend: other\n")
    with pytest.raises(ValueError):
        load_backend(cfg)
