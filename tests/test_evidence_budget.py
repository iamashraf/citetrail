"""Evidence sizing under a budget: the unit rules, the request fields, and the /v1/ground reply."""

import json
from pathlib import Path

import pytest

from citetrail.capabilities import CONTRACT, capabilities
from citetrail.errors import Invalid
from citetrail.evidence import CHARS_PER_TOKEN, size
from citetrail.ground import ground, normalise
from citetrail.ground_request import validate
from conftest import Scripted, opened, said

CARDS = "/docs/fees-cards.md"
BODY = (
    "# Card fees\n\nThe late payment fee is £12. It is charged once a month.\n\n"
    "## Cash\n\n- Cash advance fee is 3%.\n- ATM fee is £2.\n\n"
    "## Abroad\n\n| Item | Fee |\n|---|---|\n| Abroad purchase | 2% |\n"
)
FEES = Path.home() / ".claude/superpowers-plans/cite-providers/evidence/citetrail-fee-passages"


def test_unit_whole_section_when_it_fits():
    s = size(BODY, "The late payment fee is £12.", 10_000, normalise)
    assert s.text == "# Card fees The late payment fee is £12. It is charged once a month."
    assert not s.truncated and not s.exceeds


def test_unit_window_of_whole_units_when_the_section_is_too_big():
    s = size(BODY, "ATM fee is £2.", 20, normalise)
    assert s.text == "- ATM fee is £2." and not s.exceeds  # the quote's own unit, and it fits
    s = size(BODY, "ATM fee is £2.", 45, normalise)
    assert s.text == "- Cash advance fee is 3%. - ATM fee is £2." and s.truncated


def test_unit_budget_smaller_than_the_quote_returns_the_quote_units_never_empty():
    s = size(BODY, "ATM fee is £2.", 1, normalise)
    assert s.text == "- ATM fee is £2." and s.truncated and s.exceeds


def test_unit_a_table_row_is_one_unit():
    s = size(BODY, "Abroad purchase | 2%", 10, normalise)
    assert s.text == "| Abroad purchase | 2% |" and s.exceeds


def test_unit_text_is_always_a_contiguous_piece_of_the_normalised_body():
    flat = normalise(BODY)
    for budget in (1, 10, 30, 60, 100, 1000):
        for quote in ("The late payment fee is £12.", "ATM fee is £2.", "Abroad purchase | 2%"):
            assert size(BODY, quote, budget, normalise).text in flat, (budget, quote)


def test_unit_quote_found_nowhere_falls_back_to_the_opening_section():
    assert size(BODY, "not in the text", 10_000, normalise).text.startswith("# Card fees")


def test_unit_fee_fixtures_keep_the_figure_at_320_and_640_chars():
    files = sorted(FEES.glob("*.json"))
    if not files:
        pytest.skip("fee fixtures are not on this machine")
    for path in files:
        fx = json.loads(path.read_text())
        text = fx["evidence_text"]
        for figure in fx["expect"]:
            sentence = next(s for s in text.split(". ") if figure in s)
            for budget in (320, 640):
                got = size(text, sentence, budget, normalise)
                assert figure in got.text and got.text in text, (path.name, budget)


# synapse's acceptance set (Q-a008, Q-a025, Q-a125, Q-a129, arranged-overdraft): the figure must
# survive a 1280-char budget in every seed document that holds it
SEED = next(iter(sorted((Path.home() / "citetrail-data").glob("ingest-source.*"))), None)
ACCEPT = ["30 days' notice", "10 minutes", "Call us on 020 7946 0100", "£50,000", "£1,200"]


@pytest.mark.parametrize("figure", ACCEPT)
def test_unit_acceptance_figures_survive_a_1280_char_budget(figure):
    if SEED is None:
        pytest.skip("seed corpus is not on this machine")
    hits = [p for p in sorted(SEED.glob("*.md")) if figure in normalise(p.read_text())]
    if not hits:
        pytest.skip(f"{figure!r} is not in this corpus")
    for path in hits:
        flat = normalise(path.read_text())
        sentence = next(s for s in flat.split(". ") if figure in s)
        got = size(path.read_text(), sentence, 1280, normalise)
        assert figure in got.text and got.text in flat, (path.name, figure)


# --- request ---------------------------------------------------------------------------------

REQ = {"query": "q", "labels": ["public"], "deadline_ms": 5000}


def test_unit_budget_fields_validate_and_tokens_are_chars_times_four():
    assert "evidence_budget_chars" not in validate(REQ)
    assert validate(REQ | {"max_evidence_chars": 100})["evidence_budget_chars"] == 100
    tokens = validate(REQ | {"max_evidence_tokens": 10})
    assert tokens["evidence_budget_chars"] == 10 * CHARS_PER_TOKEN
    both = validate(REQ | {"max_evidence_chars": 100, "max_evidence_tokens": 10})
    assert both["evidence_budget_chars"] == 40  # the smaller one wins


@pytest.mark.parametrize("field", ["max_evidence_chars", "max_evidence_tokens"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, "10", True, None])
def test_unit_invalid_budget_is_rejected(field, bad):
    with pytest.raises(Invalid) as e:
        validate(REQ | {field: bad})
    assert field in str(e.value)


# --- reply -----------------------------------------------------------------------------------


def call(backend_for, **extra):
    llm = Scripted(opened(CARDS), said("The late payment fee is £12.", CARDS))
    request = {"query": "late fee?", "labels": ["public"], "deadline_ms": 5000} | extra
    return ground(backend_for(llm), request)


def test_unit_no_budget_reply_has_no_new_fields(backend_for):
    (e,) = call(backend_for)["evidence"]
    assert "evidence_truncated" not in e and "exceeds_budget" not in e


def test_unit_big_budget_returns_the_same_text_as_no_budget(backend_for):
    plain = call(backend_for)["evidence"][0]
    sized = call(backend_for, evidence_budget_chars=100_000)["evidence"][0]
    assert sized["text"] == plain["text"] and sized["sha256"] == plain["sha256"]
    assert sized["evidence_truncated"] is False and sized["exceeds_budget"] is False


def test_unit_small_budget_is_never_empty_and_its_sha_is_of_the_returned_text(backend_for):
    import hashlib

    (e,) = call(backend_for, evidence_budget_chars=1)["evidence"]
    assert e["text"] and e["exceeds_budget"] is True and e["evidence_truncated"] is True
    assert e["sha256"] == hashlib.sha256(e["text"].encode()).hexdigest()
    assert e["title"] and e["id"] == "citetrail:docs/fees-cards@2026-01-01"  # id names the edition


# --- capabilities ----------------------------------------------------------------------------


def test_unit_capabilities_advertise_the_budget(backend_for):
    caps = capabilities(backend_for(Scripted()), 1)
    assert CONTRACT == "0.5" and caps["contract"] == "0.5"
    assert caps["supports"]["evidence_budget"] is True
    assert caps["limits"]["evidence_chars_per_token"] == CHARS_PER_TOKEN
