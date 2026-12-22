import pytest

from hostkit.verify import verify

EV = ["The late payment fee is £12. The rate is 2.75% on purchases, or £1,000 a year."]


def test_unit_figures_inside_the_evidence_pass():
    v = verify("The fee is £12 and the rate is 2.75%.", EV)
    assert v.ok and v.checked == 2 and v.missing_figures == ()


def test_unit_a_figure_not_in_the_evidence_is_flagged():
    v = verify("The fee is £13.", EV)
    assert not v.ok and v.missing_figures == ("£13",)


@pytest.mark.parametrize(
    "sentence, missing",
    [
        ("The fee is £1.", "£1"),  # prefix of £12
        ("The fee is £120.", "£120"),  # £12 is a prefix of it
        ("The fee is 12.", "12"),  # no currency symbol: not the evidence's figure
        ("The fee is $12.", "$12"),  # another currency
        ("The rate is 2.7%.", "2.7%"),
        ("The rate is 2.75.", "2.75"),  # percent sign dropped
        ("You pay £100 a year.", "£100"),  # £1,000 with its comma is not £100
    ],
)
def test_edge_lookalike_figures_do_not_match(sentence, missing):
    assert verify(sentence, EV).missing_figures == (missing,)


def test_unit_thousands_separator_and_sentence_punctuation():
    assert verify("It costs £1,000, plus nothing.", EV).ok
    assert verify("It costs £1,000.", EV).ok


def test_unit_figures_are_checked_across_all_evidence_texts():
    assert verify("A is £5 and B is £7.", ["A costs £5.", "B costs £7."]).ok


def test_unit_quoted_span_must_be_in_the_evidence():
    assert verify('It says "late payment fee is £12".', EV).ok
    v = verify('It says "late payment fee is £15".', EV)
    assert not v.ok and v.missing_quotes == ("late payment fee is £15",)


def test_edge_curly_quotes_and_case():
    assert verify("It says “The rate is 2.75%”.", EV).ok
    assert verify('It says "THE RATE IS 2.75%".', EV).missing_quotes  # verbatim means exact


def test_edge_normalisation_of_whitespace_and_compatibility_forms():
    assert verify("The fee is £12.", ["The  late\nfee is\t£12."]).ok
    assert verify("The fee is 12.", ["The fee is １２."]).ok  # fullwidth digits, NFKC
    assert verify('It says "late   fee"', ["the late\nfee"]).ok


def test_edge_no_evidence_means_every_figure_and_quote_is_missing():
    v = verify('Pay £5 as "stated".', [])
    assert not v.ok and v.missing_figures == ("£5",) and v.missing_quotes == ("stated",)


def test_edge_nothing_to_check_is_visible_as_checked_zero():
    v = verify("The fee is low.", EV)
    assert v.ok and v.checked == 0  # the host can see nothing was actually verified
    assert verify("", EV).checked == 0


def test_edge_ordinals_and_words_with_digits_are_not_figures():
    assert verify("On the 12th of May, call 24x7.", EV).checked == 0


def test_edge_unicode_in_quotes():
    assert verify('Quote "Gebühr 手数料 🙂".', ["Die Gebühr 手数料 🙂 ist hier"]).ok
