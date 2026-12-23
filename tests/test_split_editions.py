"""The prepared path (search outside the slot) applies the same edition rules as answer()."""

from datetime import date

import pytest

from citetrail.backend import OKFBackend
from conftest import Scripted
from retain_support import A, B

LABELS = frozenset({"public"})
DECLINE = {"action": "decline"}


def shown_to_the_model(ab, **kw):
    """The text the model is shown when the question goes through prepare() and finish()."""
    model = Scripted(DECLINE)
    backend = OKFBackend(ab.bundle, model, mode="retrieve_first")
    finish = backend.prepare("what is the fee", labels=LABELS, deadline_ms=5000, **kw)
    assert callable(finish)
    finish(5000)
    return "\n".join(model.shown)


def shown_by_answer(ab, **kw):
    model = Scripted(DECLINE)
    OKFBackend(ab.bundle, model, mode="retrieve_first").answer(
        "what is the fee", labels=LABELS, deadline_ms=5000, **kw
    )
    return "\n".join(model.shown)


@pytest.mark.parametrize(
    "kw, sees_a, sees_b",
    [
        ({}, False, True),  # a default request never shows the retained edition
        ({"include_superseded": True}, True, True),
        ({"as_of": date(2025, 6, 1)}, True, False),  # A in force then; B not yet effective
        ({"as_of": date(2026, 6, 1)}, False, True),
    ],
)
def test_int_the_prepared_path_shows_the_editions_the_request_allows(ab, kw, sees_a, sees_b):
    seen = shown_to_the_model(ab, **kw)
    assert (f"CANARY-{A}" in seen, f"CANARY-{B}" in seen) == (sees_a, sees_b)
    assert shown_by_answer(ab, **kw) == seen  # the split changes nothing the model sees
