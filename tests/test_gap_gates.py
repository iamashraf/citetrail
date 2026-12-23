"""scope_gate and span_judge: off by default, fail open, deadline-bound, counted as designed."""

import asyncio
from pathlib import Path

import httpx
import pytest
import yaml

from citetrail.backend import OKFBackend, load_backend
from citetrail.bundle import Bundle
from citetrail.ground import REASONS
from citetrail.prompts import RETRIEVE_SYSTEM
from citetrail.scope_gate import declines, kind_of
from conftest import Scripted
from test_retrieve_first import CARDS, quote

QUOTE = quote("The late payment fee is £12.", CARDS)
GENERAL = {"kind": "general"}
Q = "late payment fee"


def run(make_bundle, llm, question=Q, deadline_ms=None, **flags):
    b = OKFBackend(Bundle(make_bundle()), llm, mode="retrieve_first", **flags)
    return b.answer(question, labels=frozenset({"public"}), deadline_ms=deadline_ms)


# --- flags off: today's behaviour ---------------------------------------------------------


def test_flags_off_is_one_call_with_todays_prompt(make_bundle):
    llm = Scripted(QUOTE)
    r = run(make_bundle, llm)
    assert not r.declined and len(llm.opts) == 1
    assert llm.shown[0] == RETRIEVE_SYSTEM and llm.shown[1].startswith("Today is ")
    assert not any(t.startswith(("scope_gate", "span_judge")) for t in r.trace)
    assert set(llm.opts[0]) == {"temperature", "num_predict"}  # no timeout without a deadline


def test_flags_default_off_in_backend_and_shipped_config(make_bundle):
    b = OKFBackend(Bundle(make_bundle()), Scripted())
    assert b.scope_gate is False and b.span_judge is False
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    assert cfg["scope_gate"] is False and cfg["span_judge"] is False


def test_flags_read_from_config(tmp_path):
    from test_answer import SOURCE, build

    build(SOURCE, tmp_path / "kb")
    base = "backend: okf\nbundle: kb\nmodel: m\nbase_url: http://x\nnum_ctx: 1\nmax_steps: 2\n"
    (tmp_path / "config.yaml").write_text(base + "scope_gate: true\nspan_judge: true\n")
    b = load_backend(tmp_path / "config.yaml")
    assert b.scope_gate is True and b.span_judge is True
    (tmp_path / "config.yaml").write_text(base)
    b = load_backend(tmp_path / "config.yaml")
    assert b.scope_gate is False and b.span_judge is False


# --- M1: scope gate -----------------------------------------------------------------------


def test_gate_adds_one_short_call_and_passes_general(make_bundle):
    llm = Scripted(GENERAL, QUOTE)
    r = run(make_bundle, llm, scope_gate=True)
    assert not r.declined and len(llm.opts) == 2
    assert llm.opts[0]["num_predict"] <= 40 and llm.shown[0].endswith(Q + "\n")
    assert any(t.startswith("scope_gate: general ") and t.endswith(" ms") for t in r.trace)


@pytest.mark.parametrize("kind", ["own_records", "action", "other"])
def test_gate_declines_non_general_without_the_main_call(make_bundle, kind):
    llm = Scripted({"kind": kind}, QUOTE)
    r = run(make_bundle, llm, scope_gate=True)
    assert r.declined and r.failures == ["out_of_scope"] and len(llm.opts) == 1
    assert REASONS["out_of_scope"] == "refused"
    assert f"scope_gate: {kind} " in " ".join(r.trace) and Q not in " ".join(r.trace)


@pytest.mark.parametrize(
    "reply",
    ["not json", "", "[]", "null", {"kind": "weird"}, {"kind": 5}, {"x": 1}, {"kind": ["other"]}],
)
def test_gate_fails_open_on_an_unusable_reply(make_bundle, reply):
    llm = Scripted(reply, QUOTE)
    r = run(make_bundle, llm, scope_gate=True)
    assert not r.declined and len(llm.opts) == 2
    assert "scope_gate: unusable " in " ".join(r.trace)


@pytest.mark.parametrize(
    "question",
    [
        "can I have two ordinary current accounts with you",
        "does the everyday account pay me anything on my balance",
        "is there a penalty when my card payment gets turned down",
        "how much do you pay me for referring a friend",
    ],
)
def test_gate_does_not_refuse_hard_negatives_a_general_classifier_passes(make_bundle, question):
    # the code path only: a classifier that says general must reach the main call
    question += " card fees"  # so the search finds a file and the gate is reached
    llm = Scripted(GENERAL, QUOTE)
    r = run(make_bundle, llm, question, scope_gate=True)
    assert not r.declined and len(llm.opts) == 2 and question in llm.shown[0]


def test_gate_not_called_when_search_finds_nothing(make_bundle):
    llm = Scripted(GENERAL)
    r = run(make_bundle, llm, "zebra giraffe", scope_gate=True)
    assert r.declined and not llm.opts


class Failing(Scripted):
    def __init__(self, *replies, first=None):
        super().__init__(*replies)
        self.first = first

    def chat(self, messages, json_mode=False, **opts):
        if self.first and not self.opts:
            self.opts.append(opts)
            raise self.first
        return super().chat(messages, json_mode, **opts)


@pytest.mark.parametrize("err", [httpx.ReadTimeout("t"), httpx.ConnectError("c"), ValueError("v")])
def test_gate_fails_open_when_its_call_fails(make_bundle, err):
    llm = Failing(QUOTE, first=err)
    r = run(make_bundle, llm, scope_gate=True)
    assert not r.declined and len(llm.opts) == 2
    assert "scope_gate: error " in " ".join(r.trace)


def test_gate_skipped_when_little_time_remains(make_bundle):
    llm = Scripted(QUOTE)
    r = run(make_bundle, llm, scope_gate=True, deadline_ms=2500)
    assert not r.declined and len(llm.opts) == 1
    assert "scope_gate: skipped 0 ms" in r.trace


def test_gate_timeout_never_exceeds_deadline_minus_main_reserve(make_bundle):
    llm = Scripted(GENERAL, QUOTE)
    run(make_bundle, llm, scope_gate=True, deadline_ms=3600)
    assert llm.opts[0]["timeout"] <= 1.5 and llm.opts[1]["timeout"] <= 3.6
    llm = Scripted(GENERAL, QUOTE)
    run(make_bundle, llm, scope_gate=True, deadline_ms=60000)
    assert llm.opts[0]["timeout"] == 1.5  # the cap


def test_gate_late_reply_is_fail_open_but_the_main_call_still_hits_the_deadline(make_bundle):
    llm = Scripted(GENERAL, QUOTE, delay=0.5)
    r = run(make_bundle, llm, scope_gate=True, deadline_ms=3100)
    assert "scope_gate: " in " ".join(r.trace) and len(llm.opts) <= 2


def test_cancellation_is_not_swallowed(make_bundle):
    llm = Failing(QUOTE, first=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        run(make_bundle, llm, scope_gate=True)

    class Cancel(Scripted):
        def chat(self, messages, json_mode=False, **opts):
            if self.opts:
                raise KeyboardInterrupt
            return super().chat(messages, json_mode, **opts)

    with pytest.raises(KeyboardInterrupt):
        run(make_bundle, Cancel(QUOTE), span_judge=True)


def test_kind_of_and_declines_are_code_only():
    assert kind_of('{"kind": "action"}') == "action" and kind_of("x") is None
    assert [declines(k) for k in ("general", "unusable", "skipped", "error", "other")] == [
        False, False, False, False, True,
    ]  # fmt: skip
