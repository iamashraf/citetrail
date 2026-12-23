"""span_judge (M2) and the rules code checks its reply with."""

import time

import httpx
import pytest

from citetrail.backend import OKFBackend, load_backend
from citetrail.bundle import Bundle
from citetrail.ground import REASONS
from citetrail.sidecall import JUDGE, ask
from citetrail.span_judge import rejects, unmatched
from conftest import Scripted
from test_retrieve_first import CARDS, DECLINE, quote

QUOTE = quote("The late payment fee is £12.", CARDS)
GENERAL = {"kind": "general"}
Q = "late payment fee"


def run(make_bundle, llm, question=Q, deadline_ms=None, **flags):
    b = OKFBackend(Bundle(make_bundle()), llm, mode="retrieve_first", **flags)
    return b.answer(question, labels=frozenset({"public"}), deadline_ms=deadline_ms)


# --- M2: span judge -----------------------------------------------------------------------

CHARGE = "is there a charge for the late payment fee"


def test_judge_adds_one_call_and_accepts_empty(make_bundle):
    llm = Scripted(QUOTE, {"unmatched": ""})
    r = run(make_bundle, llm, span_judge=True)
    assert not r.declined and len(llm.opts) == 2
    assert "The late payment fee is £12." in llm.shown[-1] and Q in llm.shown[-1]
    assert any(t.startswith("span_judge: accepted ") for t in r.trace)


def test_judge_rejects_a_copied_span_the_quote_lacks(make_bundle):
    llm = Scripted(QUOTE, {"unmatched": "waived"})
    r = run(make_bundle, llm, "is the late payment fee waived", span_judge=True)
    assert r.declined and r.failures == ["unanswered"] and len(llm.opts) == 2
    assert REASONS["unanswered"] == "not_in_corpus"
    assert "waived" not in " ".join(r.trace)


@pytest.mark.parametrize(
    "span", ["", "invented words", "payment", "can you tell me", "WAIVED", None, 3]
)
def test_judge_accepts_invented_present_empty_or_filler_spans(make_bundle, span):
    llm = Scripted(QUOTE, {"unmatched": span})
    r = run(make_bundle, llm, "is the late payment fee waived", span_judge=True)
    assert (r.declined, r.failures) == (span == "WAIVED", ["unanswered"] * (span == "WAIVED"))


@pytest.mark.parametrize("reply", ["junk", "[]", {"kind": "x"}, ""])
def test_judge_fails_open_on_unusable_reply(make_bundle, reply):
    llm = Scripted(QUOTE, reply)
    r = run(make_bundle, llm, span_judge=True)
    assert not r.declined and "span_judge: unusable " in " ".join(r.trace)


def test_judge_fails_open_when_its_call_fails(make_bundle):
    class Second(Scripted):
        def chat(self, messages, json_mode=False, **opts):
            if self.opts:
                raise httpx.ConnectError("c")
            return super().chat(messages, json_mode, **opts)

    r = run(make_bundle, Second(QUOTE), span_judge=True)
    assert not r.declined and "span_judge: error " in " ".join(r.trace)


def test_judge_not_called_on_a_decline_or_an_unchecked_quote(make_bundle):
    llm = Scripted(DECLINE, {"unmatched": "x"})
    assert run(make_bundle, llm, span_judge=True).declined and len(llm.opts) == 1
    llm = Scripted(quote("made up text", CARDS), {"unmatched": "x"})
    r = run(make_bundle, llm, span_judge=True)
    assert r.failures == ["quote"] and len(llm.opts) == 1


def test_judge_skipped_when_little_time_remains():
    llm = Scripted()
    assert ask(llm, "p", time.monotonic() + 0.6, JUDGE) == (None, "skipped", 0) and not llm.opts


def test_late_judge_keeps_the_cited_answer(make_bundle):
    class Slow(Scripted):
        def chat(self, messages, json_mode=False, **opts):
            if self.opts:
                time.sleep(1.9)
            return super().chat(messages, json_mode, **opts)

    r = run(make_bundle, Slow(QUOTE, {"unmatched": "waived"}), span_judge=True, deadline_ms=1800)
    assert not r.declined and r.status == "cited"
    assert any(t.startswith("span_judge: late ") for t in r.trace)


def test_judge_timeout_leaves_a_reserve_before_the_deadline(make_bundle):
    llm = Scripted(QUOTE, {"unmatched": ""})
    run(make_bundle, llm, span_judge=True, deadline_ms=1800)
    assert llm.opts[1]["timeout"] <= 1.8 - 0.2


def test_production_deadline_skips_the_gate(make_bundle):
    llm = Scripted(GENERAL, QUOTE)
    r = run(make_bundle, llm, scope_gate=True, deadline_ms=2300)
    assert len(llm.opts) == 1 and "scope_gate: skipped 0 ms" in r.trace


def test_side_calls_run_inside_the_split_path_with_the_slot(make_bundle):
    b = OKFBackend(
        Bundle(make_bundle()), Scripted(GENERAL, QUOTE, {"unmatched": ""}),
        mode="retrieve_first", scope_gate=True, span_judge=True,
    )  # fmt: skip
    finish = b.prepare(Q, labels=frozenset({"public"}))
    assert not b.llm.opts  # nothing before the slot
    assert not finish(5000).declined and len(b.llm.opts) == 3


def test_strict_flags_and_agent_mode_warning(tmp_path, caplog):
    from test_answer import SOURCE, build

    build(SOURCE, tmp_path / "kb")
    base = "backend: okf\nbundle: kb\nmodel: m\nbase_url: http://x\nnum_ctx: 1\nmax_steps: 2\n"
    (tmp_path / "config.yaml").write_text(base + 'scope_gate: "false"\n')
    with pytest.raises(ValueError, match="scope_gate"):
        load_backend(tmp_path / "config.yaml")
    (tmp_path / "config.yaml").write_text(base + "span_judge: true\nmode: agent\n")
    load_backend(tmp_path / "config.yaml")
    assert "only apply in mode retrieve_first" in caplog.text


def test_judge_cap_is_not_the_deadline(make_bundle):
    llm = Scripted(QUOTE, {"unmatched": ""})
    r = run(make_bundle, llm, span_judge=True, deadline_ms=30000)
    assert llm.opts[1]["timeout"] == 1.5 and not r.declined


def test_both_on_is_three_calls_and_gate_decline_is_one(make_bundle):
    llm = Scripted(GENERAL, QUOTE, {"unmatched": ""})
    r = run(make_bundle, llm, scope_gate=True, span_judge=True)
    assert not r.declined and len(llm.opts) == 3
    assert [t.split(":")[0] for t in r.trace if ": " in t][:2] == ["scope_gate", "span_judge"]
    llm = Scripted({"kind": "action"}, QUOTE, {"unmatched": ""})
    assert run(make_bundle, llm, scope_gate=True, span_judge=True).declined and len(llm.opts) == 1


def test_rejects_rules():
    q, quote_ = "is there a charge for moving money", "Money moved to a linked account is instant."
    assert rejects("charge", q, quote_)
    assert not rejects("moving money", q, quote_)  # "money" is in the quote
    assert rejects("charge for", q, quote_) and not rejects("charge", "other question", quote_)
    assert not rejects("arge", "is there a charge", "No fee applies.")  # a word fragment
    assert rejects("charge for moving money", q, quote_, any_stem=True)
    assert not rejects("charge for moving money", q, quote_)
    assert not rejects("the of", "the of", "x")  # stop words only
    assert unmatched('{"unmatched": "x"}') == "x" and unmatched("{}") is None
