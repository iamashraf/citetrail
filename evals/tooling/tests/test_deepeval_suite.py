"""DeepEval metrics over provider output, scored by a judge. Offline the judge is a fake."""

import json
from pathlib import Path

import pytest
from judge import FakeJudge, build_cases, judge_from_env, metrics

from evals.harness import make_bundle, scripted_backend

ROOT = Path(__file__).parents[3]
TUNE = [json.loads(x) for x in (ROOT / "data/eval/answers_tune.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return make_bundle(tmp_path_factory.mktemp("deepeval"))


@pytest.fixture(scope="module")
def cases(bundle):
    answerable = [q for q in TUNE if q["must_contain"] and q["docs"]][:40]
    built = build_cases(bundle, lambda script: scripted_backend(bundle, script), answerable)
    assert len(built) >= 15  # most scripted answers pass the provider's own grounding checks
    return built[:12]


def score_all(judge, cases):
    out = {name: [] for name in metrics(judge)}
    for case in cases:
        for name, metric in metrics(judge).items():
            metric.measure(case)
            out[name].append(metric.score)
    return out


def test_cases_carry_the_providers_evidence_as_context(cases):
    for c in cases:
        assert c.retrieval_context and all(isinstance(t, str) and t for t in c.retrieval_context)
        assert c.context == c.retrieval_context


def test_a_yes_judge_scores_all_four_metrics_one(cases):
    scores = score_all(FakeJudge("yes"), cases)
    assert set(scores) == {
        "faithfulness",
        "contextual_precision",
        "contextual_recall",
        "hallucination",
    }
    assert all(s == 1.0 for v in scores.values() for s in v)


def test_a_no_judge_scores_all_four_metrics_zero(cases):
    # the score follows the judge: this is what shows the metrics are wired to it
    scores = score_all(FakeJudge("no"), cases)
    assert all(s == 0 for v in scores.values() for s in v)


def test_the_judge_is_called_for_every_metric(cases):
    judge = FakeJudge("yes")
    score_all(judge, cases[:1])
    assert judge.calls >= 4


def test_without_a_judge_model_set_the_fake_is_used(monkeypatch):
    monkeypatch.delenv("CITETRAIL_JUDGE_MODEL", raising=False)
    assert isinstance(judge_from_env(), FakeJudge)
