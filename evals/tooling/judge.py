"""The judge model behind the DeepEval metrics, and the test cases they score.

Offline, FakeJudge answers every verdict the same way. That proves the plumbing (provider evidence
in, metric score out, the score follows the judge). It says nothing about answer quality. For a
real run, set CITETRAIL_JUDGE_MODEL (and optionally CITETRAIL_JUDGE_URL): see judge_from_env.
"""

import enum
import os
import typing

import pydantic
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from citetrail.ground import ground


def _fill(tp, name: str, verdict: str):
    """A schema instance whose verdict fields all say verdict."""
    origin = typing.get_origin(tp)
    if origin is list:
        return [_fill(typing.get_args(tp)[0], name, verdict)]
    if origin is typing.Literal:
        return verdict if verdict in typing.get_args(tp) else typing.get_args(tp)[0]
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        return _fill(next(a for a in typing.get_args(tp) if a is not type(None)), name, verdict)
    if isinstance(tp, type) and issubclass(tp, pydantic.BaseModel):
        return tp(**{k: _fill(f.annotation, k, verdict) for k, f in tp.model_fields.items()})
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return next((m for m in tp if m.value == verdict), next(iter(tp)))
    return {str: verdict if name == "verdict" else "text", int: 1, float: 1.0, bool: True}.get(tp)


class FakeJudge(DeepEvalBaseLLM):
    """Offline judge: every verdict is the same word. No model, no network."""

    def __init__(self, verdict: str = "yes"):
        self.verdict, self.calls = verdict, 0

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        self.calls += 1
        return _fill(schema, "", self.verdict) if schema else "{}"

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return f"fake-judge-{self.verdict}"


def judge_from_env():
    """FakeJudge unless CITETRAIL_JUDGE_MODEL names a real (Ollama) model."""
    model = os.environ.get("CITETRAIL_JUDGE_MODEL")
    if not model:
        return FakeJudge()
    from deepeval.models import OllamaModel

    return OllamaModel(model=model, base_url=os.environ.get("CITETRAIL_JUDGE_URL"))


def metrics(judge):
    kw = {"model": judge, "include_reason": False, "async_mode": False}
    return {
        "faithfulness": FaithfulnessMetric(**kw),
        "contextual_precision": ContextualPrecisionMetric(**kw),
        "contextual_recall": ContextualRecallMetric(**kw),
        "hallucination": HallucinationMetric(**kw),
    }


def build_cases(bundle, backend_for, questions) -> list[LLMTestCase]:
    """One case per answerable question the provider answered: its evidence is the context.

    backend_for(script) builds the backend. The scripted model opens the question's first source
    and answers with the gold strings, so the case holds real provider output, not canned text.
    """
    paths = {p.rsplit("/", 1)[-1][:-3]: p for p in bundle.concepts}
    cases = []
    for q in questions:
        path = "/" + paths[q["docs"][0]]
        answer = " ".join(q["must_contain"])
        reply = ground(
            backend_for({q["question"]: (path, answer)}),
            {"query": q["question"], "labels": ["public"], "deadline_ms": 5000},
        )
        if reply["status"] != "found":
            continue
        context = [e["text"] for e in reply["evidence"]]
        cases.append(
            LLMTestCase(
                input=q["question"],
                actual_output=answer,
                expected_output=answer,
                retrieval_context=context,
                context=context,
            )
        )
    return cases
