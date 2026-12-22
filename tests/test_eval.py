from pathlib import Path

from citetrail import eval as evaluation
from citetrail.contract import REFUSAL, Answer, KnowledgeUnavailable

ROOT = Path(__file__).parents[1]


class Backend:
    def __init__(self, result):
        self.result = result

    def answer(self, question, *, tier="unverified"):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Judge:
    model = "fake"

    def __init__(self, verdict):
        self.verdict = verdict

    def chat(self, messages, json_mode=False, **opts):
        return f'{{"reason": "r", "verdict": "{self.verdict}"}}'


def outcome(must, answer, verdict="incorrect"):
    q = {"id": "1", "kind": "basic", "question": "q", "must_contain": must}
    result = (
        answer
        if isinstance(answer, Exception)
        else Answer("replaced", REFUSAL)
        if answer is None
        else Answer("cited", answer)
    )
    return evaluation.grade(q, Backend(result), Judge(verdict))


def test_grading():
    assert outcome(["£2"], "It was **£2**.")["basis"] == "strict"
    assert outcome(["£2"], "It was £20.")["outcome"] == "confident_wrong"
    assert outcome(["£2"], "It was £2.50.")["outcome"] == "confident_wrong"
    assert outcome(["no fee"], "Nothing is charged.", "correct")["basis"] == "judge"
    assert outcome(["£2"], "It was £3.", "correct")["outcome"] == "confident_wrong"
    assert outcome(["£2"], "x", "maybe")["outcome"] == "error"
    assert outcome(["£2"], None)["outcome"] == "declined"
    assert outcome([], None)["outcome"] == "declined"
    assert outcome([], "Yes.")["outcome"] == "false_answer"
    assert outcome([], KnowledgeUnavailable("down"))["outcome"] == "error"


def test_report_and_tune_file():
    questions = evaluation.load_questions(ROOT / "data/eval/answers_tune.jsonl")
    assert all({"question", "docs", "must_contain", "kind"} <= q.keys() for q in questions)
    backend = Backend(Answer("replaced", REFUSAL, failures=["model_declined"]))
    text = evaluation.report([evaluation.grade(q, backend, None) for q in questions])
    answerable = sum(bool(q["must_contain"]) for q in questions)
    assert f"all | {answerable} | 0 | {answerable} | 0 | 0" in text
