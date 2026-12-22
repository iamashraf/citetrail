import json

from typer.testing import CliRunner

from citetrail import cli
from citetrail.contract import REFUSAL, Answer


class Backend:
    def __init__(self):
        self.tiers = []

    def answer(self, question, *, tier="unverified"):
        self.tiers.append(tier)
        return Answer("replaced", REFUSAL, failures=["model_declined"], trace=["opened index.md"])


def test_ask_and_eval_go_through_the_backend(monkeypatch, tmp_path):
    backend = Backend()
    monkeypatch.setattr(cli, "load_backend", lambda path: backend)
    monkeypatch.setattr(cli, "load_config", lambda path: {})
    runner = CliRunner()
    asked = runner.invoke(cli.app, ["ask", "q"])
    assert asked.exit_code == 0 and REFUSAL in asked.output and backend.tiers == ["unverified"]

    questions, out = tmp_path / "q.jsonl", tmp_path / "r.json"
    questions.write_text(
        json.dumps({"id": "1", "kind": "near_miss", "question": "q", "must_contain": []})
    )
    args = ["eval", "--no-judge", "--questions", str(questions), "--out", str(out)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())[0]["outcome"] == "declined"
    assert backend.tiers[-1] == "verified"
