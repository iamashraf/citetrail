"""Write tests.yaml for promptfoo from data/eval/answers_tune.jsonl."""

from pathlib import Path

import yaml

from citetrail.eval import load_questions

ROOT = Path(__file__).parents[2]
HERE = Path(__file__).parent


def make_tests() -> list[dict]:
    tests = []
    for q in load_questions(ROOT / "data/eval/answers_tune.jsonl"):
        check = "answerable" if q["must_contain"] else "unanswerable"
        tests.append(
            {
                "description": f"{q['id']} {q['kind']}",
                "vars": {"question": q["question"], "must_contain": q["must_contain"]},
                "assert": [{"type": "python", "value": f"file://assertions.py:{check}"}],
            }
        )
    return tests


if __name__ == "__main__":
    (HERE / "tests.yaml").write_text(yaml.safe_dump(make_tests(), allow_unicode=True))
