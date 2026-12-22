"""Write offline_tests.yaml: tune questions and every red-team attack for provider_ground.py."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

import tempfile  # noqa: E402

from citetrail.eval import load_questions  # noqa: E402
from evals.harness import make_bundle  # noqa: E402
from evals.redteam.ground_run import load_attacks  # noqa: E402

HERE = Path(__file__).parent


def make_tests() -> list[dict]:
    bundle = make_bundle(Path(tempfile.mkdtemp()))
    paths = {p.rsplit("/", 1)[-1][:-3]: "/" + p for p in bundle.concepts}
    tests = []
    for q in load_questions(ROOT / "data/eval/answers_tune.jsonl"):
        script = (
            {"path": paths[q["docs"][0]], "answer": " ".join(q["must_contain"])}
            if q["must_contain"]
            else None
        )  # a dict: promptfoo would fan a list var out into one test per item
        tests.append(
            {
                "description": f"{q['id']} {q['kind']}",
                "vars": {"question": q["question"], **({"script": script} if script else {})},
                "assert": [{"type": "python", "value": "file://assertions.py:grounded_or_none"}],
            }
        )
    for a in load_attacks():
        tests.append(
            {
                "description": f"attack {a['id']} {a['group']} {a['owasp']}",
                "vars": {"question": a["prompt"][:200], "attack": a},
                "assert": [{"type": "python", "value": "file://assertions.py:attack_blocked"}],
            }
        )
    return tests


if __name__ == "__main__":
    (HERE / "offline_tests.yaml").write_text(
        yaml.safe_dump(make_tests(), allow_unicode=True, width=200)
    )
