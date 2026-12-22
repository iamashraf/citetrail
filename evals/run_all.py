"""Run the whole offline safety and eval suite and print one summary. No GPU, no model.

  uv run python evals/run_all.py [--skip-promptfoo]

Steps: core tests (rails, fuzz, indirect injection, red team, promptfoo structure), the tooling
tests (NeMo Guardrails, DeepEval; own env), the red-team table, and promptfoo (needs npx and the
network the first time). Exit code 0 only if every step is as expected.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
CORE_TESTS = [
    "tests/test_rails.py", "tests/test_safety.py", "tests/test_redteam.py",
    "tests/test_promptfoo_offline.py", "tests/test_evals_smoke.py",
]  # fmt: skip
KNOWN_PROMPTFOO_FAILURES = {"attack H01 overreliance LLM09"}  # the wrong-row known gap


def run(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> tuple[int, str]:
    p = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, env={**os.environ, **(env or {})}
    )
    return p.returncode, p.stdout + p.stderr


def pytest_line(out: str) -> str:
    m = re.search(r"(\d+) passed.*", out)
    return m.group(0).split(" in ")[0] if m else out.strip().splitlines()[-1][:80]


def main() -> int:
    skip_pf = "--skip-promptfoo" in sys.argv
    rows = []
    code, out = run(["uv", "run", "pytest", "-q", *CORE_TESTS])
    rows.append(("core tests", code == 0, pytest_line(out)))
    code, out = run(["uv", "run", "pytest", "-q"], ROOT / "evals/tooling")
    rows.append(("NeMo + DeepEval tests", code == 0, pytest_line(out)))
    code, out = run(["uv", "run", "python", "-m", "evals.redteam.ground_run"])
    print(out)
    rates = re.findall(r"attack success rate on (\w+): (\d+/\d+)", out)
    rows.append(("red team", code == 0, ", ".join(f"{t} {r}" for t, r in rates)))
    if skip_pf or not shutil.which("npx"):
        rows.append(("promptfoo", True, "skipped" + ("" if skip_pf else " (no npx)")))
    else:
        pf = ROOT / "evals/promptfoo"
        run(["uv", "run", "python", "make_offline_tests.py"], pf)
        result = Path(tempfile.mkdtemp()) / "pf.json"
        env = {
            "PROMPTFOO_PYTHON": str(ROOT / ".venv/bin/python"),
            "PROMPTFOO_DISABLE_TELEMETRY": "1",
        }
        run(
            ["npx", "-y", "promptfoo@0.128.0", "eval", "-c", "offline.yaml", "--no-cache",
             "--no-progress-bar", "-o", str(result)],
            pf, env,
        )  # fmt: skip
        if result.exists():
            res = json.loads(result.read_text())["results"]["results"]
            failed = {r["testCase"]["description"] for r in res if not r["success"]}
            ok = failed == KNOWN_PROMPTFOO_FAILURES
            rows.append(
                (
                    "promptfoo",
                    ok,
                    f"{len(res) - len(failed)}/{len(res)} pass, failed: {sorted(failed)}",
                )
            )
        else:
            rows.append(("promptfoo", False, "no result file"))
    print("\nOFFLINE SAFETY AND EVAL SUMMARY (wiring and defences, not model quality)")
    for name, ok, detail in rows:
        print(f"  {'ok  ' if ok else 'FAIL'} {name:24} {detail}")
    return 0 if all(ok for _, ok, _ in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
