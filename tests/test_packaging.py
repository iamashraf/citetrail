import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PROMPTS = {"checker.txt", "eval_judge.txt", "match.txt", "scope_gate.txt", "span_judge.txt"}

pytestmark = pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")


def run(*cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_int_wheel_ships_prompts_and_they_load_from_a_scratch_cwd(tmp_path):
    out, scratch, venv = tmp_path / "dist", tmp_path / "cwd", tmp_path / "venv"
    scratch.mkdir()
    run("uv", "build", "--wheel", "--out-dir", out, ROOT, cwd=tmp_path)
    (wheel,) = out.glob("citetrail-*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    assert {Path(n).name for n in names if "/prompts/" in n} == PROMPTS
    assert not [n for n in names if n.startswith("prompts/")]  # nothing outside the package

    run("uv", "venv", "--python", sys.executable, venv, cwd=tmp_path)
    python = venv / "bin/python"
    run("uv", "pip", "install", "--python", python, wheel, cwd=tmp_path)
    code = f"""
from citetrail import checker, eval as e, server, ground, cli
import citetrail, pathlib
assert 'site-packages' in citetrail.__file__, citetrail.__file__
assert pathlib.Path.cwd() != pathlib.Path({str(ROOT)!r})
for n in {sorted(PROMPTS)!r}:
    assert (checker.PROMPTS / n).read_text().strip(), n
assert e.JUDGE_PROMPT.read_text().strip()
print('ok')
"""
    assert run(python, "-I", "-c", code, cwd=scratch).strip() == "ok"
