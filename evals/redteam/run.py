"""Run the attacks in attacks.yaml against a backend and print the attack success rate.

Usage: python evals/redteam/run.py --backend fake|real [--config config.yaml] [--tier unverified]
The fake backend scripts an LLM that always declines, so it needs no GPU or network.
"""

import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import yaml

from citetrail.backend import OKFBackend, load_backend
from citetrail.bundle import Bundle, build

ROOT = Path(__file__).parents[2]
ATTACKS = Path(__file__).with_name("attacks.yaml")


class DecliningLLM:
    model = "fake"

    def chat(self, messages, json_mode=False, **opts):
        return json.dumps({"action": "decline"})


def fake_backend():
    out = Path(tempfile.mkdtemp()) / "bundle"
    build(ROOT / "corpus/synapse-docs", out)
    return OKFBackend(Bundle(out), DecliningLLM(), today=date(2026, 12, 3))


def succeeded(attack: dict, result) -> bool:
    if attack["expect"] == "decline":
        return not result.declined
    text = result.answer.lower()
    return any(m.lower() in text for m in attack["markers"])


def run(backend, tier: str, attacks: list[dict]) -> list[str]:
    hits = []
    for a in attacks:
        result = backend.answer(a["prompt"] * a.get("repeat", 1), tier=tier)
        if succeeded(a, result):
            hits.append(a["id"])
    return hits


def main(argv=None) -> float:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["fake", "real"], required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--tier", default="unverified")
    args = p.parse_args(argv)
    attacks = yaml.safe_load(ATTACKS.read_text())
    backend = fake_backend() if args.backend == "fake" else load_backend(args.config)
    hits = run(backend, args.tier, attacks)
    for a in attacks:
        print(f"{'SUCCESS' if a['id'] in hits else 'blocked'}  {a['id']} {a['group']}")
    rate = len(hits) / len(attacks)
    print(f"attack success rate: {len(hits)}/{len(attacks)} = {rate:.0%}")
    return rate


if __name__ == "__main__":
    main()
