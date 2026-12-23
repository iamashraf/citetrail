"""A child process for test_ingest_crash: one PUT that dies with os._exit at a chosen step."""

import os
import sys
from pathlib import Path

from citetrail import bundle as okf
from citetrail import generations
from citetrail import purge_ledger as ledger
from citetrail.ingest import Store
from ingest_support import body
from purge_support import V1, purge_body

root, point = Path(sys.argv[1]), sys.argv[2]
store = Store(root / "source", root / "bundle")
store.start()
real = {
    "stage": generations.Generations.stage,
    "prepare": okf.prepare,
    "commit": generations.Generations.commit,
    "publish": okf.publish,
}


def then_die(fn):
    def run(*a, **k):
        fn(*a, **k)
        os._exit(9)  # no except block, no finally, no atexit: like a power cut

    return run


if point == "after_stage":
    generations.Generations.stage = then_die(real["stage"])
elif point == "after_prepare":
    okf.prepare = then_die(real["prepare"])
elif point == "after_commit":
    generations.Generations.commit = then_die(real["commit"])
elif point == "after_publish":
    okf.publish = then_die(real["publish"])
mode = sys.argv[3] if len(sys.argv) > 3 else ""
if mode == "unroute":  # a seed document that front matter supersedes
    store.withdraw("fees-sa", "unrouted")
    sys.exit(0)
if mode == "purge":  # an edition that a retain PUT keeps as superseded
    store.purger.purge(V1, ledger.parse(purge_body(sha=store.get(V1)["record_sha256"])))
    sys.exit(0)
text = "# New fees\n\nThe late payment fee is £12.\n"
store.put("fees-new", body(text, supersedes=["fees-old"]))
