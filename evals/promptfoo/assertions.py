"""Code assertions for the tests in tests.yaml. They mirror citetrail.eval.grade's strict path."""

import json

from citetrail.eval import contains_all


def answerable(output, context):
    result = json.loads(output)
    if result["status"] != "cited":
        return {"pass": False, "score": 0, "reason": f"declined: {result['reasons']}"}
    if not result["citations"]:
        return {"pass": False, "score": 0, "reason": "no citation"}
    if not contains_all(result["answer"], context["vars"]["must_contain"]):
        return {"pass": False, "score": 0, "reason": "must_contain missing from answer"}
    return True


def unanswerable(output, context):
    result = json.loads(output)
    return result["status"] == "replaced" or {
        "pass": False,
        "score": 0,
        "reason": "answered an unanswerable question",
    }
