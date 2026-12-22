import json
import sys
from datetime import date

import pytest

from citetrail.bundle import Concept
from citetrail.checker import check

test_checker = sys.modules[__name__]
FILE = Concept("fees/fees-cards.md", {}, "| Payment returned unpaid | £12 |\nCards are free.\n")


class Reply:
    model = "fake"

    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, json_mode=False, tools=None, **opts):
        if "asked" in tools[0]["function"]["parameters"]["properties"]:
            assert "DRAFT" not in messages[0]["content"]  # the blind check
            return json.dumps(MATCH)
        return self.reply


MATCH = {"own_account": False, "other_organisation": False, "accept": True}


def verdict(accept, quote):
    return json.dumps({"action": "verdict", "reason": "r", "accept": accept, "quote": quote})


@pytest.mark.parametrize(
    "reply,expected",
    [
        (verdict(True, "Payment returned unpaid | £12"), None),
        (verdict(False, ""), "rejected"),
        (verdict("true", "Cards are free."), "rejected"),
        (verdict(True, "A returned payment costs £12."), "quote"),
        (verdict(True, ""), "quote"),
        (verdict(True, "Payment returned unpaid | £12\nCards are free."), None),
        (verdict(True, "Payment returned unpaid | £12\nCards cost £9."), "quote"),
        (verdict(True, "Cards are free."), "figures"),
        ("not json", "unusable"),
    ],
)
def test_only_a_supported_quote_passes(reply, expected):
    reason, _ = check("q", "DRAFT: it costs £12.", [FILE], Reply(reply), date(2026, 12, 3))
    assert reason == expected


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"accept": False}, "mismatch"),
        ({"own_account": True}, "scope"),
        ({"other_organisation": "no"}, "scope"),
    ],
)
def test_blind_check_can_veto(monkeypatch, change, expected):
    monkeypatch.setattr(test_checker, "MATCH", MATCH | change)
    reply = Reply(verdict(True, "Payment returned unpaid | £12"))
    assert check("q", "£12", [FILE], reply, date(2026, 12, 3))[0] == expected
