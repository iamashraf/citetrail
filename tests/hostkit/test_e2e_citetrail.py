"""The host client and router against the real citetrail server over HTTP, with a scripted model."""

import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle, build
from citetrail.server import make_server
from hostkit.client import GroundClient
from hostkit.fakes import FakeProvider
from hostkit.results import ProviderRejected
from hostkit.router import Router
from hostkit.verify import verify

TOKEN = "e2e-token"
CARDS = "/fees/fees-cards.md"
STAFF = "/products/offers-existing-customer-loan-rates.md"
STAFF_FIGURE = "16.9%"
SCRIPT = {  # question -> (file to open, sentence to answer with)
    "What is the debit card foreign transaction fee?": (CARDS, "The fee is 2.75% of the amount."),
    "What is the loyalty loan rate?": (STAFF, "The loyalty rate is 16.9% for £1,000 to £4,999."),
}


class Model:
    """Stateless scripted model: open the file for the question, then answer from it."""

    model = "fake"

    def __init__(self):
        self.shown, self.delay = [], 0.0

    def chat(self, messages, json_mode=False, **opts):
        time.sleep(self.delay)
        self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
        question = messages[1]["content"].split("Question: ")[1].split("\n")[0]
        path, text = SCRIPT[question]
        if len(messages) == 2:
            return json.dumps({"action": "open", "path": path})
        return json.dumps({"action": "answer", "answer": text, "sources": [path]})


class Citetrail:
    def __init__(self, bundle):
        self.model = Model()
        self.server = make_server(OKFBackend(bundle, self.model), TOKEN, "127.0.0.1", 0, 2)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.up = True

    def kill(self):
        if self.up:
            self.server.shutdown()
            self.server.server_close()
            self.up = False


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e") / "bundle"
    build(Path(__file__).parents[2] / "corpus/synapse-docs", out)
    return Bundle(out)


@pytest.fixture
def ct(bundle):
    server = Citetrail(bundle)
    yield server
    server.kill()


def client(ct, token=TOKEN):
    return GroundClient(ct.url, token, timeout_s=10)


PUBLIC_Q = "What is the debit card foreign transaction fee?"
STAFF_Q = "What is the loyalty loan rate?"


def test_e2e_public_question_returns_found_with_verifiable_evidence(ct):
    got = client(ct).ground(PUBLIC_Q, ["public"], 10_000)
    assert got.status == "found" and got.provider["name"] == "citetrail"
    (item,) = got.evidence
    assert item["labels"] == ["public"] and item["id"].startswith("citetrail:")
    assert hashlib.sha256(item["text"].encode()).hexdigest() == item["sha256"]
    assert item["document_id"]


def test_e2e_host_rechecks_the_sentence_against_the_evidence(ct):
    got = client(ct).ground(PUBLIC_Q, ["public"], 10_000)
    texts = [e["text"] for e in got.evidence]
    assert verify("The fee is 2.75% of the amount.", texts).ok
    wrong = verify("The fee is 3.75% of the amount.", texts)
    assert not wrong.ok and wrong.missing_figures == ("3.75%",)
    assert not verify('The card says "no fee at all".', texts).ok


def test_e2e_verified_only_question_with_public_label_returns_none_and_no_evidence(ct):
    got = client(ct).ground(STAFF_Q, ["public"], 10_000)
    assert got.status == "none" and got.evidence == ()
    # the model was never shown the verified text, so it could not have been used
    assert not any(
        STAFF_FIGURE in s or "Existing customer loan offers" in s for s in ct.model.shown
    )


def test_e2e_with_the_verified_label_the_same_question_is_found(ct):
    got = client(ct).ground(STAFF_Q, ["public", "verified"], 10_000)
    assert got.status == "found"
    assert [e["labels"] for e in got.evidence] == [["verified"]]
    assert STAFF_FIGURE in got.evidence[0]["text"]


def test_e2e_duplicate_and_unordered_labels_give_the_same_answer(ct):
    got = client(ct).ground(STAFF_Q, ["verified", "public", "verified"], 10_000)
    assert got.status == "found"


def test_e2e_wrong_token_is_rejected_not_unavailable(ct):
    with pytest.raises(ProviderRejected) as err:
        client(ct, "wrong").ground(PUBLIC_Q, ["public"], 10_000)
    assert err.value.status == 401


def test_e2e_citetrail_422_is_a_rejection(ct):
    with pytest.raises(ProviderRejected) as err:
        client(ct).ground(PUBLIC_Q, ["public"], 10_000, tags=[""])  # an empty tag is malformed
    assert err.value.status == 422


def test_e2e_a_scoped_request_does_not_make_citetrail_reject_it(ct):
    router = Router([{"name": "citetrail", "client": client(ct), "role": "primary"}])
    r = router.ground(PUBLIC_Q, ["public"], 10_000, tags=["fees"])  # citetrail declares no tags
    assert r.status == "found"


def test_e2e_register_reads_the_real_capabilities(ct):
    caps = client(ct).register()
    assert caps["contract"] == "0.5" and caps["provenance"] == "quotable"
    assert {"public", "verified"} <= set(caps["labels"])


def test_e2e_deadline_of_one_ms_is_a_decline_not_evidence(ct):
    ct.model.delay = 0.05  # the model is slower than the deadline
    got = client(ct).ground(PUBLIC_Q, ["public"], 1)
    assert got.status == "none" and got.reason == "deadline" and not got.cacheable


def test_e2e_router_found_and_none_through_the_real_server(ct):
    router = Router([{"name": "citetrail", "client": client(ct), "role": "primary"}])
    found = router.ground(PUBLIC_Q, ["public"], 10_000)
    assert found.status == "found" and found.cacheable and found.provider == "citetrail"
    gone = router.ground(STAFF_Q, ["public"], 10_000)
    assert gone.status == "none" and gone.result.evidence == ()


def test_e2e_killing_the_server_is_unavailable_not_none(ct):
    router = Router([{"name": "citetrail", "client": client(ct), "role": "primary"}])
    assert router.ground(PUBLIC_Q, ["public"], 10_000).status == "found"
    ct.kill()
    r = router.ground(PUBLIC_Q, ["public"], 10_000)
    assert r.status == "unavailable" and r.result is None and not r.cacheable
    assert r.attempts == (("citetrail", "connect"),)


def two_providers(ct, fake):
    return Router([
        {"name": "citetrail", "client": client(ct), "role": "primary"},
        {"name": "fake", "client": GroundClient(fake.url, fake.token, 1), "role": "fallback"},
    ])  # fmt: skip


def test_e2e_none_is_final_even_with_a_fallback_that_would_answer(ct):
    with FakeProvider(text="The loyalty rate is 16.9%.") as fake:
        r = two_providers(ct, fake).ground(STAFF_Q, ["public"], 10_000)
        assert r.status == "none" and fake.calls == 0


def test_e2e_unavailable_primary_falls_through_to_the_fallback(ct):
    with FakeProvider() as fake:
        router = two_providers(ct, fake)
        ct.kill()
        r = router.ground(PUBLIC_Q, ["public"], 10_000)
        assert r.status == "found" and r.provider == "fake" and not r.cacheable
        assert (
            r.attempts == (("citetrail", "caps_unknown"),) and fake.calls == 1
        )  # never registered


def test_e2e_a_lying_fallback_cannot_widen_labels_after_an_outage(ct):
    with FakeProvider(mode="wrong_label") as fake:
        router = two_providers(ct, fake)
        ct.kill()
        r = router.ground(PUBLIC_Q, ["public"], 10_000)
        assert r.status == "unavailable" and r.result is None


def test_e2e_shadow_never_changes_the_reply(ct):
    with FakeProvider(text="SHADOWCANARY costs £99.") as shadow:
        plain = Router([{"name": "citetrail", "client": client(ct), "role": "primary"}])
        shadowed = Router([
            {"name": "citetrail", "client": client(ct), "role": "primary"},
            {"name": "shadow", "client": GroundClient(shadow.url, shadow.token), "role": "shadow"},
        ])  # fmt: skip
        want = plain.ground(PUBLIC_Q, ["public"], 10_000)
        got = shadowed.ground(PUBLIC_Q, ["public"], 10_000)
        assert shadowed.wait_shadows(5)
        assert got == want and "SHADOWCANARY" not in repr(got)
        (rec,) = shadowed.records
        assert rec["provider"] == "shadow" and rec["status"] == "found" and shadow.calls == 1
        assert PUBLIC_Q not in repr(rec)  # no query text in what is kept
        # a shadow that is slow or broken changes nothing either
        shadow.mode = "5xx"
        assert shadowed.ground(PUBLIC_Q, ["public"], 10_000) == want
        shadowed.wait_shadows(5)
        shadowed.close()
