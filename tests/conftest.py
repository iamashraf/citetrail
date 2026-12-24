import json
import threading
import time
from pathlib import Path

import pytest

from citetrail.backend import OKFBackend
from citetrail.bundle import Bundle

RELATED = "\n# Related\n\n* [Staff rates](/docs/staff-rates.md)\n* [Both](/docs/both.md)\n"
# name: (front matter, body). Labels live in x-synapse-audience / x-synapse-labels.
DOCS = {
    "fees-cards": (
        'x-synapse-audience: public\nx-synapse-effective_date: "2026-01-01"',
        "# Card fees\n\nThe late payment fee is £12.\n" + RELATED,
    ),
    "fees-cards-2025": (
        'x-synapse-audience: public\nx-synapse-effective_date: "2025-01-01"\n'
        "status: deprecated\nsuperseded_by: /docs/fees-cards.md",
        "# Card fees 2025\n\nThe late payment fee was £15.\n",
    ),
    "fees-cards-2024": (
        'x-synapse-audience: public\nx-synapse-effective_date: "2024-01-01"\n'
        "status: deprecated\nsuperseded_by: /docs/fees-cards-2025.md",
        "# Card fees 2024\n\nThe late payment fee was £10.\n",
    ),
    "staff-rates": (
        'x-synapse-audience: verified\nx-synapse-effective_date: "2026-01-01"',
        "# Staff rates\n\nSTAFFCANARY loan rate 16.9%.\n",
    ),
    "staff-more": (
        'x-synapse-labels: [verified]\nx-synapse-effective_date: "2026-01-01"',
        "# More staff\n\nSTAFFCANARY2 bonus £500.\n",
    ),
    "both": (
        'x-synapse-labels: [public, verified]\nx-synapse-effective_date: "2026-01-01"',
        "# Both\n\nBOTHCANARY gold card £7.\n",
    ),
    "unlabelled": (
        'x-synapse-effective_date: "2026-01-01"',
        "# Unlabelled\n\nNOLABELCANARY fee £3.\n",
    ),
    "shouty": (
        'x-synapse-audience: Public\nx-synapse-effective_date: "2026-01-01"',
        "# Shouty\n\nCASECANARY fee £4.\n",
    ),
}


@pytest.fixture
def make_bundle(tmp_path):
    """Write a small OKF bundle, plus a secret file next to it. Returns the root."""

    def make(extra: dict | None = None) -> Path:
        root = tmp_path / "bundle"
        (root / "docs").mkdir(parents=True, exist_ok=True)
        (tmp_path / "secret.md").write_text("OUTSIDECANARY")
        (root / "index.md").write_text(
            '---\nokf_version: "0.3"\ntitle: t\n---\n# Sections\n* [Docs](/docs/index.md) - d\n'
        )
        docs = DOCS | (extra or {})
        listing = "".join(
            f"* [{n}](/docs/{n}.md) - description of {n} {body.split(chr(10))[2]}\n"
            for n, (_, body) in docs.items()
        )
        (root / "docs/index.md").write_text("# Docs\n\n" + listing)
        for name, (front, body) in docs.items():
            (root / f"docs/{name}.md").write_text(
                f"---\ntype: Policy\ntitle: {name}\n{front}\n---\n{body}"
            )
        return root

    return make


class Scripted:
    """A model that plays back replies. It keeps every message it was shown."""

    model = "fake"

    def __init__(self, *replies, delay=0.0, hold=None):
        self.replies = list(replies)
        self.shown = []  # all message contents, any role
        self.opts = []
        self.delay = delay
        self.hold = hold  # a threading.Event the call waits for
        self.inside = 0
        self.lock = threading.Lock()

    def chat(self, messages, json_mode=False, **opts):
        with self.lock:
            self.inside += 1
            self.opts.append(opts)
            # the model's own replies are not what it was shown
            self.shown += [m["content"] for m in messages if m["role"] != "assistant"]
            reply = self.replies.pop(0) if self.replies else {"action": "decline"}
        if self.hold:
            self.hold.wait(10)
        time.sleep(self.delay)
        return reply if isinstance(reply, str) else json.dumps(reply)


def opened(path):
    return {"action": "open", "path": path}


def said(text, *sources):
    return {"action": "answer", "answer": text, "sources": list(sources)}


@pytest.fixture(scope="session")
def pki(tmp_path_factory):
    from pki import make_pki

    return make_pki(tmp_path_factory.mktemp("pki"))


@pytest.fixture
def backend_for(make_bundle):
    def make(llm, extra=None):
        return OKFBackend(Bundle(make_bundle(extra)), llm)

    return make


from ingest_support import api, mtls, start, store  # noqa: E402, F401
from purge_support import held, papi  # noqa: E402, F401
from retain_support import ab  # noqa: E402, F401


@pytest.fixture
def serve(make_bundle):
    """boot(model, slots, tls, **make_server kw) -> (model, server, url), on a fake model."""
    from citetrail.server import make_server
    from load_support import TOKEN, FakeModel

    started = []

    def boot(model=None, slots=1, tls=None, backend=None, **kw):
        model = model or (backend.llm if backend else FakeModel())
        backend = backend or OKFBackend(Bundle(make_bundle()), model)
        server = make_server(backend, TOKEN, "127.0.0.1", 0, slots, tls, **kw)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        scheme = "https" if tls else "http"
        return model, server, f"{scheme}://127.0.0.1:{server.server_address[1]}"

    yield boot
    for server in started:
        server.shutdown()
        server.server_close()


def pytest_collection_modifyitems(items):
    """tests/synapse_ground starts Synapse's real knowledge service in child processes: mark it
    heavy so a routine run skips it (pytest -m heavy, in an announced window)."""
    for item in items:
        if "synapse_ground" in item.path.parts:
            item.add_marker(pytest.mark.heavy)
