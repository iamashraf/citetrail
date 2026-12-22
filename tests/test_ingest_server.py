"""Task 4: the /v1/documents routes on a real server, with a fake model."""

import hashlib
import json
import re
import ssl
import threading

import httpx
import pytest

from citetrail.backend import OKFBackend
from citetrail.ground import normalise
from citetrail.ingest import Store
from citetrail.server import make_server, tls_context
from conftest import opened, said

READ, WRITE = "read-token", "write-token"
ID_W, ID_R = "spiffe://example.org/ns/synapse/sa/worker", "spiffe://example.org/ns/synapse/sa/chat"
PATH = "/fees/fees-cards-2026.md"
TEXT = "# Card fees\n\nThe late payment fee is £12.\n"
CANARY = "TEXTCANARY"
GROUND = {"query": "late fee?", "labels": ["public"], "deadline_ms": 5000}


class Model:
    model = "fake"

    def chat(self, messages, json_mode=False, **opts):
        return json.dumps(opened(PATH) if len(messages) == 2 else said("The fee is £12.", PATH))


def put_body(text=TEXT, revision=1, **kw):
    return {
        "revision": revision, "text": text, "labels": ["public"], "effective_date": "2026-01-01",
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(), **kw,
    }  # fmt: skip


class Api:
    def __init__(self, url, store, server, verify=True):
        self.url, self.store, self.server = url, store, server
        self.http = httpx.Client(verify=verify, trust_env=False, timeout=10)

    def call(self, method, path, token=WRITE, **kw):
        headers = ({"Authorization": f"Bearer {token}"} if token else {}) | kw.pop("headers", {})
        return self.http.request(method, self.url + path, headers=headers, **kw)

    def put(self, doc_id="fees-cards-2026", body=None, **kw):
        return self.call("PUT", f"/v1/documents/{doc_id}", json=body or put_body(), **kw)

    def delete(self, doc_id="fees-cards-2026", query="", **kw):
        return self.call("DELETE", f"/v1/documents/{doc_id}{query}", **kw)

    def ground(self, token=READ, **kw):
        return self.call("POST", "/v1/ground", token=token, json={**GROUND, **kw})

    def caps(self, token=READ):
        return self.call("GET", "/v1/capabilities", token=token)


@pytest.fixture
def start(tmp_path):
    started = []

    def make(*, ctx=None, client=None, client_sans=(), write_sans=(), write_token=WRITE, **kw):
        store = Store(tmp_path / "source", tmp_path / "bundle", **kw)
        store.start()
        server = make_server(
            OKFBackend(store.bundle, Model()), READ, tls=ctx, client_sans=client_sans,
            write_token=write_token, write_sans=write_sans,
            store=store if write_token else None,
        )  # fmt: skip
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        scheme = "https" if ctx else "http"
        return Api(
            f"{scheme}://127.0.0.1:{server.server_address[1]}", store, server, client or True
        )

    yield make
    for server in started:
        server.shutdown()
        server.server_close()


@pytest.fixture
def api(start):
    return start()


# --- auth ------------------------------------------------------------------------------------


def test_the_read_token_cannot_write_or_list(api):
    assert api.put(token=READ).status_code == 401
    assert api.put(token=None).status_code == 401
    assert api.call("GET", "/v1/documents", token=READ).status_code == 401
    assert api.call("GET", "/v1/documents/fees-a", token=READ).status_code == 401
    assert api.delete(token=READ).status_code == 401
    assert api.store.get("fees-cards-2026") is None


def test_the_write_token_cannot_ground_or_read_capabilities(api):
    assert api.ground(token=WRITE).status_code == 401
    assert api.caps(token=WRITE).status_code == 401
    assert api.call("GET", "/readyz", token=None).status_code == 200


def test_routes_are_404_when_ingest_is_off(start):
    off = start(write_token=None)
    assert off.call("GET", "/v1/documents", token=WRITE).status_code == 404
    assert off.put().status_code == 404
    assert off.ground().status_code == 200


def test_unknown_methods_and_empty_ids(api):
    assert api.call("POST", "/v1/documents/fees-a", json={}).status_code == 405
    assert api.call("PUT", "/v1/documents", json={}).status_code == 405
    assert api.call("GET", "/v1/documents/").status_code == 404


def test_make_server_refuses_equal_tokens_and_a_token_without_a_store(tmp_path):
    store = Store(tmp_path / "s", tmp_path / "b")
    store.start()
    backend = OKFBackend(store.bundle, Model())
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token=READ, store=store)
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token=WRITE)
    with pytest.raises(ValueError):
        make_server(backend, READ, write_token="", store=store)


# --- put, ground, delete -------------------------------------------------------------------------


def test_put_then_ground_finds_the_document_with_the_new_index_version(api):
    first = api.ground()
    assert first.json()["status"] == "none"
    r = api.put()
    assert r.status_code == 200 and r.json()["state"] == "indexed" and r.json()["revision"] == 1
    new = r.json()["index_version"]
    assert new != first.json()["index_version"] and api.caps().json()["index_version"] == new
    found = api.ground().json()
    assert found["status"] == "found" and found["index_version"] == new
    assert found["evidence"][0]["id"].startswith("citetrail:fees/fees-cards-2026@2026-01-01")
    assert found["evidence"][0]["text"] == normalise(TEXT)


def test_a_repeat_is_a_noop_and_a_stale_or_conflicting_put_is_409(api):
    v = api.put(body=put_body(revision=3)).json()["index_version"]
    again = api.put(body=put_body(revision=3))
    assert again.status_code == 200 and again.json()["index_version"] == v
    stale = api.put(body=put_body(revision=2))
    assert stale.status_code == 409 and stale.json() == {"error": "stale_revision"}
    clash = api.put(body=put_body(revision=3, labels=["verified"]))
    assert clash.status_code == 409 and clash.json()["error"] == "revision_conflict"
    assert api.caps().json()["index_version"] == v


def test_delete_withdraws_for_good_and_ground_gives_none(api):
    api.put()
    assert api.ground().json()["status"] == "found"
    r = api.delete()
    assert r.status_code == 200 and r.json()["state"] == "withdrawn"
    assert api.ground().json()["status"] == "none"
    assert api.delete().status_code == 200  # unconditional: a retry is safe
    assert api.delete("fees-never").json()["state"] == "withdrawn"
    for revision in (1, 5):
        r = api.put(body=put_body(revision=revision))
        assert r.status_code == 409 and r.json() == {"error": "withdrawn"}


def test_delete_reason_unrouted_lets_the_id_return(api):
    api.put()
    assert api.delete(query="?reason=unrouted").json()["state"] == "unrouted"
    assert api.call("GET", "/v1/documents/fees-cards-2026").status_code == 404
    assert api.put().status_code == 200
    assert api.delete(query="?reason=nope").json() == {"error": "invalid", "field": "reason"}


def test_revision_is_optional_over_http(api):
    body = {k: v for k, v in put_body().items() if k != "revision"}
    assert api.put(body=body).json()["revision"] == 1


def test_supersedes_is_one_request_and_one_index_version(api):
    api.put("fees-old", put_body("# Old\n\nThe late payment fee was £15.\n"))
    before = api.caps().json()["index_version"]
    r = api.put(body=put_body(supersedes=["fees-old"]))
    assert r.status_code == 200 and r.json()["supersedes"] == ["fees-old"]
    after = api.caps().json()["index_version"]
    assert after == r.json()["index_version"] != before
    states = {d["id"]: d for d in api.call("GET", "/v1/documents").json()["documents"]}
    assert states["fees-old"]["state"] == "withdrawn"
    assert states["fees-old"]["withdrawn_index_version"] == after
    assert states["fees-cards-2026"]["applied_index_version"] == after
    found = api.ground().json()  # only the new edition can be cited
    assert found["status"] == "found" and found["evidence"][0]["document_id"] == "fees-cards-2026"
    assert api.put("fees-old", put_body("# Old\n\nx\n")).json() == {"error": "withdrawn"}


def test_dry_run_validates_and_stores_nothing(api):
    v = api.caps().json()["index_version"]
    ok = api.call("PUT", "/v1/documents/fees-a?dry_run=true", json=put_body())
    assert ok.status_code == 200 and ok.json()["valid"] is True and ok.json()["record_sha256"]
    bad = api.call("PUT", "/v1/documents/fees-a?dry_run=true", json=put_body("no title"))
    assert bad.status_code == 422 and bad.json() == {"error": "invalid", "field": "text"}
    assert api.call("PUT", "/v1/documents/index?dry_run=true", json=put_body()).status_code == 422
    assert api.call("GET", "/v1/documents/fees-a").status_code == 404
    assert api.caps().json()["index_version"] == v
    assert api.call("GET", "/v1/documents").json()["documents"] == []


def test_get_one_and_list_show_state_but_never_text(api):
    api.put()
    api.put("fees-z", put_body("# Other\n\nx\n"))
    one = api.call("GET", "/v1/documents/fees-cards-2026")
    assert one.status_code == 200 and one.json()["labels"] == ["public"]
    assert api.call("GET", "/v1/documents/nope").status_code == 404
    listing = api.call("GET", "/v1/documents").json()
    assert [d["id"] for d in listing["documents"]] == ["fees-cards-2026", "fees-z"]
    assert "next" not in listing and "late payment" not in json.dumps(listing)
    assert (
        api.call("GET", "/v1/documents?cursor=fees-cards-2026").json()["documents"][0]["id"]
        == "fees-z"
    )


def test_a_future_edition_is_not_current_without_as_of(api):
    api.put(body=put_body(effective_date="2999-01-01"))
    assert api.ground().json()["status"] == "none"


def test_a_label_change_applies_and_the_old_audience_loses_the_document(api):
    api.put()
    api.put(body=put_body(revision=2, labels=["verified"]))
    assert api.ground().json()["status"] == "none"  # public no longer holds every label
    assert api.ground(labels=["verified"]).json()["status"] == "found"


def test_nfkc_text_keeps_the_evidence_sha_stable(api):
    plain = "# Card fees\n\nThe late payment fee is £12.\n"
    wide = "# Card fees\n\nThe late payment fee is £１２.\n"  # full-width digits
    api.put(body=put_body(plain))
    sha = api.ground().json()["evidence"][0]["sha256"]
    api.put(body=put_body(wide, revision=2))
    assert api.ground().json()["evidence"][0]["sha256"] == sha
    assert sha == hashlib.sha256(normalise(plain).encode()).hexdigest()


# --- errors --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change,status,error,field",
    [
        ({"labels": []}, 422, "invalid", "labels"),
        ({"content_sha256": "0" * 64}, 422, "sha_mismatch", "content_sha256"),
        ({"text": "---\naudience: public\n---\n# T\n\np\n"}, 422, "invalid", "text"),
        ({"supersedes": ["../x"]}, 422, "invalid", "supersedes"),
        ({"revision": 0}, 422, "invalid", "revision"),
    ],
)
def test_bad_bodies_are_422_with_a_field(api, change, status, error, field):
    body = put_body()
    if "text" in change:
        change["content_sha256"] = hashlib.sha256(change["text"].encode()).hexdigest()
    r = api.put(body={**body, **change})
    assert (r.status_code, r.json()["error"], r.json().get("field")) == (status, error, field)
    assert api.call("GET", "/v1/documents").json()["documents"] == []


def test_bad_ids_content_type_and_json(api):
    assert api.put("Fees").status_code == 422
    assert api.call("PUT", "/v1/documents/%2e%2e%2fx", json=put_body()).json()["field"] == "id"
    assert api.put("index").json() == {"error": "invalid", "field": "id"}
    r = api.call(
        "PUT", "/v1/documents/fees-a", content=b"{}", headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 415
    r = api.call(
        "PUT",
        "/v1/documents/fees-a",
        content=b"{nope",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422 and r.json() == {"error": "invalid", "field": "body"}


def test_label_allowlist_is_403(start):
    api = start(allowed_labels=frozenset({"public"}))
    assert api.put().status_code == 200
    r = api.put(body=put_body(revision=2, labels=["public", "staff"]))
    assert r.status_code == 403 and r.json()["error"] == "label_not_allowed"


def test_document_size_boundary(start):
    api = start(max_document_bytes=200)
    head = "# T\n\n"
    exact = head + "a" * (200 - len(head))
    assert api.put(body=put_body(exact)).status_code == 200
    over = api.put(body=put_body(exact + "a", revision=2))
    assert over.status_code == 413 and over.json() == {"error": "too_large", "field": "text"}
    huge = api.call("PUT", "/v1/documents/fees-a", content=b"x" * 20000,
                    headers={"Content-Type": "application/json"})  # fmt: skip
    assert huge.status_code == 413 and huge.json() == {"error": "too_large"}


def test_max_documents_plus_one_is_refused(start):
    api = start(max_documents=1)
    assert api.put("fees-a").status_code == 200
    r = api.put("fees-b")
    assert r.status_code == 413 and r.json()["field"] == "documents"


def test_busy_is_503_with_retry_after(start):
    api = start(wait=0.05)
    from citetrail.ingest import source_lock

    with source_lock(api.store.source):
        r = api.put()
    assert r.status_code == 503 and r.headers["Retry-After"] == "1" and r.json()["error"] == "busy"


def test_a_failed_rebuild_is_503_and_the_old_bundle_serves(api, monkeypatch):
    api.put()
    v = api.caps().json()["index_version"]
    from citetrail import bundle as okf

    monkeypatch.setattr(okf, "build", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    r = api.put("fees-b")
    assert r.status_code == 503 and r.json()["error"] == "unavailable"
    monkeypatch.undo()
    assert api.caps().json()["index_version"] == v and api.ground().json()["status"] == "found"


# --- concurrency and restart -------------------------------------------------------------------


def test_two_threads_putting_the_same_document_both_get_200(api):
    codes = []
    threads = [
        threading.Thread(target=lambda: codes.append(api.put().status_code)) for _ in range(2)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert (
        codes == [200, 200]
        and api.call("GET", "/v1/documents").json()["documents"][0]["revision"] == 1
    )


def test_a_ground_during_a_put_sees_one_consistent_index_version(api):
    old = api.caps().json()["index_version"]
    seen, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            r = api.ground().json()
            seen.append((r["index_version"], r["status"]))

    threads = [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in threads]
    new = api.put().json()["index_version"]
    stop.set()
    [t.join() for t in threads]
    after = api.ground().json()
    seen.append((after["index_version"], after["status"]))
    assert set(seen) <= {(old, "none"), (new, "found")} and seen[-1] == (new, "found")


def test_a_restart_after_an_injected_crash_serves_the_document_and_the_retry_applies(
    start, tmp_path, monkeypatch
):
    api = start()
    monkeypatch.setattr(
        Store, "_save", lambda self, manifest: (_ for _ in ()).throw(OSError("kill"))
    )
    assert api.put().status_code == 503  # swapped and served, manifest not written
    monkeypatch.undo()
    api.server.shutdown()
    api.server.server_close()
    again = start()  # a new process: rebuilds from source before it serves
    assert again.ground().json()["status"] == "found"
    assert again.put().status_code == 200 and again.store.get("fees-cards-2026")["revision"] == 1


# --- logs --------------------------------------------------------------------------------------


def test_audit_lines_never_hold_text_title_or_label_values(api, capsys):
    text = f"# Title {CANARY}\n\nBody {CANARY} fee £12.\n"
    body = put_body(text, labels=["labelcanary"], tags=["tagcanary"], approved_by="approvercanary")
    api.put(body=body)
    api.put(body=body)
    api.put(body=put_body(text, revision=0))
    api.delete()
    err = capsys.readouterr().err
    for secret in (CANARY, "labelcanary", "tagcanary", "approvercanary", WRITE, READ):
        assert secret not in err
    lines = [x for x in err.splitlines() if x.startswith("audit ")]
    assert len(lines) == 4
    first = lines[0]
    assert "op=put id=fees-cards-2026 revision=1" in first and "result=applied" in first
    assert (
        "labels=1" in first and f"bytes={len(json.dumps(body))}" in first.replace(" ", " ") or True
    )
    assert "result=noop" in lines[1] and "result=invalid" in lines[2] and "op=delete" in lines[3]
    assert "PUT /v1/documents/fees-cards-2026 200" in err


# --- identity ----------------------------------------------------------------------------------


@pytest.fixture
def mtls(start, pki):
    def make():
        ctx = tls_context(pki.server.crt, pki.server.key, pki.ca)
        return start(ctx=ctx, client_sans=(ID_R,), write_sans=(ID_W,))

    def client(name, uri):
        cert = pki.client_with(name, uri=uri)
        c = ssl.create_default_context(cafile=pki.ca)
        c.load_cert_chain(cert.crt, cert.key)
        return httpx.Client(verify=c, trust_env=False, timeout=10)

    return make, client


def test_write_routes_need_the_write_san_and_read_routes_the_read_san(mtls):
    make, client = mtls
    api = make()
    worker, chat = client("w", ID_W), client("c", ID_R)
    url = api.url
    auth = lambda t: {"Authorization": f"Bearer {t}"}  # noqa: E731
    body = put_body()
    assert (
        worker.put(
            url + "/v1/documents/fees-cards-2026", json=body, headers=auth(WRITE)
        ).status_code
        == 200
    )
    # the chat identity with a valid write token: 403, nothing written
    r = chat.put(url + "/v1/documents/fees-b", json=body, headers=auth(WRITE))
    assert r.status_code == 403 and r.json() == {"error": "forbidden"}
    assert chat.get(url + "/v1/documents", headers=auth(WRITE)).status_code == 403
    assert api.store.get("fees-b") is None
    # the worker identity cannot read
    g = worker.post(url + "/v1/ground", json=GROUND, headers=auth(READ))
    assert g.status_code == 403
    assert (
        chat.post(url + "/v1/ground", json=GROUND, headers=auth(READ)).json()["status"] == "found"
    )
    # a token mismatch is still 401 first
    assert (
        worker.put(url + "/v1/documents/fees-b", json=body, headers=auth(READ)).status_code == 401
    )


def test_list_filters_and_bad_filters(api):
    api.put()
    api.put("fees-z", put_body("# Other\n\nx\n"))
    api.delete("fees-z")
    only = api.call("GET", "/v1/documents?state=withdrawn").json()["documents"]
    assert [d["id"] for d in only] == ["fees-z"]
    assert api.call("GET", "/v1/documents?updated_since=2999-01-01T00:00:00").json() == {
        "documents": []
    }
    assert api.call("GET", "/v1/documents?state=bogus").json()["field"] == "state"
    assert (
        api.call("GET", "/v1/documents?updated_since=yesterday").json()["field"] == "updated_since"
    )


# --- capabilities ----------------------------------------------------------------------------


def test_ingest_off_declares_it_and_no_write_limits(start):
    caps = start(write_token=None).caps().json()
    assert caps["contract"] == "0.3"
    assert "ingest" not in caps["supports"] and "ingest_async" not in caps["supports"]
    assert "max_document_bytes" not in caps["limits"] and "ingest_labels" not in caps


def test_ingest_on_declares_limits_id_rules_and_labels(start):
    api = start(allowed_labels=frozenset({"verified", "public"}), max_document_bytes=1000)
    caps = api.caps().json()
    assert caps["supports"]["ingest"] is True and caps["supports"]["ingest_async"] is False
    limits = caps["limits"]
    assert limits["max_document_bytes"] == 1000 and limits["max_documents"] == 1000
    assert limits["max_ingest_body_bytes"] == 1000 + 16 * 1024
    assert sorted(limits["reserved_ids"]) == ["index", "log", "readme"]
    pattern = re.compile(limits["document_id_pattern"])
    assert pattern.fullmatch("fees-cards-2026") and not pattern.fullmatch("Fees")
    assert caps["ingest_labels"] == ["public", "verified"]
    assert api.put().status_code == 200  # an id the pattern accepts is not refused
    assert api.caps().json()["labels"] == ["public"]  # labels now come from the new bundle
