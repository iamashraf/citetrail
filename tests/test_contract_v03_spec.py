"""The v0.3 contract file: the write path, encoded in the spec and in the conformance cases.

Also checks that the spec and the running provider agree (limits, states, error codes).
"""

import re
from pathlib import Path

import pytest
import yaml

from citetrail.ingest import PAGE, REASONS
from citetrail.ingest_record import MAX_LABELS, MAX_SUPERSEDES

HERE = Path(__file__).parent
SPEC = yaml.safe_load((HERE / "contract-v0.3.openapi.yaml").read_text())
V02 = yaml.safe_load((HERE / "contract-v0.2.openapi.yaml").read_text())
CASES = (HERE / "conformance" / "CASES.md").read_text()
SCHEMAS = SPEC["components"]["schemas"]
RULES = ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8"]


@pytest.mark.parametrize("rule", RULES)
def test_every_write_rule_is_in_the_spec_and_has_a_conformance_row(rule):
    assert rule in SPEC["x-rules"]
    assert re.search(rf"^\| {rule} \|", CASES, re.M)


def test_the_v02_rules_and_read_paths_are_kept():
    assert set(V02["x-rules"]) <= set(SPEC["x-rules"])
    for path in ("/v1/ground", "/v1/capabilities"):
        assert SPEC["paths"][path] == V02["paths"][path]
    assert SCHEMAS["GroundRequest"] == V02["components"]["schemas"]["GroundRequest"]
    assert SCHEMAS["Evidence"] == V02["components"]["schemas"]["Evidence"]
    assert SPEC["info"]["version"] == "0.3-draft"
    assert set(SPEC["x-changelog"]) == {"0.3-draft", "0.2-draft", "0.1.0-draft"}


def test_the_document_routes_and_methods():
    one, many = SPEC["paths"]["/v1/documents/{id}"], SPEC["paths"]["/v1/documents"]
    assert {"put", "delete", "get"} <= set(one) and "get" in many
    pattern = one["parameters"][0]["schema"]["pattern"]
    assert re.fullmatch(pattern, "fees-cards-2026") and not re.fullmatch(pattern, "Fees")
    for op in (*(one[m] for m in ("put", "delete", "get")), many["get"]):
        assert op["security"] == [{"writeBearer": []}, {"writeMtls": []}]
    assert {"200", "202", "409", "413", "422", "503"} <= set(one["put"]["responses"])
    for status in ("429", "503"):
        assert one["put"]["responses"][status]["$ref"].endswith("ErrorRetry")
    assert not [p for p in one["delete"]["parameters"] if p["name"] == "revision"]


def test_b1_i2_put_body_revision_optional_and_the_hashed_fields():
    put = SCHEMAS["DocumentPut"]
    assert "revision" not in put["required"] and put["properties"]["revision"]["default"] == 1
    assert set(put["required"]) == {"text", "labels", "effective_date", "content_sha256"}
    assert put.get("additionalProperties") is not False
    assert put["properties"]["labels"]["minItems"] == 1
    assert put["properties"]["labels"]["maxItems"] == MAX_LABELS
    assert put["properties"]["supersedes"]["maxItems"] == MAX_SUPERSEDES
    assert "superseded_by" not in put["properties"]


def test_the_states_and_reasons_match_the_provider():
    state = SCHEMAS["DocumentState"]["properties"]
    assert set(state["state"]["enum"]) >= {"indexed", "withdrawn", "pending", "failed", "unrouted"}
    reasons = SPEC["paths"]["/v1/documents/{id}"]["delete"]["parameters"][0]["schema"]["enum"]
    assert tuple(reasons) == REASONS
    for key in ("content_sha256", "record_sha256", "labels", "supersedes", "applied_index_version",
                "withdrawn_index_version", "tags", "error", "poll_after_ms"):  # fmt: skip
        assert key in state
    assert PAGE == 100


def test_capabilities_declare_the_ingest_surface():
    caps = SCHEMAS["Capabilities"]["properties"]
    assert {"ingest", "ingest_async"} <= set(caps["supports"]["properties"])
    assert {"max_document_bytes", "max_documents", "max_ingest_body_bytes",
            "document_id_pattern", "reserved_ids"} <= set(caps["limits"]["properties"])  # fmt: skip
    assert "ingest_labels" in caps
    assert "opaque" in caps["index_version"]["description"].lower()
    assert re.fullmatch(caps["contract"]["pattern"], "0.3")


def test_write_security_schemes_are_separate_from_the_read_ones():
    schemes = SPEC["components"]["securitySchemes"]
    assert {"bearer", "mtls", "writeBearer", "writeMtls"} <= set(schemes)
    assert SPEC["security"] == [{"bearer": []}, {"mtls": []}]


def test_the_error_vocabulary_names_the_write_codes():
    text = SCHEMAS["Error"]["properties"]["error"]["description"]
    for code in ("stale_revision", "revision_conflict", "withdrawn", "sha_mismatch", "busy",
                 "label_not_allowed", "forbidden"):  # fmt: skip
        assert code in text


def test_write_4xx_stay_outside_the_read_breaker_and_the_vector_is_published():
    assert "never counts as a read breaker failure" in SPEC["x-rules"]["I1"]
    assert "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb" in CASES
