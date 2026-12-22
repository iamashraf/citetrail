"""The v0.2 draft contract file: every rule is encoded, in the spec and in the conformance cases."""

import re
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).parent
SPEC = yaml.safe_load((HERE / "contract-v0.2.openapi.yaml").read_text())
CASES = (HERE / "conformance" / "CASES.md").read_text()
SCHEMAS = SPEC["components"]["schemas"]
RULES = ["B1", "B2", "B3", "B4", "B5", "S1", "S2", "S3", "S8", "S9", "S10"]
ID = re.compile(SCHEMAS["Evidence"]["properties"]["id"]["pattern"])
CONTRACT = re.compile(SCHEMAS["Capabilities"]["properties"]["contract"]["pattern"])


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_is_in_the_spec_and_has_a_conformance_row(rule):
    assert rule in SPEC["x-rules"]
    assert re.search(rf"^\| {rule} \|", CASES, re.M)


def test_b1_request_allows_unknown_fields_and_lists_narrowing_flags():
    assert SCHEMAS["GroundRequest"].get("additionalProperties") is not False
    assert {"as_of", "include_superseded", "tags"} <= set(
        SCHEMAS["Capabilities"]["properties"]["supports"]["properties"]
    )
    assert "422" in SPEC["paths"]["/v1/ground"]["post"]["responses"]


def test_b3_status_closed_reason_open_with_classes():
    reply = SCHEMAS["GroundResponse"]["properties"]
    assert reply["status"]["enum"] == ["found", "none"]
    assert "enum" not in reply["reason"]
    classes = reply["reason"]["x-reason-classes"]
    assert set(classes["transient"]) == {"deadline", "step_limit"}
    assert {"not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"} == set(
        classes["final"]
    )
    assert SCHEMAS["Capabilities"]["properties"]["provenance"]["enum"] == ["quotable", "ungrounded"]


@pytest.mark.parametrize(
    "good", ["citetrail:cards/fees@2026-01-01#s3", "a:x", "a" + "b" * 31 + ":x"]
)
def test_b4_id_pattern_accepts(good):
    assert ID.fullmatch(good)


@pytest.mark.parametrize(
    "bad",
    ["fees", "Citetrail:x", "1a:x", ":x", "a:", "a" + "b" * 32 + ":x", "a:" + "x" * 201, "a:b c"],
)
def test_b4_id_pattern_rejects(bad):
    assert not ID.fullmatch(bad)


def test_b4_id_boundary_200_chars():
    assert ID.fullmatch("a:" + "x" * 200)


@pytest.mark.parametrize(
    "good,ok",
    [
        ("0.2", True),
        ("1.0", True),
        ("10.12", True),
        ("0.2.0", False),
        ("0", False),
        ("v0.2", False),
        ("0.2-draft", False),
    ],
)
def test_b5_contract_pattern(good, ok):
    assert bool(CONTRACT.fullmatch(good)) is ok


def test_b5_one_axis():
    assert "/v1/ground" in SPEC["paths"]
    assert SPEC["info"]["version"] == "0.2-draft"


def test_s1_error_schema_and_statuses():
    err = SCHEMAS["Error"]
    assert err["required"] == ["error"]
    assert (
        err["properties"]["error"]["type"] == "string" and "enum" not in err["properties"]["error"]
    )
    assert {"field", "retry_after_ms"} <= set(err["properties"])
    listed = set(SPEC["paths"]["/v1/ground"]["post"]["responses"])
    assert {
        "400",
        "401",
        "403",
        "404",
        "413",
        "415",
        "422",
        "429",
        "500",
        "502",
        "503",
        "504",
    } <= listed
    for status in ("429", "503"):
        assert SPEC["paths"]["/v1/ground"]["post"]["responses"][status]["$ref"].endswith(
            "ErrorRetry"
        )
    assert "Retry-After" in SPEC["components"]["responses"]["ErrorRetry"]["headers"]


def test_s3_capabilities_required():
    assert {"index_version", "supports"} <= set(SCHEMAS["Capabilities"]["required"])


def test_s2_s9_limits_declared():
    assert {"max_items", "max_concurrency", "max_deadline_ms"} <= set(
        SCHEMAS["Capabilities"]["properties"]["limits"]["properties"]
    )


def test_s8_s10_optional_reply_fields_and_trace_headers():
    reply = SCHEMAS["GroundResponse"]
    assert "notes" in reply["properties"] and "notes" not in reply["required"]
    assert "request_id" in reply["properties"] and "request_id" in SCHEMAS["Error"]["properties"]
    assert {"traceparent", "tracestate"} <= set(SPEC["components"]["parameters"])


def test_security_schemes_bearer_and_mtls():
    schemes = SPEC["components"]["securitySchemes"]
    assert schemes["bearer"]["scheme"] == "bearer"
    assert schemes["mtls"]["type"] == "mutualTLS"
    assert SPEC["security"] == [{"bearer": []}, {"mtls": []}]


def test_changelog_has_both_versions():
    assert set(SPEC["x-changelog"]) == {"0.2-draft", "0.1.0-draft"}
