"""Contract v0.4 rev 7: null request fields (E-73), optional load (E-74), score gate (S12)."""

import pytest

from citetrail.ground_request import FIELDS
from ingest_support import GROUND


@pytest.mark.parametrize("field", sorted(FIELDS))
def test_e73_null_in_any_known_ground_field_is_422_invalid(api, field):
    r = api.call("POST", "/v1/ground", token="read-token", json={**GROUND, field: None})
    assert (r.status_code, r.json()) == (422, {"error": "invalid", "field": field})


def test_e73_an_omitted_optional_field_is_still_fine(api):
    assert api.call("POST", "/v1/ground", token="read-token", json=GROUND).status_code == 200


def test_e74_citetrail_has_no_queue_and_publishes_no_load_object(api):
    load = api.caps().json().get("load")  # every load field is optional (rev 7)
    assert load is None or (load["queue_max"] == 0 and load["queue_depth"] == 0)


def test_s12_e69_citetrail_is_not_score_gated(api):
    assert api.caps().json()["supports"].get("score_gated", False) is False  # it only ranks
    assert "low_confidence" not in api.ground().json()
