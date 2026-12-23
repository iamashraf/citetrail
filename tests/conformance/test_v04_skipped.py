"""Cases that cannot run against citetrail, each with its reason (contract v0.4 rev 5, s. 11)."""

import pytest

SKIPPED = {
    "E-02": "citetrail always declares retain; E-02 needs a tombstone-only provider",
    "E-30": "async case: citetrail is synchronous (supports.ingest_async false)",
    "E-31": "async case: citetrail is synchronous (supports.ingest_async false)",
    "E-37": "async case: citetrail is synchronous (supports.ingest_async false)",
    "E-32": "host case: runs against host fakes, not a provider",
    "E-33": "host case: runs against host fakes, not a provider",
    "E-42": "host case: runs against host fakes, not a provider",
    "E-43": "host case: runs against host fakes, not a provider",
    "E-44": "host case: runs against host fakes, not a provider",
    "E-56": "host case: runs against host fakes, not a provider",
    "E-57": "host case: runs against host fakes, not a provider",
    "E-58": "host case: runs against host fakes, not a provider",
    "E-59": "host case: runs against host fakes, not a provider",
    "E-60": "host case: runs against host fakes, not a provider",
    "E-61": "host case: runs against host fakes, not a provider",
    "E-41": "optional: needs an operator switch for the mode; citetrail's mode is static (D12 met)",
    "E-67": "optional: needs an operator switch for the mode; citetrail's mode is static",
    "E-64": "optional: folder or corpus ids; every citetrail id is a flat stem",
    "E-47": "no admission queue, so S11 never triggers (the queue is the async build)",
    "E-55": "no admission queue, so S11 never triggers (the queue is the async build)",
    "E-68": "not score gated (score_gated absent); see test_v04_rev7",
    "E-70": "host case: runs against host fakes, not a provider",
    "E-72": "async case; citetrail has no pending revisions",
}


@pytest.mark.parametrize("case", sorted(SKIPPED))
def test_case(case):
    pytest.skip(f"{case}: {SKIPPED[case]}")
