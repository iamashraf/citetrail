# Demo runbook corpus

A neutral corpus for trying citetrail ingest. One runbook in three editions (`demo-runbook-v1` to `v3`), each superseding the last under `supersedes_mode: retain`. The restart wait and the queue limit change between editions. A fourth file, `demo-erasure-case`, is a placeholder note to purge.

## Load it

Start `citetrail serve` with `CITETRAIL_WRITE_TOKEN` set, then:

```bash
python examples/demo_runbook/load.py http://127.0.0.1:PORT "$CITETRAIL_WRITE_TOKEN"
```

Each file is `PUT /v1/documents/{id}` with the text, labels, `effective_date` and, for v2 and v3, `supersedes` plus `keep_superseded: true`. v3 is current. v1 and v2 answer only to `as_of` or `include_superseded`.

## Purge the case

Withdraw first: only a withdrawn or superseded document may be purged. Then purge with `CITETRAIL_PURGE_TOKEN` (see [operations](../../docs/operations.md#purge-contract-v04-rev-8)).

```bash
curl -X DELETE -H "Authorization: Bearer $CITETRAIL_WRITE_TOKEN" $BASE/v1/documents/demo-erasure-case
curl -X POST -H "Authorization: Bearer $CITETRAIL_PURGE_TOKEN" -H "Content-Type: application/json" \
  -d '{"purge_request_id":"pr-demo-0001","expected_record_sha256":"'$(printf '0%.0s' {1..64})'","reason":"erasure","audit_id":"aud-demo","approved_by":"demo-approver"}' \
  $BASE/v1/documents/demo-erasure-case/purge
```

After the purge, GET returns 410 and a new PUT of the same id returns 409.
