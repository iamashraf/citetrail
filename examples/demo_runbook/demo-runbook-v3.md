---
id: demo-runbook-v3
effective_date: 2026-01-01
labels: public
supersedes: demo-runbook-v2
keep_superseded: true
---
# Queue worker runbook (edition 3)

## Restart procedure

Drain the queue worker, then restart it after 120 seconds. Run `qctl drain worker` and then `qctl restart worker --wait`.

## Limits

A queue holds at most 5000 jobs.
