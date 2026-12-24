---
id: demo-runbook-v2
effective_date: 2025-06-01
labels: public
supersedes: demo-runbook-v1
keep_superseded: true
---
# Queue worker runbook (edition 2)

## Restart procedure

Drain the queue worker, then restart it after 60 seconds. Run `qctl drain worker` and then `qctl restart worker`.

## Limits

A queue holds at most 1000 jobs.
