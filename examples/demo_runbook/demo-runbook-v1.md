---
id: demo-runbook-v1
effective_date: 2025-01-01
labels: public
---
# Queue worker runbook (edition 1)

## Restart procedure

Restart the queue worker after 30 seconds of idle time. Run `qctl restart worker`.

## Limits

A queue holds at most 500 jobs.
