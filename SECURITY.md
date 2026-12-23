# Security policy

## Report a vulnerability

Report privately through GitHub security advisories: open the Security tab of this repository and choose "Report a vulnerability". Do not open a public issue.

Include the version or commit, the steps to reproduce, and the effect you saw.

## In scope

- Label escalation: a caller reading a document its labels do not cover.
- Bypass of mutual TLS, the bearer tokens or the client identity check.
- Evidence that is not word for word from an approved document.
- Query, token or document text in logs.

## Out of scope

- The fictional sample corpus content.
- Rewording or non-English prompt injections that the input rails miss. This is a documented limit (`evals/README.md`).
- Findings that need `--insecure-localhost`, which is for development only.

## No secrets in issues

Do not paste tokens, keys, certificates or real customer text into issues or advisories. Redact them first.
