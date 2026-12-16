# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.
Instead, report them privately via GitHub Security Advisories on
[chetanyamalhotra-jpg/medjudge-s1](https://github.com/chetanyamalhotra-jpg/medjudge-s1/security/advisories/new).

## Scope & Threat Model

- **BYOK Secrets:** API keys for Tier 2/3 LLM judges must only be supplied via environment variables or local `.env` files (never committed).
- **Local-First Execution:** Tier 0 verifiers and Tier 1 ONNX inference run offline on CPU without network calls.
