# Security Policy

## Supported versions

Security fixes go into the latest release on the `main` branch.

## Reporting a vulnerability

**Please don't report security problems in public issues.**

Use GitHub's private vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**. Include:

- what the problem is and where it is (file, function, solver or provider),
- the steps or input needed to reproduce it,
- the impact you expect (for example code execution, key leakage, denial of service).

We aim to confirm the report within 5 working days and to agree a fix and disclosure date with you.

## Areas we care about most

- **LLM output reaching code execution.** Math strings from the model must go through the AST whitelist in
  `ors/solvers/expr.py`. Any way to escape it is a vulnerability.
- **API key exposure.** Keys come from `.env` or the Settings page and must never be logged, printed, persisted
  in `runs/*.json`, or sent anywhere except the provider they belong to.
- **Resource exhaustion** from crafted solver input that bypasses `validate` limits.
