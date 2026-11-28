## What does this change?

<!-- One or two sentences. Link the issue it fixes, e.g. "Fixes #12". -->

## How was it tested?

<!-- New or updated tests, and anything you checked by hand (CLI, Streamlit page). -->

## Checklist

- [ ] `pytest -q` and `OR_NATIVE=off pytest -q` pass
- [ ] `ruff check .` passes
- [ ] Tests stay offline (no real LLM calls)
- [ ] New solvers have a test against a known optimum, and `input_doc`/`example` match `validate`
- [ ] User-visible changes are listed under **Unreleased** in `CHANGELOG.md`
- [ ] No secrets, `.env`, `runs/` or build output committed
