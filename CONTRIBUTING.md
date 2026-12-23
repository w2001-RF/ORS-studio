# Contributing to OR Studio

Thanks for your interest in OR Studio. Bug reports, new solvers, LLM providers, docs and translations are all
welcome. This guide explains how to get set up and what a pull request needs before it can be merged.

By taking part you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug.** Open an issue with the bug report form. Include the solver name, the input JSON (or the
  plain-language prompt) and the full error.
- **Suggest a feature or a new algorithm.** Open an issue first so we can agree on the scope before you write code.
- **Improve the docs.** Typos and clearer explanations can go straight to a pull request.
- **Pick up an issue.** Issues labelled `good first issue` are a good place to start. Comment on the issue so
  nobody else works on it at the same time.

Security problems must **not** go in public issues. See [SECURITY.md](SECURITY.md).

## Development setup

You need Python 3.10 or newer. The Rust toolchain is only needed if you work on `native/`.

```bash
git clone <your fork URL> or-studio && cd or-studio
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # only needed for the AI assistant; tests never use it
```

Check that everything works:

```bash
pytest -q                          # fully offline, a few seconds
OR_NATIVE=off pytest -q            # same suite on the pure-Python solver paths
ruff check .
```

Optional Rust kernels: `pip install maturin && cd native && maturin develop --release`.

## Making a change

1. Fork the repository and create a branch from `main`: `git checkout -b fix/queueing-mmck`.
2. Make your change, with tests (see below).
3. Run `pytest -q`, `OR_NATIVE=off pytest -q` and `ruff check .`. All three must pass.
4. Add a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
5. Open a pull request and fill in the template.

Keep pull requests focused: one bug fix or one feature per PR is much easier to review.

### Commit messages

Write the subject in the imperative mood and keep it under about 72 characters, for example
`Add M/M/c/K queueing model` or `Fix race when reading job metrics`. Use the body to explain *why* the change is
needed when it isn't obvious.

## Project rules

[ARCHITECTURE.md](ARCHITECTURE.md) explains the design and [AGENTS.md](AGENTS.md) lists the project rules. The
most important ones:

- **Layering.** Solvers must not import from `ors.llm`, `ors.agent`, `streamlit` or `app`. UI code goes only in
  `app.py`.
- **Tests stay offline.** Use `MockAdapter` or mock `httpx`. Never call a real LLM API from a test.
- **LLM output is untrusted.** Never `eval`/`exec` model text. Compile math strings with
  `ors.solvers.expr.compile_expr`.
- **No secrets.** Never commit `.env`, and never print or log API keys.
- **Dependencies.** The stack is numpy, scipy, pandas, httpx, streamlit and python-dotenv. Discuss any new
  runtime dependency in an issue first.
- **Style.** `from __future__ import annotations`, type hints, a module docstring in every file, a 120-column
  line width, and the existing compact style. Code, identifiers and docs are in English.

### Adding a solver

1. Subclass `Solver` in the right module under `ors/solvers/`, decorate it with `@register` and fill in every
   metadata field.
2. `input_doc` and `example` are sent to the LLM, so they must be exact and consistent with `validate`.
3. `validate` raises `ValueError` with a message precise enough for an LLM to fix its input.
4. Long loops call `progress.check()`. Use `progress.metric(...)` for anything worth charting.
5. Return a `SolverResult` whose `solution`/`details` contain only JSON-friendly values.
6. Add a test that checks the result against a known optimum computed another way (brute force, a closed-form
   formula or another solver). See `tests/test_devops_scenarios.py` for examples.

### Adding a property test

With a new solver, add a property to `tests/test_properties.py`: a Hypothesis strategy generates small instances, an
independent oracle (brute force with `itertools`, a closed form, or z3 as in `tests/test_symbolic.py`) gives the
optimum, and the test asserts the solver matches it within a tolerance and returns a feasible solution. Call the
solver through `solve_within` so an endless loop fails instead of hanging CI. Never weaken a property to make it pass.

### Adding an LLM provider

Add an adapter in `ors/llm/adapters.py` (reuse `_post_with_retry`), register a builder with `@register_provider`
in `ors/llm/factory.py`, then update `PROVIDER_FIELDS` and `DEFAULT_MODELS` in `app.py`, `.env.example` and the
provider table in the README.

### Rust kernels

Every kernel in `native/src/lib.rs` must keep a Python fallback with the same result shape, release the GIL for
compute and call the Python progress/cancel callbacks between chunks. Add a test comparing both engines.

## Review process

A maintainer will review your pull request, usually within a week. CI must be green before merge. We may ask for
changes; that's a normal part of the process. Once approved, a maintainer squash-merges the PR.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE), the same
license as the project.
