# AGENTS.md

Instructions for AI coding agents working on OR Studio. Read [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

## Project in one line

A Python 3 Operations Research toolkit: 22 solvers (`ors/solvers/`), a threaded job engine (`ors/jobs.py`),
an LLM agent that formulates problems (`ors/agent.py`) over pluggable vendor adapters (`ors/llm/`), and two
front ends: Streamlit (`app.py`) and the CLI (`cli.py`).

## Setup and commands

```bash
python -m venv .ors                     # the repo's venv is .ors/ (git-ignored)
.ors/Scripts/activate                   # Windows; on Unix: source .ors/bin/activate
pip install -e ".[dev]"                 # or: pip install -r requirements.txt

pytest -q                               # 160 tests with mealpy (111 without), fully offline
ruff check .                            # lint (config in pyproject.toml)
OR_NATIVE=off pytest -q                 # same suite on the pure-Python solver paths
cd native && maturin develop --release  # rebuild the Rust kernels after editing native/src
streamlit run app.py                    # UI
python cli.py solvers                   # list algorithms
python cli.py example <solver>          # print example input
python cli.py run <solver> input.json   # solve with live progress
```

Run `pytest -q` before you say a change is finished. Tests must stay offline: use `MockAdapter` or mock
`httpx`, and never call a real LLM API.

## Rules

- **Layering.** Solvers must not import from `ors.llm`, `ors.agent`, `streamlit` or `app`. The agent must not
  import Streamlit. UI code goes only in `app.py`.
- **Adding a solver.** Subclass `Solver`, decorate it with `@register`, and fill in every metadata field. `input_doc`
  and `example` are sent to the LLM, so keep them exact and consistent with `validate`. `validate` raises
  `ValueError` with a message precise enough for an LLM to fix its input (the agent's repair loop sends it back
  verbatim). Return a `SolverResult`. Add a test with a known optimum.
- **Progress and cancellation.** Long loops must call `progress.check()` regularly. Use `progress.metric(...)`
  (with `throttle=` in tight loops) for anything worth charting. Clamp nothing yourself: `Progress.update`
  already clamps to 0–100.
- **Serialisation.** Results and job state go through `_clean`. Don't put raw numpy arrays, sets or custom
  objects in `solution`/`details` that `_clean` can't handle.
- **LLM output is untrusted.** Never `eval`/`exec` model text. Compile math strings with
  `ors.solvers.expr.compile_expr`, and extend its whitelist only with pure, side-effect-free math functions.
- **Prompts** live in `ors/agent.py`. When a prompt changes the JSON shape it returns, update `Formulation`, the
  `formulate` field copy, and `render_formulation` in `app.py` together.
- **New LLM provider.** Add an adapter in `ors/llm/adapters.py` (reuse `_post_with_retry`), register a builder with
  `@register_provider` in `factory.py`, then update `PROVIDER_FIELDS` and `DEFAULT_MODELS` in `app.py`,
  `.env.example`, and the README table.
- **Language.** Prompts tell the LLM to answer in the user's language (often French). Keep code, identifiers and
  docs in English.
- **Rust kernels** (`native/src/lib.rs`) must keep a Python fallback with the same result shape, release the GIL
  for compute (`py.allow_threads`) and call the Python `check`/progress callbacks between chunks. Add a test
  comparing both engines (`needs_rust` marker) and run the suite with `OR_NATIVE=off` too.
- **mealpy** is optional: import it only inside `ors/solvers/metaheuristic.py` (lazily), and keep the solver
  unregistered when it is missing. Permutation objectives are fixed numpy code, never model text.
- **GPU code** goes through `ors.compute` (`backend_for`, `xp`). Never import `cupy` directly in a solver; CPU
  must always work.

## Do not

- Commit `.env`, `.ors/`, `runs/` or `__pycache__/` (all git-ignored).
- Print or log API keys. Settings values entered in the UI must stay in `st.session_state` only.
- Change the `Job` dataclass fields without keeping `_load_history` able to read existing `runs/*.json`.
- Add heavy dependencies without need. The stack is numpy, scipy (HiGHS, SLSQP), pandas, httpx, streamlit and
  python-dotenv.

## Style

- `from __future__ import annotations`, type hints, dataclasses, a module docstring at the top of each file.
- Keep functions small and comments rare. Follow the existing compact style and the 120-column line width.
