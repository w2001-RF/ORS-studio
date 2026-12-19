# OR Studio

**An open-source Operations Research toolkit with an AI modelling assistant.**
Describe an optimisation problem in plain language and OR Studio picks the algorithm, writes the mathematical
model, solves it with an exact or heuristic solver, and explains the result.

**Live app:** [ors-studio.streamlit.app](https://ors-studio.streamlit.app/), hosted on Streamlit Community Cloud.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ors-studio.streamlit.app/)
[![CI](https://github.com/w2001-RF/ORS-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/w2001-RF/ORS-studio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

---

## Contents

- [Why OR Studio](#why-or-studio)
- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage): web app, CLI, Python
- [Algorithm catalogue](#algorithm-catalogue)
- [Example problems](#example-problems)
- [Optional metaheuristics](#optional-metaheuristics-mealpy)
- [Optional acceleration](#optional-acceleration-rust-kernels-and-gpu)
- [Architecture](#architecture)
- [Development](#development)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)

## Why OR Studio

Real problems such as sizing a cloud cluster, planning a release or routing deliveries are usually written in
words, not equations. Turning them into a correct model is the hard part. OR Studio closes that gap:

1. **Picks the right algorithm** from 22 solvers (23 with the optional metaheuristics), explains why, and lists
   alternatives.
2. **Writes the model**: decision variables, objective, constraints, a full LaTeX formulation and its assumptions.
3. **Generates and validates the solver input.** If the solver rejects it, the error goes back to the LLM to fix
   (up to 2 rounds).
4. **Solves it in a background job** that you can watch live (progress, logs, convergence charts) and cancel.
5. **Explains the result** in business terms: binding constraints, shadow prices, critical path, sensitivity,
   caveats.

Prefer to skip the AI? Every solver also runs directly from JSON, in the web app or the CLI.

## Features

- **22 solvers** for LP/MIP, networks, combinatorial problems, scheduling, queueing, inventory, Markov
  chains, decision analysis, games and nonlinear optimisation. They are built on SciPy's HiGHS and SLSQP, with
  readable textbook implementations such as the two-phase simplex and branch & bound.
- **Any LLM provider**: Groq, Cloudflare Workers AI, OpenAI, Anthropic, Ollama (local) or any OpenAI-compatible
  server, with automatic fallback.
- **Answers in your language.** Ask in French, English or another language and get the explanation in it.
- **Live job engine**: thread pool, progress, logs, metrics, cancellation, and a run history saved to disk.
- **Safe by design.** Math written by the LLM is compiled through an AST whitelist and never `eval`'d.
- **Optional metaheuristics** from [mealpy](https://github.com/thieu1995/mealpy): TLBO, whale, grey wolf, particle
  swarm, L-SHADE and more, for black-box models and for sequencing problems such as m-machine flow shops, with a
  mode that compares several algorithms side by side.
- **Optional speed-ups**: Rust kernels (PyO3) for TSP and shortest paths, and a GPU for the genetic algorithm.
- **Fully offline test suite** of 160 tests, each checked against independently computed optima.

## Installation

You need **Python 3.10 or newer**.

```bash
git clone https://github.com/w2001-RF/ORS-studio.git
cd ORS-studio
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # add ".[dev]" for tests and lint
```

`pip install -r requirements.txt` also works if you don't want an editable install.

## Configuration

The solvers need no configuration. The AI assistant needs at least one LLM provider. Copy the example file and
fill in the keys you have:

```bash
cp .env.example .env
```

| Provider | `*_PROVIDER` value | Environment variables |
|---|---|---|
| Groq Cloud | `groq` | `GROQ_API_KEY`, `GROQ_MODEL` |
| Cloudflare Workers AI | `cloudflare` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_MODEL` |
| OpenAI | `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL`, optional `OPENAI_BASE_URL` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` |
| Ollama (local, no key) | `ollama` | `OLLAMA_HOST`, `OLLAMA_MODEL` |
| Any OpenAI-compatible server (vLLM, LM Studio, OpenRouter…) | `openai_compatible` | `COMPAT_BASE_URL`, `COMPAT_API_KEY`, `COMPAT_MODEL` |

OR Studio uses two **roles**, and each can use any provider:

| Role | Default | Used for |
|---|---|---|
| `MODELER_PROVIDER` | Cloudflare, `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | choosing the algorithm, writing equations and solver JSON |
| `ASSISTANT_PROVIDER` | Groq, `llama-3.3-70b-versatile` | chat and explaining results |

If the modeler is set to `cloudflare` but its keys are missing, it falls back to **Ollama** (when a local server
is running with `OLLAMA_MODEL` pulled), then to **Groq**. You can also switch providers on the **Settings**
page. Keys entered there stay in your browser session and are never written to disk.

Never commit your `.env` file. It is already in `.gitignore`.

## Usage

### Web app

```bash
streamlit run app.py
```

| Page | What it does |
|---|---|
| **Assistant** | Describe a problem in words. The AI formulates it, solves it and explains the result, and you can keep chatting about it. |
| **Workbench** | Pick any solver, edit its JSON input and run it without the AI. |
| **Monitor** | All jobs with live progress, logs, convergence charts and cancellation. |
| **Catalog** | Every algorithm with its input format and an example. |
| **Settings** | Admin console: LLM providers and a health check, live engine statistics and maintenance (cancel all, purge history), system resources, packages and masked configuration. |

#### Restricting Settings to administrators

With no access control configured (local development), Settings is open. As soon as `OR_ADMIN_EMAILS` is set,
the page locks and only signed-in users whose email is on that list can open it. Sign-in uses Streamlit's
OpenID Connect support (`st.login`); configure it in `.streamlit/secrets.toml` locally or in the Community Cloud
**Secrets** box. [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) has a full template.

- **GitHub accounts.** GitHub does not speak OpenID Connect, so route it through an OIDC broker. With Auth0 (free
  tier): create a *Regular Web Application*, enable only the **GitHub** social connection, add
  `https://<your-app>.streamlit.app/oauth2callback` (and `http://localhost:8501/oauth2callback`) to *Allowed
  Callback URLs*, then put its client ID, secret and `https://<tenant>.auth0.com/.well-known/openid-configuration`
  in an `[auth.github]` section.
- **Google or Microsoft accounts** work directly as `[auth.google]` / `[auth.microsoft]` sections.
- **Streamlit Community Cloud accounts.** Cloud's own viewer list (App settings → Sharing → private app) can
  only lock the *whole* app, not one page. Use it in addition to the above if the entire app should be private.

The other pages stay public and keep using the server's default LLM keys.

### Command line

```bash
python cli.py solvers                                   # list algorithms
python cli.py example transportation > t.json           # print an example input
python cli.py run transportation t.json                 # solve with live progress
python cli.py ask "A factory makes chairs and tables... maximise profit" --assistant groq --modeler cloudflare
```

After `pip install -e .` the same commands are available as `or-studio`, for example `or-studio solvers`.

### Python

Call a solver directly:

```python
from ors.solvers import Progress, get_solver

backlog = {"capacity": 40, "items": [
    {"name": "auth_sso", "value": 90, "weight": 13}, {"name": "search", "value": 70, "weight": 8},
    {"name": "perf_fix", "value": 60, "weight": 5}, {"name": "billing_v2", "value": 120, "weight": 21}]}
result = get_solver("knapsack").solve(backlog, Progress())
print(result.status, result.objective, result.solution)
# optimal 270.0 {'selected': {'auth_sso': 1, 'perf_fix': 1, 'billing_v2': 1}}
```

Or let the agent formulate the problem:

```python
from ors.agent import ORAgent
from ors.llm import llm_from_env

agent = ORAgent(modeler=llm_from_env("MODELER"), assistant=llm_from_env("ASSISTANT"))
formulation, job_id = agent.solve("Our API receives 120 req/s and each worker handles 25 req/s. "
                                  "How many workers keep the average wait under 50 ms?")
job = agent.jobs.wait(job_id)
print(agent.explain(job))
```

## Algorithm catalogue

All solvers live in [`ors/solvers/`](ors/solvers/).

| Category | Solvers |
|---|---|
| Linear / Integer Programming | `linear_programming` (HiGHS, shadow prices, reduced costs) · `simplex` (two-phase tableau, every pivot logged) · `integer_programming` (HiGHS MILP) · `branch_and_bound` (live incumbent/bound/gap) |
| Network | `shortest_path` (Dijkstra / Bellman-Ford) · `max_flow` (Edmonds-Karp + min cut) · `min_cost_flow` · `minimum_spanning_tree` (Kruskal) |
| Combinatorial | `knapsack` (DP, bounded) · `assignment` (Hungarian) · `transportation` (Vogel + optimum, duals) · `tsp` (Held-Karp exact ≤13 nodes; NN + 2-opt + simulated annealing) |
| Scheduling | `cpm_pert` (critical path, P(deadline)) · `flow_shop_johnson` · `single_machine_sequencing` (SPT/WSPT/EDD/Moore-Hodgson) |
| Stochastic | `queueing` (M/M/1, M/M/c, M/M/1/K, cost-optimal servers) · `inventory_eoq` (EOQ, backorders, discounts, safety stock) · `markov_chain` (steady state, absorbing) |
| Decision & Games | `decision_analysis` (maximax, maximin, Laplace, Hurwicz, regret, EMV, EVPI) · `zero_sum_game` (saddle point / mixed LP) |
| Nonlinear & Metaheuristics | `nonlinear_programming` (SLSQP multi-start) · `genetic_algorithm` (integer support, penalties) · `metaheuristic` (optional, see below: 10 mealpy algorithms; continuous, integer and binary models; TSP, m-machine flow shop, weighted tardiness and quadratic assignment; algorithm comparison) |

## Example problems

Paste any of these into the **Assistant** page:

- **Cloud costs:** "We need at least 64 vCPUs and 256 GB of RAM. m5.large has 2 vCPU and 8 GB for $0.096/h,
  r5.xlarge has 4 vCPU and 32 GB for $0.252/h, … What is the cheapest mix of at most 20 machines?"
- **Release planning:** "Design API takes 3/5/8 days (optimistic/likely/pessimistic), backend 5/8/14 after the
  API, … What is the critical path, and how likely are we to ship within 20 days?"
- **Autoscaling:** "Our API receives 120 req/s and each worker handles 25 req/s. How many workers keep the average
  wait under 50 ms?"
- **Production planning:** "A chair earns $40 and needs 2 h of carpentry and 1 h of painting; a table earns $70 and
  needs 3 h and 2 h. We have 120 h and 70 h per week. What should we make, and what is an extra hour worth?"
- **Scheduling with a metaheuristic:** "Seven jobs go through cutting, welding and painting with these times: … Find
  the order with the shortest makespan, and compare grey wolf, whale and particle swarm optimisation."
- **En français :** « Trois usines fournissent 200, 300 et 250 tonnes à quatre marchés… minimiser le coût de
  transport. »

[`tests/test_devops_scenarios.py`](tests/test_devops_scenarios.py) contains 25 complete software-engineering and
DevOps scenarios with verified answers.

## Optional metaheuristics (mealpy)

The `metaheuristic` solver runs algorithms from [mealpy](https://github.com/thieu1995/mealpy) (MIT). It appears in
the catalogue only when mealpy is installed. mealpy 3.0.3 pins `numpy<=1.26`, but it works with numpy 2, so install
it without its dependency pins:

```bash
pip install -e ".[metaheuristics]"
pip install --no-deps "mealpy==3.0.3"
```

`--no-deps` also skips mealpy's declared dependency opfunu (GPLv3), which only its docstring examples use.

| Feature | Details |
|---|---|
| Algorithms | `TLBO` (default, no tuning parameters), `WOA`, `GWO`, `PSO`, `LSHADE`, `SMA`, `HHO`, `ABC`, `EO`, `AEO` |
| Continuous models | Same input as `genetic_algorithm`: an objective string, bounded continuous / integer / binary variables, penalty constraints |
| Permutation models | `"mode"`: `tsp` (closed or open), `flow_shop` (any number of machines, minimises makespan), `weighted_tardiness`, `qap` |
| Local search | The best permutation is polished by an iterated local search (swap, 2-opt and insertion moves). Set `"local_search": false` to see the raw mealpy result; both values are reported. |
| Comparison | `"compare": ["TLBO", "WOA", "PSO"]` runs each algorithm with the same settings and returns a ranked table, with one convergence curve per algorithm in the Monitor |
| Controls | `epoch`, `pop_size`, `seed` (results are reproducible), `time_limit`; live progress and Cancel |

```bash
python cli.py example metaheuristic > m.json && python cli.py run metaheuristic m.json
```

## Optional acceleration: Rust kernels and GPU

Both are optional. Without them every solver runs in pure Python/NumPy and returns the same kind of result. The
sidebar shows what is active, and each result's `details` records which engine ran.

**Rust kernels** (`native/`, PyO3 + maturin) cover the TSP Held-Karp DP, the TSP 2-opt + simulated annealing
heuristic, and Dijkstra / Bellman-Ford. They release the GIL and call back into Python between chunks, so live
progress and **Cancel** keep working. You need a Rust toolchain, plus the MSVC Build Tools on Windows:

```bash
pip install -e ".[native]"
cd native && maturin develop --release
```

One `abi3` build works on every CPython ≥ 3.9. Set `OR_NATIVE=off` to force the Python code.

| Kernel | Python | Rust |
|---|---|---|
| Held-Karp, 13 cities | 0.12 s | 0.001 s |
| 2-opt + SA, 150 cities, 200k iterations | 0.60 s | 0.015 s |
| Dijkstra, 20k nodes / 100k arcs | 0.53 s | 0.43 s (graph conversion dominates) |

**GPU** (`ors/compute.py`). With an NVIDIA GPU and `pip install -e ".[gpu]"` (CuPy, CUDA 12), the genetic
algorithm scores its population on the GPU. It only does this when the population is at least
`OR_GPU_MIN_BATCH` (default 2048), because smaller batches are faster on the CPU. `OR_DEVICE=auto | cpu | gpu`
overrides detection. Exact solvers (HiGHS, DP, graph algorithms) stay on the CPU.

## Architecture

```
app.py (Streamlit: Assistant · Workbench · Monitor · Catalog · Settings)      cli.py
        │                                                                        │
        └──────────────► ors/agent.py  ORAgent ◄───────────────────────────────┘
                          select_algorithm → build_model (+repair loop) → submit → explain / chat
                                │ LLMClient (adapters)          │
                                ▼                               ▼
                         ors/llm/*                       ors/jobs.py  JobManager
                                                         thread pool · progress/logs/metrics
                                                         cancel · runs/<id>.json history
                                                                │
                                                                ▼
                                                         ors/solvers/*  (22 algorithms)
```

The LLM layer uses the **Adapter pattern**. Every vendor implements one interface,
`chat(messages, json_mode) -> LLMResponse`:

```
          LLMClient
               ▲
 ┌─────────────┼────────────────────┬───────────────────┬──────────────┐
OpenAICompatibleAdapter       AnthropicAdapter      OllamaAdapter     MockAdapter
 ├── GroqAdapter                                                      (offline tests)
 ├── OpenAIAdapter
 └── CloudflareAdapter
```

| Path | Contents |
|---|---|
| `ors/solvers/` | the 22 solvers, the `Solver` base class and registry, and the safe expression compiler (`expr.py`) |
| `ors/jobs.py` | background job manager: threads, progress, cancellation, run history |
| `ors/agent.py` | the AI agent and its prompts |
| `ors/llm/` | LLM interface, vendor adapters, provider factory |
| `ors/compute.py` | CPU/GPU backend selection |
| `native/` | optional Rust kernels |
| `app.py`, `cli.py` | Streamlit web app and command line |
| `tests/` | offline test suite |

[ARCHITECTURE.md](ARCHITECTURE.md) has the detailed design, and an interactive diagram is in
[`.archify/`](.archify/).

## Development

```bash
pip install -e ".[dev]"
pytest -q                  # 160 tests with mealpy installed (111 without), fully offline
OR_NATIVE=off pytest -q    # same suite on the pure-Python solver paths
ruff check .               # lint
```

CI runs lint and the tests on Linux, Windows and macOS with Python 3.10 and 3.13, with and without the Rust
kernels, and with mealpy installed.

**Adding a solver** takes one class: subclass `Solver`, decorate it with `@register`, and it appears
automatically in the AI catalogue, the web app and the CLI. **Adding an LLM provider** takes one adapter and one
`@register_provider` builder. [CONTRIBUTING.md](CONTRIBUTING.md) walks through both.

## Contributing

Contributions of all sizes are welcome: bug reports, new algorithms, LLM providers, docs, translations and
examples.

1. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the project rules and the pull request checklist.
2. Look for issues labelled `good first issue`, or open one to discuss your idea.
3. Fork, branch from `main`, add tests, and open a pull request.

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Changes are listed in
[CHANGELOG.md](CHANGELOG.md).

## Security

Please don't report vulnerabilities in public issues. See [SECURITY.md](SECURITY.md) for how to report them
privately.

## License

OR Studio is released under the [MIT License](LICENSE).

## Acknowledgements

OR Studio builds on [SciPy](https://scipy.org/) (including the [HiGHS](https://highs.dev/) solver),
[NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [Streamlit](https://streamlit.io/),
[httpx](https://www.python-httpx.org/) and [PyO3](https://pyo3.rs/).
