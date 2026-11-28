# OR Studio — Operations Research system with an LLM modelling assistant

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Describe a problem in plain language. The AI:

1. **Picks the right OR algorithm** from a catalogue of 22 solvers, explains why, and lists alternatives.
2. **Writes the mathematical model**: decision variables, objective, constraints, full LaTeX model, assumptions, and how the method will solve it.
3. **Generates the solver input**, which is **validated** against the solver. If it's rejected, the error is sent back to the LLM to fix it (up to 2 rounds).
4. **Hands the model to the OR engine.** It runs in a background worker that you can **monitor live** (progress bar, logs, convergence charts for objective, bound, gap or fitness) and **cancel**.
5. **Explains the result** in business terms (binding constraints, shadow prices, critical path, sensitivity, caveats).

You can also skip the AI and run any algorithm directly from JSON (the Workbench page or the CLI).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"     # or: pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY (+ Cloudflare keys for the modeler role)
streamlit run app.py
```

CLI:

```bash
python cli.py solvers
python cli.py example transportation > t.json && python cli.py run transportation t.json
python cli.py ask "Une usine fabrique A et B ... maximiser le profit"  --assistant groq --modeler cloudflare
```

Tests (108, fully offline): `pytest -q`. Lint: `ruff check .`

## Acceleration (optional): Rust kernels and GPU

Both are optional. Without them every solver runs in pure Python/NumPy and gives the same kind of result.
The sidebar shows what is active (`Compute: … · Solver kernels: …`), and each result's `details` records it.

**Rust solver kernels** (`native/`, PyO3 + maturin). They cover the TSP Held-Karp DP, the TSP
nearest-neighbour + 2-opt + simulated annealing heuristic, and Dijkstra / Bellman-Ford shortest paths. The
kernels release the GIL and call back into Python between chunks, so live progress and **Cancel** keep working.
Needs a Rust toolchain (and the MSVC Build Tools on Windows):

```bash
pip install maturin
cd native && maturin develop --release     # builds and installs `ors_native` into the active venv
```

One `abi3` build works on every CPython ≥ 3.9. Set `OR_NATIVE=off` to force the Python code.

| Kernel | Python | Rust |
|---|---|---|
| Held-Karp, 13 cities | 0.12 s | 0.001 s |
| 2-opt + SA, 150 cities, 200k iterations | 0.60 s | 0.015 s |
| Dijkstra, 20k nodes / 100k arcs | 0.53 s | 0.43 s (graph conversion dominates) |

**GPU** (`ors/compute.py`). With an NVIDIA GPU and `pip install cupy-cuda12x`, the genetic algorithm
scores its population on the GPU. It does this only when the population is at least `OR_GPU_MIN_BATCH`
(default 2048), because smaller batches are faster on the CPU. The fitness is always vectorised (NumPy on the
CPU), which is about 10× faster than the old per-individual loop. `OR_DEVICE=auto | cpu | gpu` overrides
detection. Exact solvers (HiGHS, DP, graph algorithms) don't benefit from a GPU and stay on the CPU. Ollama
uses your GPU by itself when it can.

## LLM layer: the Adapter pattern

```
          LLMClient  (target interface: chat(messages, json_mode) -> LLMResponse)
               ▲
 ┌─────────────┼────────────────────┬───────────────────┬──────────────┐
OpenAICompatibleAdapter       AnthropicAdapter      OllamaAdapter     MockAdapter
 ├── GroqAdapter              (/v1/messages,        (/api/chat,       (offline tests)
 ├── OpenAIAdapter             system top-level)     format=json)
 └── CloudflareAdapter (Workers AI /ai/v1)
```

* `ors/llm/base.py`: the interface, plus robust JSON extraction.
* `ors/llm/adapters.py`: one adapter per vendor. Retries with backoff on 429/5xx.
* `ors/llm/factory.py`: a registry/factory (`create_llm("groq", model=...)`). To add a vendor, write a class and decorate a builder with `@register_provider("name")`.

There are two roles, and each can use any provider:

| Role | Default | Used for |
|---|---|---|
| `modeler` (system model) | Cloudflare Workers AI, `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | algorithm choice, equations, solver JSON |
| `assistant` | Groq, `llama-3.3-70b-versatile` | chat, explaining results |

If a role is set to `cloudflare` but `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` are missing, it falls back to
**Ollama** (when a local server is running with `OLLAMA_MODEL` pulled), then to **Groq** as the last resort. Switch providers in the **Settings** page or in `.env`.

## Algorithm catalogue (`ors/solvers/`)

| Category | Solvers |
|---|---|
| Linear / Integer Programming | `linear_programming` (HiGHS, shadow prices, reduced costs) · `simplex` (two-phase tableau, every pivot logged) · `integer_programming` (HiGHS MILP) · `branch_and_bound` (live incumbent/bound/gap) |
| Network | `shortest_path` (Dijkstra / Bellman-Ford) · `max_flow` (Edmonds-Karp + min cut) · `min_cost_flow` · `minimum_spanning_tree` (Kruskal) |
| Combinatorial | `knapsack` (DP, bounded) · `assignment` (Hungarian) · `transportation` (Vogel + optimum, duals) · `tsp` (Held-Karp exact ≤13 nodes; NN + 2-opt + simulated annealing) |
| Scheduling | `cpm_pert` (critical path, P(deadline)) · `flow_shop_johnson` · `single_machine_sequencing` (SPT/WSPT/EDD/Moore-Hodgson) |
| Stochastic | `queueing` (M/M/1, M/M/c, M/M/1/K, cost-optimal servers) · `inventory_eoq` (EOQ, backorders, discounts, safety stock) · `markov_chain` (steady state, absorbing) |
| Decision & Games | `decision_analysis` (maximax, maximin, Laplace, Hurwicz, regret, EMV, EVPI) · `zero_sum_game` (saddle point / mixed LP) |
| Nonlinear & Metaheuristics | `nonlinear_programming` (SLSQP multi-start) · `genetic_algorithm` (integer support, penalties) |

To add an algorithm, subclass `Solver` and decorate it with `@register`. It then appears automatically in the AI catalogue, the UI and the CLI. Report progress with `progress.update(pct, msg)`, `progress.log(msg)` and `progress.metric(iteration=..., objective=...)`, and call `progress.check()` so the job can be cancelled.

Nonlinear objectives are strings (`"x*y - x**2"`). They are compiled through an **AST whitelist** (`ors/solvers/expr.py`), so LLM-written text can never run arbitrary code.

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

## Contributing

Contributions are welcome: bug reports, new solvers, LLM providers, docs and translations. Read
[CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the project rules and the pull request checklist. Everyone
taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately
as described in [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

OR Studio is released under the [MIT License](LICENSE).
