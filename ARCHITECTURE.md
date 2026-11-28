# Architecture

OR Studio turns a plain-language problem into a solved Operations Research model. It has three layers,
with one rule between them: **the UI talks to the agent, the agent talks to the LLM layer and the job
engine, and the job engine talks to the solvers.** Solvers know nothing about LLMs or the UI.

```
 app.py (Streamlit)                                    cli.py (argparse)
 Assistant · Workbench · Monitor · Catalog · Settings  solvers · example · run · ask
        │                                                     │
        └───────────────┬─────────────────────────────────────┘
                        ▼
              ors/agent.py  ORAgent
   select_algorithm → build_model (validate + repair) → submit → explain / chat
          │                                         │
          ▼                                         ▼
   ors/llm/  LLMClient                       ors/jobs.py  JobManager
   (Adapter pattern)                         thread pool, progress, cancel,
   Groq · Cloudflare · OpenAI ·              runs/<id>.json persistence
   Anthropic · Ollama · compat · Mock               │
                                                    ▼
                                         ors/solvers/  Solver + REGISTRY
                                         22 algorithms, Progress callbacks
```

## Module map

| Path | Responsibility |
|---|---|
| `ors/__init__.py` | Loads `.env` (python-dotenv, optional) and defines `__version__`. Import `ors` first in any entry point. |
| `ors/agent.py` | `ORAgent` and the `Formulation` dataclass. Holds every LLM prompt (`SELECT_SYSTEM`, `MODEL_SYSTEM`, `EXPLAIN_SYSTEM`, `CHAT_SYSTEM`). |
| `ors/jobs.py` | `Job` dataclass and `JobManager`: runs solvers on a `ThreadPoolExecutor`, collects progress/logs/metrics, handles cancellation, persists to disk. |
| `ors/llm/base.py` | Target interface `LLMClient.chat(messages, json_mode) -> LLMResponse`, plus `Message`, `LLMError` and `extract_json`. |
| `ors/llm/adapters.py` | One adapter per vendor, sharing `_post_with_retry` (backoff on 429/5xx). |
| `ors/llm/factory.py` | Provider registry: `@register_provider`, `create_llm(name, **cfg)`, `llm_from_env(role)`. |
| `ors/solvers/base.py` | `Solver` ABC, `Progress`, `SolverResult`, `Cancelled`, `REGISTRY`, `@register`, `_clean`, validation helpers. |
| `ors/solvers/*.py` | Solver implementations grouped by category (`linear`, `network`, `combinatorial`, `scheduling`, `stochastic`, `decision`, `nonlinear`). |
| `ors/solvers/expr.py` | `compile_expr`: AST-whitelisted compiler for objective/constraint strings. |
| `app.py` | Streamlit UI. One `page_*` function per sidebar page; `JobManager` is a `st.cache_resource` singleton. |
| `cli.py` | Command line front end over the same agent and job manager. |
| `tests/` | Offline pytest suite (`MockAdapter`, mocked HTTP via `httpx`). |

## End-to-end flow (`ORAgent.solve`)

1. **Select algorithm.** `select_algorithm` sends the problem plus a catalogue built from `REGISTRY`
   (`name | category | when_to_use`) to the *modeler* LLM and expects JSON. If the model names an algorithm
   that is not in the registry, the agent makes one corrective call and then raises `LLMError`. The model can
   instead return `needs_clarification` with questions, and the flow stops there.
2. **Build model.** `build_model` sends the chosen solver's `description`, `input_doc` and `example` and asks for
   the equations, LaTeX, assumptions and `solver_input`. `Solver.validate(solver_input)` is called. On
   `ValueError`/`KeyError`/`TypeError` the error text goes back to the LLM, up to `max_repairs` (default 2) times.
   The result lands in a `Formulation` with `valid`, `repairs` and `validation_error`.
3. **Submit.** `JobManager.submit` validates again (fail fast), creates a `Job` and queues it on the pool.
4. **Run.** The worker calls `solver.solve(data, progress)`. The solver reports through `Progress`:
   `update(pct, msg)`, `log(msg)`, `metric(**values)`. It also calls `check()`, which raises `Cancelled` when the
   job's cancel event is set.
5. **Explain.** `explain(job)` sends the problem, model, status and result (truncated to 12 kB) to the
   *assistant* LLM and stores the markdown on the job.

The Workbench page and `cli.py run` skip steps 1, 2 and 5 and submit JSON straight to `JobManager`.

## LLM layer

The rest of the code depends only on `LLMClient`. Adapters convert to each vendor's wire format:

- `OpenAICompatibleAdapter` → `GroqAdapter`, `OpenAIAdapter`, `CloudflareAdapter` (Workers AI `/ai/v1`)
- `AnthropicAdapter` (`/v1/messages`, system prompt top-level)
- `OllamaAdapter` (`/api/chat`, `format=json`)
- `MockAdapter` (scripted responses for tests)

`complete_json` calls `chat(json_mode=True)` and then `extract_json`, which accepts fenced code blocks or prose
around the object.

**Two roles.** `modeler` handles formulation (default Cloudflare Workers AI) and `assistant` handles chat and
explanations (default Groq). Configuration comes from `.env` (`ASSISTANT_PROVIDER`, `MODELER_PROVIDER`,
`*_MODEL`, vendor keys). The Streamlit Settings page can override it per session. If `cloudflare` is requested
without credentials, `create_llm` falls back to Ollama (if `/api/tags` answers and lists `OLLAMA_MODEL`), then
Groq; the adapter's `describe()` reports `(fallback from cloudflare)`.

## Solver framework

- Every solver subclasses `Solver`, sets the metadata (`name`, `title`, `category`, `description`,
  `when_to_use`, `input_doc`, `example`), overrides `validate`, implements `solve` and is decorated with `@register`.
- `ors/solvers/__init__.py` imports every category module, which fills `REGISTRY` as a side effect. The LLM
  catalogue, the Catalog page and `cli.py solvers` all read from `REGISTRY`, so new solvers show up everywhere
  with no extra wiring.
- `SolverResult(status, objective, solution, details, summary)` is the only output contract. `to_dict()` runs
  `_clean`, which turns numpy types into plain values, NaN into `None` and ±inf into `"inf"`/`"-inf"`.
- `input_doc` and `example` are part of the LLM prompt, so they must stay accurate and in sync with `validate`.

## Job engine

- Status lifecycle: `queued → running → completed | failed | cancelled` (`FINAL`).
- All job mutation happens under one `RLock`. Logs are capped at 2000 entries. Metrics are capped at 5000 and
  downsampled ×2 when they overflow, so the chart keeps its shape.
- Every finished job (and every explanation) is written to `runs/<id>.json`. On startup `_load_history` reloads
  them and marks jobs that were still running as `failed` ("Interrupted").
- Concurrency comes from `OR_MAX_WORKERS` (default 2). Solvers run in threads, not processes, so a solver that
  never calls `progress.check()` cannot be cancelled.

## Acceleration

- **Rust kernels.** `native/` is a PyO3 crate built with maturin into the optional `ors_native` module.
  `ors/solvers/native.py` imports it, and `native.lib()` returns `None` when it isn't built or when
  `OR_NATIVE=off`. Solvers then run their Python code. It is wired into `tsp` (Held-Karp for 20 nodes or
  fewer, NN + 2-opt + SA) and `shortest_path`. Kernels release the GIL during compute and call
  `progress.check()` / report callbacks between chunks, so cancellation and live metrics still work. Results
  record `details.engine`.
- **GPU.** `ors/compute.py` chooses the array backend. It uses CuPy when it imports and a CUDA device runs a
  test kernel, otherwise NumPy (`OR_DEVICE`). `backend_for(n)` returns the GPU only for batches of at least
  `OR_GPU_MIN_BATCH`. `expr.compile_batch` evaluates a whitelisted expression for a whole `(n, d)` array with
  that backend's functions (`a if c else b` becomes `where`). `genetic_algorithm` uses it for penalised
  fitness and falls back to the scalar loop if an expression can't be vectorised (e.g. chained comparisons).

## Security boundaries

- **LLM-written expressions** (nonlinear programming, genetic algorithm) go only through `compile_expr`. The
  AST whitelist allows arithmetic, comparisons, conditional expressions, numeric constants, declared variables,
  `pi`/`e` and a fixed set of math functions. Evaluation runs with empty `__builtins__`. Never `eval` LLM output
  any other way.
- **Solver input** from the LLM is untrusted: it is always passed through `Solver.validate` before it runs.
- **Secrets** live in `.env` (git-ignored); `.env.example` documents every variable.

## Extension points

| To add… | Do this |
|---|---|
| An algorithm | Subclass `Solver` in the matching category module, add `@register`, write `validate` + `solve`, report through `Progress`, add a test in `tests/test_solvers.py`. |
| A new category module | Create `ors/solvers/<name>.py` and import it in `ors/solvers/__init__.py`. |
| An LLM vendor | Write an adapter (subclass `OpenAICompatibleAdapter` if the API is OpenAI-shaped), add a builder with `@register_provider("name")` in `factory.py`, add its fields to `PROVIDER_FIELDS`/`DEFAULT_MODELS` in `app.py` and its variables to `.env.example`. |
| A UI page | Add a `page_*` function in `app.py` and register it in the sidebar radio and the dispatch dict at the bottom. |
