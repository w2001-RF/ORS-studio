"""The OR agent: natural-language problem -> algorithm choice -> mathematical
model (equations + description) -> validated solver input -> background job
-> plain-language interpretation of the result.

Two LLM roles (each can be any adapter):
  * modeler   - formulation engine ("system" model, e.g. Cloudflare Llama)
  * assistant - conversation and result explanation (e.g. Groq)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .jobs import Job, JobManager
from .llm import LLMClient, LLMError, Message
from .solvers import REGISTRY, get_solver

SELECT_SYSTEM = """You are a senior Operations Research (Recherche Opérationnelle) consultant.
Read the user's problem, classify it and pick the single best algorithm from the catalog below.

CATALOG (name | category | when to use):
{catalog}

Rules:
- Choose ONLY a name that appears in the catalog.
- Prefer exact methods (linear_programming, integer_programming, assignment, transportation, shortest_path,
  max_flow, knapsack, tsp for <=13 cities...) when they fit; metaheuristics only for non-convex / black-box cases.
- If integer or yes/no decisions exist use integer_programming (or branch_and_bound if the user wants to see the tree).
- If "metaheuristic" is in the catalog, use it for sequencing/assignment problems no exact solver above covers: flow
  shops with 3+ machines, single-machine total weighted tardiness, quadratic assignment, very large TSPs. Also use it
  when the user names a nature-inspired algorithm (whale, grey wolf, particle swarm, TLBO, L-SHADE...) or asks to
  compare several algorithms. Use genetic_algorithm when the user asks for a genetic algorithm.
- If the user explicitly names a method (e.g. "simplex"), use it when it is in the catalog.
- If essential numeric data is missing, set needs_clarification=true and ask precise questions.
- Write human-readable fields in the same language as the user's problem.

Return ONLY a JSON object:
{{"needs_clarification": bool, "questions": [str], "problem_class": str, "algorithm": str,
  "algorithm_rationale": str, "alternatives": [{{"algorithm": str, "reason": str}}]}}"""

MODEL_SYSTEM = """You are a senior Operations Research modeller. Build the complete mathematical model of the
user's problem for the solver "{name}" ({title}) and produce the exact JSON input this solver expects.

Solver description: {description}

INPUT FORMAT for solver_input:
{input_doc}

EXAMPLE solver_input:
{example}

Rules:
- Use ONLY numbers given or clearly implied by the problem. Never invent data; list any assumption.
- Variable / node / item names must be short identifiers consistent between the equations and solver_input.
- "objective" and "constraints" are human-readable equations (e.g. "Max Z = 3x1 + 5x2", "x1 + 2x2 <= 12  (machine hours)").
- "latex" is the whole model in LaTeX (aligned environment, no $ delimiters).
- "method_description" explains step by step how the chosen algorithm will solve this model.
- Write human-readable fields in the same language as the user's problem.

Return ONLY a JSON object:
{{"title": str, "summary": str,
  "decision_variables": [{{"symbol": str, "description": str}}],
  "objective": str, "constraints": [str], "latex": str, "assumptions": [str],
  "method_description": str, "solver_input": {{...}}}}"""

EXPLAIN_SYSTEM = """You are an Operations Research consultant explaining solver output to a decision maker.
Be precise with numbers (taken only from the result), then translate them into business meaning.
Structure (markdown): 1) Answer in one sentence, 2) Optimal decisions (table if useful), 3) Why
(binding constraints, shadow prices, critical items, bottlenecks if available), 4) Sensitivity / what-if hints,
5) Caveats (assumptions, heuristic vs proven optimal). Use the same language as the original problem."""

CHAT_SYSTEM = """You are an expert Operations Research assistant inside an OR solver application.
You can explain OR theory (LP, duality, simplex, B&B, networks, queueing, inventory, games, metaheuristics),
help the user describe problems, and discuss the current model/result shown in CONTEXT.
When the user wants something solved, tell them to use the "Formulate & solve" action (or call formulate).
Available solvers: {names}.
Answer in the user's language.

CONTEXT:
{context}"""


@dataclass
class Formulation:
    problem: str
    algorithm: str
    problem_class: str = ""
    algorithm_rationale: str = ""
    alternatives: list[dict] = field(default_factory=list)
    title: str = ""
    summary: str = ""
    decision_variables: list[dict] = field(default_factory=list)
    objective: str = ""
    constraints: list[str] = field(default_factory=list)
    latex: str = ""
    assumptions: list[str] = field(default_factory=list)
    method_description: str = ""
    solver_input: dict[str, Any] = field(default_factory=dict)
    needs_clarification: bool = False
    questions: list[str] = field(default_factory=list)
    repairs: int = 0
    valid: bool = False
    validation_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ORAgent:
    def __init__(self, modeler: LLMClient, assistant: LLMClient | None = None,
                 jobs: JobManager | None = None, max_repairs: int = 2,
                 on_step: Callable[[str], None] | None = None):
        self.modeler = modeler
        self.assistant = assistant or modeler
        self.jobs = jobs or JobManager()
        self.max_repairs = max_repairs
        self.on_step = on_step or (lambda s: None)

    # ---- step 1: choose the algorithm --------------------------------------
    def select_algorithm(self, problem: str) -> dict[str, Any]:
        catalog = "\n".join(f"- {s.name} | {s.category} | {s.when_to_use}" for s in REGISTRY.values())
        out = self.modeler.complete_json([Message("system", SELECT_SYSTEM.format(catalog=catalog)),
                                          Message("user", problem)])
        algo = out.get("algorithm")
        if algo not in REGISTRY and not out.get("needs_clarification"):
            # one corrective round
            out = self.modeler.complete_json([
                Message("system", SELECT_SYSTEM.format(catalog=catalog)), Message("user", problem),
                Message("assistant", json.dumps(out)),
                Message("user", f"'{algo}' is not in the catalog. Choose one of: {sorted(REGISTRY)}")])
            if out.get("algorithm") not in REGISTRY and not out.get("needs_clarification"):
                raise LLMError(f"Model chose an unknown algorithm: {out.get('algorithm')!r}")
        return out

    # ---- step 2: equations + solver input, with validation/repair loop -------
    def build_model(self, problem: str, algorithm: str) -> dict[str, Any]:
        s = get_solver(algorithm)
        system = MODEL_SYSTEM.format(name=s.name, title=s.title, description=s.description,
                                     input_doc=s.input_doc, example=json.dumps(s.example))
        msgs = [Message("system", system), Message("user", problem)]
        last_err = None
        for attempt in range(self.max_repairs + 1):
            out = self.modeler.complete_json(msgs)
            data = out.get("solver_input")
            try:
                if not isinstance(data, dict):
                    raise ValueError("solver_input missing or not an object")
                s.validate(data)
                out["_repairs"], out["_valid"], out["_error"] = attempt, True, None
                return out
            except (ValueError, KeyError, TypeError) as e:
                last_err = str(e)
                self.on_step(f"Solver input rejected ({last_err}); asking the model to repair it")
                msgs += [Message("assistant", json.dumps(out)),
                         Message("user", f"The solver rejected solver_input with error: {last_err}. "
                                         "Return the full corrected JSON object.")]
        out["_repairs"], out["_valid"], out["_error"] = self.max_repairs, False, last_err
        return out

    def formulate(self, problem: str, algorithm: str | None = None) -> Formulation:
        self.on_step("Analysing the problem and selecting the algorithm")
        if algorithm:
            sel = {"algorithm": algorithm, "algorithm_rationale": "Chosen by the user", "problem_class": ""}
        else:
            sel = self.select_algorithm(problem)
        f = Formulation(problem=problem, algorithm=sel.get("algorithm") or "",
                        problem_class=sel.get("problem_class", ""),
                        algorithm_rationale=sel.get("algorithm_rationale", ""),
                        alternatives=sel.get("alternatives", []) or [],
                        needs_clarification=bool(sel.get("needs_clarification")),
                        questions=sel.get("questions", []) or [])
        if f.needs_clarification and not algorithm:
            return f
        self.on_step(f"Building the mathematical model for '{f.algorithm}'")
        m = self.build_model(problem, f.algorithm)
        for k in ("title", "summary", "decision_variables", "objective", "constraints", "latex",
                  "assumptions", "method_description", "solver_input"):
            if k in m and m[k] is not None:
                setattr(f, k, m[k])
        if isinstance(f.constraints, str):
            f.constraints = [f.constraints]
        f.repairs, f.valid, f.validation_error = m["_repairs"], m["_valid"], m["_error"]
        self.on_step("Model ready" if f.valid else f"Model still invalid: {f.validation_error}")
        return f

    # ---- step 3: delegate to the OR engine ----------------------------------
    def submit(self, f: Formulation, solver_input: dict | None = None) -> str:
        data = solver_input if solver_input is not None else f.solver_input
        return self.jobs.submit(f.algorithm, data, title=f.title or f.problem[:80], formulation=f.to_dict())

    def solve(self, problem: str, algorithm: str | None = None) -> tuple[Formulation, str | None]:
        f = self.formulate(problem, algorithm)
        if f.needs_clarification or not f.valid:
            return f, None
        return f, self.submit(f)

    # ---- step 4: interpretation & chat --------------------------------------
    def explain(self, job: Job) -> str:
        payload = {"problem": (job.formulation or {}).get("problem"),
                   "model": {k: (job.formulation or {}).get(k) for k in ("objective", "constraints", "assumptions")},
                   "algorithm": job.solver, "status": job.status, "result": job.result, "error": job.error}
        text = json.dumps(payload, default=str)[:12000]
        resp = self.assistant.chat([Message("system", EXPLAIN_SYSTEM), Message("user", text)])
        self.jobs.set_explanation(job.id, resp.text)
        return resp.text

    def chat(self, history: list[Message], context: dict | None = None) -> str:
        ctx = json.dumps(context, default=str)[:8000] if context else "(nothing yet)"
        sys = CHAT_SYSTEM.format(names=", ".join(REGISTRY), context=ctx)
        return self.assistant.chat([Message("system", sys)] + history[-20:]).text
