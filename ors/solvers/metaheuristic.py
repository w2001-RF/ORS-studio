"""Population-based metaheuristics from the optional `mealpy` package (WOA, GWO, PSO, L-SHADE, TLBO...).

Registered only when mealpy is installed. Continuous models compile their objective and constraints through the same
AST whitelist as the other nonlinear solvers. Permutation models (TSP, flow shop, weighted tardiness, QAP) are scored
by fixed numpy code from numeric data only, so no model-written text is ever evaluated."""
from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .base import Progress, SolverResult, as_matrix, register, require
from .nonlinear import NLP_DOC, _NLBase, _parse, _violation

# Short name -> mealpy class. Curated: each one converges on standard test functions with its default parameters.
ALGORITHMS = {
    "TLBO": ("OriginalTLO", "Teaching-learning-based optimisation (no tuning parameters)"),
    "WOA": ("OriginalWOA", "Whale optimisation algorithm"),
    "GWO": ("OriginalGWO", "Grey wolf optimiser"),
    "PSO": ("OriginalPSO", "Particle swarm optimisation"),
    "LSHADE": ("L_SHADE", "Adaptive differential evolution with linear population reduction"),
    "SMA": ("OriginalSMA", "Slime mould algorithm"),
    "HHO": ("OriginalHHO", "Harris hawks optimisation"),
    "ABC": ("OriginalABC", "Artificial bee colony"),
    "EO": ("OriginalEO", "Equilibrium optimiser"),
    "AEO": ("OriginalAEO", "Artificial ecosystem-based optimisation"),
}
DEFAULT_ALGORITHM = "TLBO"
MODES = ("continuous", "tsp", "flow_shop", "weighted_tardiness", "qap")
PENALTY = 1e6
INVALID = 1e18          # score for points where the objective is undefined
LIMITS = {"epoch": (1, 100_000), "pop_size": (5, 10_000)}
MAX_VARIABLES = 1000
MAX_ITEMS = 1000        # cities / jobs / facilities in permutation modes
MAX_HISTORY = 200
LOCAL_SEARCH_BUDGET = 200_000  # max objective evaluations for the permutation polish step
LOCAL_SEARCH_SECONDS = 5.0     # and its wall-clock limit
ILS_KICKS = 50                 # perturb-and-descend rounds after the first descent

PERMUTATION_DOC = (
    'Permutation problems (always minimised) set "mode" instead of "objective"/"variables":\n'
    '  "tsp": "distance_matrix": n x n, "labels": [...] (optional), "return_to_start": true (default)\n'
    '  "flow_shop": "processing_times": jobs x machines (every job visits the machines in column order), '
    '"jobs": [...] (optional); minimises the makespan\n'
    '  "weighted_tardiness": "jobs": [{"name": str, "processing_time": n, "due_date": n, "weight": n (default 1)}]; '
    'one machine, minimises the sum of weight * tardiness\n'
    '  "qap": "flow": n x n between facilities, "distance": n x n between locations, "facilities"/"locations": [...] '
    '(optional); assigns one facility per location, minimises the sum of flow * distance')
RUN_DOC = (f'Optional for every mode: "algorithm": one of {list(ALGORITHMS)} (default "{DEFAULT_ALGORITHM}"), '
           '"compare": [2+ algorithm names] to run each with the same settings and keep the best, '
           '"epoch": 200, "pop_size": 50, "seed": 0, "time_limit": seconds per algorithm, '
           '"local_search": true (permutation modes: polish the best permutation with swap/2-opt/insertion moves)')


def mealpy_available() -> bool:
    try:
        return importlib.util.find_spec("mealpy") is not None
    except (ImportError, ValueError):  # e.g. a broken install, or sys.modules["mealpy"] = None
        return False


def _canonical(name) -> str:
    """'l-shade', 'L_SHADE' and 'LShade' all mean LSHADE."""
    return str(name).upper().replace("-", "").replace("_", "").replace(" ", "")


def _optimizer_class(short: str):
    import mealpy
    return mealpy.get_all_optimizers(verbose=False)[ALGORITHMS[short][0]]


def _downsample(values: list, n: int = MAX_HISTORY) -> list:
    if len(values) <= n:
        return list(values)
    idx = np.linspace(0, len(values) - 1, n).round().astype(int)
    return [values[i] for i in idx]


# ---- problem specs: how to score a candidate and how to report the winner ------------------------------------------

@dataclass
class _Spec:
    bounds: Callable[[], Any]                                   # builds the mealpy variable(s)
    evaluate: Callable[[np.ndarray], tuple[float, float | None]]  # -> (penalised score, score if feasible else None)
    finish: Callable[[np.ndarray], tuple[float, dict, dict, float]]  # -> (objective, solution, details, violation)
    sign: float = 1.0                                           # reported objective = sign * minimised score
    polish: Callable[[np.ndarray, Progress, int], tuple[np.ndarray, int]] | None = None  # (x, progress, seed)
    #                                                                                     -> (x, evaluations)


def _continuous_spec(data: dict) -> _Spec:
    names, f, sign, cons, lb, ub, integer = _parse(data)

    def fix(x):
        x = np.clip(np.asarray(x, float), lb, ub)
        x[integer] = np.round(x[integer])
        return x

    def evaluate(x):
        x = fix(x)
        try:
            val = sign * f(x)
        except (ValueError, ZeroDivisionError, OverflowError):
            return INVALID, None
        viol = _violation(cons, x)
        out = val + PENALTY * viol
        if not math.isfinite(out):
            return INVALID, None
        return out, (val if viol < 1e-6 else None)

    def finish(x):
        x = fix(x)
        viol = _violation(cons, x)
        sol = {n: (int(v) if integer[i] else float(v)) for i, (n, v) in enumerate(zip(names, x))}
        return f(x), sol, {"constraint_violation": viol}, viol

    def bounds():
        from mealpy import FloatVar
        return FloatVar(lb=lb.tolist(), ub=ub.tolist())
    return _Spec(bounds, evaluate, finish, sign)


def _labels(data: dict, key: str, n: int, default: str) -> list[str]:
    labels = data.get(key)
    if labels is None:
        return [f"{default}{i + 1}" for i in range(n)]
    if not isinstance(labels, list) or len(labels) != n:
        raise ValueError(f"'{key}' must be a list of {n} names (one per row), got {labels!r}")
    return [str(v) for v in labels]


def _square(data: dict, key: str) -> np.ndarray:
    m = as_matrix(data[key], key)
    if m.shape[0] != m.shape[1]:
        raise ValueError(f"'{key}' must be square, got {m.shape[0]} x {m.shape[1]}")
    if not np.isfinite(m).all():
        raise ValueError(f"'{key}' must contain only finite numbers")
    return m


def _permutation_spec(data: dict, mode: str) -> _Spec:
    if str(data.get("sense", "min")).startswith("max"):
        raise ValueError(f"mode {mode!r} always minimises; remove \"sense\": \"max\"")

    if mode == "tsp":
        require(data, "distance_matrix")
        D = _square(data, "distance_matrix")
        n, closed = len(D), bool(data.get("return_to_start", True))
        labels = _labels(data, "labels", n, "city")

        def cost(p):
            return float(D[p[:-1], p[1:]].sum() + (D[p[-1], p[0]] if closed else 0.0))

        def finish(p):
            if closed:
                p = np.roll(p, -int(np.where(p == 0)[0][0]))   # start the tour at the first label
            c = cost(p)
            return c, {"tour": [labels[i] for i in p] + ([labels[p[0]]] if closed else []), "length": c}, {}, 0.0

    elif mode == "flow_shop":
        require(data, "processing_times")
        P = as_matrix(data["processing_times"], "processing_times")
        if (P < 0).any() or not np.isfinite(P).all():
            raise ValueError("'processing_times' must contain finite, non-negative numbers")
        n, machines = P.shape
        labels = _labels(data, "jobs", n, "job")

        def completion(p):
            C = np.zeros(machines)
            for j in p:
                C[0] += P[j, 0]
                for k in range(1, machines):
                    C[k] = max(C[k], C[k - 1]) + P[j, k]
            return C

        def cost(p):
            return float(completion(p)[-1])

        def finish(p):
            c = cost(p)
            return c, {"sequence": [labels[i] for i in p], "makespan": c}, {"machines": machines}, 0.0

    elif mode == "weighted_tardiness":
        require(data, "jobs")
        jobs = data["jobs"]
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("'jobs' must be a non-empty list of {name, processing_time, due_date, weight}")
        try:
            proc = np.array([float(j["processing_time"]) for j in jobs])
            due = np.array([float(j["due_date"]) for j in jobs])
            weight = np.array([float(j.get("weight", 1)) for j in jobs])
        except (KeyError, TypeError, ValueError):
            raise ValueError("every job needs numeric 'processing_time' and 'due_date' "
                             "(and an optional numeric 'weight')") from None
        if (proc < 0).any() or (weight < 0).any():
            raise ValueError("'processing_time' and 'weight' must be non-negative")
        n = len(jobs)
        labels = [str(j.get("name", f"job{i + 1}")) for i, j in enumerate(jobs)]

        def cost(p):
            return float((weight[p] * np.maximum(0.0, np.cumsum(proc[p]) - due[p])).sum())

        def finish(p):
            done = np.cumsum(proc[p])
            schedule = [{"job": labels[j], "completion": float(c), "tardiness": float(max(0.0, c - due[j]))}
                        for j, c in zip(p, done)]
            c = cost(p)
            return (c, {"sequence": [labels[i] for i in p], "total_weighted_tardiness": c},
                    {"schedule": schedule, "tardy_jobs": sum(s["tardiness"] > 0 for s in schedule)}, 0.0)

    else:  # qap
        require(data, "flow", "distance")
        F, D = _square(data, "flow"), _square(data, "distance")
        if F.shape != D.shape:
            raise ValueError(f"'flow' and 'distance' must have the same size, got {F.shape[0]} and {D.shape[0]}")
        n = len(F)
        fac, loc = _labels(data, "facilities", n, "facility"), _labels(data, "locations", n, "location")

        def cost(p):
            return float((F * D[np.ix_(p, p)]).sum())

        def finish(p):
            c = cost(p)
            return c, {"assignment": {fac[i]: loc[p[i]] for i in range(n)}, "cost": c}, {}, 0.0

    if not 2 <= n <= MAX_ITEMS:
        raise ValueError(f"mode {mode!r} needs between 2 and {MAX_ITEMS} items, got {n}")

    def evaluate(x):
        c = cost(np.asarray(x).astype(int))
        return c, c

    def bounds():
        from mealpy import PermutationVar
        return PermutationVar(valid_set=list(range(n)))
    return _Spec(bounds, evaluate, lambda x: finish(np.asarray(x).astype(int)),
                 polish=lambda x, progress, seed: _local_search(np.asarray(x).astype(int), cost, progress, seed))


def _moves(p: np.ndarray, i: int, j: int):
    """Neighbours of p for i < j: swap, segment reversal (2-opt for tours), and moving one item forward/backward."""
    q = p.copy()
    q[i], q[j] = q[j], q[i]
    yield q
    q = p.copy()
    q[i:j + 1] = q[i:j + 1][::-1]
    yield q
    yield np.insert(np.delete(p, i), j, p[i])
    yield np.insert(np.delete(p, j), i, p[j])


def _descent(p: np.ndarray, best: float, cost: Callable[[np.ndarray], float], progress: Progress,
             out_of_budget: Callable[[], bool], count: list[int]) -> tuple[np.ndarray, float]:
    """First-improvement descent over `_moves` until no move improves or the budget runs out."""
    n, improved = len(p), True
    while improved:
        improved = False
        for i in range(n - 1):
            progress.check()
            if out_of_budget():
                return p, best
            for j in range(i + 1, n):
                for q in _moves(p, i, j):
                    count[0] += 1
                    c = cost(q)
                    if c < best - 1e-12:
                        p, best, improved = q, c, True
                        break
    return p, best


def _kick(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Double-bridge perturbation: cut into four segments A B C D and reorder them A C B D."""
    if len(p) < 8:
        q = p.copy()
        for _ in range(2):
            i, j = rng.choice(len(p), 2, replace=False)
            q[i], q[j] = q[j], q[i]
        return q
    a, b, c = np.sort(rng.choice(np.arange(1, len(p)), 3, replace=False))
    return np.concatenate([p[:a], p[b:c], p[a:b], p[c:]])


def _local_search(p: np.ndarray, cost: Callable[[np.ndarray], float], progress: Progress,
                  seed: int) -> tuple[np.ndarray, int]:
    """Iterated local search: descend, then repeatedly kick the best permutation and descend again, keeping
    improvements. Bounded by an evaluation budget and a wall-clock limit."""
    n, count, t0 = len(p), [0], time.time()
    budget = min(LOCAL_SEARCH_BUDGET, 500 * n * n)

    def out_of_budget():
        return count[0] >= budget or time.time() - t0 > LOCAL_SEARCH_SECONDS

    rng = np.random.default_rng(seed)
    p, best = _descent(p, cost(p), cost, progress, out_of_budget, count)
    for _ in range(ILS_KICKS):
        if out_of_budget():
            break
        q = _kick(p, rng)
        q, c = _descent(q, cost(q), cost, progress, out_of_budget, count)
        if c < best - 1e-12:
            p, best = q, c
    return p, count[0]


def _spec(data: dict) -> _Spec:
    mode = str(data.get("mode", "continuous"))
    if mode not in MODES:
        raise ValueError(f"'mode' must be one of {list(MODES)}, got {mode!r}")
    return _continuous_spec(_normalise(data)) if mode == "continuous" else _permutation_spec(data, mode)


# ---- running one algorithm -----------------------------------------------------------------------------------------

def _run_one(algo: str, spec: _Spec, epoch: int, pop_size: int, seed: int, time_limit: float | None,
             progress: Progress, slot: int, slots: int, metric_key: str) -> dict:
    from mealpy import Problem

    model = _optimizer_class(algo)(epoch=epoch, pop_size=pop_size)
    state = {"evals": 0, "epoch": 0, "best": math.inf, "x": None, "convergence": [], "t0": time.time()}

    def report():
        done = len(model.history.list_global_best_fit)
        if done == state["epoch"]:
            return
        state["epoch"] = done
        best = spec.sign * state["best"] if math.isfinite(state["best"]) else None
        state["convergence"].append(best)
        progress.metric(**{"iteration": done, metric_key: best})
        progress.update(100 * (slot + done / epoch) / slots,
                        f"{algo} epoch {done}/{epoch}, best " + ("not feasible yet" if best is None else f"{best:.6g}"))

    class _Scored(Problem):
        def obj_func(self, x):
            progress.check()
            state["evals"] += 1
            if state["evals"] % pop_size == 0:
                report()
            score, feasible = spec.evaluate(x)
            if feasible is not None and feasible < state["best"]:
                state["best"], state["x"] = feasible, np.array(x, dtype=float)
            return score

    progress.log(f"mealpy {ALGORITHMS[algo][0]}: epoch={epoch}, pop_size={pop_size}, seed={seed}")
    best = model.solve(_Scored(bounds=spec.bounds(), minmax="min", log_to=None),
                       termination={"max_time": time_limit} if time_limit else None, seed=seed)
    report()
    return {"algorithm": algo, "x": state["x"] if state["x"] is not None else best.solution,
            "feasible": state["x"] is not None, "best": state["best"], "epochs": state["epoch"],
            "evaluations": state["evals"], "runtime_s": time.time() - state["t0"],
            "convergence": _downsample(state["convergence"])}


class Metaheuristic(_NLBase):
    name = "metaheuristic"
    title = "Metaheuristics (mealpy: TLBO, WOA, GWO, PSO, L-SHADE, ...)"
    description = ("Population-based global search from the mealpy library with a choice of "
                   f"{', '.join(ALGORITHMS)}. Continuous, integer and binary models with penalty constraints, plus "
                   "permutation problems (TSP, m-machine flow shop, weighted tardiness, quadratic assignment). Can "
                   "compare several algorithms on the same problem. Streams the best value per epoch.")
    when_to_use = ("Black-box, non-convex, discontinuous or multimodal objectives where exact or gradient methods "
                   "fail; large permutation problems such as TSP beyond 13 cities, flow shops with 3+ machines, "
                   "weighted tardiness or quadratic assignment; or when the user wants to compare nature-inspired "
                   "algorithms. Prefer exact solvers (LP, MIP, DP, graph algorithms) whenever the model fits them.")
    input_doc = (NLP_DOC + '\nEvery variable needs finite "low" and "up". "type" may also be "binary".\n'
                 + PERMUTATION_DOC + "\n" + RUN_DOC)
    example = {"sense": "min", "algorithm": "TLBO", "epoch": 150, "pop_size": 40, "seed": 0,
               "objective": "(x**2 + y - 11)**2 + (x + y**2 - 7)**2 + 0.5*n",
               "variables": [{"name": "x", "low": -5, "up": 5}, {"name": "y", "low": -5, "up": 5},
                             {"name": "n", "low": 0, "up": 10, "type": "integer"}],
               "constraints": [{"expr": "x + y", "sense": ">=", "rhs": 1}]}

    def validate(self, data):
        if not isinstance(data, dict):
            raise ValueError("solver input must be a JSON object")
        _algorithms(data)
        for key, (lo, hi) in LIMITS.items():
            if key in data and not (isinstance(data[key], int) and lo <= data[key] <= hi):
                raise ValueError(f"'{key}' must be an integer between {lo} and {hi}, got {data[key]!r}")
        if "time_limit" in data and not (isinstance(data["time_limit"], (int, float)) and data["time_limit"] > 0):
            raise ValueError(f"'time_limit' must be a positive number of seconds, got {data['time_limit']!r}")
        if "local_search" in data and not isinstance(data["local_search"], bool):
            raise ValueError(f"'local_search' must be true or false, got {data['local_search']!r}")
        if data.get("mode", "continuous") == "continuous":
            _check_variables(data.get("variables"))
            super().validate(_normalise(data))
        spec = _spec(data)
        if data.get("mode", "continuous") != "continuous":  # score one permutation now, not inside a worker
            spec.evaluate(np.arange(_size(data), dtype=float))

    def solve(self, data, progress: Progress) -> SolverResult:
        spec = _spec(data)
        algorithms = _algorithms(data)
        epoch, pop_size, seed = int(data.get("epoch", 200)), int(data.get("pop_size", 50)), int(data.get("seed", 0))
        time_limit = float(data["time_limit"]) if "time_limit" in data else None
        compare = len(algorithms) > 1
        runs = [_run_one(a, spec, epoch, pop_size, seed, time_limit, progress, k, len(algorithms),
                         f"best_{a}" if compare else "best_fitness") for k, a in enumerate(algorithms)]

        winner = min(runs, key=lambda r: (not r["feasible"], r["best"]))
        x, polish = winner["x"], {}
        if spec.polish is not None and data.get("local_search", True):
            progress.update(None, f"Local search on the {winner['algorithm']} result")
            x, evals = spec.polish(x, progress, seed)
            before, after = spec.sign * winner["best"], spec.finish(x)[0]
            polish = {"metaheuristic_objective": before,
                      "local_search": {"evaluations": evals, "improvement": before - after}}
            progress.log(f"Local search: {before:.6g} -> {after:.6g} in {evals} evaluations")
        obj, sol, extra, viol = spec.finish(x)
        details = {"algorithm": winner["algorithm"], "mealpy_class": ALGORITHMS[winner["algorithm"]][0],
                   "mode": data.get("mode", "continuous"), "epochs": winner["epochs"],
                   "evaluations": winner["evaluations"], "pop_size": pop_size, "seed": seed,
                   "runtime_s": sum(r["runtime_s"] for r in runs), "convergence": winner["convergence"],
                   "engine": f"mealpy {_mealpy_version()}", **polish, **extra}
        if compare:
            details["comparison"] = sorted(
                [{"algorithm": r["algorithm"], "objective": spec.sign * r["best"] if r["feasible"] else None,
                  "feasible": r["feasible"], "epochs": r["epochs"], "evaluations": r["evaluations"],
                  "runtime_s": r["runtime_s"]} for r in runs],
                key=lambda r: (not r["feasible"], spec.sign * r["objective"] if r["feasible"] else 0.0))
        status = "feasible" if viol < 1e-6 else "infeasible"
        shown = ", ".join(f"{k}={_short(v)}" for k, v in sol.items())
        summary = (f"{winner['algorithm']} best found {obj:.6g}: {shown}"
                   + ("" if status == "feasible" else f" (constraint violation {viol:.3g})")
                   + (f". Compared {', '.join(algorithms)}." if compare else ""))
        return SolverResult(status, obj, sol, details, summary)


def _algorithms(data: dict) -> list[str]:
    if "compare" in data:
        names = data["compare"]
        if not isinstance(names, list) or len(names) < 2:
            raise ValueError(f"'compare' must be a list of at least 2 names from {list(ALGORITHMS)}, got {names!r}")
    else:
        names = [data.get("algorithm", DEFAULT_ALGORITHM)]
    out = []
    for n in names:
        c = _canonical(n)
        if c not in ALGORITHMS:
            raise ValueError(f"'algorithm' must be one of {list(ALGORITHMS)}, got {n!r}")
        if c in out:
            raise ValueError(f"'compare' lists {c} twice")
        out.append(c)
    return out


def _check_variables(variables) -> None:
    if not isinstance(variables, list) or not variables:
        raise ValueError("'variables' must be a non-empty list of {name, low, up} "
                         f"(or set \"mode\" to one of {list(MODES[1:])} for a permutation problem)")
    if len(variables) > MAX_VARIABLES:
        raise ValueError(f"at most {MAX_VARIABLES} variables are supported, got {len(variables)}")
    for v in variables:
        if not isinstance(v, dict) or "name" not in v:
            raise ValueError("every variable needs a 'name'")
        if v.get("type") == "binary":
            continue
        try:
            low, up = float(v["low"]), float(v["up"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"variable {v['name']!r} needs numeric 'low' and 'up' bounds for a metaheuristic, "
                             f"got low={v.get('low')!r}, up={v.get('up')!r}") from None
        if not (math.isfinite(low) and math.isfinite(up)):
            raise ValueError(f"variable {v['name']!r} needs finite 'low' and 'up' bounds for a metaheuristic")
        if low > up:
            raise ValueError(f"variable {v['name']!r} has low > up ({low} > {up})")


def _size(data: dict) -> int:
    mode = data["mode"]
    key = {"tsp": "distance_matrix", "flow_shop": "processing_times", "weighted_tardiness": "jobs", "qap": "flow"}[mode]
    return len(data[key])


def _short(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list) and len(v) > 12:
        return "[" + ", ".join(map(str, v[:12])) + ", ...]"
    if isinstance(v, dict) and len(v) > 8:
        return "{" + ", ".join(f"{k}: {x}" for k, x in list(v.items())[:8]) + ", ...}"
    return str(v)


def _normalise(data: dict) -> dict:
    """Binary variables become integers in [0, 1] so the shared parser handles them."""
    out = dict(data)
    out["variables"] = [{**v, "type": "integer", "low": 0, "up": 1} if v.get("type") == "binary" else v
                        for v in data.get("variables", [])]
    return out


def _mealpy_version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("mealpy")
    except PackageNotFoundError:
        return "unknown"


if mealpy_available():
    register(Metaheuristic)
