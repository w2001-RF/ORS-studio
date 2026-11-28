"""Population-based metaheuristics from the optional `mealpy` package (WOA, GWO, PSO, L-SHADE, TLBO...).

Registered only when mealpy is installed. The objective and constraints are compiled through the same AST whitelist
as the other nonlinear solvers; mealpy only ever sees a plain Python callable."""
from __future__ import annotations

import importlib.util
import math
import time

import numpy as np

from .base import Progress, SolverResult, register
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
PENALTY = 1e6
LIMITS = {"epoch": (1, 100_000), "pop_size": (5, 10_000)}
MAX_VARIABLES = 1000
MAX_HISTORY = 200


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


def _downsample(values: list[float], n: int = MAX_HISTORY) -> list[float]:
    if len(values) <= n:
        return list(values)
    idx = np.linspace(0, len(values) - 1, n).round().astype(int)
    return [values[i] for i in idx]


class Metaheuristic(_NLBase):
    name = "metaheuristic"
    title = "Metaheuristics (mealpy: TLBO, WOA, GWO, PSO, L-SHADE, ...)"
    description = ("Population-based global search from the mealpy library. Choose one of "
                   f"{', '.join(ALGORITHMS)}. Constraints are handled with penalties; integer variables are rounded. "
                   "Streams the best fitness per epoch.")
    when_to_use = ("Black-box, non-convex, discontinuous or multimodal objectives where exact or gradient methods "
                   "fail, and you want a specific nature-inspired algorithm. Prefer exact solvers (LP, MIP, DP, "
                   "graph algorithms) whenever the model fits them.")
    input_doc = (NLP_DOC + "\nEvery variable needs finite \"low\" and \"up\". \"type\" may also be \"binary\".\n"
                 f'Optional: "algorithm": one of {list(ALGORITHMS)} (default "{DEFAULT_ALGORITHM}"), '
                 '"epoch": 200, "pop_size": 50, "seed": 0, "time_limit": seconds')
    example = {"sense": "min", "algorithm": "TLBO", "epoch": 150, "pop_size": 40, "seed": 0,
               "objective": "(x**2 + y - 11)**2 + (x + y**2 - 7)**2 + 0.5*n",
               "variables": [{"name": "x", "low": -5, "up": 5}, {"name": "y", "low": -5, "up": 5},
                             {"name": "n", "low": 0, "up": 10, "type": "integer"}],
               "constraints": [{"expr": "x + y", "sense": ">=", "rhs": 1}]}

    def validate(self, data):
        if not isinstance(data, dict):
            raise ValueError("solver input must be a JSON object")
        algo = _canonical(data.get("algorithm", DEFAULT_ALGORITHM))
        if algo not in ALGORITHMS:
            raise ValueError(f"'algorithm' must be one of {list(ALGORITHMS)}, got {data.get('algorithm')!r}")
        variables = data.get("variables")
        if not isinstance(variables, list) or not variables:
            raise ValueError("'variables' must be a non-empty list of {name, low, up}")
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
        for key, (lo, hi) in LIMITS.items():
            if key in data and not (isinstance(data[key], int) and lo <= data[key] <= hi):
                raise ValueError(f"'{key}' must be an integer between {lo} and {hi}, got {data[key]!r}")
        if "time_limit" in data and not (isinstance(data["time_limit"], (int, float)) and data["time_limit"] > 0):
            raise ValueError(f"'time_limit' must be a positive number of seconds, got {data['time_limit']!r}")
        super().validate(_normalise(data))

    def solve(self, data, progress: Progress) -> SolverResult:
        from mealpy import FloatVar, Problem

        data = _normalise(data)
        names, f, sign, cons, lb, ub, integer = _parse(data)
        algo = _canonical(data.get("algorithm", DEFAULT_ALGORITHM))
        epoch, pop_size = int(data.get("epoch", 200)), int(data.get("pop_size", 50))
        seed = int(data.get("seed", 0))
        model = _optimizer_class(algo)(epoch=epoch, pop_size=pop_size)

        def fix(x: np.ndarray) -> np.ndarray:
            x = np.clip(np.asarray(x, float), lb, ub)
            x[integer] = np.round(x[integer])
            return x

        state = {"evals": 0, "epoch": 0, "t0": time.time()}

        def report():
            hist = model.history.list_global_best_fit
            if len(hist) == state["epoch"]:
                return
            state["epoch"] = len(hist)
            best = float(hist[-1])
            feasible = best < PENALTY / 2
            progress.metric(iteration=state["epoch"], best_fitness=sign * best if feasible else None)
            progress.update(100 * state["epoch"] / epoch,
                            f"{algo} epoch {state['epoch']}/{epoch}, best {sign * best:.6g}"
                            + ("" if feasible else " (infeasible)"))

        class _Penalised(Problem):
            def obj_func(self, x):
                progress.check()
                state["evals"] += 1
                if state["evals"] % pop_size == 0:
                    report()
                x = fix(x)
                try:
                    val = sign * f(x)
                except (ValueError, ZeroDivisionError, OverflowError):
                    return PENALTY * 1e6
                out = val + PENALTY * _violation(cons, x)
                return out if math.isfinite(out) else PENALTY * 1e6

        problem = _Penalised(bounds=FloatVar(lb=lb.tolist(), ub=ub.tolist()), minmax="min", log_to=None)
        progress.log(f"mealpy {ALGORITHMS[algo][0]}: epoch={epoch}, pop_size={pop_size}, seed={seed}")
        termination = {"max_time": float(data["time_limit"])} if "time_limit" in data else None
        best = model.solve(problem, termination=termination, seed=seed)
        report()

        x = fix(best.solution)
        viol = _violation(cons, x)
        obj = f(x)  # the raw objective; `sign` only applies to the internal minimisation
        sol = {n: (int(v) if integer[i] else float(v)) for i, (n, v) in enumerate(zip(names, x))}
        history = model.history.list_global_best_fit
        details = {"algorithm": algo, "mealpy_class": ALGORITHMS[algo][0], "epochs": len(history),
                   "evaluations": state["evals"], "pop_size": pop_size, "seed": seed, "constraint_violation": viol,
                   "runtime_s": time.time() - state["t0"],
                   "convergence": [sign * v if v < PENALTY / 2 else None
                                   for v in _downsample(history)],
                   "engine": f"mealpy {_mealpy_version()}"}
        status = "feasible" if viol < 1e-6 else "infeasible"
        summary = (f"{algo} best found {obj:.6g} at " + ", ".join(f"{k}={v:.4g}" for k, v in sol.items())
                   + ("" if status == "feasible" else f" (constraint violation {viol:.3g})"))
        return SolverResult(status, obj, sol, details, summary)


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
