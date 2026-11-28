"""Nonlinear programming (SLSQP multistart) and a genetic algorithm metaheuristic."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .base import Progress, Solver, SolverResult, register, require
from ..compute import CPU, backend_for
from .expr import compile_batch, compile_expr

NLP_DOC = ('{ "sense": "min" | "max", "variables": [{"name": str, "low": n, "up": n, "init": n, '
           '"type": "continuous" | "integer"}], "objective": "python-like expression, e.g. x*y - x**2", '
           '"constraints": [{"expr": "x + y", "sense": "<=" | ">=" | "=", "rhs": number}] }\n'
           'Functions allowed: sin cos tan exp log log10 sqrt abs min max pow floor ceil atan tanh; constants pi, e.')


def _parse(data):
    require(data, "variables", "objective")
    names = [v["name"] for v in data["variables"]]
    f = compile_expr(str(data["objective"]), names)
    sign = -1.0 if str(data.get("sense", "min")).startswith("max") else 1.0
    cons = []
    for c in data.get("constraints", []):
        require(c, "expr", "sense", "rhs")
        g = compile_expr(str(c["expr"]), names)
        cons.append((g, str(c["sense"]), float(c["rhs"])))
    lb = np.array([float(v.get("low", -1e6) if v.get("low") is not None else -1e6) for v in data["variables"]])
    ub = np.array([float(v.get("up", 1e6) if v.get("up") is not None else 1e6) for v in data["variables"]])
    integer = np.array([v.get("type") in ("integer", "int") for v in data["variables"]])
    return names, f, sign, cons, lb, ub, integer


def _violation(cons, x):
    tot = 0.0
    for g, s, r in cons:
        val = g(x)
        if s in ("<=", "<"):
            tot += max(0.0, val - r)
        elif s in (">=", ">"):
            tot += max(0.0, r - val)
        else:
            tot += abs(val - r)
    return tot


def _batch_fitness(data, names, sign, cons, P):
    """Vectorised penalised fitness for a whole population, on the GPU when it pays off.
    Returns (backend, fn) or (CPU, None) when an expression cannot be vectorised."""
    be = backend_for(P)
    xp = be.xp
    try:
        f = compile_batch(str(data["objective"]), names, xp)
        gs = [(compile_batch(str(c["expr"]), names, xp), str(c["sense"]), float(c["rhs"]))
              for c in data.get("constraints", [])]
    except ValueError:
        return CPU, None

    def fn(X: np.ndarray) -> np.ndarray:
        Xd = be.asarray(X)
        val = sign * f(Xd)
        viol = xp.zeros(len(X))
        for g, s, r in gs:
            v = g(Xd)
            viol = viol + (xp.maximum(0.0, v - r) if s in ("<=", "<") else
                           xp.maximum(0.0, r - v) if s in (">=", ">") else xp.abs(v - r))
        out = val + 1e6 * viol
        out = xp.where(xp.isnan(out), xp.inf, out)  # invalid domain = infeasible, as in the scalar path
        return be.to_numpy(out).astype(float, copy=False)

    try:  # sanity check on one row; fall back to the scalar loop on any surprise
        fn(np.zeros((1, len(names))))
    except Exception:  # noqa: BLE001
        return CPU, None
    return be, fn


class _NLBase(Solver):
    category = "Nonlinear & Metaheuristics"
    input_doc = NLP_DOC

    def validate(self, data):
        super().validate(data)
        names, f, *_rest, lb, ub, _ = _parse(data)
        f(np.clip(np.zeros(len(names)), lb, ub))


@register
class NonlinearProgramming(_NLBase):
    name = "nonlinear_programming"
    title = "Nonlinear Programming (SLSQP, multi-start)"
    description = "Gradient-based constrained optimisation from several starting points to avoid poor local optima."
    when_to_use = ("Smooth nonlinear objective or constraints: pricing with demand curves, portfolio variance, "
                   "economic order with nonlinear costs, engineering design.")
    example = {"sense": "max", "objective": "p*(100 - 2*p) - 10*(100 - 2*p)",
               "variables": [{"name": "p", "low": 0, "up": 50, "init": 20}],
               "constraints": [{"expr": "100 - 2*p", "sense": ">=", "rhs": 10}]}

    def solve(self, data, progress: Progress) -> SolverResult:
        names, f, sign, cons, lb, ub, integer = _parse(data)
        if integer.any():
            progress.log("Integer variables are relaxed by SLSQP; use genetic_algorithm for integer NLPs.")
        sc = []
        for g, s, r in cons:
            if s in ("<=", "<"):
                sc.append({"type": "ineq", "fun": (lambda x, g=g, r=r: r - g(x))})
            elif s in (">=", ">"):
                sc.append({"type": "ineq", "fun": (lambda x, g=g, r=r: g(x) - r)})
            else:
                sc.append({"type": "eq", "fun": (lambda x, g=g, r=r: g(x) - r)})
        starts = int(data.get("multistart", 8))
        rng = np.random.default_rng(int(data.get("seed", 0)))
        init = np.array([float(v.get("init", (max(lb[i], -10) + min(ub[i], 10)) / 2))
                         for i, v in enumerate(data["variables"])])
        best = None
        for k in range(starts):
            progress.check()
            x0 = init if k == 0 else rng.uniform(np.maximum(lb, -100), np.minimum(ub, 100))
            r = minimize(lambda x: sign * f(x), x0, method="SLSQP", bounds=list(zip(lb, ub)), constraints=sc,
                         options={"maxiter": 500, "ftol": 1e-10})
            feas = _violation(cons, r.x) < 1e-6
            if feas and (best is None or r.fun < best.fun):
                best = r
            progress.update(100 * (k + 1) / starts, f"Start {k + 1}/{starts}")
            if best is not None:
                progress.metric(start=k + 1, best_objective=sign * best.fun)
        if best is None:
            return SolverResult("infeasible", summary="No feasible point found from any start")
        sol = dict(zip(names, best.x))
        return SolverResult("optimal" if best.success else "feasible", sign * best.fun, sol,
                            {"message": best.message, "starts": starts},
                            f"Objective {sign * best.fun:.6g} at " + ", ".join(f"{k}={v:.4g}" for k, v in sol.items()))


@register
class GeneticAlgorithm(_NLBase):
    name = "genetic_algorithm"
    title = "Genetic Algorithm (real/integer coded, penalty constraints)"
    category = "Nonlinear & Metaheuristics"
    description = ("Population-based global search: tournament selection, blend crossover, Gaussian mutation, "
                   "elitism. Handles non-smooth, multimodal and integer models; streams best fitness per generation.")
    when_to_use = ("Non-convex, discontinuous or black-box objectives, mixed-integer nonlinear models, when "
                   "gradient methods get stuck in local optima.")
    input_doc = NLP_DOC + '\nOptional: "population": 80, "generations": 200, "mutation_rate": 0.15, "seed": 0'
    example = {"sense": "min", "objective": "(x**2 + y - 11)**2 + (x + y**2 - 7)**2 + 0.5*n",
               "variables": [{"name": "x", "low": -5, "up": 5}, {"name": "y", "low": -5, "up": 5},
                             {"name": "n", "low": 0, "up": 10, "type": "integer"}],
               "constraints": [{"expr": "x + y", "sense": ">=", "rhs": 1}], "generations": 150}

    def solve(self, data, progress: Progress) -> SolverResult:
        names, f, sign, cons, lb, ub, integer = _parse(data)
        rng = np.random.default_rng(int(data.get("seed", 0)))
        P, G = int(data.get("population", 80)), int(data.get("generations", 200))
        pm = float(data.get("mutation_rate", 0.15))
        lb_, ub_ = np.maximum(lb, -1e4), np.minimum(ub, 1e4)
        span = ub_ - lb_

        def fix(X):
            X = np.clip(X, lb_, ub_)
            X[:, integer] = np.round(X[:, integer])
            return X

        be, batch = _batch_fitness(data, names, sign, cons, P)
        progress.log(f"Fitness evaluation: {'vectorised on ' + be.device if batch else 'per-individual (Python)'}")

        def fitness(X):
            if batch is not None:
                return batch(X)
            out = np.empty(len(X))
            for k, x in enumerate(X):
                try:
                    v = sign * f(x)
                except (ValueError, ZeroDivisionError, OverflowError):
                    v = math.inf
                out[k] = v + 1e6 * _violation(cons, x)
            return out

        X = fix(rng.uniform(lb_, ub_, (P, len(names))))
        F = fitness(X)
        for gen in range(G):
            progress.check()
            elite = X[np.argsort(F)[:max(2, P // 10)]]
            idx = rng.integers(0, P, (P, 2))
            parents = np.where((F[idx[:, 0]] < F[idx[:, 1]])[:, None], X[idx[:, 0]], X[idx[:, 1]])
            mates = parents[rng.permutation(P)]
            alpha = rng.uniform(-0.25, 1.25, parents.shape)
            child = alpha * parents + (1 - alpha) * mates
            mask = rng.random(child.shape) < pm
            child = child + mask * rng.normal(0, 0.1, child.shape) * span * (1 - gen / G + 0.05)
            child[:len(elite)] = elite
            X = fix(child)
            F = fitness(X)
            b = int(np.argmin(F))
            progress.metric(generation=gen + 1, best_fitness=sign * F[b] if F[b] < 1e5 else None,
                            mean_fitness=float(np.mean(sign * F[F < 1e5])) if (F < 1e5).any() else None)
            progress.update(100 * (gen + 1) / G, f"Generation {gen + 1}/{G}, best {sign * F[b]:.6g}")
        b = int(np.argmin(F))
        x = X[b]
        viol = _violation(cons, x)
        sol = dict(zip(names, x))
        obj = f(x)  # the raw objective; `sign` only applies to the internal minimisation
        return SolverResult("feasible" if viol < 1e-6 else "infeasible", obj, sol,
                            {"constraint_violation": viol, "generations": G, "population": P,
                             "device": be.device if batch else "CPU (Python loop)"},
                            f"Best found {obj:.6g} at " + ", ".join(f"{k}={v:.4g}" for k, v in sol.items()))
