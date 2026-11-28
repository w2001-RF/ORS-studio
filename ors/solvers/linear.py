"""Linear & integer programming: HiGHS LP, two-phase simplex tableau,
HiGHS MILP and a hand-written branch & bound (with live bound/incumbent)."""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .base import Progress, Solver, SolverResult, register, require

LP_DOC = """{
  "sense": "max" | "min",
  "variables": [{"name": str, "low": number|null (default 0), "up": number|null,
                 "type": "continuous" | "integer" | "binary"}],
  "objective": {var_name: coefficient, ...},
  "constraints": [{"name": str, "coefs": {var_name: coefficient}, "sense": "<=" | ">=" | "=", "rhs": number}]
}"""

LP_EXAMPLE = {
    "sense": "max",
    "variables": [{"name": "x1", "low": 0}, {"name": "x2", "low": 0}],
    "objective": {"x1": 3, "x2": 5},
    "constraints": [
        {"name": "plant1", "coefs": {"x1": 1}, "sense": "<=", "rhs": 4},
        {"name": "plant2", "coefs": {"x2": 2}, "sense": "<=", "rhs": 12},
        {"name": "plant3", "coefs": {"x1": 3, "x2": 2}, "sense": "<=", "rhs": 18},
    ],
}


@dataclass
class LinearModel:
    names: list[str]
    c: np.ndarray            # objective in *minimisation* form
    sign: float              # +1 for min, -1 for max (to restore objective)
    A_ub: np.ndarray
    b_ub: np.ndarray
    ub_names: list[str]
    ub_flip: list[float]     # -1 when a '>=' row was negated into '<='
    A_eq: np.ndarray
    b_eq: np.ndarray
    eq_names: list[str]
    lb: np.ndarray
    ub: np.ndarray
    integrality: np.ndarray  # 1 = integer


def _num(v, default):
    if v is None or v == "" or (isinstance(v, str) and v.lower() in {"inf", "+inf", "none", "null"}):
        return default
    if isinstance(v, str) and v.lower() == "-inf":
        return -np.inf
    return float(v)


def parse_linear(data: dict) -> LinearModel:
    require(data, "variables", "objective", "constraints")
    sense = str(data.get("sense", "min")).lower()
    if sense not in {"min", "max", "minimize", "maximize"}:
        raise ValueError("sense must be 'min' or 'max'")
    sign = -1.0 if sense.startswith("max") else 1.0
    vars_ = data["variables"]
    if not vars_:
        raise ValueError("at least one variable is required")
    names = [str(v["name"]) for v in vars_]
    if len(set(names)) != len(names):
        raise ValueError("variable names must be unique")
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    lb, ub, integ = np.zeros(n), np.full(n, np.inf), np.zeros(n)
    for i, v in enumerate(vars_):
        t = str(v.get("type", "continuous")).lower()
        lb[i] = _num(v.get("low", 0), -np.inf)
        ub[i] = _num(v.get("up"), np.inf)
        if t == "binary":
            lb[i], ub[i], integ[i] = max(lb[i], 0), min(ub[i], 1), 1
        elif t in {"integer", "int"}:
            integ[i] = 1
        elif t != "continuous":
            raise ValueError(f"variable {names[i]}: unknown type {t!r}")

    def row(coefs: dict, where: str) -> np.ndarray:
        r = np.zeros(n)
        for k, val in coefs.items():
            if k not in idx:
                raise ValueError(f"{where}: unknown variable {k!r}")
            r[idx[k]] = float(val)
        return r

    c = sign * row(data["objective"], "objective")
    A_ub, b_ub, ub_names, A_eq, b_eq, eq_names, flip = [], [], [], [], [], [], []
    for j, con in enumerate(data["constraints"]):
        cname = str(con.get("name") or f"c{j + 1}")
        require(con, "coefs", "sense", "rhs")
        r = row(con["coefs"], f"constraint {cname}")
        s, rhs = str(con["sense"]).strip(), float(con["rhs"])
        if s in {"<=", "=<", "<"}:
            A_ub.append(r); b_ub.append(rhs); ub_names.append(cname); flip.append(1.0)
        elif s in {">=", "=>", ">"}:
            A_ub.append(-r); b_ub.append(-rhs); ub_names.append(cname); flip.append(-1.0)
        elif s in {"=", "=="}:
            A_eq.append(r); b_eq.append(rhs); eq_names.append(cname)
        else:
            raise ValueError(f"constraint {cname}: unknown sense {s!r}")
    mk = lambda rows: np.array(rows) if rows else np.zeros((0, n))
    return LinearModel(names, c, sign, mk(A_ub), np.array(b_ub), ub_names, flip, mk(A_eq),
                       np.array(b_eq), eq_names, lb, ub, integ)


def _lp_relax(m: LinearModel, lb=None, ub=None):
    bounds = list(zip(m.lb if lb is None else lb, m.ub if ub is None else ub))
    bounds = [(None if not np.isfinite(a) else a, None if not np.isfinite(b) else b) for a, b in bounds]
    return linprog(m.c, A_ub=m.A_ub if len(m.b_ub) else None, b_ub=m.b_ub if len(m.b_ub) else None,
                   A_eq=m.A_eq if len(m.b_eq) else None, b_eq=m.b_eq if len(m.b_eq) else None,
                   bounds=bounds, method="highs")


_STATUS = {0: "optimal", 1: "iteration_limit", 2: "infeasible", 3: "unbounded", 4: "numerical_issue"}


class _LinearBase(Solver):
    category = "Linear / Integer Programming"
    input_doc = LP_DOC
    example = LP_EXAMPLE

    def validate(self, data):
        super().validate(data)
        parse_linear(data)


@register
class LinearProgramming(_LinearBase):
    name = "linear_programming"
    title = "Linear Programming (HiGHS dual simplex / interior point)"
    description = "Solves continuous LPs at industrial scale and reports shadow prices and slacks."
    when_to_use = ("Continuous decision variables, linear objective and linear constraints: "
                   "product mix, blending, diet, production planning, resource allocation.")

    def solve(self, data, progress: Progress) -> SolverResult:
        progress.update(5, "Building LP matrices")
        m = parse_linear(data)
        if m.integrality.any():
            progress.log("Integer/binary variables present: relaxing them (use integer_programming for exact).")
        progress.update(30, f"Solving LP with HiGHS ({len(m.names)} vars, {len(m.b_ub) + len(m.b_eq)} constraints)")
        res = _lp_relax(m)
        progress.check()
        status = _STATUS.get(res.status, "error")
        if res.status != 0:
            return SolverResult(status=status, summary=res.message)
        x = res.x
        obj = m.sign * res.fun
        details = {"constraints": []}
        if len(m.b_ub):
            slack = res.ineqlin.residual
            duals = res.ineqlin.marginals
            for k, nm in enumerate(m.ub_names):
                details["constraints"].append({"name": nm, "slack": slack[k],
                                               "shadow_price": m.sign * m.ub_flip[k] * duals[k],
                                               "binding": abs(slack[k]) < 1e-7})
        if len(m.b_eq):
            for k, nm in enumerate(m.eq_names):
                details["constraints"].append({"name": nm, "slack": 0.0,
                                               "shadow_price": m.sign * res.eqlin.marginals[k],
                                               "binding": True})
        # reduced costs = marginals on bounds
        details["reduced_costs"] = dict(zip(m.names, m.sign * (res.lower.marginals + res.upper.marginals)))
        progress.update(100, "Optimal solution found")
        sol = dict(zip(m.names, x))
        return SolverResult("optimal", obj, sol, details,
                            f"Optimal objective {obj:.6g} with " +
                            ", ".join(f"{k}={v:.4g}" for k, v in sol.items() if abs(v) > 1e-9))


@register
class SimplexTableau(_LinearBase):
    name = "simplex"
    title = "Two-phase Simplex (tableau, step-by-step)"
    description = ("Textbook two-phase simplex that records every pivot (entering/leaving variable, "
                   "objective). Ideal for teaching and auditing small LPs.")
    when_to_use = ("Small LPs where the user wants to see simplex iterations / tableaux, or asks "
                   "explicitly for the simplex method.")

    def solve(self, data, progress: Progress) -> SolverResult:
        m = parse_linear(data)
        n = len(m.names)
        if np.any(m.lb < 0) and np.any(~np.isfinite(m.lb)):
            raise ValueError("simplex tableau requires finite lower bounds; use linear_programming for free variables")
        # shift x = x' + lb so x' >= 0, upper bounds become constraints
        rows, rhs, kinds, labels = [], [], [], []
        shift = m.lb.copy()
        def add(r, b, kind, label):
            if b < 0:
                r, b, kind = -r, -b, {"<=": ">=", ">=": "<=", "=": "="}[kind]
            rows.append(r); rhs.append(b); kinds.append(kind); labels.append(label)
        for k in range(len(m.b_ub)):
            add(m.A_ub[k].copy(), m.b_ub[k] - m.A_ub[k] @ shift, "<=", m.ub_names[k])
        for k in range(len(m.b_eq)):
            add(m.A_eq[k].copy(), m.b_eq[k] - m.A_eq[k] @ shift, "=", m.eq_names[k])
        for i in range(n):
            if np.isfinite(m.ub[i]):
                r = np.zeros(n); r[i] = 1
                add(r, m.ub[i] - shift[i], "<=", f"ub_{m.names[i]}")
        mrows = len(rows)
        n_slack = sum(k in ("<=", ">=") for k in kinds)
        n_art = sum(k in (">=", "=") for k in kinds)
        total = n + n_slack + n_art
        T = np.zeros((mrows + 1, total + 1))
        col_names = list(m.names)
        basis = []
        s_i, a_i = n, n + n_slack
        art_cols = []
        for k, (r, b, kind) in enumerate(zip(rows, rhs, kinds)):
            T[k, :n] = r
            T[k, -1] = b
            if kind == "<=":
                T[k, s_i] = 1; basis.append(s_i); col_names.append(f"s{k + 1}"); s_i += 1
            elif kind == ">=":
                T[k, s_i] = -1; col_names.append(f"e{k + 1}"); s_i += 1
                T[k, a_i] = 1; basis.append(a_i); art_cols.append(a_i); a_i += 1
            else:
                T[k, a_i] = 1; basis.append(a_i); art_cols.append(a_i); a_i += 1
        # column names for artificials (appended after slacks)
        names_full = col_names[:n] + [c for c in col_names[n:]] + [f"a{j + 1}" for j in range(n_art)]
        iterations = []
        max_iter = int(data.get("max_iterations", 500))

        def run(phase: int, allowed: np.ndarray, it0: int) -> str:
            it = it0
            while True:
                progress.check()
                obj_row = T[-1, :-1]
                cand = np.where(allowed & (obj_row < -1e-9))[0]
                if cand.size == 0:
                    return "optimal"
                enter = cand[np.argmin(obj_row[cand])]
                col = T[:-1, enter]
                pos = col > 1e-9
                if not pos.any():
                    return "unbounded"
                ratios = np.full(mrows, np.inf)
                ratios[pos] = T[:-1, -1][pos] / col[pos]
                leave = int(np.argmin(ratios))
                pivot = T[leave, enter]
                T[leave] /= pivot
                for r_ in range(mrows + 1):
                    if r_ != leave and abs(T[r_, enter]) > 0:
                        T[r_] -= T[r_, enter] * T[leave]
                iterations.append({"phase": phase, "iteration": it + 1, "entering": names_full[enter],
                                   "leaving": names_full[basis[leave]], "pivot": pivot,
                                   "objective": (m.sign * -T[-1, -1]) if phase == 2 else -T[-1, -1]})
                basis[leave] = enter
                it += 1
                z = T[-1, -1]
                progress.metric(iteration=it, objective=(m.sign * -z if phase == 2 else -z),
                                phase=phase)
                progress.log(f"Phase {phase} it {it}: {iterations[-1]['entering']} enters, "
                             f"{iterations[-1]['leaving']} leaves")
                progress.update(min(95, (10 if phase == 1 else 50) + it * 2), f"Phase {phase}, iteration {it}")
                if it >= max_iter:
                    return "iteration_limit"

        allowed = np.ones(total, bool)
        if art_cols:
            progress.update(10, "Phase 1: driving artificial variables to zero")
            T[-1, :] = 0
            T[-1, art_cols] = 1
            for k, b in enumerate(basis):
                if b in art_cols:
                    T[-1] -= T[k]
            st = run(1, allowed, 0)
            if st != "optimal" or T[-1, -1] < -1e-7:
                return SolverResult("infeasible", summary="Phase 1 ended with positive artificial variables: no feasible solution.",
                                    details={"iterations": iterations})
            # drive remaining (zero-level) artificials out of the basis
            for k, b in enumerate(list(basis)):
                if b in art_cols:
                    nz = [j for j in range(n + n_slack) if abs(T[k, j]) > 1e-9]
                    if nz:
                        j = nz[0]; T[k] /= T[k, j]
                        for r_ in range(mrows + 1):
                            if r_ != k:
                                T[r_] -= T[r_, j] * T[k]
                        basis[k] = j
            allowed[art_cols] = False
        progress.update(50, "Phase 2: optimising the real objective")
        # phase-2 objective row (maximise -c_min  <=> minimise c_min)
        T[-1, :] = 0
        T[-1, :n] = m.c  # row = -(max objective) = c_min
        for k, b in enumerate(basis):
            if abs(T[-1, b]) > 0:
                T[-1] -= T[-1, b] * T[k]
        st = run(2, allowed, len(iterations))
        if st == "unbounded":
            return SolverResult("unbounded", summary="Objective is unbounded.", details={"iterations": iterations})
        xfull = np.zeros(total)
        for k, b in enumerate(basis):
            xfull[b] = T[k, -1]
        x = xfull[:n] + shift
        obj_min = float(m.c @ x)
        obj = m.sign * obj_min
        reduced = dict(zip(names_full[:n + n_slack], T[-1, :n + n_slack]))
        progress.update(100, f"Simplex finished ({st}) in {len(iterations)} pivots")
        final_tab = {"columns": names_full[:n + n_slack] + ["RHS"],
                     "basis": [names_full[b] for b in basis],
                     "rows": [list(np.r_[T[k, :n + n_slack], T[k, -1]]) for k in range(mrows)],
                     "objective_row": list(np.r_[T[-1, :n + n_slack], T[-1, -1]])}
        sol = dict(zip(m.names, x))
        return SolverResult(st, obj, sol, {"iterations": iterations, "final_tableau": final_tab,
                                           "reduced_costs": reduced},
                            f"{st} after {len(iterations)} pivots, objective {obj:.6g}")


@register
class IntegerProgramming(_LinearBase):
    name = "integer_programming"
    title = "Mixed-Integer Programming (HiGHS branch-and-cut)"
    description = "Exact MILP solver for integer / binary / mixed models with time and gap limits."
    when_to_use = ("Any linear model with integer or yes/no decisions: facility location, set covering, "
                   "scheduling with binaries, capital budgeting, lot sizing, fixed costs.")
    input_doc = LP_DOC + '\nOptional: "time_limit": seconds, "mip_gap": relative gap (e.g. 0.01)'

    def solve(self, data, progress: Progress) -> SolverResult:
        m = parse_linear(data)
        progress.update(10, f"MILP: {int(m.integrality.sum())} integer of {len(m.names)} vars")
        cons = []
        if len(m.b_ub):
            cons.append(LinearConstraint(m.A_ub, -np.inf, m.b_ub))
        if len(m.b_eq):
            cons.append(LinearConstraint(m.A_eq, m.b_eq, m.b_eq))
        opts = {"disp": False, "time_limit": float(data.get("time_limit", 300))}
        if data.get("mip_gap") is not None:
            opts["mip_rel_gap"] = float(data["mip_gap"])
        t0 = time.time()
        res = milp(m.c, constraints=cons, integrality=m.integrality, bounds=Bounds(m.lb, m.ub), options=opts)
        progress.check()
        if res.x is None:
            return SolverResult({2: "infeasible", 3: "unbounded"}.get(res.status, "no_solution"), summary=res.message)
        x = np.where(m.integrality > 0, np.round(res.x), res.x)
        obj = m.sign * res.fun
        status = "optimal" if res.status == 0 else "feasible"
        progress.update(100, f"{status} in {time.time() - t0:.2f}s")
        sol = dict(zip(m.names, x))
        details = {"mip_gap": getattr(res, "mip_gap", None), "nodes": getattr(res, "mip_node_count", None),
                   "dual_bound": None if getattr(res, "mip_dual_bound", None) is None else m.sign * res.mip_dual_bound,
                   "solve_time_s": time.time() - t0}
        return SolverResult(status, obj, sol, details,
                            f"{status} objective {obj:.6g}: " +
                            ", ".join(f"{k}={v:.4g}" for k, v in sol.items() if abs(v) > 1e-9))


@register
class BranchAndBound(_LinearBase):
    name = "branch_and_bound"
    title = "Branch & Bound (LP relaxations, live tree statistics)"
    description = ("Didactic best-first branch & bound over LP relaxations. Streams nodes explored, "
                   "incumbent and best bound so you can watch the gap close.")
    when_to_use = ("Small/medium integer programs when the user wants to monitor or understand the B&B tree, "
                   "or asks explicitly for branch and bound.")
    input_doc = LP_DOC + '\nOptional: "max_nodes": int (default 20000), "time_limit": seconds'

    def solve(self, data, progress: Progress) -> SolverResult:
        m = parse_linear(data)
        if not m.integrality.any():
            progress.log("No integer variables: B&B reduces to a single LP.")
        max_nodes = int(data.get("max_nodes", 20000))
        tlim = float(data.get("time_limit", 300))
        t0 = time.time()
        root = _lp_relax(m)
        if root.status != 0:
            return SolverResult(_STATUS.get(root.status, "error"), summary=f"Root relaxation: {root.message}")
        best_x, best_val = None, math.inf
        heap = [(root.fun, 0, m.lb.copy(), m.ub.copy(), root.x)]
        counter, nodes, pruned = 1, 0, 0
        int_idx = np.where(m.integrality > 0)[0]
        while heap:
            progress.check()
            bound, _, lb, ub, x = heapq.heappop(heap)
            if bound >= best_val - 1e-9:
                pruned += 1
                continue
            nodes += 1
            frac = [(abs(x[i] - round(x[i])), i) for i in int_idx if abs(x[i] - round(x[i])) > 1e-6]
            if not frac:
                best_val, best_x = bound, x
                progress.log(f"Node {nodes}: new incumbent {m.sign * best_val:.6g}")
            else:
                _, i = max(frac)  # most fractional branching
                for new_lb, new_ub in ((lb[i], math.floor(x[i])), (math.ceil(x[i]), ub[i])):
                    l2, u2 = lb.copy(), ub.copy()
                    l2[i], u2[i] = new_lb, new_ub
                    if l2[i] > u2[i]:
                        continue
                    r = _lp_relax(m, l2, u2)
                    if r.status == 0 and r.fun < best_val - 1e-9:
                        heapq.heappush(heap, (r.fun, counter, l2, u2, r.x)); counter += 1
                    else:
                        pruned += 1
            gbound = min([h[0] for h in heap] + [best_val]) if heap else best_val
            gap = (abs(best_val - gbound) / max(1e-9, abs(best_val))) if math.isfinite(best_val) else None
            progress.metric(throttle=0.05, nodes=nodes, open_nodes=len(heap),
                            incumbent=m.sign * best_val if math.isfinite(best_val) else None,
                            best_bound=m.sign * gbound, gap=gap)
            pct = 100 * (1 - gap) if gap is not None else min(50, nodes / max_nodes * 100)
            progress.update(min(99, pct), f"{nodes} nodes, {len(heap)} open, gap "
                                          f"{'n/a' if gap is None else f'{gap:.2%}'}")
            if nodes >= max_nodes or time.time() - t0 > tlim:
                progress.log("Node/time limit reached; returning best incumbent.")
                break
        if best_x is None:
            return SolverResult("infeasible", summary="No integer-feasible solution found",
                                details={"nodes": nodes})
        x = np.where(m.integrality > 0, np.round(best_x), best_x)
        status = "optimal" if not heap else "feasible"
        obj = m.sign * best_val
        progress.update(100, f"B&B done: {status}")
        sol = dict(zip(m.names, x))
        return SolverResult(status, obj, sol,
                            {"nodes_explored": nodes, "nodes_pruned": pruned, "open_nodes": len(heap),
                             "root_relaxation": m.sign * root.fun, "time_s": time.time() - t0},
                            f"{status} objective {obj:.6g} after {nodes} nodes")
