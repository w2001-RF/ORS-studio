"""Combinatorial optimisation: knapsack, assignment, transportation, TSP."""
from __future__ import annotations

import math
import random
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from . import native
from .base import Progress, Solver, SolverResult, as_matrix, register, require


@register
class Knapsack(Solver):
    name = "knapsack"
    title = "Knapsack (dynamic programming, 0/1 and bounded)"
    category = "Combinatorial Optimization"
    description = "Exact DP over capacity. Bounded quantities handled by binary splitting. Weights are scaled to integers."
    when_to_use = "Select items/projects under one budget or capacity to maximise value: capital budgeting, cargo loading."
    input_doc = ('{ "capacity": number, "items": [{"name": str, "value": number, "weight": number >= 0, '
                 '"quantity": int (optional, default 1)}], "precision": int (optional) number of decimals used to '
                 'scale weights to integers; default: inferred from the data, giving an exact optimum. A smaller '
                 'value rounds weights up and the capacity down: the result stays feasible but is marked "feasible" }')
    example = {"capacity": 50, "items": [
        {"name": "A", "value": 60, "weight": 10}, {"name": "B", "value": 100, "weight": 20},
        {"name": "C", "value": 120, "weight": 30}, {"name": "D", "value": 40, "weight": 15, "quantity": 2}]}
    MAX_CELLS = 5_000_000

    @staticmethod
    def _decimal(value, field: str) -> Decimal:
        try:
            d = Decimal(str(value))
        except (InvalidOperation, ValueError) as e:
            raise ValueError(f"{field} must be a number, got {value!r}") from e
        if not d.is_finite():
            raise ValueError(f"{field} must be a finite number, got {value!r}")
        return d

    @staticmethod
    def _places(d: Decimal) -> int:
        return max(0, -d.normalize().as_tuple().exponent)

    def validate(self, data):
        super().validate(data)
        require(data, "capacity", "items")
        if self._decimal(data["capacity"], "capacity") < 0:
            raise ValueError(f"capacity must be >= 0, got {data['capacity']}")
        for it in data["items"]:
            require(it, "name", "value", "weight")
            if self._decimal(it["weight"], f"weight of item {it['name']!r}") < 0:
                raise ValueError(f"weight of item {it['name']!r} must be >= 0, got {it['weight']}")
        if "precision" in data and (not isinstance(data["precision"], int) or data["precision"] < 0):
            raise ValueError(f"precision must be a non-negative integer, got {data['precision']!r}")

    def solve(self, data, progress: Progress) -> SolverResult:
        capacity = self._decimal(data["capacity"], "capacity")
        weights = [self._decimal(it["weight"], "weight") for it in data["items"]]
        if "precision" in data:
            places = int(data["precision"])
        else:
            places = max(self._places(d) for d in [capacity, *weights])
        scale = Decimal(10) ** places
        cap_exact, w_exact = capacity * scale, [w * scale for w in weights]
        cap = int(cap_exact.to_integral_value(ROUND_FLOOR))
        scaled = [int(w.to_integral_value(ROUND_CEILING)) for w in w_exact]
        rounded = cap != cap_exact or any(w != e for w, e in zip(scaled, w_exact))
        if cap > self.MAX_CELLS:
            raise ValueError(f"capacity*10^precision = {cap} is too large for the DP (>5e6) at precision {places}; "
                             "pass a smaller 'precision' (weights are then rounded up and the result is marked "
                             "feasible) or use integer_programming")
        pieces = []  # (item_index, multiplicity, value, weight)
        for i, it in enumerate(data["items"]):
            q, k = int(it.get("quantity", 1)), 1
            w, v = scaled[i], float(it["value"])
            while q > 0:
                take = min(k, q)
                pieces.append((i, take, v * take, w * take)); q -= take; k *= 2
        best = np.zeros(cap + 1)
        keep = np.zeros((len(pieces), cap + 1), dtype=bool)
        for p, (_, _, v, w) in enumerate(pieces):
            progress.check()
            if w <= cap:
                cand = best[:cap + 1 - w] + v
                improve = cand > best[w:]
                keep[p, w:] = improve
                best[w:] = np.where(improve, cand, best[w:])
            progress.update(100 * (p + 1) / len(pieces), f"Item piece {p + 1}/{len(pieces)}")
            progress.metric(piece=p + 1, best_value=float(best[cap]))
        c, counts = cap, [0] * len(data["items"])
        for p in range(len(pieces) - 1, -1, -1):
            if keep[p, c]:
                i, mult, _, w = pieces[p]; counts[i] += mult; c -= w
        chosen = {data["items"][i]["name"]: n for i, n in enumerate(counts) if n}
        used = float(sum((w * n for w, n in zip(weights, counts)), Decimal(0)))
        status = "feasible" if rounded else "optimal"
        if rounded:
            progress.log(f"precision {places} rounds weights up and capacity down: the result is feasible, "
                         "possibly not optimal")
        return SolverResult(status, float(best[cap]), {"selected": chosen},
                            {"capacity_used": used, "capacity": float(data["capacity"])},
                            f"Value {best[cap]:g} using {used:g}/{data['capacity']} capacity: {chosen}")


@register
class Assignment(Solver):
    name = "assignment"
    title = "Assignment Problem (Hungarian / Jonker-Volgenant)"
    category = "Combinatorial Optimization"
    description = "Optimal one-to-one matching of agents to tasks; rectangular matrices allowed."
    when_to_use = "Assign workers to jobs, machines to tasks, drivers to routes (each used at most once)."
    input_doc = ('{ "cost_matrix": [[...], ...] (rows=agents, cols=tasks), "row_labels": [...], '
                 '"col_labels": [...], "sense": "min" | "max", "forbidden": [[row, col], ...] (optional, 0-based '
                 'indices inside the matrix) }')
    example = {"sense": "min", "row_labels": ["Ali", "Sara", "Omar"], "col_labels": ["J1", "J2", "J3"],
               "cost_matrix": [[9, 2, 7], [6, 4, 3], [5, 8, 1]]}

    def validate(self, data):
        super().validate(data)
        require(data, "cost_matrix")
        rows, cols = as_matrix(data["cost_matrix"], "cost_matrix").shape
        forbidden = data.get("forbidden", [])
        if not isinstance(forbidden, list):
            raise ValueError("forbidden must be a list of [row, col] pairs")
        for cell in forbidden:
            ok = (isinstance(cell, (list, tuple)) and len(cell) == 2
                  and all(isinstance(v, int) and not isinstance(v, bool) for v in cell))
            if not ok:
                raise ValueError(f"forbidden entries must be [row, col] pairs of integers, got {cell!r}")
            if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
                raise ValueError(f"forbidden cell {list(cell)} is outside the {rows}x{cols} cost_matrix "
                                 f"(0-based: row 0..{rows - 1}, col 0..{cols - 1})")

    def solve(self, data, progress: Progress) -> SolverResult:
        C = as_matrix(data["cost_matrix"], "cost_matrix")
        maximize = str(data.get("sense", "min")).startswith("max")
        work = C.copy()
        big = (np.abs(C).max() + 1) * C.size * 10
        for r, c in data.get("forbidden", []):
            work[r, c] = -big if maximize else big
        rows = data.get("row_labels") or [f"R{i + 1}" for i in range(C.shape[0])]
        cols = data.get("col_labels") or [f"C{j + 1}" for j in range(C.shape[1])]
        progress.update(30, "Running Hungarian algorithm")
        r_idx, c_idx = linear_sum_assignment(work, maximize=maximize)
        banned = {(int(r), int(c)) for r, c in data.get("forbidden", [])}
        if banned & set(zip(r_idx.tolist(), c_idx.tolist())):
            progress.update(100, "Infeasible")
            return SolverResult("infeasible", summary=(
                f"No complete assignment of {min(C.shape)} pair(s) avoids the {len(banned)} forbidden pair(s): "
                "every way to match rows to distinct columns uses a forbidden pair. Remove some forbidden pairs."))
        pairs = [{"row": rows[r], "col": cols[c], "value": C[r, c]} for r, c in zip(r_idx, c_idx)]
        total = float(C[r_idx, c_idx].sum())
        progress.update(100, "Done")
        return SolverResult("optimal", total, {"assignment": pairs},
                            {"unassigned_rows": [rows[i] for i in range(len(rows)) if i not in r_idx],
                             "unassigned_cols": [cols[j] for j in range(len(cols)) if j not in c_idx]},
                            "Total " + ("value" if maximize else "cost") + f" {total:g}: " +
                            ", ".join(f"{p['row']}->{p['col']}" for p in pairs))


@register
class Transportation(Solver):
    name = "transportation"
    title = "Transportation Problem (Vogel initial solution + exact optimum)"
    category = "Combinatorial Optimization"
    description = ("Balances supply/demand with a dummy source or destination, builds Vogel's Approximation "
                   "Method (VAM) starting solution, then solves to optimality with the network simplex LP.")
    when_to_use = "Ship goods from sources (plants) to destinations (markets) at minimum cost given supplies and demands."
    input_doc = ('{ "supply": {"source": qty}, "demand": {"dest": qty}, '
                 '"costs": [[...]] (rows follow supply order, cols follow demand order) }')
    example = {"supply": {"Casablanca": 300, "Tanger": 400, "Agadir": 500},
               "demand": {"Rabat": 250, "Fes": 350, "Marrakech": 400, "Oujda": 200},
               "costs": [[3, 1, 7, 4], [2, 6, 5, 9], [8, 3, 3, 2]]}

    def validate(self, data):
        super().validate(data)
        require(data, "supply", "demand", "costs")
        C = as_matrix(data["costs"], "costs")
        if C.shape != (len(data["supply"]), len(data["demand"])):
            raise ValueError(f"costs must be {len(data['supply'])}x{len(data['demand'])}, got {C.shape}")

    @staticmethod
    def vogel(C, s, d):
        s, d = s.copy(), d.copy()
        X = np.zeros_like(C)
        rows, cols = set(range(len(s))), set(range(len(d)))
        while rows and cols:
            def pen(vals):
                v = sorted(vals)
                return v[1] - v[0] if len(v) > 1 else v[0]
            rp = {i: pen([C[i, j] for j in cols]) for i in rows}
            cp = {j: pen([C[i, j] for i in rows]) for j in cols}
            i_best, j_best = max(rp, key=rp.get), max(cp, key=cp.get)
            if rp[i_best] >= cp[j_best]:
                i = i_best; j = min(cols, key=lambda jj: C[i, jj])
            else:
                j = j_best; i = min(rows, key=lambda ii: C[ii, j])
            q = min(s[i], d[j]); X[i, j] = q; s[i] -= q; d[j] -= q
            if s[i] <= 1e-12:
                rows.discard(i)
            elif d[j] <= 1e-12:
                cols.discard(j)
            else:
                rows.discard(i)
        return X

    def solve(self, data, progress: Progress) -> SolverResult:
        src, dst = list(data["supply"]), list(data["demand"])
        s = np.array([float(data["supply"][k]) for k in src])
        d = np.array([float(data["demand"][k]) for k in dst])
        C = as_matrix(data["costs"], "costs")
        diff = s.sum() - d.sum()
        if diff > 1e-9:
            dst.append("DUMMY_DEST"); d = np.r_[d, diff]; C = np.c_[C, np.zeros(len(s))]
            progress.log(f"Supply exceeds demand by {diff:g}: dummy destination added")
        elif diff < -1e-9:
            src.append("DUMMY_SOURCE"); s = np.r_[s, -diff]; C = np.r_[C, np.zeros((1, len(d)))]
            progress.log(f"Demand exceeds supply by {-diff:g}: dummy source added (unmet demand)")
        progress.update(20, "Vogel's approximation method")
        X0 = self.vogel(C, s, d)
        vam_cost = float((X0 * C).sum())
        progress.metric(stage=1, cost=vam_cost)
        progress.log(f"VAM initial cost: {vam_cost:g}")
        m, n = C.shape
        A_eq = np.zeros((m + n, m * n))
        for i in range(m):
            A_eq[i, i * n:(i + 1) * n] = 1
        for j in range(n):
            A_eq[m + j, j::n] = 1
        progress.update(60, "Optimising (network simplex via HiGHS)")
        res = linprog(C.ravel(), A_eq=A_eq, b_eq=np.r_[s, d], bounds=(0, None), method="highs")
        if res.status != 0:
            return SolverResult("error", summary=res.message)
        X = res.x.reshape(m, n)
        progress.metric(stage=2, cost=res.fun)
        u, v = res.eqlin.marginals[:m], res.eqlin.marginals[m:]
        alloc = [{"from": src[i], "to": dst[j], "quantity": X[i, j], "unit_cost": C[i, j]}
                 for i in range(m) for j in range(n) if X[i, j] > 1e-9]
        progress.update(100, "Optimal")
        return SolverResult("optimal", res.fun, {"shipments": alloc},
                            {"vam_initial_cost": vam_cost, "improvement_vs_vam": vam_cost - res.fun,
                             "vam_allocation": X0.tolist(), "dual_u_sources": dict(zip(src, u)),
                             "dual_v_destinations": dict(zip(dst, v))},
                            f"Minimum transport cost {res.fun:g} (VAM start was {vam_cost:g})")


@register
class TSP(Solver):
    name = "tsp"
    title = "Travelling Salesman (Held-Karp exact / 2-opt + simulated annealing)"
    category = "Combinatorial Optimization"
    description = ("Exact Held-Karp dynamic programming up to 13 cities; otherwise nearest-neighbour start, "
                   "2-opt local search and simulated annealing with live tour length.")
    when_to_use = "Shortest round trip visiting every location once: delivery tour, drilling sequence, sales visits."
    input_doc = ('{ "distance_matrix": [[...]] with "labels": [...]  OR  "coordinates": [{"name": str, "x": n, "y": n}], '
                 '"method": "auto" | "exact" | "heuristic", "iterations": int (SA, default 20000), "return_to_start": true }')
    example = {"coordinates": [{"name": n, "x": x, "y": y} for n, x, y in
                               [("Depot", 0, 0), ("A", 2, 6), ("B", 5, 2), ("C", 6, 6), ("D", 8, 3),
                                ("E", 1, 3), ("F", 4, 8), ("G", 7, 9)]], "method": "auto"}

    def validate(self, data):
        super().validate(data)
        if "distance_matrix" not in data and "coordinates" not in data:
            raise ValueError("provide 'distance_matrix' or 'coordinates'")
        if "distance_matrix" in data:
            D = as_matrix(data["distance_matrix"], "distance_matrix")
            if D.shape[0] != D.shape[1]:
                raise ValueError("distance_matrix must be square")
        else:
            pts = data["coordinates"]
            if not isinstance(pts, list) or not pts:
                raise ValueError("coordinates must be a non-empty list of {\"name\", \"x\", \"y\"} objects")
            for p in pts:
                if not isinstance(p, dict) or not {"name", "x", "y"} <= p.keys():
                    raise ValueError(f"each entry of coordinates needs \"name\", \"x\" and \"y\", got {p!r}")

    def solve(self, data, progress: Progress) -> SolverResult:
        if "distance_matrix" in data:
            D = as_matrix(data["distance_matrix"], "distance_matrix")
            labels = data.get("labels") or [str(i) for i in range(len(D))]
        else:
            pts = data["coordinates"]
            labels = [p["name"] for p in pts]
            xy = np.array([[p["x"], p["y"]] for p in pts], float)
            D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        n = len(D)
        method = data.get("method", "auto")
        if n <= 2:
            return SolverResult("optimal", float(D[0, 1] + D[1, 0] if n == 2 else 0), {"tour": labels + labels[:1]})
        if method == "exact" or (method == "auto" and n <= 13):
            tour, length, engine = self._held_karp(D, progress)
            status = "optimal"
        else:
            tour, length, engine = self._heuristic(D, progress, int(data.get("iterations", 20000)),
                                                   data.get("seed", 42))
            status = "feasible"
        named = [labels[i] for i in tour] + [labels[tour[0]]]
        progress.update(100, f"Tour length {length:g}")
        return SolverResult(status, length, {"tour": named},
                            {"method": "held_karp" if status == "optimal" else "nn+2opt+sa", "engine": engine},
                            f"{'Optimal' if status == 'optimal' else 'Best found'} tour length {length:.4g}: {' -> '.join(named)}")

    @staticmethod
    def _length(D, t):
        return float(sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t))))

    @staticmethod
    def _reversal_delta(D, t, i, k, symmetric):
        """Change in tour length when t[i..k] is reversed. On an asymmetric matrix the arcs inside the
        segment change direction too, so their cost difference is added (O(k - i) instead of O(1))."""
        a, b, c, d = t[i - 1], t[i], t[k], t[(k + 1) % len(t)]
        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
        if not symmetric:
            delta += sum(D[t[j + 1], t[j]] - D[t[j], t[j + 1]] for j in range(i, k))
        return delta

    def _held_karp(self, D, progress):
        n = len(D)
        rs = native.lib()
        if rs is not None and n <= 20:

            def report(pct, states):
                progress.check()
                progress.update(pct * 0.99, f"Held-Karp (Rust): {states:,} states")
                progress.metric(throttle=0.1, states=states)
            tour, length = rs.held_karp(D.tolist(), report)
            return list(tour), float(length), native.engine()
        layer = {((1 | (1 << j)), j): (D[0, j], 0) for j in range(1, n)}
        layers = [layer]
        for size in range(3, n + 1):
            progress.check()
            progress.update(100 * size / (n + 1), f"Held-Karp: subsets of size {size}/{n}")
            new = {}
            for (mask, last), (cost, _) in layer.items():
                for nxt in range(1, n):
                    if (mask >> nxt) & 1:
                        continue
                    key, c = (mask | (1 << nxt), nxt), cost + D[last, nxt]
                    if key not in new or c < new[key][0]:
                        new[key] = (c, last)
            layer = new
            layers.append(layer)
            progress.metric(subset_size=size, states=len(layer))
        best, last = min((v[0] + D[k[1], 0], k[1]) for k, v in layer.items())
        mask, tour, cur = (1 << n) - 1, [], last
        for L in reversed(layers):
            tour.append(cur)
            prev = L[(mask, cur)][1]
            mask ^= 1 << cur
            cur = prev
        tour.append(0)
        return tour[::-1], float(best), "Python"

    def _heuristic(self, D, progress, iterations, seed):
        n = len(D)
        rs = native.lib()
        if rs is not None:

            def report(it, best, cur, T):
                progress.check()
                progress.update(100 * it / max(1, iterations), f"SA iteration {it}, best {best:.4g}")
                progress.metric(iteration=it, best_length=best, current_length=cur, temperature=T)
            tour, length, nn, two = rs.tsp_heuristic(D.tolist(), iterations, int(seed) & (2**64 - 1),
                                                     progress.check, report)
            progress.log(f"Nearest neighbour tour: {nn:.4g}")
            progress.log(f"After 2-opt: {two:.4g}")
            return list(tour), float(length), native.engine()
        rng, symmetric = random.Random(seed), bool(np.array_equal(D, D.T))
        tour, seen = [0], {0}
        while len(tour) < n:
            nxt = min((j for j in range(n) if j not in seen), key=lambda j: D[tour[-1], j])
            tour.append(nxt); seen.add(nxt)
        best = cur = self._length(D, tour)
        best_t = tour[:]
        progress.log(f"Nearest neighbour tour: {cur:.4g}")
        improved = True
        while improved:  # 2-opt
            progress.check()
            improved = False
            for i in range(1, n - 1):
                for k in range(i + 1, n):
                    delta = self._reversal_delta(D, tour, i, k, symmetric)
                    if delta < -1e-10:
                        tour[i:k + 1] = reversed(tour[i:k + 1]); cur += delta; improved = True
        best, best_t = cur, tour[:]
        progress.log(f"After 2-opt: {best:.4g}")
        T = max(1e-9, cur / n * 0.5)
        for it in range(iterations):
            if it % 200 == 0:
                progress.check()
                progress.update(100 * it / iterations, f"SA iteration {it}, best {best:.4g}")
                progress.metric(iteration=it, best_length=best, current_length=cur, temperature=T)
            i, k = sorted(rng.sample(range(1, n), 2))
            delta = self._reversal_delta(D, tour, i, k, symmetric)
            if delta < 0 or rng.random() < math.exp(-delta / T):
                tour[i:k + 1] = reversed(tour[i:k + 1]); cur += delta
                if cur < best - 1e-10:
                    best, best_t = cur, tour[:]
            T *= 0.9995
        return best_t, self._length(D, best_t), "Python"
