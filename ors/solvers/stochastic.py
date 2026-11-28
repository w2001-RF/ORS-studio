"""Stochastic & analytical models: queueing, inventory (EOQ), Markov chains."""
from __future__ import annotations

import math

import numpy as np

from .base import Progress, Solver, SolverResult, as_matrix, register, require


@register
class Queueing(Solver):
    name = "queueing"
    title = "Queueing Theory (M/M/1, M/M/c, M/M/1/K, M/M/c optimisation)"
    category = "Stochastic Models"
    description = ("Steady-state performance (L, Lq, W, Wq, utilisation, P0, probability of waiting). "
                   "If server_cost and waiting_cost are given, finds the cost-optimal number of servers.")
    when_to_use = "Waiting lines: call centres, bank counters, toll booths, servers; how many servers to staff."
    input_doc = ('{ "model": "M/M/1" | "M/M/c" | "M/M/1/K", "arrival_rate": lambda, "service_rate": mu (per server), '
                 '"servers": c, "capacity": K, "server_cost": cost per server per time, '
                 '"waiting_cost": cost per customer per time, "max_servers": int }')
    example = {"model": "M/M/c", "arrival_rate": 20, "service_rate": 8, "servers": 3,
               "server_cost": 15, "waiting_cost": 25, "max_servers": 8}

    def validate(self, data):
        super().validate(data)
        require(data, "arrival_rate", "service_rate")
        if float(data["arrival_rate"]) <= 0 or float(data["service_rate"]) <= 0:
            raise ValueError("rates must be positive")

    @staticmethod
    def mmc(lam, mu, c):
        rho = lam / (c * mu)
        if rho >= 1:
            return None
        a = lam / mu
        s = sum(a ** n / math.factorial(n) for n in range(c))
        p0 = 1 / (s + a ** c / (math.factorial(c) * (1 - rho)))
        pw = a ** c / (math.factorial(c) * (1 - rho)) * p0
        lq = pw * rho / (1 - rho)
        wq = lq / lam
        return {"servers": c, "utilization": rho, "P0": p0, "P_wait": pw, "Lq": lq, "Wq": wq,
                "W": wq + 1 / mu, "L": lq + a}

    @staticmethod
    def mm1k(lam, mu, K):
        rho = lam / mu
        if abs(rho - 1) < 1e-12:
            probs = [1 / (K + 1)] * (K + 1)
        else:
            p0 = (1 - rho) / (1 - rho ** (K + 1))
            probs = [p0 * rho ** n for n in range(K + 1)]
        L = sum(n * p for n, p in enumerate(probs))
        lam_eff = lam * (1 - probs[K])
        Lq = L - (1 - probs[0])
        return {"capacity": K, "P0": probs[0], "P_block": probs[K], "effective_arrival_rate": lam_eff,
                "L": L, "Lq": Lq, "W": L / lam_eff, "Wq": Lq / lam_eff, "utilization": 1 - probs[0]}

    def solve(self, data, progress: Progress) -> SolverResult:
        lam, mu = float(data["arrival_rate"]), float(data["service_rate"])
        model = str(data.get("model", "M/M/1")).upper()
        if model == "M/M/1/K":
            r = self.mm1k(lam, mu, int(data.get("capacity", 10)))
            return SolverResult("optimal", r["W"], r, {"model": model},
                                f"M/M/1/K: L={r['L']:.3f}, W={r['W']:.3f}, blocking={r['P_block']:.2%}")
        c = int(data.get("servers", 1)) if model != "M/M/1" else 1
        base = self.mmc(lam, mu, c)
        details: dict = {"model": model}
        if "server_cost" in data and "waiting_cost" in data:
            cs, cw = float(data["server_cost"]), float(data["waiting_cost"])
            table = []
            c_min = max(1, math.floor(lam / mu) + 1)
            for k in range(c_min, int(data.get("max_servers", c_min + 10)) + 1):
                r = self.mmc(lam, mu, k)
                if r:
                    r["total_cost"] = cs * k + cw * r["L"]
                    table.append(r)
                progress.update(100 * k / int(data.get("max_servers", c_min + 10)), f"Evaluating c={k}")
            best = min(table, key=lambda r: r["total_cost"])
            details["cost_table"] = table
            details["optimal_servers"] = best["servers"]
            if base is None:
                base = best
        if base is None:
            return SolverResult("unstable", summary=f"System unstable: lambda >= c*mu ({lam} >= {c * mu}). Add servers.")
        s = (f"{model} with c={base['servers']}: utilisation {base['utilization']:.1%}, Lq={base['Lq']:.3f}, "
             f"Wq={base['Wq']:.4f}, W={base['W']:.4f}")
        if "optimal_servers" in details:
            s += f"; cost-optimal servers = {details['optimal_servers']}"
        return SolverResult("optimal", base["W"], base, details, s)


@register
class InventoryEOQ(Solver):
    name = "inventory_eoq"
    title = "Inventory (EOQ, planned shortages, quantity discounts, reorder point)"
    category = "Stochastic Models"
    description = ("Classic Wilson EOQ, EOQ with backorders, all-units quantity discounts, reorder point and "
                   "safety stock for a service level.")
    when_to_use = "How much and when to order: order quantity, reorder point, safety stock, discount decisions."
    input_doc = ('{ "annual_demand": D, "order_cost": S, "holding_cost": H per unit per year '
                 '(or "holding_rate": i with "unit_cost": C), "backorder_cost": per unit per year (optional), '
                 '"discounts": [{"min_qty": q, "unit_cost": c}] (optional), "lead_time_days": L, '
                 '"working_days": 250, "demand_std_daily": sigma (optional), "service_level": 0.95 }')
    example = {"annual_demand": 12000, "order_cost": 50, "holding_rate": 0.2, "unit_cost": 10,
               "lead_time_days": 5, "working_days": 300, "demand_std_daily": 8, "service_level": 0.95,
               "discounts": [{"min_qty": 0, "unit_cost": 10}, {"min_qty": 1000, "unit_cost": 9.6},
                             {"min_qty": 3000, "unit_cost": 9.3}]}

    def validate(self, data):
        super().validate(data)
        require(data, "annual_demand", "order_cost")
        if "holding_cost" not in data and not {"holding_rate", "unit_cost"} <= data.keys():
            raise ValueError("give 'holding_cost' or both 'holding_rate' and 'unit_cost'")

    def solve(self, data, progress: Progress) -> SolverResult:
        from scipy.stats import norm
        D, S = float(data["annual_demand"]), float(data["order_cost"])
        rate = data.get("holding_rate")
        def H(unit_cost):
            return float(rate) * unit_cost if rate is not None else float(data["holding_cost"])
        C = float(data.get("unit_cost", 0))
        details = {}
        if data.get("discounts"):
            options = []
            tiers = sorted(data["discounts"], key=lambda t: t["min_qty"])
            for k, t in enumerate(tiers):
                c = float(t["unit_cost"]); h = H(c)
                q = math.sqrt(2 * D * S / h)
                hi = tiers[k + 1]["min_qty"] - 1e-9 if k + 1 < len(tiers) else float("inf")
                q = min(max(q, t["min_qty"]), hi)
                if q <= 0:
                    continue
                tc = D * c + D / q * S + q / 2 * h
                options.append({"min_qty": t["min_qty"], "unit_cost": c, "order_qty": q, "total_cost": tc})
            best = min(options, key=lambda o: o["total_cost"])
            Q, C, h = best["order_qty"], best["unit_cost"], H(best["unit_cost"])
            details["discount_analysis"] = options
        else:
            h = H(C)
            Q = math.sqrt(2 * D * S / h)
        b = data.get("backorder_cost")
        max_short = 0.0
        if b:
            b = float(b)
            Q = math.sqrt(2 * D * S / h * (h + b) / b)
            max_short = Q * h / (h + b)
            details["max_backorder"] = max_short
        total = D * C + D / Q * S + (Q - max_short) ** 2 / (2 * Q) * h + (max_short ** 2 / (2 * Q) * b if b else 0)
        days = float(data.get("working_days", 365))
        d_daily = D / days
        L = float(data.get("lead_time_days", 0))
        ss = 0.0
        if data.get("demand_std_daily"):
            z = norm.ppf(float(data.get("service_level", 0.95)))
            ss = z * float(data["demand_std_daily"]) * math.sqrt(L)
            details["z"] = z
        rop = d_daily * L + ss
        sol = {"order_quantity": Q, "orders_per_year": D / Q, "cycle_time_days": Q / d_daily,
               "reorder_point": rop, "safety_stock": ss, "unit_cost": C}
        details.update({"annual_ordering_cost": D / Q * S, "annual_holding_cost": (Q / 2 - max_short) * h + ss * h,
                        "annual_purchase_cost": D * C})
        progress.update(100, "Done")
        return SolverResult("optimal", total + ss * h, sol, details,
                            f"Order {Q:.0f} units ({D / Q:.1f} orders/yr), reorder at {rop:.0f}, "
                            f"total annual cost {total + ss * h:,.2f}")


@register
class MarkovChain(Solver):
    name = "markov_chain"
    title = "Markov Chains (n-step, steady state, absorbing analysis)"
    category = "Stochastic Models"
    description = ("Distribution after n steps, stationary distribution, mean recurrence times; for absorbing "
                   "chains the fundamental matrix, expected steps to absorption and absorption probabilities.")
    when_to_use = "Brand switching, customer churn, machine states, credit ratings, accounts receivable ageing."
    input_doc = ('{ "states": [...], "transition_matrix": [[...]] (rows sum to 1), '
                 '"initial_distribution": [...] (optional), "steps": n (optional) }')
    example = {"states": ["BrandA", "BrandB", "BrandC"],
               "transition_matrix": [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.3, 0.6]],
               "initial_distribution": [0.4, 0.35, 0.25], "steps": 3}

    def validate(self, data):
        super().validate(data)
        require(data, "transition_matrix")
        P = as_matrix(data["transition_matrix"], "transition_matrix")
        if P.shape[0] != P.shape[1] or not np.allclose(P.sum(1), 1, atol=1e-6) or (P < 0).any():
            raise ValueError("transition_matrix must be square, non-negative, rows summing to 1")

    def solve(self, data, progress: Progress) -> SolverResult:
        P = as_matrix(data["transition_matrix"], "transition_matrix")
        n = len(P)
        states = data.get("states") or [f"S{i}" for i in range(n)]
        out, details = {}, {}
        if data.get("initial_distribution") is not None:
            pi0 = np.asarray(data["initial_distribution"], float)
            steps = int(data.get("steps", 1))
            hist, cur = [pi0], pi0
            for _ in range(steps):
                cur = cur @ P; hist.append(cur)
            out["distribution_after_steps"] = dict(zip(states, cur))
            details["trajectory"] = [dict(zip(states, h)) for h in hist]
        absorbing = [i for i in range(n) if abs(P[i, i] - 1) < 1e-12]
        if absorbing and len(absorbing) < n:
            tr = [i for i in range(n) if i not in absorbing]
            Q, R = P[np.ix_(tr, tr)], P[np.ix_(tr, absorbing)]
            N = np.linalg.inv(np.eye(len(tr)) - Q)
            out["expected_steps_to_absorption"] = dict(zip([states[i] for i in tr], N.sum(1)))
            B = N @ R
            out["absorption_probabilities"] = {states[t]: dict(zip([states[a] for a in absorbing], B[k]))
                                               for k, t in enumerate(tr)}
            details["fundamental_matrix"] = N
        else:
            A = np.vstack([P.T - np.eye(n), np.ones(n)])
            b = np.r_[np.zeros(n), 1]
            pi = np.linalg.lstsq(A, b, rcond=None)[0]
            out["steady_state"] = dict(zip(states, pi))
            out["mean_recurrence_time"] = dict(zip(states, [1 / p if p > 1e-12 else None for p in pi]))
        progress.update(100, "Done")
        return SolverResult("optimal", None, out, details,
                            "Steady state: " + ", ".join(f"{k}={v:.3f}" for k, v in out.get("steady_state", {}).items())
                            if "steady_state" in out else "Absorbing chain analysed")
