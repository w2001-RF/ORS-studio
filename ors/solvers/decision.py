"""Decision analysis under uncertainty and two-person zero-sum games."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .base import Progress, Solver, SolverResult, as_matrix, register, require


@register
class DecisionAnalysis(Solver):
    name = "decision_analysis"
    title = "Decision Analysis (maximax, maximin, Laplace, Hurwicz, regret, EMV, EVPI)"
    category = "Decision & Game Theory"
    description = "Applies every classical decision criterion to a payoff table and reports EVPI when probabilities exist."
    when_to_use = "Choose among alternatives under uncertain states of nature (demand scenarios, investments)."
    input_doc = ('{ "alternatives": [...], "states": [...], "payoffs": [[...]] (rows=alternatives), '
                 '"probabilities": [...] (optional), "hurwicz_alpha": 0.6, "type": "profit" | "cost" }')
    example = {"alternatives": ["Large plant", "Small plant", "No plant"], "states": ["High demand", "Low demand"],
               "payoffs": [[200000, -180000], [100000, -20000], [0, 0]], "probabilities": [0.5, 0.5],
               "hurwicz_alpha": 0.6, "type": "profit"}

    def validate(self, data):
        super().validate(data)
        require(data, "payoffs")
        as_matrix(data["payoffs"], "payoffs")

    def solve(self, data, progress: Progress) -> SolverResult:
        M = as_matrix(data["payoffs"], "payoffs")
        alts = data.get("alternatives") or [f"A{i + 1}" for i in range(M.shape[0])]
        cost = data.get("type", "profit") == "cost"
        V = -M if cost else M
        a = float(data.get("hurwicz_alpha", 0.5))
        crit = {
            "maximax (optimistic)": V.max(1),
            "maximin (pessimistic)": V.min(1),
            "laplace (equal likelihood)": V.mean(1),
            f"hurwicz (alpha={a})": a * V.max(1) + (1 - a) * V.min(1),
            "minimax regret": -(V.max(0) - V).max(1),
        }
        res, best_emv = {}, None
        if data.get("probabilities") is not None:
            p = np.asarray(data["probabilities"], float)
            crit["expected value (EMV)"] = V @ p
            evwpi = (V.max(0) * p).sum()
            evpi = evwpi - (V @ p).max()
            res["EVPI"] = evpi
            res["EV_with_perfect_information"] = (-1 if cost else 1) * evwpi
        table = {}
        for k, score in crit.items():
            i = int(np.argmax(score))
            shown = -score if (cost or k == "minimax regret") else score
            if k == "minimax regret":
                shown = -score
            table[k] = {"best_alternative": alts[i], "value": float(shown[i]),
                        "scores": dict(zip(alts, shown.tolist()))}
        if "expected value (EMV)" in table:
            best_emv = table["expected value (EMV)"]
        progress.update(100, "Done")
        main = best_emv or table["maximin (pessimistic)"]
        return SolverResult("optimal", main["value"], {"recommendation": main["best_alternative"], "criteria": table},
                            res, "; ".join(f"{k}: {v['best_alternative']}" for k, v in table.items()))


@register
class ZeroSumGame(Solver):
    name = "zero_sum_game"
    title = "Two-person Zero-sum Game (saddle point / mixed strategies via LP)"
    category = "Decision & Game Theory"
    description = "Detects a pure saddle point; otherwise solves both players' optimal mixed strategies and game value by LP."
    when_to_use = "Competitive situations: pricing/advertising wars, strategic bidding, any payoff matrix between two rivals."
    input_doc = '{ "payoff_matrix": [[...]] (payoffs to the ROW player), "row_strategies": [...], "col_strategies": [...] }'
    example = {"row_strategies": ["Low price", "Medium", "High"], "col_strategies": ["TV", "Radio", "Web"],
               "payoff_matrix": [[3, -1, 2], [-2, 4, -1], [1, -2, 3]]}

    def validate(self, data):
        super().validate(data)
        require(data, "payoff_matrix")
        as_matrix(data["payoff_matrix"], "payoff_matrix")

    def solve(self, data, progress: Progress) -> SolverResult:
        A = as_matrix(data["payoff_matrix"], "payoff_matrix")
        m, n = A.shape
        rs = data.get("row_strategies") or [f"R{i + 1}" for i in range(m)]
        cs = data.get("col_strategies") or [f"C{j + 1}" for j in range(n)]
        maximin, minimax = A.min(1).max(), A.max(0).min()
        if abs(maximin - minimax) < 1e-12:
            i, j = int(A.min(1).argmax()), int(A.max(0).argmin())
            return SolverResult("optimal", maximin, {"saddle_point": True, "row_strategy": {rs[i]: 1.0},
                                                     "col_strategy": {cs[j]: 1.0}}, {},
                                f"Saddle point at ({rs[i]}, {cs[j]}), value {maximin:g}")
        shift = -A.min() + 1
        B = A + shift
        # row player: min sum x  s.t. B^T x >= 1
        r1 = linprog(np.ones(m), A_ub=-B.T, b_ub=-np.ones(n), bounds=(0, None), method="highs")
        r2 = linprog(-np.ones(n), A_ub=B, b_ub=np.ones(m), bounds=(0, None), method="highs")
        v = 1 / r1.x.sum()
        x, y = r1.x * v, r2.x / r2.x.sum()
        value = v - shift
        progress.update(100, "Done")
        return SolverResult("optimal", value, {"saddle_point": False, "row_strategy": dict(zip(rs, x)),
                                               "col_strategy": dict(zip(cs, y))},
                            {"lower_value_maximin": maximin, "upper_value_minimax": minimax},
                            f"Mixed-strategy game value {value:.4g}")
