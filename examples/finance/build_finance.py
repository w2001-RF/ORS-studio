"""Build the Casablanca Stock Exchange finance examples, one OR Studio input file per use case.

  allocation_markowitz.json      nonlinear_programming  Markowitz: min variance for a target return (QP)
  allocation_cardinality_ga.json genetic_algorithm      Markowitz with "at most K stocks" (non-convex, metaheuristic)
  execution_vwap.json            nonlinear_programming  sell a large block over the day (Almgren-Chriss, VWAP cap)
  arbitrage_lp.json              linear_programming     best currency round trip from MAD (triangular arbitrage)
  arbitrage_detect.json          shortest_path          same market as a -log(rate) graph: negative cycle = arbitrage
  risk_cvar_rebalancing.json     integer_programming    buy/sell shares this month, Monte-Carlo scenarios, 95% CVaR

Derivative pricing has no solver in OR Studio: see binomial_option.py in this folder.
All market data below is ILLUSTRATIVE. Replace it with today's quotes and your own estimates.

Usage:  python examples/finance/build_finance.py [--out-dir examples/finance] [--seed 7]
Then:   python examples/finance/run_all.py   (or: python cli.py run <solver> <file>)"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

MASI_MU, MASI_VOL = 0.08, 0.14   # yearly expected return / volatility of the MASI index (assumption)
FEE = 0.006                      # all-in trading cost per side: brokerage + exchange + settlement + VAT (assumption)

# ticker, company, sector, indicative price (DH), expected yearly return, yearly volatility, beta to the MASI
STOCKS = [
    ("IAM", "Itissalat Al-Maghrib (Maroc Telecom)", "Telecom", 95.0, 0.06, 0.18, 0.8),
    ("ATW", "Attijariwafa Bank", "Banks", 690.0, 0.10, 0.20, 1.1),
    ("BCP", "Banque Centrale Populaire", "Banks", 290.0, 0.09, 0.19, 1.0),
    ("BOA", "Bank of Africa", "Banks", 230.0, 0.09, 0.22, 1.1),
    ("LHM", "LafargeHolcim Maroc", "Building materials", 1950.0, 0.09, 0.22, 0.9),
    ("CSR", "Cosumar", "Agri-food", 190.0, 0.07, 0.17, 0.7),
    ("MNG", "Managem", "Mining", 4500.0, 0.14, 0.35, 1.3),
    ("TQM", "Taqa Morocco", "Utilities", 1500.0, 0.08, 0.20, 0.8),
    ("LBV", "Label'Vie", "Distribution", 4500.0, 0.09, 0.24, 0.9),
    ("MSA", "Marsa Maroc", "Transport", 700.0, 0.12, 0.28, 1.2),
    ("ADH", "Douja Prom Addoha", "Real estate", 35.0, 0.11, 0.40, 1.5),
    ("TGC", "TGCC", "Construction", 700.0, 0.13, 0.33, 1.3),
]
BOND = ("BDT", "Moroccan Treasury bond fund (OPCVM obligataire)", "Bonds", 100.0, 0.035, 0.03, 0.0)
DISCLAIMER = "Illustrative data and a decision-support example, not investment advice."


def idio_vol(vol: float, beta: float) -> float:
    return math.sqrt(max(vol**2 - (beta * MASI_VOL) ** 2, 0.01**2))


def covariance(assets) -> np.ndarray:
    """One-factor (MASI) covariance: beta_i beta_j var_m + idiosyncratic variance on the diagonal."""
    b = np.array([a[6] for a in assets])
    cov = np.outer(b, b) * MASI_VOL**2
    cov[np.diag_indices_from(cov)] += [idio_vol(a[5], a[6]) ** 2 for a in assets]
    return cov


def quad(cov: np.ndarray, names: list[str]) -> str:
    terms = [f"{cov[i, i]:.6f}*{names[i]}**2" for i in range(len(names))]
    terms += [f"{2 * cov[i, j]:.6f}*{names[i]}*{names[j]}" for i in range(len(names)) for j in range(i + 1, len(names))]
    return " + ".join(terms)


def markowitz(target: float = 0.08, max_stock: float = 0.25, max_banks: float = 0.40) -> dict:
    assets = [s for s in STOCKS if s[0] in {"IAM", "ATW", "BCP", "LHM", "CSR", "MNG", "TQM", "MSA"}] + [BOND]
    names = [f"w_{a[0].lower()}" for a in assets]
    return {
        "title": "Allocation de portefeuille (Markowitz) : variance minimale pour un rendement cible",
        "notes": [f"w_x = share of the portfolio in asset x. Minimise yearly variance s.t. expected return >= "
                  f"{target:.0%}, fully invested, no short selling, max {max_stock:.0%} per stock, "
                  f"max {max_banks:.0%} in banks, bonds up to 100%.",
                  "Re-run with several targets to draw the efficient frontier. " + DISCLAIMER],
        "assets": [{"ticker": a[0], "name": a[1], "sector": a[2], "expected_return": a[4], "volatility": a[5],
                    "beta": a[6]} for a in assets],
        "sense": "min",
        "objective": quad(covariance(assets), names),
        "variables": [{"name": n, "low": 0, "up": 1.0 if a is BOND else max_stock, "init": 1 / len(names)}
                      for n, a in zip(names, assets)],
        "constraints": [
            {"expr": " + ".join(names), "sense": "=", "rhs": 1},
            {"expr": " + ".join(f"{a[4]}*{n}" for n, a in zip(names, assets)), "sense": ">=", "rhs": target},
            {"expr": " + ".join(n for n, a in zip(names, assets) if a[2] == "Banks"), "sense": "<=",
             "rhs": max_banks},
        ],
        "multistart": 6,
    }


def cardinality_ga(k_max: int = 4, risk_aversion: float = 3.0, max_weight: float = 0.40) -> dict:
    assets = STOCKS[:8]
    t = [a[0].lower() for a in assets]
    s = "(" + " + ".join(f"a_{x}*z_{x}" for x in t) + ")"
    cov = covariance(assets)
    q = " + ".join(f"{cov[i, j] * (1 if i == j else 2):.6f}*a_{t[i]}*z_{t[i]}*a_{t[j]}*z_{t[j]}"
                   for i in range(len(t)) for j in range(i, len(t)))
    ret = " + ".join(f"{a[4]}*a_{x}*z_{x}" for a, x in zip(assets, t))
    return {
        "title": "Allocation avec au plus K actions (cardinalité) : métaheuristique",
        "notes": [f"z_x = 1 if stock x is held, a_x = raw size; weight w_x = a_x z_x / sum(a z). Hold {k_max - 1} "
                  f"to {k_max} stocks, max {max_weight:.0%} each. Minimise variance - {risk_aversion} x return "
                  "(mean-variance utility).",
                  "The 'at most K assets' rule makes the problem non-convex, so a genetic algorithm is used. "
                  "Report weights as a_x z_x / sum(a z). " + DISCLAIMER],
        "assets": [{"ticker": a[0], "name": a[1], "expected_return": a[4], "volatility": a[5]} for a in assets],
        "sense": "min",
        "objective": f"({q}) / {s}**2 - {risk_aversion}*({ret}) / {s}",
        "variables": [v for x in t for v in ({"name": f"a_{x}", "low": 0.05, "up": 1},
                                              {"name": f"z_{x}", "low": 0, "up": 1, "type": "integer"})],
        "constraints": [{"expr": " + ".join(f"z_{x}" for x in t), "sense": "<=", "rhs": k_max},
                        {"expr": " + ".join(f"z_{x}" for x in t), "sense": ">=", "rhs": k_max - 1}]
                       + [{"expr": f"a_{x}*z_{x} - {max_weight}*{s}", "sense": "<=", "rhs": 0} for x in t],
        "population": 200, "generations": 400, "mutation_rate": 0.2, "seed": 1,
    }


def execution(shares: int = 10_000, adv: int = 60_000, eta: float = 0.05, risk_aversion: float = 2.5e-5,
              max_participation: float = 0.25) -> dict:
    tic, name, _, price, _, vol, _ = STOCKS[1]           # Attijariwafa Bank
    slots = [f"{9 + (30 + 30 * k) // 60:02d}:{(30 + 30 * k) % 60:02d}" for k in range(12)]   # 09:30 .. 15:00
    profile = np.array([1.8, 1.2, 1.0, 0.8, 0.7, 0.6, 0.6, 0.7, 0.8, 1.0, 1.3, 2.5])          # U-shaped volume
    volume = np.round(adv * profile / profile.sum())
    sigma_slot = vol / math.sqrt(252 * 12)
    x = [f"x{k + 1}" for k in range(12)]
    impact = " + ".join(f"{price * eta / v:.6f}*{xi}**2" for xi, v in zip(x, volume))
    remaining = [f"({shares} - " + " - ".join(x[: k + 1]) + ")" for k in range(11)]
    risk = f"{risk_aversion * (price * sigma_slot) ** 2:.8f}*(" + " + ".join(f"{r}**2" for r in remaining) + ")"
    vwap = shares * volume / volume.sum()
    return {
        "title": f"Exécution d'ordre : vendre {shares} actions {tic} dans la journée (slippage minimal)",
        "notes": [f"x_k = shares sold in half-hour slot k (Casablanca continuous session 09:30-15:30). "
                  f"Expected volume {adv} shares/day, U-shaped intraday profile.",
                  f"Cost = temporary impact price*eta*x_k^2/V_k (eta {eta}) + risk aversion {risk_aversion} x "
                  "variance of the unsold position (Almgren-Chriss). Each slot <= "
                  f"{max_participation:.0%} of its volume (VWAP-style participation cap).",
                  "Discrete-time optimal control solved as a QP; TWAP = equal slices, VWAP = slices "
                  "proportional to volume. " + DISCLAIMER],
        "stock": {"ticker": tic, "name": name, "price_dh": price, "volatility_year": vol},
        "slots": [{"var": xi, "start": s, "expected_volume": int(v), "vwap_slice": round(float(w))}
                  for xi, s, v, w in zip(x, slots, volume, vwap)],
        "sense": "min",
        "objective": f"{impact} + {risk}",
        "variables": [{"name": xi, "low": 0, "up": float(max_participation * v), "init": round(float(w), 1)}
                      for xi, v, w in zip(x, volume, vwap)],
        "constraints": [{"expr": " + ".join(x), "sense": "=", "rhs": shares}],
        "multistart": 4,
    }


# mid rates: how many units of the quote currency for one unit of the base currency (illustrative)
FX_MID = {("EUR", "MAD"): 10.80, ("USD", "MAD"): 9.95, ("GBP", "MAD"): 12.60,
          ("EUR", "USD"): 1.0890, ("GBP", "USD"): 1.2660, ("EUR", "GBP"): 0.8570}
FX_SPREAD = 0.0004   # 4 bp bid/ask half-spread on every quote


def fx_edges() -> list[tuple[str, str, float]]:
    edges = []
    for (b, q), mid in FX_MID.items():
        edges += [(b, q, mid * (1 - FX_SPREAD)), (q, b, (1 / mid) * (1 - FX_SPREAD))]
    return edges


def arbitrage_lp(capital: float = 1_000_000) -> dict:
    edges = fx_edges()
    mad_value = {"MAD": 1.0, "EUR": FX_MID["EUR", "MAD"], "USD": FX_MID["USD", "MAD"], "GBP": FX_MID["GBP", "MAD"]}
    var = {e: f"{e[0]}_to_{e[1]}".lower() for e in edges}
    cons = [{"name": "start_capital", "coefs": {var[e]: 1 for e in edges if e[0] == "MAD"}, "sense": "<=",
             "rhs": capital}]
    for c in ("EUR", "USD", "GBP"):
        coefs = {var[e]: round(e[2], 6) for e in edges if e[1] == c}
        coefs.update({var[e]: -1 for e in edges if e[0] == c})
        cons.append({"name": f"no_short_{c.lower()}", "coefs": coefs, "sense": ">=", "rhs": 0})
    obj = {var[e]: round(e[2], 6) for e in edges if e[1] == "MAD"}
    obj.update({var[e]: -1 for e in edges if e[0] == "MAD"})
    return {
        "title": "Arbitrage de change triangulaire depuis le dirham (programmation linéaire)",
        "notes": ["x_from_to = amount of the source currency converted. Maximise the MAD profit of the round trip "
                  f"with up to {capital:,.0f} MAD, after a {FX_SPREAD * 1e4:.0f} bp bid/ask spread on every quote.",
                  "Each conversion is capped at the equivalent of the capital (market depth). Objective 0 means no "
                  "arbitrage. Real quotes move in milliseconds: this shows the method, not a strategy. " + DISCLAIMER],
        "quotes": [{"from": a, "to": b, "rate": round(r, 6)} for a, b, r in edges],
        "sense": "max",
        "variables": [{"name": var[e], "low": 0, "up": round(capital / mad_value[e[0]], 2)} for e in edges],
        "objective": obj,
        "constraints": cons,
    }


def arbitrage_graph() -> dict:
    return {
        "title": "Détection d'arbitrage : cycle négatif dans le graphe -log(taux)",
        "notes": ["Edge weight = -ln(rate). A round trip multiplies money by prod(rates) > 1 exactly when its weights "
                  "sum to < 0, so a negative cycle (status 'unbounded') signals an arbitrage. Bellman-Ford is used "
                  "automatically because weights are negative. " + DISCLAIMER],
        "directed": True, "source": "MAD",
        "edges": [{"from": a, "to": b, "weight": round(-math.log(r), 8)} for a, b, r in fx_edges()],
    }


def cvar_rebalancing(seed: int, n: int = 300, risk: float = 0.10, df: int = 4, crash: float = 0.01,
                     months: int = 3) -> dict:
    holdings = {"IAM": 200, "ATW": 30, "CSR": 50, "ADH": 1000}
    cash, cash_rate, alpha = 20_000.0, 0.025, 0.95
    max_stock, max_sector, min_cash = 0.25, 0.40, 0.05
    rng = np.random.default_rng(seed)
    # fat-tailed market factor (Student t) plus a few crash scenarios, then a one-factor model per stock
    t = rng.standard_t(df, n) * math.sqrt((df - 2) / df)
    mkt = MASI_MU * months / 12 + MASI_VOL * math.sqrt(months / 12) * t
    n_crash = int(round(crash * n))
    mkt[:n_crash] = -0.20
    returns = {s[0]: (s[4] - s[6] * MASI_MU) * months / 12 + s[6] * mkt
               + rng.normal(0, idio_vol(s[5], s[6]) * math.sqrt(months / 12), n) for s in STOCKS}
    v0 = cash + sum(s[3] * holdings.get(s[0], 0) for s in STOCKS)
    growth = round(1 + cash_rate * months / 12, 6)

    variables = [{"name": "cash_end", "low": 0, "up": None, "type": "continuous"}]
    objective, cons, catalogue, cash_coefs = {"cash_end": growth}, [], [], {"cash_end": 1}
    for tic, name, sector, p, mu, vol, beta in STOCKS:
        x, held = tic.lower(), holdings.get(tic, 0)
        variables += [{"name": f"buy_{x}", "low": 0, "up": None, "type": "integer"},
                      {"name": f"sell_{x}", "low": 0, "up": held, "type": "integer"},
                      {"name": f"hold_{x}", "low": 0, "up": None, "type": "continuous"}]
        cons.append({"name": f"position_{x}", "coefs": {f"hold_{x}": 1, f"buy_{x}": -1, f"sell_{x}": 1},
                     "sense": "=", "rhs": held})
        cash_coefs[f"buy_{x}"] = round(p * (1 + FEE), 4)
        cash_coefs[f"sell_{x}"] = round(-p * (1 - FEE), 4)
        mean = float(returns[tic].mean())
        objective[f"hold_{x}"] = round(p * (1 + mean), 4)
        catalogue.append({"ticker": tic, "company": name, "sector": sector, "price_dh": p, "shares_held": held,
                          "expected_return_year": mu, "volatility_year": vol, "beta_masi": beta,
                          "scenario_mean_return_horizon": round(mean, 5)})
    cons.append({"name": "cash_balance", "coefs": cash_coefs, "sense": "=", "rhs": cash})

    value = {"cash_end": 1, **{f"hold_{s[0].lower()}": s[3] for s in STOCKS}}   # post-trade value at today's prices

    def share_cap(members: list[str], cap: float, label: str) -> dict:
        coefs = {k: -cap * v for k, v in value.items()}
        for m in members:
            coefs[m] += value[m]
        return {"name": label, "coefs": coefs, "sense": "<=", "rhs": 0}

    cons += [share_cap([f"hold_{s[0].lower()}"], max_stock, f"max_weight_{s[0].lower()}") for s in STOCKS]
    for sector in sorted({s[2] for s in STOCKS}):
        members = [f"hold_{s[0].lower()}" for s in STOCKS if s[2] == sector]
        if len(members) > 1:
            cons.append(share_cap(members, max_sector, f"max_sector_{sector.lower().replace(' ', '_')}"))
    cons.append({"name": "min_cash", "coefs": {k: (1 - min_cash) if k == "cash_end" else -min_cash * v
                                               for k, v in value.items()}, "sense": ">=", "rhs": 0})
    # Rockafellar-Uryasev: u_s >= loss_s - var, u_s >= 0, var + sum(u_s) / ((1 - alpha) n) <= risk * v0
    variables.append({"name": "var", "low": None, "up": None, "type": "continuous"})
    for k in range(n):
        variables.append({"name": f"u_{k}", "low": 0, "up": None, "type": "continuous"})
        coefs = {f"u_{k}": 1, "var": 1, "cash_end": growth}
        coefs.update({f"hold_{s[0].lower()}": round(s[3] * (1 + float(returns[s[0]][k])), 4) for s in STOCKS})
        cons.append({"name": f"tail_{k}", "coefs": coefs, "sense": ">=", "rhs": round(v0, 2)})
    cons.append({"name": "cvar_limit", "coefs": {"var": 1, **{f"u_{k}": round(1 / ((1 - alpha) * n), 6)
                                                               for k in range(n)}},
                 "sense": "<=", "rhs": round(risk * v0, 2)})
    return {
        "title": "Gestion des risques : achats / ventes à horizon trimestriel sous contrainte de CVaR 95 % (Monte-Carlo)",
        "notes": ["buy_x / sell_x = shares to buy / sell today, hold_x = shares after trading, cash_end = cash left, "
                  f"var = 95% VaR of the loss over the {months}-month horizon at the optimum (DH).",
                  f"Objective = expected portfolio value in {months} months (DH), net of trading fees. With a 1-month "
                  "horizon the expected gain (~0.5%) is below the 0.6% buying fee, so the model would never buy.",
                  f"Risk: 95% CVaR of the {months}-month loss <= {risk:.0%} of today's value ({v0:,.0f} DH) over {n} "
                  f"Monte-Carlo scenarios: Student-t market factor (df {df}, fat tails) with {n_crash} crash "
                  f"scenarios at -20% for the market, one-factor MASI model, seed {seed}.",
                  f"Fees {FEE:.1%} per side. Max {max_stock:.0%} per stock, {max_sector:.0%} per sector, "
                  f"min {min_cash:.0%} cash. No short selling. " + DISCLAIMER],
        "portfolio_value_dh": round(v0, 2), "cash_dh": cash, "catalogue": catalogue,
        "sense": "max", "variables": variables, "objective": objective, "constraints": cons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--seed", type=int, default=7, help="Monte-Carlo seed for the CVaR model")
    args = ap.parse_args()
    files = {"allocation_markowitz.json": markowitz(), "allocation_cardinality_ga.json": cardinality_ga(),
             "execution_vwap.json": execution(), "arbitrage_lp.json": arbitrage_lp(),
             "arbitrage_detect.json": arbitrage_graph(), "risk_cvar_rebalancing.json": cvar_rebalancing(args.seed)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in files.items():
        (args.out_dir / name).write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
