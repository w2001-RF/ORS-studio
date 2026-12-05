"""Price a European and an American put on a Casablanca stock: CRR binomial tree vs Black-Scholes vs Monte-Carlo.

OR Studio has no derivative-pricing solver, so this is a standalone numerical example (numpy only). The binomial
tree is backward dynamic programming: at each node the American holder keeps max(exercise now, continue).
Inputs are ILLUSTRATIVE: the Casablanca market has no listed options, so this prices an OTC put or a hedge.

Usage:  python examples/finance/binomial_option.py [--spot 690] [--strike 650] [--rate 0.025] [--vol 0.20]
                                                   [--years 0.5] [--steps 500] [--paths 200000]"""
from __future__ import annotations

import argparse
import math

import numpy as np


def crr_put(s0: float, k: float, r: float, vol: float, t: float, steps: int, american: bool) -> float:
    dt = t / steps
    u = math.exp(vol * math.sqrt(dt))
    d, disc = 1 / u, math.exp(-r * dt)
    p = (math.exp(r * dt) - d) / (u - d)                       # risk-neutral up probability
    prices = s0 * u ** np.arange(steps, -1, -1) * d ** np.arange(0, steps + 1)
    values = np.maximum(k - prices, 0.0)
    for step in range(steps - 1, -1, -1):
        prices = prices[:-1] * d                                # undo one up move: prices one step earlier
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            values = np.maximum(values, k - prices)
    return float(values[0])


def black_scholes_put(s0: float, k: float, r: float, vol: float, t: float) -> float:
    n = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    d1 = (math.log(s0 / k) + (r + vol**2 / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    return k * math.exp(-r * t) * n(-d2) - s0 * n(-d1)


def monte_carlo_put(s0: float, k: float, r: float, vol: float, t: float, paths: int, seed: int = 0):
    z = np.random.default_rng(seed).standard_normal(paths)
    st = s0 * np.exp((r - vol**2 / 2) * t + vol * math.sqrt(t) * z)  # geometric Brownian motion at maturity
    pay = math.exp(-r * t) * np.maximum(k - st, 0.0)
    return float(pay.mean()), float(1.96 * pay.std() / math.sqrt(paths))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spot", type=float, default=690.0, help="Attijariwafa Bank indicative price (DH)")
    ap.add_argument("--strike", type=float, default=650.0)
    ap.add_argument("--rate", type=float, default=0.025, help="risk-free rate (Treasury bill, assumption)")
    ap.add_argument("--vol", type=float, default=0.20)
    ap.add_argument("--years", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--paths", type=int, default=200_000)
    a = ap.parse_args()
    eu = crr_put(a.spot, a.strike, a.rate, a.vol, a.years, a.steps, american=False)
    am = crr_put(a.spot, a.strike, a.rate, a.vol, a.years, a.steps, american=True)
    bs = black_scholes_put(a.spot, a.strike, a.rate, a.vol, a.years)
    mc, ci = monte_carlo_put(a.spot, a.strike, a.rate, a.vol, a.years, a.paths)
    print(f"Put K={a.strike:g} on S={a.spot:g} DH, {a.years:g} year, vol {a.vol:.0%}, rate {a.rate:.1%}")
    print(f"  Black-Scholes (European)      {bs:8.3f} DH")
    print(f"  Binomial CRR  (European)      {eu:8.3f} DH   ({a.steps} steps)")
    print(f"  Monte-Carlo   (European)      {mc:8.3f} DH   +/- {ci:.3f} (95%, {a.paths} paths)")
    print(f"  Binomial CRR  (American)      {am:8.3f} DH   early-exercise premium {am - eu:.3f} DH")


if __name__ == "__main__":
    main()
