"""Solve every finance example built by build_finance.py and print the decisions in plain terms.

Usage:  python examples/finance/run_all.py [--dir examples/finance]"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run from anywhere without installing

from ors.solvers import get_solver  # noqa: E402
from ors.solvers.base import Progress  # noqa: E402

CASES = [("allocation_markowitz.json", "nonlinear_programming"),
         ("allocation_cardinality_ga.json", "genetic_algorithm"),
         ("execution_vwap.json", "nonlinear_programming"),
         ("arbitrage_lp.json", "linear_programming"),
         ("arbitrage_detect.json", "shortest_path"),
         ("risk_cvar_rebalancing.json", "integer_programming")]


def solve(solver: str, model: dict) -> dict:
    return get_solver(solver).solve(model, Progress(lambda *a: None, threading.Event())).to_dict()


def show_markowitz(m: dict, r: dict) -> None:
    s, var = r["solution"], r["objective"]
    ret = sum(a["expected_return"] * s[f"w_{a['ticker'].lower()}"] for a in m["assets"])
    print(f"  expected return {ret:.2%}/year, volatility {math.sqrt(var):.2%}/year")
    for a in m["assets"]:
        w = s[f"w_{a['ticker'].lower()}"]
        if w > 1e-3:
            print(f"  {a['ticker']:4} {w:7.1%}  {a['name']}")


def show_cardinality(m: dict, r: dict) -> None:
    s = r["solution"]
    raw = {a["ticker"]: s[f"a_{a['ticker'].lower()}"] * s[f"z_{a['ticker'].lower()}"] for a in m["assets"]}
    total = sum(raw.values())
    ret = sum(a["expected_return"] * raw[a["ticker"]] / total for a in m["assets"])
    print(f"  {sum(1 for v in raw.values() if v > 0)} stocks, expected return {ret:.2%}/year, "
          f"utility {r['objective']:.5f}")
    for a in m["assets"]:
        if raw[a["ticker"]] > 0:
            print(f"  {a['ticker']:4} {raw[a['ticker']] / total:7.1%}  {a['name']}")


def show_execution(m: dict, r: dict) -> None:
    s = r["solution"]
    print(f"  cost {r['objective']:,.0f} DH (impact + risk penalty)")
    for slot in m["slots"]:
        x = s[slot["var"]]
        print(f"  {slot['start']}  sell {x:7.0f}  (VWAP slice {slot['vwap_slice']:5d}, "
              f"{x / slot['expected_volume']:5.1%} of volume)")


def show_arbitrage(m: dict, r: dict) -> None:
    print(f"  profit {r['objective']:,.2f} MAD" + ("  -> no arbitrage" if r["objective"] < 0.01 else ""))
    for k, v in r["solution"].items():
        if v > 0.01:
            print(f"  convert {v:,.2f} {k.replace('_to_', ' -> ').upper()}")


def show_detect(m: dict, r: dict) -> None:
    print("  negative cycle found: an arbitrage exists" if r["status"] == "unbounded" else "  no arbitrage cycle")


def show_cvar(m: dict, r: dict) -> None:
    s, v0 = r["solution"], m["portfolio_value_dh"]
    print(f"  today {v0:,.0f} DH -> expected at horizon {r['objective']:,.0f} DH "
          f"({r['objective'] / v0 - 1:+.2%}), 95% VaR {s['var']:,.0f} DH, cash left {s['cash_end']:,.0f} DH")
    for c in m["catalogue"]:
        t = c["ticker"].lower()
        buy, sell, hold = round(s[f"buy_{t}"]), round(s[f"sell_{t}"]), round(s[f"hold_{t}"])
        action = f"BUY {buy}" if buy else f"SELL {sell}" if sell else "keep"
        if buy or sell or hold:
            print(f"  {c['ticker']:4} {action:10} -> {hold:5d} shares ({hold * c['price_dh']:9,.0f} DH)")


SHOW = {"allocation_markowitz.json": show_markowitz, "allocation_cardinality_ga.json": show_cardinality,
        "execution_vwap.json": show_execution, "arbitrage_lp.json": show_arbitrage,
        "arbitrage_detect.json": show_detect, "risk_cvar_rebalancing.json": show_cvar}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    folder = ap.parse_args().dir
    for file, solver in CASES:
        model = json.loads((folder / file).read_text(encoding="utf-8"))
        r = solve(solver, model)
        print(f"\n== {model['title']}\n  [{solver}] status {r['status']}")
        if r["status"] in ("optimal", "feasible") or file == "arbitrage_detect.json":
            SHOW[file](model, r)


if __name__ == "__main__":
    main()
