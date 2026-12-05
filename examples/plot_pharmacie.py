"""Solve one to three pharmacy models (from build_pharmacie.py) and save the results as a PNG.

Usage:  python examples/plot_pharmacie.py examples/pharmacie_village.json \
            examples/pharmacie_village_budget800.json -o examples/pharmacie_resultat.png
Needs matplotlib (pip install matplotlib)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere without installing

from ors.solvers import get_solver  # noqa: E402
from ors.solvers.base import Progress  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3, fixed order
GROUPS_FR = {"anti-infective": "anti-infectieux", "ENT / rhinitis": "ORL / rhinite", "chronic": "chronique",
             "digestive": "digestif", "contraception": "contraception", "ophthalmology": "ophtalmologie",
             "flu / cough": "grippe / toux", "infant milk": "lait infantile", "migraine / fever": "migraine / fièvre"}
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def solve(path: Path) -> dict:
    model = json.loads(path.read_text(encoding="utf-8"))
    res = get_solver("integer_programming").solve(model, Progress(lambda *a: None, threading.Event())).to_dict()
    if res["status"] != "optimal":
        raise SystemExit(f"{path}: solver status {res['status']}")
    sol, rows = res["solution"], []
    for c in model["catalogue"]:
        stock, sold = sol[f"stock_{c['key']}"], sol[f"sold_{c['key']}"]
        rows.append({**c, "stock": stock, "profit": c["unit_margin_dh"] * sold,
                     "spend": c["purchase_cost_dh"] * stock})
    budget = next((k["rhs"] for k in model["constraints"] if k["name"] == "daily_purchase_budget"), None)
    label = f"Budget {budget:,.0f} DH/jour".replace(",", " ") if budget else "Sans budget"
    return {"label": label, "objective": res["objective"], "rows": rows,
            "spend": sum(r["spend"] for r in rows), "pieces": sum(r["stock"] for r in rows)}


def hbars(ax, names, scenarios, field, fmt, title):
    n, h = len(scenarios), 0.8 / len(scenarios)
    top = max(r[field] for s in scenarios for r in s["rows"]) or 1
    for i, s in enumerate(scenarios):
        ys = [y + (i - (n - 1) / 2) * h for y in range(len(names))]  # series 1 on top once inverted
        vals = [r[field] for r in s["rows"]]
        ax.barh(ys, vals, height=h * 0.85, color=SERIES[i], label=s["label"], edgecolor=SURFACE, linewidth=1)
        for y, v in zip(ys, vals):
            ax.text(v + top * 0.01, y, fmt(v), va="center", fontsize=7.5, color=TEXT if v else MUTED)
    ax.set_yticks(range(len(names)), names, fontsize=8.5, color=TEXT)
    ax.set_xlim(0, top * 1.15)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", type=Path, help="one to three JSON files")
    ap.add_argument("-o", "--out", type=Path, default=Path("examples/pharmacie_resultat.png"))
    args = ap.parse_args()
    if len(args.models) > len(SERIES):
        raise SystemExit(f"At most {len(SERIES)} scenarios per image.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is required: pip install matplotlib")

    scenarios = [solve(p) for p in args.models]
    order = sorted(range(len(scenarios[0]["rows"])), key=lambda i: (scenarios[0]["rows"][i]["group"], i))
    for s in scenarios:
        s["rows"] = [s["rows"][i] for i in order]
    names = [f"{r['product'][:34]}{' *' if r['price_source'] == 'ESTIMATE' else ''}   "
             f"[{GROUPS_FR.get(r['group'], r['group'])}]" for r in scenarios[0]["rows"]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 0.42 * len(names) + 2.6), sharey=True,
                                 gridspec_kw={"wspace": 0.08}, facecolor=SURFACE)
    hbars(a1, names, scenarios, "stock", lambda v: f"{v:.0f}", "Stock à commander (pièces)")
    hbars(a2, names, scenarios, "profit", lambda v: f"{v:.1f}" if v else "0", "Marge attendue (DH / jour)")
    a1.invert_yaxis()  # shared y-axis: invert once, top row = first product
    headline = "   ·   ".join(f"{s['label']} : {s['objective']:.2f} DH/jour, achats {s['spend']:.0f} DH, "
                              f"{s['pieces']:.0f} pièces" for s in scenarios)
    fig.suptitle("Pharmacie de village : stock journalier optimal", x=0.01, ha="left", fontsize=14,
                 color=TEXT, weight="bold")
    fig.text(0.01, 0.925, headline, fontsize=9, color=MUTED)
    if len(scenarios) > 1:
        a2.legend(loc="lower right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "* prix estimé (absent du BO n° 6994) : à remplacer par le prix du grossiste.   "
             "Marge supposée : 30 % du PPV (médicaments), 15 % (lait).", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.29, right=0.98, top=0.86, bottom=0.08, wspace=0.08)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
