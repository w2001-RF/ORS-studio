"""Build the village-pharmacy daily stocking MILP as an `integer_programming` input file.

Usage:  python examples/build_pharmacie.py [out.json] [--capacity 10000] [--budget DH]
Then:   python cli.py run integer_programming examples/pharmacie_village.json"""
from __future__ import annotations

import argparse
import json

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out", nargs="?", default="examples/pharmacie_village.json")
ap.add_argument("--capacity", type=int, default=10_000, help="storage capacity in pieces")
ap.add_argument("--budget", type=float, default=None, help="optional daily purchase budget in DH")
args = ap.parse_args()

CAPACITY = args.capacity
HOLD_RATE = 0.25 / 365     # daily holding cost as a share of the purchase price
DRUG_MARGIN, MILK_MARGIN = 0.30, 0.15   # pharmacist margin as a share of the public price (assumption)

# key, label, PPV (DH), source, group, expected daily demand (units/day), minimum stock
P = [
    # --- prices from BO n° 6994 (10 June 2021), PPV after revision where revised
    ("auclavin_1g_12s", "AUCLAVIN 1g/125mg 12 sachets", 81.70, "BO6994 annex 3", "anti-infective", 1.5, 0),
    ("auclavin_500_12s", "AUCLAVIN 500mg/62,5mg 12 sachets", 53.00, "BO6994 annex 3", "anti-infective", 1.0, 0),
    ("nasonex_120", "NASONEX 50µg spray 120 doses", 131.70, "BO6994 annex 3", "ENT / rhinitis", 0.3, 0),
    ("tabunex_120", "TABUNEX 0,05% spray 120 doses", 102.10, "BO6994 annex 3", "ENT / rhinitis", 0.3, 0),
    ("losartan_100_28", "LOSARTAN PHARMA 5 100mg x28", 138.10, "BO6994 annex 3", "chronic", 0.5, 0),
    ("tegretol_lp200_50", "TEGRETOL LP 200mg x50", 77.40, "BO6994 annex 3", "chronic", 0.2, 0),
    ("zenaspan_10", "ZENASPAN 62,233-80mg x10", 8.90, "BO6994 annex 2", "digestive", 2.0, 0),
    ("zenaspan_30", "ZENASPAN 62,233-80mg x30", 23.40, "BO6994 annex 2", "digestive", 1.0, 0),
    ("elychor_21", "ELYCHOR 0,03mg/2mg x21", 46.00, "BO6994 annex 2", "contraception", 0.5, 0),
    ("posiformin_5g", "POSIFORMIN 2% ophthalmic ointment 5g", 129.20, "BO6994 annex 2", "ophthalmology", 0.2, 0),
    ("besivance_5ml", "BESIVANCE 0,6% eye drops 5ml", 114.40, "BO6994 annex 1", "ophthalmology", 0.1, 0),
    # --- not in BO 6994: ESTIMATED prices, replace with your supplier's list
    ("pulmofluide_adulte", "PULMOFLUIDE adulte sirop", 30.00, "ESTIMATE", "flu / cough", 2.0, 1),
    ("bronchathiol_adulte", "BRONCHATHIOL adulte sirop", 25.00, "ESTIMATE", "flu / cough", 2.0, 1),
    ("akindex_adulte", "AKINDEX adulte sirop", 30.00, "ESTIMATE", "flu / cough", 1.0, 1),
    ("lait_poudre_1age", "Lait en poudre enfant 1er âge", 110.00, "ESTIMATE", "infant milk", 2.0, 1),
    ("antigrippal_cp", "Antigrippal comprimés (paracétamol + décongestionnant)", 30.00, "ESTIMATE", "flu / cough",
     3.0, 1),
    ("antitussif_enfant", "Sirop antitussif enfant", 25.00, "ESTIMATE", "flu / cough", 1.5, 1),
    ("paracetamol_1g_8", "Paracétamol 1g x8", 15.00, "ESTIMATE", "migraine / fever", 8.0, 2),
    ("paracetamol_sirop", "Paracétamol sirop enfant", 15.00, "ESTIMATE", "migraine / fever", 3.0, 2),
    ("ibuprofene_400_20", "Ibuprofène 400mg x20", 20.00, "ESTIMATE", "migraine / fever", 3.0, 2),
]

variables, objective, constraints, catalogue = [], {}, [], []
for key, label, ppv, src, group, demand, min_stock in P:
    rate = MILK_MARGIN if group == "infant milk" else DRUG_MARGIN
    margin, cost = round(ppv * rate, 2), round(ppv * (1 - rate), 2)
    hold = round(cost * HOLD_RATE, 4)
    variables += [{"name": f"stock_{key}", "low": min_stock, "up": None, "type": "integer"},
                  {"name": f"sold_{key}", "low": 0, "up": demand, "type": "continuous"}]
    objective[f"sold_{key}"] = round(margin + hold, 4)   # margin earned, plus the holding cost a sale avoids
    objective[f"stock_{key}"] = -hold
    constraints.append({"name": f"sell_from_stock_{key}", "coefs": {f"sold_{key}": 1, f"stock_{key}": -1},
                        "sense": "<=", "rhs": 0})
    catalogue.append({"key": key, "product": label, "ppv_dh": ppv, "price_source": src, "group": group,
                      "unit_margin_dh": margin, "purchase_cost_dh": cost, "daily_demand": demand,
                      "min_stock": min_stock})
constraints.append({"name": "storage_capacity", "coefs": {f"stock_{p[0]}": 1 for p in P}, "sense": "<=",
                    "rhs": CAPACITY})
costs = {f"stock_{c['key']}": c["purchase_cost_dh"] for c in catalogue}
min_spend = sum(costs[f"stock_{c['key']}"] * c["min_stock"] for c in catalogue)
if args.budget is not None:
    if args.budget < min_spend:
        raise SystemExit(f"Budget {args.budget:.2f} DH cannot cover the minimum stocks ({min_spend:.2f} DH).")
    constraints.append({"name": "daily_purchase_budget", "coefs": costs, "sense": "<=", "rhs": args.budget})

model = {
    "title": "Pharmacie de village : stock journalier optimal (rentabilité)",
    "notes": ["Daily replenishment: stock_x = pieces to hold today, sold_x = expected sales (<= daily demand).",
              "Objective = pharmacist margin on sales - daily holding cost (25%/year of purchase cost).",
              f"Margin assumption: {DRUG_MARGIN:.0%} of PPV for drugs, {MILK_MARGIN:.0%} for infant milk.",
              "Prices marked ESTIMATE are not in BO 6994 and must be replaced with real supplier prices.",
              "Min stock 1 for Pulmofluide, Bronchathiol, Akindex, infant milk and flu/cough products; "
              "min 2 for migraine/fever products.",
              f"Storage capacity {CAPACITY} pieces; daily purchase budget "
              + (f"{args.budget:.0f} DH." if args.budget is not None else "not set.")],
    "catalogue": catalogue,
    "sense": "max", "variables": variables, "objective": objective, "constraints": constraints,
}
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(model, f, ensure_ascii=False, indent=2)
print(f"Wrote {args.out}: {len(P)} products, minimum-stock spend {min_spend:.2f} DH")
