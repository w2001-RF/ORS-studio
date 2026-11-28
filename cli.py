"""OR Studio command line.

  python cli.py solvers                         # list algorithms
  python cli.py example tsp > tsp.json          # print an example input
  python cli.py run tsp tsp.json                # solve with live progress
  python cli.py ask "problem in plain words"    # AI formulation + solve + explanation
      [--algorithm simplex] [--assistant groq] [--modeler cloudflare] [--no-explain]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import ors  # noqa: F401
from ors.agent import ORAgent
from ors.jobs import FINAL, JobManager
from ors.llm import create_llm, llm_from_env
from ors.solvers import REGISTRY, get_solver


def follow(jm: JobManager, jid: str) -> None:
    shown_logs = 0
    while True:
        j = jm.get(jid)
        for _, msg in j.logs[shown_logs:]:
            print(f"   · {msg}", file=sys.stderr)
        shown_logs = len(j.logs)
        bar = "█" * int(j.progress / 4) + "░" * (25 - int(j.progress / 4))
        print(f"\r[{bar}] {j.progress:5.1f}%  {j.message[:70]:<70}", end="", file=sys.stderr, flush=True)
        if j.status in FINAL:
            print(file=sys.stderr)
            return
        time.sleep(0.3)


def main() -> None:
    p = argparse.ArgumentParser(description="OR Studio CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("solvers")
    e = sub.add_parser("example"); e.add_argument("solver")
    r = sub.add_parser("run"); r.add_argument("solver"); r.add_argument("input_file")
    a = sub.add_parser("ask"); a.add_argument("problem")
    a.add_argument("--algorithm"); a.add_argument("--assistant"); a.add_argument("--modeler")
    a.add_argument("--no-explain", action="store_true")
    args = p.parse_args()

    if args.cmd == "solvers":
        for s in REGISTRY.values():
            print(f"{s.name:28s} {s.category:30s} {s.title}")
        return
    if args.cmd == "example":
        print(json.dumps(get_solver(args.solver).example, indent=2))
        return
    jm = JobManager()
    if args.cmd == "run":
        with open(args.input_file, encoding="utf-8") as fh:
            jid = jm.submit(args.solver, json.load(fh))
        follow(jm, jid)
        j = jm.get(jid)
        print(json.dumps(j.result or {"error": j.error}, indent=2))
        return

    assistant = create_llm(args.assistant) if args.assistant else llm_from_env("ASSISTANT")
    modeler = create_llm(args.modeler) if args.modeler else llm_from_env("MODELER")
    agent = ORAgent(modeler, assistant, jm, on_step=lambda s: print(f"» {s}", file=sys.stderr))
    f, jid = agent.solve(args.problem, args.algorithm)
    if f.needs_clarification:
        print("The assistant needs more information:\n- " + "\n- ".join(f.questions))
        return
    print(f"\n=== {f.title} ===\nClass: {f.problem_class}\nAlgorithm: {f.algorithm} — {f.algorithm_rationale}")
    print(f"Objective: {f.objective}\nConstraints:\n  " + "\n  ".join(f.constraints))
    if not jid:
        print(f"\nModel invalid: {f.validation_error}\n{json.dumps(f.solver_input, indent=2)}")
        return
    follow(jm, jid)
    j = jm.get(jid)
    print("\nResult:", (j.result or {}).get("summary") or j.error)
    if not args.no_explain and j.status == "completed":
        print("\n" + agent.explain(j))


if __name__ == "__main__":
    main()
