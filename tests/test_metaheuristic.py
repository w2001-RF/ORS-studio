"""mealpy-backed `metaheuristic` solver: known optima, constraints, progress, cancellation and validation."""
from __future__ import annotations

import itertools
import math
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from ors.solvers import REGISTRY, Cancelled, Progress, get_solver
from ors.solvers.metaheuristic import ALGORITHMS, mealpy_available

needs_mealpy = pytest.mark.skipif(not mealpy_available(), reason="mealpy not installed (pip install --no-deps mealpy)")

SPHERE = {"sense": "min", "objective": "(a - 3)**2 + (b + 1)**2 + (c - 0.5)**2", "epoch": 150, "pop_size": 30,
          "variables": [{"name": n, "low": -10, "up": 10} for n in "abc"]}


def run(data, progress=None):
    s = get_solver("metaheuristic")
    s.validate(data)
    r = s.solve(data, progress or Progress())
    r.to_dict()
    return r


def test_not_registered_without_mealpy():
    code = ("import sys; sys.modules['mealpy'] = None; import ors.solvers as s; "
            "assert 'metaheuristic' not in s.REGISTRY and 'genetic_algorithm' in s.REGISTRY")
    subprocess.run([sys.executable, "-c", code], check=True)


@needs_mealpy
@pytest.mark.parametrize("algo", list(ALGORITHMS))
def test_every_algorithm_finds_sphere_minimum(algo):
    r = run({**SPHERE, "algorithm": algo})
    assert r.status == "feasible" and r.objective < 0.05, (algo, r.objective)
    assert r.details["algorithm"] == algo and r.details["epochs"] == 150


@needs_mealpy
def test_maximisation_and_integer_variables():
    r = run({"sense": "max", "objective": "-(k - 7)**2 - abs(m - 2) + 10", "epoch": 80, "pop_size": 20,
             "variables": [{"name": "k", "low": 0, "up": 20, "type": "integer"},
                           {"name": "m", "low": -5, "up": 5, "type": "integer"}]})
    assert r.solution == {"k": 7, "m": 2} and math.isclose(r.objective, 10)


@needs_mealpy
def test_binary_selection_matches_brute_force():
    value, weight, cap = [10, 13, 7, 8, 12, 4], [5, 6, 3, 4, 6, 2], 15
    names = [f"x{i}" for i in range(6)]
    r = run({"sense": "max", "algorithm": "LSHADE", "epoch": 150, "pop_size": 40,
             "objective": " + ".join(f"{v}*{n}" for v, n in zip(value, names)),
             "variables": [{"name": n, "type": "binary"} for n in names],
             "constraints": [{"expr": " + ".join(f"{w}*{n}" for w, n in zip(weight, names)), "sense": "<=",
                              "rhs": cap}]})
    best = max(sum(v for v, t in zip(value, pick) if t) for pick in itertools.product([0, 1], repeat=6)
               if sum(w for w, t in zip(weight, pick) if t) <= cap)
    assert r.status == "feasible" and math.isclose(r.objective, best)
    assert set(r.solution.values()) <= {0, 1}


@needs_mealpy
def test_constrained_matches_slsqp():
    data = {"sense": "min", "objective": "(x - 4)**2 + (y - 4)**2",
            "variables": [{"name": "x", "low": -10, "up": 10}, {"name": "y", "low": -10, "up": 10}],
            "constraints": [{"expr": "x + y", "sense": "<=", "rhs": 4}]}
    exact = get_solver("nonlinear_programming").solve(data, Progress())
    r = run({**data, "algorithm": "TLBO", "epoch": 200, "pop_size": 40})
    assert r.details["constraint_violation"] < 1e-6
    assert math.isclose(r.objective, exact.objective, rel_tol=1e-3, abs_tol=1e-3)


@needs_mealpy
def test_same_seed_same_result():
    a, b = run({**SPHERE, "algorithm": "WOA", "seed": 7}), run({**SPHERE, "algorithm": "WOA", "seed": 7})
    assert a.solution == b.solution and a.objective == b.objective


@needs_mealpy
def test_streams_one_metric_per_epoch():
    events = []
    run({**SPHERE, "epoch": 40}, Progress(lambda kind, payload: events.append((kind, payload))))
    metrics = [p for k, p in events if k == "metric"]
    assert [m["iteration"] for m in metrics] == list(range(1, 41))
    assert all(x["best_fitness"] >= y["best_fitness"] for x, y in zip(metrics, metrics[1:]))


@needs_mealpy
def test_cancel_stops_the_run():
    cancel, seen = threading.Event(), []

    def on_event(kind, payload):
        if kind == "metric":
            seen.append(payload["iteration"])
            if payload["iteration"] == 5:
                cancel.set()
    with pytest.raises(Cancelled):
        run({**SPHERE, "epoch": 10_000}, Progress(on_event, cancel))
    assert max(seen) <= 6


@needs_mealpy
def test_time_limit():
    t = time.time()
    r = run({**SPHERE, "epoch": 100_000, "time_limit": 0.5})
    assert time.time() - t < 3 and r.details["epochs"] < 100_000


@pytest.mark.skipif("metaheuristic" not in REGISTRY, reason="mealpy not installed")
@pytest.mark.parametrize("patch,message", [
    ({"algorithm": "FOO"}, "'algorithm' must be one of"),
    ({"variables": [{"name": "a", "low": 0}]}, "needs numeric 'low' and 'up'"),
    ({"variables": [{"name": "a", "low": 5, "up": 1}]}, "low > up"),
    ({"epoch": 0}, "'epoch' must be an integer between"),
    ({"pop_size": 2}, "'pop_size' must be an integer between"),
    ({"time_limit": -1}, "'time_limit' must be a positive number"),
    ({"objective": "__import__('os')"}, "function not allowed"),
])
def test_validation_messages(patch, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        get_solver("metaheuristic").validate({**SPHERE, **patch})


def test_algorithm_name_aliases():
    from ors.solvers.metaheuristic import _canonical
    assert _canonical("l-shade") == _canonical("L_SHADE") == "LSHADE"


# ---- phase 2: permutation problems and algorithm comparison ---------------------------------------------------------

def _rng_matrix(seed, n, lo=1, hi=50, symmetric=True):
    m = np.random.default_rng(seed).integers(lo, hi, (n, n)).astype(float)
    if symmetric:
        m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    return m.tolist()


@needs_mealpy
@pytest.mark.parametrize("closed", [True, False])
def test_tsp_matches_brute_force(closed):
    n, D = 8, _rng_matrix(1, 8)
    r = run({"mode": "tsp", "distance_matrix": D, "return_to_start": closed, "epoch": 150, "pop_size": 60,
             "labels": [f"c{i}" for i in range(n)]})

    def length(t):
        return sum(D[a][b] for a, b in zip(t, t[1:]))
    if closed:
        best = min(length((0,) + p + (0,)) for p in itertools.permutations(range(1, n)))
        assert r.solution["tour"][0] == r.solution["tour"][-1] == "c0" and len(r.solution["tour"]) == n + 1
    else:
        best = min(length(p) for p in itertools.permutations(range(n)))
        assert len(r.solution["tour"]) == n
    assert math.isclose(r.objective, best) and math.isclose(r.solution["length"], best)


@needs_mealpy
def test_tsp_agrees_with_exact_held_karp():
    pts = [{"name": str(i), "x": float(x), "y": float(y)}
           for i, (x, y) in enumerate(np.random.default_rng(5).uniform(0, 100, (11, 2)))]
    exact = get_solver("tsp").solve({"coordinates": pts, "method": "exact"}, Progress())
    xy = np.array([[p["x"], p["y"]] for p in pts])
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).tolist()
    r = run({"mode": "tsp", "distance_matrix": D, "epoch": 300, "pop_size": 80})
    assert r.objective <= exact.objective * 1.02


@needs_mealpy
def test_two_machine_flow_shop_matches_johnson():
    jobs = [(3, 6), (7, 2), (4, 7), (5, 3), (7, 4), (2, 5)]
    johnson = get_solver("flow_shop_johnson").solve(
        {"jobs": [{"name": f"j{i}", "m1": a, "m2": b} for i, (a, b) in enumerate(jobs)]}, Progress())
    r = run({"mode": "flow_shop", "processing_times": [list(j) for j in jobs], "epoch": 80, "pop_size": 30})
    assert math.isclose(r.objective, johnson.objective)


def _makespan(P, seq):
    C = [0.0] * len(P[0])
    for j in seq:
        C[0] += P[j][0]
        for k in range(1, len(C)):
            C[k] = max(C[k], C[k - 1]) + P[j][k]
    return C[-1]


@needs_mealpy
def test_three_machine_flow_shop_matches_brute_force():
    P = [[5, 9, 8], [9, 3, 10], [9, 4, 5], [4, 8, 8], [3, 5, 6], [8, 2, 7], [6, 7, 3]]
    r = run({"mode": "flow_shop", "processing_times": P, "jobs": [f"J{i}" for i in range(7)],
             "epoch": 120, "pop_size": 40})
    best = min(_makespan(P, p) for p in itertools.permutations(range(7)))
    assert math.isclose(r.objective, best) and r.details["machines"] == 3
    assert math.isclose(_makespan(P, [int(j[1:]) for j in r.solution["sequence"]]), best)


@needs_mealpy
def test_weighted_tardiness_matches_brute_force():
    jobs = [(4, 6, 2), (2, 4, 1), (6, 18, 3), (3, 8, 2), (5, 12, 1), (7, 15, 4), (2, 5, 3)]
    r = run({"mode": "weighted_tardiness", "epoch": 150, "pop_size": 40,
             "jobs": [{"name": f"J{i}", "processing_time": p, "due_date": d, "weight": w}
                      for i, (p, d, w) in enumerate(jobs)]})

    def wt(seq):
        t = total = 0
        for j in seq:
            t += jobs[j][0]
            total += jobs[j][2] * max(0, t - jobs[j][1])
        return total
    best = min(wt(p) for p in itertools.permutations(range(7)))
    assert math.isclose(r.objective, best)
    assert r.details["tardy_jobs"] == sum(s["tardiness"] > 0 for s in r.details["schedule"])


@needs_mealpy
def test_qap_matches_brute_force():
    n = 6
    F, D = _rng_matrix(2, n, 0, 10), _rng_matrix(3, n, 1, 20)
    r = run({"mode": "qap", "flow": F, "distance": D, "epoch": 150, "pop_size": 40,
             "facilities": [f"f{i}" for i in range(n)], "locations": [f"L{i}" for i in range(n)]})
    Fa, Da = np.array(F), np.array(D)
    best = min(float((Fa * Da[np.ix_(p, p)]).sum()) for p in map(list, itertools.permutations(range(n))))
    assert math.isclose(r.objective, best)
    assert sorted(r.solution["assignment"].values()) == [f"L{i}" for i in range(n)]


@needs_mealpy
def test_compare_runs_each_algorithm_and_keeps_the_best():
    events = []
    r = run({**SPHERE, "epoch": 30, "compare": ["woa", "PSO", "tlbo"]},
            Progress(lambda kind, payload: events.append((kind, payload))))
    table = r.details["comparison"]
    assert {row["algorithm"] for row in table} == {"WOA", "PSO", "TLBO"}
    assert [row["objective"] for row in table] == sorted(row["objective"] for row in table)
    assert r.details["algorithm"] == table[0]["algorithm"] and math.isclose(r.objective, table[0]["objective"])
    keys = {k for kind, p in events if kind == "metric" for k in p}
    assert keys == {"iteration", "best_WOA", "best_PSO", "best_TLBO"}
    pct = [p["pct"] for kind, p in events if kind == "progress" and p["pct"] is not None]
    assert pct == sorted(pct) and pct[-1] == pytest.approx(100)


@needs_mealpy
def test_compare_maximisation_ranks_highest_first():
    r = run({"sense": "max", "objective": "10 - (x - 2)**2", "variables": [{"name": "x", "low": -5, "up": 5}],
             "epoch": 20, "pop_size": 10, "compare": ["TLBO", "WOA"]})
    objectives = [row["objective"] for row in r.details["comparison"]]
    assert objectives == sorted(objectives, reverse=True) and math.isclose(r.objective, objectives[0])


WT_JOBS = {"mode": "weighted_tardiness", "epoch": 40, "pop_size": 20,
           "jobs": [{"name": f"J{i}", "processing_time": p, "due_date": d, "weight": w}
                    for i, (p, d, w) in enumerate([(4, 6, 2), (2, 4, 1), (6, 18, 3), (3, 8, 2), (5, 12, 1),
                                                   (7, 15, 4), (2, 5, 3), (3, 9, 2), (6, 20, 1)])]}


@needs_mealpy
def test_local_search_never_worse_and_reports_raw_value():
    raw = run({**WT_JOBS, "algorithm": "WOA", "local_search": False})
    polished = run({**WT_JOBS, "algorithm": "WOA"})
    assert "local_search" not in raw.details
    assert math.isclose(polished.details["metaheuristic_objective"], raw.objective)
    assert polished.objective <= raw.objective
    assert math.isclose(polished.details["local_search"]["improvement"], raw.objective - polished.objective)


@needs_mealpy
def test_local_search_respects_time_cap(monkeypatch):
    from ors.solvers import metaheuristic
    monkeypatch.setattr(metaheuristic, "LOCAL_SEARCH_SECONDS", 0.5)
    P = np.random.default_rng(0).integers(1, 20, (150, 8)).tolist()
    t = time.time()
    r = run({"mode": "flow_shop", "processing_times": P, "epoch": 3, "pop_size": 10})
    assert time.time() - t < 6 and r.status == "feasible" and len(r.solution["sequence"]) == 150


@needs_mealpy
def test_cancel_during_local_search():
    cancel = threading.Event()

    def on_event(kind, payload):
        if kind == "progress" and (payload["message"] or "").startswith("Local search"):
            cancel.set()
    with pytest.raises(Cancelled):
        run(WT_JOBS, Progress(on_event, cancel))


@needs_mealpy
def test_large_unconstrained_objective_is_still_charted():
    events = []
    run({"objective": "1e7 + (x - 1)**2", "variables": [{"name": "x", "low": -5, "up": 5}], "epoch": 10,
         "pop_size": 10}, Progress(lambda kind, payload: events.append((kind, payload))))
    assert all(p["best_fitness"] is not None for kind, p in events if kind == "metric")


@pytest.mark.skipif("metaheuristic" not in REGISTRY, reason="mealpy not installed")
@pytest.mark.parametrize("data,message", [
    ({"mode": "vrp"}, "'mode' must be one of"),
    ({"mode": "tsp"}, "missing required field"),
    ({"mode": "tsp", "distance_matrix": [[0, 1, 2], [1, 0, 3]]}, "must be square"),
    ({"mode": "tsp", "distance_matrix": [[0, 1], [1, 0]], "labels": ["a"]}, "'labels' must be a list of 2"),
    ({"mode": "tsp", "distance_matrix": [[0, 1], [1, 0]], "sense": "max"}, "always minimises"),
    ({"mode": "qap", "flow": [[0, 1], [1, 0]], "distance": [[0, 1, 1], [1, 0, 1], [1, 1, 0]]}, "same size"),
    ({"mode": "flow_shop", "processing_times": [[1, -2], [3, 4]]}, "non-negative"),
    ({"mode": "weighted_tardiness", "jobs": [{"name": "a", "processing_time": 3}]}, "numeric 'processing_time'"),
    ({"mode": "tsp", "distance_matrix": [[0, 1], [1, 0]], "compare": ["WOA"]}, "at least 2"),
    ({"mode": "tsp", "distance_matrix": [[0, 1], [1, 0]], "compare": ["WOA", "woa"]}, "twice"),
])
def test_permutation_validation_messages(data, message):
    with pytest.raises(ValueError, match=message):
        get_solver("metaheuristic").validate(data)


@needs_mealpy
def test_agent_formulates_and_solves_a_flow_shop(tmp_path):
    import json

    from ors.agent import ORAgent
    from ors.jobs import JobManager
    from ors.llm import MockAdapter
    P = [[5, 9, 8], [9, 3, 10], [9, 4, 5], [4, 8, 8], [3, 5, 6]]
    good = {"mode": "flow_shop", "processing_times": P, "jobs": ["A", "B", "C", "D", "E"], "epoch": 40,
            "pop_size": 20}
    calls = {"model": 0}

    def respond(msgs, json_mode):
        system = msgs[0].content
        if system.startswith("You are a senior Operations Research (Recherche"):
            assert "metaheuristic |" in system and "flow" in system and "shops with 3+ machines" in system
            return json.dumps({"needs_clarification": False, "questions": [], "problem_class": "flow shop",
                               "algorithm": "metaheuristic", "algorithm_rationale": "3 machines", "alternatives": []})
        if "modeller" in system:
            calls["model"] += 1
            si = {**good, "jobs": ["A", "B"]} if calls["model"] == 1 else good   # first try is wrong -> repair
            return json.dumps({"title": "Shop", "summary": "", "decision_variables": [], "objective": "Min Cmax",
                               "constraints": [], "latex": "", "assumptions": [], "method_description": "TLBO",
                               "solver_input": si})
        return "done"
    llm = MockAdapter(respond)
    agent = ORAgent(llm, llm, JobManager(storage_dir=tmp_path))
    f, jid = agent.solve("Five jobs go through cutting, welding and painting ...")
    assert f.algorithm == "metaheuristic" and f.valid and f.repairs == 1
    job = agent.jobs.wait(jid, timeout=60)
    best = min(_makespan(P, p) for p in itertools.permutations(range(5)))
    assert job.status == "completed" and math.isclose(job.result["objective"], best)
