"""mealpy-backed `metaheuristic` solver: known optima, constraints, progress, cancellation and validation."""
from __future__ import annotations

import itertools
import math
import subprocess
import sys
import threading
import time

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
