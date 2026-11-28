import itertools
import math

import numpy as np
import pytest

from ors.solvers import REGISTRY, Progress, get_solver


@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_example_solves(name):
    s = get_solver(name)
    s.validate(s.example)
    r = s.solve(s.example, Progress())
    assert r.status in {"optimal", "feasible"}, r.summary
    r.to_dict()


def _random_lp(rng, n=4, m=5, integer=False, mixed_senses=True):
    variables = [{"name": f"x{i}", "low": 0, "up": 10, **({"type": "integer"} if integer else {})} for i in range(n)]
    cons = []
    for j in range(m):
        sense = rng.choice(["<=", ">="]) if mixed_senses and j == 0 else "<="
        coefs = {f"x{i}": int(rng.integers(1, 9)) for i in range(n)}
        rhs = int(rng.integers(5, 15)) if sense == ">=" else int(rng.integers(20, 60))
        cons.append({"name": f"c{j}", "coefs": coefs, "sense": sense, "rhs": rhs})
    return {"sense": rng.choice(["max", "min"]), "variables": variables,
            "objective": {f"x{i}": int(rng.integers(1, 10)) for i in range(n)}, "constraints": cons}


@pytest.mark.parametrize("seed", range(15))
def test_simplex_matches_highs(seed):
    rng = np.random.default_rng(seed)
    lp = _random_lp(rng)
    a = get_solver("linear_programming").solve(lp, Progress())
    b = get_solver("simplex").solve(lp, Progress())
    assert a.status == b.status
    if a.status == "optimal":
        assert math.isclose(a.objective, b.objective, rel_tol=1e-7, abs_tol=1e-7)


def test_simplex_equality_and_infeasible():
    lp = {"sense": "min", "variables": [{"name": "x"}, {"name": "y"}], "objective": {"x": 2, "y": 3},
          "constraints": [{"coefs": {"x": 1, "y": 1}, "sense": "=", "rhs": 10},
                          {"coefs": {"x": 1}, "sense": ">=", "rhs": 3}]}
    r = get_solver("simplex").solve(lp, Progress())
    assert r.status == "optimal" and math.isclose(r.objective, 20)
    lp["constraints"].append({"coefs": {"x": 1, "y": 1}, "sense": "<=", "rhs": 5})
    assert get_solver("simplex").solve(lp, Progress()).status == "infeasible"


@pytest.mark.parametrize("seed", range(10))
def test_branch_and_bound_matches_milp(seed):
    rng = np.random.default_rng(100 + seed)
    lp = _random_lp(rng, integer=True)
    a = get_solver("integer_programming").solve(lp, Progress())
    b = get_solver("branch_and_bound").solve(lp, Progress())
    assert a.status == b.status or {a.status, b.status} <= {"infeasible", "no_solution"}
    if a.status == "optimal":
        assert math.isclose(a.objective, b.objective, rel_tol=1e-6, abs_tol=1e-6)


def test_lp_shadow_prices_wyndor():
    r = get_solver("linear_programming").solve(get_solver("linear_programming").example, Progress())
    sp = {c["name"]: c["shadow_price"] for c in r.details["constraints"]}
    assert math.isclose(sp["plant2"], 1.5) and math.isclose(sp["plant3"], 1.0) and abs(sp["plant1"]) < 1e-9


def test_tsp_heuristic_close_to_exact():
    rng = np.random.default_rng(3)
    pts = [{"name": str(i), "x": float(x), "y": float(y)} for i, (x, y) in enumerate(rng.uniform(0, 100, (10, 2)))]
    exact = get_solver("tsp").solve({"coordinates": pts, "method": "exact"}, Progress())
    heur = get_solver("tsp").solve({"coordinates": pts, "method": "heuristic", "iterations": 5000}, Progress())
    xy = np.array([[p["x"], p["y"]] for p in pts])
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    brute = min(sum(D[t[i], t[i + 1]] for i in range(len(t) - 1))
                for perm in itertools.permutations(range(1, 10)) for t in [(0,) + perm + (0,)]
                if perm[0] < perm[-1])
    assert math.isclose(exact.objective, brute, rel_tol=1e-9)
    assert heur.objective <= brute * 1.05


def test_knapsack_bruteforce():
    rng = np.random.default_rng(1)
    items = [{"name": f"i{k}", "value": int(rng.integers(1, 50)), "weight": int(rng.integers(1, 20))} for k in range(12)]
    r = get_solver("knapsack").solve({"capacity": 60, "items": items}, Progress())
    best = max(sum(it["value"] for it, b in zip(items, mask) if b)
               for mask in itertools.product([0, 1], repeat=12)
               if sum(it["weight"] for it, b in zip(items, mask) if b) <= 60)
    assert r.objective == best


def test_transportation_unbalanced_and_queue_known_values():
    t = get_solver("transportation").solve({"supply": {"A": 50, "B": 60}, "demand": {"X": 30, "Y": 40},
                                            "costs": [[2, 3], [4, 1]]}, Progress())
    assert t.objective == 2 * 30 + 1 * 40
    q = get_solver("queueing").solve({"model": "M/M/1", "arrival_rate": 2, "service_rate": 3}, Progress())
    assert math.isclose(q.solution["L"], 2.0) and math.isclose(q.solution["Wq"], 2 / 3)


def test_zero_sum_rock_paper_scissors():
    r = get_solver("zero_sum_game").solve({"payoff_matrix": [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]}, Progress())
    assert abs(r.objective) < 1e-9
    assert all(math.isclose(v, 1 / 3, rel_tol=1e-6) for v in r.solution["row_strategy"].values())


def test_shortest_path_negative_weights():
    r = get_solver("shortest_path").solve({"source": "a", "target": "c", "edges": [
        {"from": "a", "to": "b", "weight": 4}, {"from": "a", "to": "c", "weight": 2},
        {"from": "b", "to": "c", "weight": -3}]}, Progress())
    assert r.objective == 1 and r.details["algorithm"] == "bellman_ford"


def test_expression_sandbox_rejects_code():
    from ors.solvers.expr import compile_expr
    with pytest.raises(ValueError):
        compile_expr("__import__('os').system('echo hi')", ["x"])
    with pytest.raises(ValueError):
        compile_expr("x.__class__", ["x"])
    assert compile_expr("x**2 + sqrt(y)", ["x", "y"])([3, 16]) == 13


def test_validation_messages():
    with pytest.raises(ValueError, match="unknown variable"):
        get_solver("linear_programming").validate({"variables": [{"name": "x"}], "objective": {"y": 1},
                                                   "constraints": []})


# ---- Rust kernels & batched (CPU/GPU) evaluation -------------------------------
import pytest

from ors.solvers import native
from ors.solvers.expr import compile_batch, compile_expr

needs_rust = pytest.mark.skipif(native.lib() is None, reason="ors_native not built (cd native && maturin develop)")


def _python(monkeypatch):
    monkeypatch.setenv("OR_NATIVE", "off")


@needs_rust
def test_rust_held_karp_matches_python(monkeypatch):
    rng = np.random.default_rng(3)
    data = {"coordinates": [{"name": str(i), "x": float(x), "y": float(y)}
                            for i, (x, y) in enumerate(rng.uniform(0, 100, (11, 2)))], "method": "exact"}
    tsp = get_solver("tsp")
    rust = tsp.solve(data, Progress())
    _python(monkeypatch)
    py = tsp.solve(data, Progress())
    assert rust.details["engine"].startswith("Rust") and py.details["engine"] == "Python"
    assert rust.objective == pytest.approx(py.objective)


@needs_rust
def test_rust_tsp_heuristic_quality(monkeypatch):
    rng = np.random.default_rng(5)
    data = {"coordinates": [{"name": str(i), "x": float(x), "y": float(y)}
                            for i, (x, y) in enumerate(rng.uniform(0, 100, (60, 2)))],
            "method": "heuristic", "iterations": 20000}
    tsp = get_solver("tsp")
    rust = tsp.solve(data, Progress())
    _python(monkeypatch)
    py = tsp.solve(data, Progress())
    assert sorted(rust.solution["tour"][:-1]) == sorted(py.solution["tour"][:-1])  # visits every city once
    assert rust.objective <= py.objective * 1.05


@needs_rust
@pytest.mark.parametrize("negative", [False, True])
def test_rust_shortest_path_matches_python(monkeypatch, negative):
    sp = get_solver("shortest_path")
    data = dict(sp.example, directed=True)
    if negative:
        data = dict(data, edges=data["edges"] + [{"from": "B", "to": "C", "weight": -3}])
    rust = sp.solve(data, Progress())
    _python(monkeypatch)
    py = sp.solve(data, Progress())
    assert rust.status == py.status and rust.objective == pytest.approx(py.objective)
    assert rust.details["all_distances"] == pytest.approx(py.details["all_distances"])


@pytest.mark.parametrize("expr", ["(x**2 + y - 11)**2 + (x + y**2 - 7)**2", "max(x, y, 0) - min(x, 1)",
                                  "x if x > y else y*2", "sqrt(abs(x)) + log(y + 10) + pi", "3"])
def test_batch_expr_matches_scalar(expr):
    X = np.random.default_rng(0).uniform(-5, 5, (50, 2))
    scalar = compile_expr(expr, ["x", "y"])
    assert compile_batch(expr, ["x", "y"])(X) == pytest.approx([scalar(r) for r in X])


def test_batch_expr_keeps_whitelist():
    with pytest.raises(ValueError):
        compile_batch("__import__('os')", ["x"])


def test_ga_uses_vectorised_fitness():
    r = get_solver("genetic_algorithm").solve(dict(get_solver("genetic_algorithm").example), Progress())
    assert "NumPy" in r.details["device"] or "GPU" in r.details["device"]


def test_genetic_algorithm_maximisation_reports_true_objective():
    d = {"sense": "max", "objective": "10 - (x - 2)**2", "variables": [{"name": "x", "low": -5, "up": 5}],
         "generations": 60}
    r = get_solver("genetic_algorithm").solve(d, Progress())
    assert math.isclose(r.objective, 10, abs_tol=1e-3)
