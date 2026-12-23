"""Property-based tests (Hypothesis): solvers checked against brute force on small instances.

Every property runs on random instances small enough for itertools to find the true optimum. Termination is
guarded by a watchdog that sets the Progress cancel event, so a regression fails instead of hanging CI.
"""
from __future__ import annotations

import itertools
import keyword
import math
import os
import random
import threading
from contextlib import contextmanager
from decimal import Decimal
from unittest import mock

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ors.solvers import Cancelled, Progress, get_solver, native
from ors.solvers.expr import compile_batch, compile_expr

settings.register_profile("ors", deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ors"))

TOL = 1e-6
ENGINES = ["python"] + (["rust"] if native.lib() is not None else [])


@contextmanager
def engine(name):
    with mock.patch.dict(os.environ, {"OR_NATIVE": "off" if name == "python" else "auto"}):
        yield


def solve_within(name, data, seconds=10.0):
    """Validate and solve; fail (instead of hanging) if the solver runs longer than `seconds`."""
    stop = threading.Event()
    timer = threading.Timer(seconds, stop.set)
    timer.daemon = True
    timer.start()
    try:
        solver = get_solver(name)
        solver.validate(data)
        return solver.solve(data, Progress(cancel_event=stop))
    except Cancelled:
        pytest.fail(f"{name} did not finish within {seconds:g}s (stopped by the watchdog)")
    finally:
        timer.cancel()


# ---- knapsack ----------------------------------------------------------------------------------------------
def knapsack_brute(items, capacity):
    """Best value over every feasible count vector, with exact decimal weights."""
    cap, best = Decimal(str(capacity)), 0
    for counts in itertools.product(*(range(it.get("quantity", 1) + 1) for it in items)):
        if sum(Decimal(str(it["weight"])) * n for it, n in zip(items, counts)) <= cap:
            best = max(best, sum(it["value"] * n for it, n in zip(items, counts)))
    return best


def check_knapsack_result(r, items, capacity):
    by_name = {it["name"]: it for it in items}
    chosen = r.solution["selected"]
    assert all(0 < n <= by_name[k].get("quantity", 1) for k, n in chosen.items())
    assert math.isclose(r.objective, sum(by_name[k]["value"] * n for k, n in chosen.items()), abs_tol=TOL)
    used = sum(Decimal(str(by_name[k]["weight"])) * n for k, n in chosen.items())
    assert used <= Decimal(str(capacity))
    assert r.details["capacity_used"] <= capacity + TOL
    assert math.isclose(r.details["capacity_used"], float(used), abs_tol=TOL)


def named(items):
    return [dict(it, name=f"item{i}") for i, it in enumerate(items)]


int_items = st.lists(st.fixed_dictionaries({"value": st.integers(0, 50), "weight": st.integers(0, 20),
                                            "quantity": st.integers(1, 3)}), min_size=1, max_size=6).map(named)


@given(items=int_items, capacity=st.integers(0, 60))
def test_knapsack_is_optimal_with_integer_weights(items, capacity):
    r = solve_within("knapsack", {"capacity": capacity, "items": items})
    assert r.status == "optimal"
    check_knapsack_result(r, items, capacity)
    assert math.isclose(r.objective, knapsack_brute(items, capacity), abs_tol=TOL)


@st.composite
def decimal_knapsack(draw):
    places = draw(st.integers(1, 3))
    scale = 10 ** places
    decimal = st.integers(0, 20 * scale).map(lambda k: k / scale)
    items = draw(st.lists(st.fixed_dictionaries({"value": st.integers(0, 50), "weight": decimal,
                                                 "quantity": st.integers(1, 2)}), min_size=1, max_size=6))
    return named(items), draw(st.integers(0, 40 * scale).map(lambda k: k / scale))


@given(case=decimal_knapsack())
def test_knapsack_never_exceeds_capacity_with_decimal_weights(case):
    items, capacity = case
    r = solve_within("knapsack", {"capacity": capacity, "items": items})
    assert r.status == "optimal"  # precision is inferred from the data, so no rounding happens
    check_knapsack_result(r, items, capacity)
    assert math.isclose(r.objective, knapsack_brute(items, capacity), abs_tol=TOL)


@given(case=decimal_knapsack(), precision=st.integers(0, 1))
def test_knapsack_with_too_low_precision_stays_feasible(case, precision):
    items, capacity = case
    r = solve_within("knapsack", {"capacity": capacity, "items": items, "precision": precision})
    assert r.status in {"optimal", "feasible"}
    check_knapsack_result(r, items, capacity)
    assert r.objective <= knapsack_brute(items, capacity) + TOL


# ---- assignment --------------------------------------------------------------------------------------------
def assignment_brute(C, forbidden, maximize):
    """Best total over complete assignments (min(rows, cols) pairs) avoiding forbidden cells; None if none."""
    r, c, bad = len(C), len(C[0]), {tuple(p) for p in forbidden}
    if r <= c:
        candidates = (list(zip(range(r), cols)) for cols in itertools.permutations(range(c), r))
    else:
        candidates = (list(zip(rows, range(c))) for rows in itertools.permutations(range(r), c))
    totals = [sum(C[i][j] for i, j in p) for p in candidates if not bad & set(p)]
    return (max if maximize else min)(totals) if totals else None


@st.composite
def assignment_case(draw, with_forbidden=True):
    r, c = draw(st.integers(1, 4)), draw(st.integers(1, 4))
    C = draw(st.lists(st.lists(st.integers(-20, 50), min_size=c, max_size=c), min_size=r, max_size=r))
    cells = list(itertools.product(range(r), range(c)))
    forbidden = draw(st.lists(st.sampled_from(cells), unique=True, max_size=len(cells))) if with_forbidden else []
    return C, [list(p) for p in forbidden], draw(st.sampled_from(["min", "max"]))


def check_assignment(case):
    C, forbidden, sense = case
    data = {"cost_matrix": C, "sense": sense, **({"forbidden": forbidden} if forbidden else {})}
    r = solve_within("assignment", data)
    expected = assignment_brute(C, forbidden, sense == "max")
    if expected is None:
        assert r.status == "infeasible", r.summary
        return
    assert r.status == "optimal", r.summary
    pairs = [(int(p["row"][1:]) - 1, int(p["col"][1:]) - 1) for p in r.solution["assignment"]]
    assert len(pairs) == min(len(C), len(C[0]))
    assert len({i for i, _ in pairs}) == len(pairs) and len({j for _, j in pairs}) == len(pairs)
    assert not {tuple(p) for p in forbidden} & set(pairs)
    assert math.isclose(r.objective, sum(C[i][j] for i, j in pairs), abs_tol=TOL)
    assert math.isclose(r.objective, expected, abs_tol=TOL)


@given(case=assignment_case(with_forbidden=False))
def test_assignment_is_optimal(case):
    check_assignment(case)


@given(case=assignment_case())
def test_assignment_respects_forbidden_pairs(case):
    check_assignment(case)


# ---- TSP ---------------------------------------------------------------------------------------------------
@st.composite
def distance_matrix(draw, min_n, max_n):
    n, symmetric = draw(st.integers(min_n, max_n)), draw(st.booleans())
    D = [[0] * n for _ in range(n)]
    for i, j in itertools.product(range(n), repeat=2):
        if i != j:
            D[i][j] = D[j][i] if symmetric and j < i else draw(st.integers(1, 30))
    return D


def tour_length(D, idx):
    return sum(D[idx[i]][idx[i + 1]] for i in range(len(idx) - 1))


def tsp_brute(D):
    n = len(D)
    if n == 1:
        return 0
    return min(tour_length(D, (0,) + p + (0,)) for p in itertools.permutations(range(1, n)))


def check_tour(r, D):
    idx = [int(x) for x in r.solution["tour"]]
    assert idx[0] == idx[-1] and sorted(idx[:-1]) == list(range(len(D)))
    assert math.isclose(r.objective, tour_length(D, idx), abs_tol=TOL)


@pytest.mark.parametrize("eng", ENGINES)
@given(D=distance_matrix(1, 6))
def test_tsp_exact_is_optimal(eng, D):
    with engine(eng):
        r = solve_within("tsp", {"distance_matrix": D, "method": "exact"})
    assert r.status == "optimal"
    check_tour(r, D)
    assert math.isclose(r.objective, tsp_brute(D), abs_tol=TOL)


@pytest.mark.parametrize("eng", ENGINES)
@given(D=distance_matrix(3, 8), iterations=st.integers(0, 400), seed=st.integers(0, 2**32))
def test_tsp_heuristic_terminates_with_a_valid_tour(eng, D, iterations, seed):
    with engine(eng):
        r = solve_within("tsp", {"distance_matrix": D, "method": "heuristic", "iterations": iterations,
                                 "seed": seed}, seconds=3)
    assert r.details["engine"].lower().startswith(eng)
    check_tour(r, D)
    assert r.objective >= tsp_brute(D) - TOL


# ---- transportation ----------------------------------------------------------------------------------------
@st.composite
def transportation_case(draw):
    m, n = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    supply = {f"S{i}": draw(st.integers(0, 20)) for i in range(m)}
    demand = {f"D{j}": draw(st.integers(0, 20)) for j in range(n)}
    costs = draw(st.lists(st.lists(st.integers(0, 9), min_size=n, max_size=n), min_size=m, max_size=m))
    return {"supply": supply, "demand": demand, "costs": costs}


@given(data=transportation_case())
def test_transportation_meets_supply_and_demand(data):
    r = solve_within("transportation", data)
    assert r.status == "optimal", r.summary
    supply, demand = dict(data["supply"]), dict(data["demand"])
    gap = sum(supply.values()) - sum(demand.values())
    if gap > 0:
        demand["DUMMY_DEST"] = gap
    elif gap < 0:
        supply["DUMMY_SOURCE"] = -gap
    shipments = r.solution["shipments"]
    assert all(s["quantity"] >= -TOL for s in shipments)
    for k, qty in supply.items():
        assert math.isclose(sum(s["quantity"] for s in shipments if s["from"] == k), qty, abs_tol=TOL)
    for k, qty in demand.items():
        assert math.isclose(sum(s["quantity"] for s in shipments if s["to"] == k), qty, abs_tol=TOL)
    assert math.isclose(r.objective, sum(s["quantity"] * s["unit_cost"] for s in shipments), abs_tol=TOL)
    vam = np.array(r.details["vam_allocation"])
    assert (vam >= -TOL).all()
    assert np.allclose(vam.sum(axis=1), list(supply.values()), atol=TOL)
    assert np.allclose(vam.sum(axis=0), list(demand.values()), atol=TOL)
    assert r.objective <= r.details["vam_initial_cost"] + TOL


# ---- expr --------------------------------------------------------------------------------------------------
VARS = ["x", "y"]
number = st.integers(-9, 9).map(str) | st.floats(-9, 9, allow_nan=False).map(lambda v: f"{v:.3f}")
leaf = st.sampled_from(VARS) | number


def _arith(children):
    """Exact IEEE arithmetic only, so both evaluators agree bit for bit (safe to feed floor, %, comparisons)."""
    pair = st.tuples(children, children)
    return st.one_of(
        st.tuples(children, st.sampled_from(["+", "-", "*"]), children).map(lambda t: f"({t[0]} {t[1]} {t[2]})"),
        st.tuples(children, st.sampled_from(["%", "//", "/"]), children).map(
            lambda t: f"({t[0]} {t[1]} (abs({t[2]}) + 1))"),
        st.tuples(st.sampled_from(["floor", "ceil", "abs", "-"]), children).map(lambda t: f"{t[0]}({t[1]})"),
        st.tuples(st.sampled_from(["min", "max"]), pair).map(lambda t: f"{t[0]}({t[1][0]}, {t[1][1]})"),
        st.tuples(children, children, st.sampled_from(["<", "<=", ">", ">=", "==", "!="]), children, children).map(
            lambda t: f"({t[0]} if {t[1]} {t[2]} {t[3]} else {t[4]})"),
    )


arith = st.recursive(leaf, _arith, max_leaves=6)
smooth_leaf = st.one_of(
    arith,
    st.tuples(st.sampled_from(["sin", "cos", "atan", "tanh"]), arith).map(lambda t: f"{t[0]}({t[1]})"),
    arith.map(lambda e: f"sqrt(abs({e}))"),
    arith.map(lambda e: f"log(abs({e}) + 1)"),
    arith.map(lambda e: f"log10(abs({e}) + 1)"),
    arith.map(lambda e: f"exp(sin({e}))"),
    arith.map(lambda e: f"pow(tanh({e}), 2)"),
)
expressions = st.recursive(smooth_leaf, lambda c: st.tuples(c, st.sampled_from(["+", "-", "*"]), c).map(
    lambda t: f"({t[0]} {t[1]} {t[2]})"), max_leaves=4)
points = st.lists(st.tuples(st.floats(-10, 10, allow_nan=False), st.floats(-10, 10, allow_nan=False)),
                  min_size=1, max_size=5)


@given(expr=expressions, pts=points)
def test_compile_expr_and_compile_batch_agree(expr, pts):
    scalar, batch = compile_expr(expr, VARS), compile_batch(expr, VARS)
    out = batch(np.array(pts, dtype=float))
    assert out.shape == (len(pts),)
    for p, b in zip(pts, out):
        assert math.isclose(scalar(p), float(b), rel_tol=1e-9, abs_tol=TOL), (expr, p)


identifiers = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,8}", fullmatch=True).filter(
    lambda s: not keyword.iskeyword(s) and s not in {"x", "y", "pi", "e", "sin", "cos", "tan", "exp", "log", "log10",
                                                     "sqrt", "abs", "min", "max", "pow", "floor", "ceil", "atan",
                                                     "tanh", "True", "False", "None"})


@pytest.mark.parametrize("compiler", [compile_expr, compile_batch])
@given(name=identifiers)
def test_unknown_names_are_rejected(compiler, name):
    with pytest.raises(ValueError):
        compiler(f"x + {name}", VARS)
    with pytest.raises(ValueError):
        compiler(f"{name}(x)", VARS)


@pytest.mark.parametrize("compiler", [compile_expr, compile_batch])
@given(base=st.sampled_from(["x", "(x + 1)", "sin(x)", "()", "''", "1"]), attr=identifiers)
def test_attribute_access_is_rejected(compiler, base, attr):
    with pytest.raises(ValueError):
        compiler(f"{base}.{attr}", VARS)


@pytest.mark.parametrize("compiler", [compile_expr, compile_batch])
@pytest.mark.parametrize("expr", ["__import__('os')", "import os", "from os import path", "x.__class__",
                                  "__import__('os').system('echo')", "exec('1')", "eval('1')", "open('f')",
                                  "globals()", "(lambda: 1)()", "[x for x in (1,)]", "x.real", "sin.__self__"])
def test_imports_and_escapes_are_rejected(compiler, expr):
    with pytest.raises(ValueError):
        compiler(expr, VARS)


# ---- explicit regressions ----------------------------------------------------------------------------------
def test_regression_knapsack_decimal_weights_do_not_exceed_capacity():
    items = [{"name": "a", "value": 1, "weight": 5.4}, {"name": "b", "value": 1, "weight": 5.4}]
    r = solve_within("knapsack", {"capacity": 10, "items": items})
    assert r.status == "optimal" and r.objective == 1
    assert sum(r.solution["selected"].values()) == 1 and math.isclose(r.details["capacity_used"], 5.4)
    low = solve_within("knapsack", {"capacity": 10, "items": items, "precision": 0})
    assert low.status == "feasible" and low.details["capacity_used"] <= 10


def test_regression_knapsack_rejects_negative_weight_and_huge_scale():
    with pytest.raises(ValueError, match="weight"):
        get_solver("knapsack").validate({"capacity": 5, "items": [{"name": "a", "value": 1, "weight": -1}]})
    with pytest.raises(ValueError, match="5e6"):
        get_solver("knapsack").solve({"capacity": 10, "items": [{"name": "a", "value": 1, "weight": 0.1 + 0.2}]},
                                     Progress())


@pytest.mark.parametrize("eng", ENGINES)
def test_regression_tsp_heuristic_terminates_on_asymmetric_matrix(eng):
    rng, n = random.Random(4), 14
    D = [[0 if i == j else rng.randint(1, 30) for j in range(n)] for i in range(n)]
    with engine(eng):
        r = solve_within("tsp", {"distance_matrix": D, "method": "heuristic"}, seconds=10)
    assert r.details["engine"].lower().startswith(eng)
    check_tour(r, D)


def test_regression_tsp_two_cities_asymmetric_cost():
    r = solve_within("tsp", {"distance_matrix": [[0, 3], [10, 0]]})
    assert r.status == "optimal" and r.objective == 13


def test_regression_assignment_forbidden_pair_is_infeasible():
    r = solve_within("assignment", {"cost_matrix": [[5]], "forbidden": [[0, 0]]})
    assert r.status == "infeasible" and "forbidden" in r.summary


# ---- input validation --------------------------------------------------------------------------------------
@given(capacity=st.one_of(st.integers(-1000, -1), st.floats(-1000, -1e-9)))
def test_knapsack_rejects_negative_capacity(capacity):
    with pytest.raises(ValueError, match="capacity must be >= 0"):
        get_solver("knapsack").validate({"capacity": capacity, "items": [{"name": "a", "value": 1, "weight": 1}]})


@given(rows=st.integers(1, 4), cols=st.integers(1, 4), data=st.data())
def test_assignment_rejects_forbidden_cells_outside_the_matrix(rows, cols, data):
    bad_row = data.draw(st.one_of(st.integers(-10, -1), st.integers(rows, rows + 10)))
    bad_col = data.draw(st.one_of(st.integers(-10, -1), st.integers(cols, cols + 10)))
    cell = data.draw(st.sampled_from([[bad_row, 0], [0, bad_col], [bad_row, bad_col]]))
    with pytest.raises(ValueError, match="forbidden"):
        get_solver("assignment").validate({"cost_matrix": [[1] * cols] * rows, "forbidden": [cell]})


def test_regression_knapsack_negative_capacity_is_a_clear_error():
    with pytest.raises(ValueError, match="capacity must be >= 0"):
        get_solver("knapsack").validate({"capacity": -1, "items": [{"name": "a", "value": 1, "weight": 1}]})


@pytest.mark.parametrize("forbidden", [[[5, 0]], [[-1, 0]], [[0, -1]], [[0]], [[0, 1, 2]], [["a", 0]], [[0.5, 0]],
                                       [[True, 0]], [0], "x"])
def test_regression_assignment_invalid_forbidden_is_rejected(forbidden):
    with pytest.raises(ValueError, match="forbidden"):
        get_solver("assignment").validate({"cost_matrix": [[1, 2], [3, 4]], "forbidden": forbidden})


def test_regression_assignment_negative_index_cannot_sneak_a_forbidden_pair():
    with pytest.raises(ValueError, match="forbidden"):
        solve_within("assignment", {"cost_matrix": [[5]], "forbidden": [[-1, 0]]})


@pytest.mark.parametrize("coordinates", [[], {}, [{"name": "a", "x": 0}], [{"x": 0, "y": 0}], "abc"])
def test_regression_tsp_rejects_empty_or_malformed_coordinates(coordinates):
    with pytest.raises(ValueError, match="coordinates"):
        get_solver("tsp").validate({"coordinates": coordinates})
