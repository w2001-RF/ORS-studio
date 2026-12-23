"""Symbolic checks with z3 and CrossHair, on top of the Hypothesis properties in test_properties.py.

- z3 proves the 2-opt reversal delta exact for *every* real distance matrix of a given size, by running the
  production function on symbolic values.
- z3's optimiser is an independent exact oracle for knapsack and assignment instances too big for brute force.
- CrossHair (as a Hypothesis backend) explores the same delta function symbolically instead of by sampling.

Each tool is optional: the tests that need it are skipped when it is not installed.
"""
from __future__ import annotations

import importlib.util
import itertools
import math
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ors.solvers import Progress, get_solver
from ors.solvers.combinatorial import TSP

z3 = pytest.importorskip("z3")
needs_crosshair = pytest.mark.skipif(importlib.util.find_spec("hypothesis_crosshair_provider") is None,
                                     reason="hypothesis-crosshair is not installed")


def cycle_length(D, t):
    return sum(D[t[j], t[(j + 1) % len(t)]] for j in range(len(t)))


def reversed_segment(t, i, k):
    return t[:i] + t[i:k + 1][::-1] + t[k + 1:]


def is_valid(claim) -> bool:
    """True if z3 finds no counterexample to `claim` (i.e. it holds for all values of its symbols)."""
    s = z3.Solver()
    s.add(z3.Not(claim))
    return s.check() == z3.unsat


# ---- z3 proof: the reversal delta used by 2-opt and simulated annealing -------------------------------------
@pytest.mark.parametrize("n", range(3, 9))
@pytest.mark.parametrize("symmetric", [False, True])
def test_reversal_delta_is_exact_for_every_matrix(n, symmetric):
    """For symbolic D (any reals), delta == length(after reversal) - length(before), for every segment i..k.
    The tour is the identity; since every entry is a free symbol, that covers every tour."""
    D = {}
    for a, b in itertools.permutations(range(n), 2):
        D[a, b] = D[b, a] if symmetric and (b, a) in D else z3.Real(f"d_{a}_{b}")
    tour = list(range(n))
    for i in range(1, n - 1):
        for k in range(i + 1, n):
            delta = TSP._reversal_delta(D, tour, i, k, symmetric)
            truth = cycle_length(D, reversed_segment(tour, i, k)) - cycle_length(D, tour)
            assert is_valid(delta == truth), (n, i, k)


def test_symmetric_shortcut_is_wrong_on_asymmetric_matrices():
    """The old O(1) formula (bug 2) is not exact once D[i][j] != D[j][i]: z3 finds a counterexample."""
    D = {(a, b): z3.Real(f"d_{a}_{b}") for a, b in itertools.permutations(range(4), 2)}
    tour = [0, 1, 2, 3]
    shortcut = TSP._reversal_delta(D, tour, 1, 2, symmetric=True)
    truth = cycle_length(D, reversed_segment(tour, 1, 2)) - cycle_length(D, tour)
    assert not is_valid(shortcut == truth)


# ---- z3 as an exact oracle --------------------------------------------------------------------------------
def z3_optimum(opt: "z3.Optimize", objective, maximize: bool):
    h = opt.maximize(objective) if maximize else opt.minimize(objective)
    if opt.check() != z3.sat:
        return None
    value = opt.upper(h) if maximize else opt.lower(h)
    return Fraction(value.as_fraction()) if z3.is_rational_value(value) else Fraction(value.as_long())


@st.composite
def knapsack_case(draw):
    scale = 10 ** draw(st.integers(0, 2))
    items = draw(st.lists(st.fixed_dictionaries({
        "value": st.integers(0, 100), "weight": st.integers(0, 25 * scale).map(lambda k: k / scale),
        "quantity": st.integers(1, 5)}), min_size=1, max_size=12))
    items = [dict(it, name=f"item{i}") for i, it in enumerate(items)]
    return items, draw(st.integers(0, 50 * scale).map(lambda k: k / scale))


@settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.too_slow])
@given(case=knapsack_case())
def test_knapsack_matches_z3_optimum(case):
    items, capacity = case
    opt, counts = z3.Optimize(), []
    for i, it in enumerate(items):
        n = z3.Int(f"n{i}")
        opt.add(n >= 0, n <= it["quantity"])
        counts.append(n)
    exact = lambda x: z3.RealVal(str(Decimal(str(x))))  # rational, no float rounding
    opt.add(z3.Sum([exact(it["weight"]) * n for it, n in zip(items, counts)]) <= exact(capacity))
    best = z3_optimum(opt, z3.Sum([it["value"] * n for it, n in zip(items, counts)]), maximize=True)
    r = get_solver("knapsack").solve({"capacity": capacity, "items": items}, Progress())
    assert r.status == "optimal"
    assert math.isclose(r.objective, float(best), abs_tol=1e-6)
    assert r.details["capacity_used"] <= capacity + 1e-9


@st.composite
def assignment_case(draw):
    rows, cols = draw(st.integers(1, 6)), draw(st.integers(1, 6))
    C = draw(st.lists(st.lists(st.integers(-50, 100), min_size=cols, max_size=cols), min_size=rows, max_size=rows))
    cells = list(itertools.product(range(rows), range(cols)))
    forbidden = draw(st.lists(st.sampled_from(cells), unique=True, max_size=len(cells)))
    return C, [list(p) for p in forbidden], draw(st.sampled_from(["min", "max"]))


@settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.too_slow])
@given(case=assignment_case())
def test_assignment_matches_z3_optimum(case):
    C, forbidden, sense = case
    rows, cols = len(C), len(C[0])
    x = [[z3.Bool(f"x_{i}_{j}") for j in range(cols)] for i in range(rows)]
    opt, as_int = z3.Optimize(), lambda b: z3.If(b, 1, 0)
    for i in range(rows):
        opt.add(z3.Sum([as_int(x[i][j]) for j in range(cols)]) <= 1)
    for j in range(cols):
        opt.add(z3.Sum([as_int(x[i][j]) for i in range(rows)]) <= 1)
    opt.add(z3.Sum([as_int(v) for row in x for v in row]) == min(rows, cols))  # a complete assignment
    for i, j in forbidden:
        opt.add(z3.Not(x[i][j]))
    best = z3_optimum(opt, z3.Sum([C[i][j] * as_int(x[i][j]) for i in range(rows) for j in range(cols)]),
                      maximize=sense == "max")
    r = get_solver("assignment").solve({"cost_matrix": C, "sense": sense, "forbidden": forbidden}, Progress())
    if best is None:
        assert r.status == "infeasible"
    else:
        assert r.status == "optimal" and math.isclose(r.objective, float(best), abs_tol=1e-6)


# ---- CrossHair: symbolic exploration through Hypothesis ---------------------------------------------------
@st.composite
def tour_and_segment(draw):
    n = draw(st.integers(3, 5))
    D = {(a, b): draw(st.integers(-100, 100)) for a, b in itertools.permutations(range(n), 2)}
    tour = draw(st.permutations(range(n)))
    i = draw(st.integers(1, n - 2))
    return D, list(tour), i, draw(st.integers(i + 1, n - 1))


@needs_crosshair
@settings(backend="crosshair", deadline=None, max_examples=40,
          suppress_health_check=list(HealthCheck))
@given(case=tour_and_segment())
def test_reversal_delta_with_crosshair(case):
    D, tour, i, k = case
    symmetric = all(D[a, b] == D[b, a] for a, b in D)
    delta = TSP._reversal_delta(D, tour, i, k, symmetric)
    assert delta == cycle_length(D, reversed_segment(tour, i, k)) - cycle_length(D, tour)
