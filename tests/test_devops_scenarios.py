"""Software-engineering and DevOps scenarios: each solver is checked against an independently computed optimum."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from ors.solvers import Progress, get_solver


def solve(name: str, data: dict):
    s = get_solver(name)
    s.validate(data)
    r = s.solve(data, Progress())
    r.to_dict()
    return r


# ---------------------------------------------------------------- capacity and cost (LP / MIP / knapsack)

def test_cloud_instance_mix():
    types = {"m5_large": (2, 8, 0.096), "m5_xlarge": (4, 16, 0.192), "r5_xlarge": (4, 32, 0.252),
             "c5_2xlarge": (8, 16, 0.34)}
    data = {"sense": "min",
            "variables": [{"name": n, "low": 0, "type": "integer"} for n in types],
            "objective": {n: c for n, (_, _, c) in types.items()},
            "constraints": [{"name": "vcpu", "coefs": {n: v for n, (v, _, _) in types.items()},
                             "sense": ">=", "rhs": 64},
                            {"name": "ram", "coefs": {n: m for n, (_, m, _) in types.items()},
                             "sense": ">=", "rhs": 256},
                            {"name": "machines", "coefs": {n: 1 for n in types}, "sense": "<=", "rhs": 20}]}
    r = solve("integer_programming", data)
    spec = list(types.values())
    best = min(sum(k * s[2] for k, s in zip(ks, spec)) for ks in itertools.product(range(21), repeat=4)
               if sum(ks) <= 20 and sum(k * s[0] for k, s in zip(ks, spec)) >= 64
               and sum(k * s[1] for k, s in zip(ks, spec)) >= 256)
    assert r.status == "optimal" and math.isclose(r.objective, best, rel_tol=1e-9)


def test_reserved_vs_on_demand():
    demand = [10, 12, 15, 18, 20, 25, 30, 28, 22, 16, 12, 10]
    reserved_year, on_demand_month = 0.06 * 8760, 0.10 * 730
    variables = [{"name": "r", "low": 0}] + [{"name": f"o{m}", "low": 0} for m in range(12)]
    objective = {"r": reserved_year, **{f"o{m}": on_demand_month for m in range(12)}}
    cons = [{"name": f"m{m}", "coefs": {"r": 1, f"o{m}": 1}, "sense": ">=", "rhs": d} for m, d in enumerate(demand)]
    r = solve("linear_programming", {"sense": "min", "variables": variables, "objective": objective,
                                     "constraints": cons})
    cost = lambda k: reserved_year * k + on_demand_month * sum(max(0, d - k) for d in demand)
    best = min(cost(k) for k in range(max(demand) + 1))
    assert r.status == "optimal" and math.isclose(r.objective, best, rel_tol=1e-9)


def test_kubernetes_bin_packing():
    pods = [(2, 4), (1, 8), (1, 2), (2, 6), (1, 4), (1, 2), (0.5, 1), (0.5, 3), (1, 4), (1, 6), (0.5, 2), (0.5, 2)]
    nodes, cpu_cap, mem_cap = 5, 4, 16
    variables = [{"name": f"y{n}", "type": "binary"} for n in range(nodes)]
    variables += [{"name": f"x{p}_{n}", "type": "binary"} for p in range(len(pods)) for n in range(nodes)]
    cons = [{"name": f"place{p}", "coefs": {f"x{p}_{n}": 1 for n in range(nodes)}, "sense": "=", "rhs": 1}
            for p in range(len(pods))]
    for n in range(nodes):
        for res, (i, cap) in {"cpu": (0, cpu_cap), "mem": (1, mem_cap)}.items():
            coefs = {**{f"x{p}_{n}": pod[i] for p, pod in enumerate(pods)}, f"y{n}": -cap}
            cons.append({"name": f"{res}{n}", "coefs": coefs, "sense": "<=", "rhs": 0})
    r = solve("integer_programming", {"sense": "min", "variables": variables,
                                      "objective": {f"y{n}": 1 for n in range(nodes)}, "constraints": cons})
    lower_bound = max(math.ceil(sum(c for c, _ in pods) / cpu_cap), math.ceil(sum(m for _, m in pods) / mem_cap))
    assert r.status == "optimal" and round(r.objective) == lower_bound == 3
    for n in range(nodes):
        placed = [p for p in range(len(pods)) if r.solution.get(f"x{p}_{n}", 0) > 0.5]
        assert sum(pods[p][0] for p in placed) <= cpu_cap + 1e-9 and sum(pods[p][1] for p in placed) <= mem_cap + 1e-9


def _knapsack_brute(items, capacity):
    return max(sum(v for _, v, _ in combo) for k in range(len(items) + 1) for combo in itertools.combinations(items, k)
               if sum(w for _, _, w in combo) <= capacity + 1e-9)


def test_sprint_planning():
    backlog = [("auth_sso", 90, 13), ("search", 70, 8), ("dark_mode", 20, 3), ("billing_v2", 120, 21),
               ("perf_fix", 60, 5), ("export_csv", 30, 5), ("audit_log", 50, 8), ("onboarding", 40, 8)]
    r = solve("knapsack", {"capacity": 40, "items": [{"name": n, "value": v, "weight": w} for n, v, w in backlog]})
    assert math.isclose(r.objective, _knapsack_brute(backlog, 40))
    assert sum(w for n, _, w in backlog if n in r.solution["selected"]) <= 40


def test_ci_test_suite_selection():
    tests = [("unit", 40, 2.5), ("integration_db", 35, 6.0), ("e2e_checkout", 50, 9.5), ("contract", 25, 1.5),
             ("smoke", 30, 1.0), ("security_scan", 45, 7.0), ("lint", 10, 0.5), ("perf", 20, 4.5)]
    r = solve("knapsack", {"capacity": 15, "precision": 1,
                           "items": [{"name": n, "value": v, "weight": w} for n, v, w in tests]})
    assert math.isclose(r.objective, _knapsack_brute(tests, 15))


# ---------------------------------------------------------------- team and work allocation

def _assignment_brute(m):
    m = np.asarray(m, float)
    rows, cols = m.shape
    return min(sum(m[i, p[i]] for i in range(rows)) for p in itertools.permutations(range(cols), rows))


def test_code_review_assignment():
    hours = [[2, 4, 6, 3, 5], [3, 2, 5, 4, 6], [6, 5, 2, 4, 3], [4, 6, 3, 2, 5], [5, 3, 4, 6, 2]]
    r = solve("assignment", {"sense": "min", "row_labels": [f"PR{i}" for i in range(5)],
                             "col_labels": ["ana", "ben", "chen", "dina", "eli"], "cost_matrix": hours})
    assert math.isclose(r.objective, _assignment_brute(hours))
    assert len({a["col"] for a in r.solution["assignment"]}) == 5


def test_incident_routing_rectangular():
    cost = [[3, 7, 5, 8, 4], [6, 2, 7, 5, 6], [5, 6, 3, 4, 7], [8, 5, 6, 2, 5]]
    r = solve("assignment", {"sense": "min", "row_labels": ["db_down", "latency", "cert_expiry", "disk_full"],
                             "col_labels": ["e1", "e2", "e3", "e4", "e5"], "cost_matrix": cost})
    assert math.isclose(r.objective, _assignment_brute(cost))
    assert len(r.solution["assignment"]) == 4


def test_traffic_routing_regions():
    supply = {"eu_west": 5000, "us_east": 8000, "ap_south": 6000}
    demand = {"europe": 4000, "americas": 5000, "asia": 6000, "africa": 3000}
    latency = [[20, 90, 160, 60], [90, 25, 200, 120], [150, 210, 30, 110]]
    r = solve("transportation", {"supply": supply, "demand": demand, "costs": latency})
    s, d = list(supply), list(demand)
    variables = [{"name": f"x{i}{j}", "low": 0} for i in range(3) for j in range(4)]
    cons = [{"name": f"s{i}", "coefs": {f"x{i}{j}": 1 for j in range(4)}, "sense": "<=", "rhs": supply[s[i]]}
            for i in range(3)]
    cons += [{"name": f"d{j}", "coefs": {f"x{i}{j}": 1 for i in range(3)}, "sense": "=", "rhs": demand[d[j]]}
             for j in range(4)]
    lp = solve("linear_programming", {"sense": "min", "variables": variables, "constraints": cons,
                                      "objective": {f"x{i}{j}": latency[i][j] for i in range(3) for j in range(4)}})
    assert math.isclose(r.objective, lp.objective, rel_tol=1e-9)


# ---------------------------------------------------------------- networks and infrastructure

def test_datacenter_latency_path():
    edges = [("paris", "frankfurt", 9), ("paris", "london", 7), ("london", "newyork", 70), ("frankfurt", "dubai", 95),
             ("frankfurt", "mumbai", 120), ("dubai", "mumbai", 30), ("dubai", "singapore", 70),
             ("mumbai", "singapore", 55), ("newyork", "singapore", 240)]
    r = solve("shortest_path", {"directed": False, "source": "paris", "target": "singapore",
                                "edges": [{"from": a, "to": b, "weight": w} for a, b, w in edges]})
    assert math.isclose(r.objective, 9 + 95 + 70)
    assert r.solution["path"] == ["paris", "frankfurt", "dubai", "singapore"]


def test_cdn_bandwidth_bottleneck():
    edges = [("origin", "tier1a", 40), ("origin", "tier1b", 30), ("tier1a", "edge1", 25), ("tier1a", "edge2", 20),
             ("tier1b", "edge2", 15), ("tier1b", "edge3", 20), ("edge1", "users", 30), ("edge2", "users", 25),
             ("edge3", "users", 10)]
    r = solve("max_flow", {"source": "origin", "sink": "users",
                           "edges": [{"from": a, "to": b, "capacity": c} for a, b, c in edges]})
    assert math.isclose(r.objective, 25 + 25 + 10)
    assert math.isclose(sum(e["capacity"] for e in r.details["min_cut"]), r.objective)


def test_data_replication_min_cost():
    supplies = {"src_eu": 6, "src_us": 4, "hub": 0, "dst_ap": -3, "dst_sa": -4, "dst_af": -3}
    edges = [("src_eu", "hub", 1, 5), ("src_us", "hub", 2, 5), ("src_eu", "dst_af", 3, None),
             ("src_us", "dst_sa", 2, 3), ("hub", "dst_ap", 4, None), ("hub", "dst_sa", 3, None),
             ("hub", "dst_af", 2, None)]
    r = solve("min_cost_flow", {"supplies": supplies, "edges": [
        {"from": a, "to": b, "cost": c, **({"capacity": k} if k else {})} for a, b, c, k in edges]})
    variables = [{"name": f"f{i}", "low": 0, "up": k} for i, (_, _, _, k) in enumerate(edges)]
    cons = [{"name": n, "sense": "=", "rhs": b,
             "coefs": {f"f{i}": (1 if a == n else -1) for i, (a, t, _, _) in enumerate(edges) if n in (a, t)}}
            for n, b in supplies.items()]
    lp = solve("linear_programming", {"sense": "min", "variables": variables, "constraints": cons,
                                      "objective": {f"f{i}": c for i, (_, _, c, _) in enumerate(edges)}})
    assert math.isclose(r.objective, lp.objective, rel_tol=1e-9)


def test_rack_cabling_spanning_tree():
    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 50, (8, 2))
    edges = [(i, j, float(np.hypot(*(pts[i] - pts[j])))) for i in range(8) for j in range(i + 1, 8)]
    r = solve("minimum_spanning_tree", {"edges": [{"from": f"r{a}", "to": f"r{b}", "weight": w} for a, b, w in edges]})
    in_tree, total = {0}, 0.0
    while len(in_tree) < 8:
        w, j = min((w, b if a in in_tree else a) for a, b, w in edges if (a in in_tree) != (b in in_tree))
        in_tree.add(j)
        total += w
    assert math.isclose(r.objective, total, rel_tol=1e-9) and len(r.solution["edges"]) == 7


def test_microservice_migration_order():
    rng = np.random.default_rng(11)
    n = 8
    m = rng.integers(1, 30, (n, n)).astype(float)
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    labels = ["gateway"] + [f"svc{i}" for i in range(1, n)]
    r = solve("tsp", {"distance_matrix": m.tolist(), "labels": labels, "method": "exact"})
    best = min(sum(m[t[i], t[i + 1]] for i in range(n)) for p in itertools.permutations(range(1, n))
               for t in [(0,) + p + (0,)])
    assert math.isclose(r.objective, best, rel_tol=1e-9)


# ---------------------------------------------------------------- pipelines and scheduling

def test_release_planning_pert():
    acts = [("api", (3, 5, 8), []), ("backend", (5, 8, 14), ["api"]), ("frontend", (4, 6, 10), ["api"]),
            ("tests", (2, 3, 5), ["backend", "frontend"]), ("audit", (2, 4, 7), ["backend"]),
            ("deploy", (1, 1, 2), ["tests", "audit"])]
    r = solve("cpm_pert", {"deadline": 20, "activities": [
        {"id": i, "optimistic": a, "most_likely": m, "pessimistic": b, "predecessors": p} for i, (a, m, b), p in acts]})
    te = {i: (a + 4 * m + b) / 6 for i, (a, m, b), _ in acts}
    var = {i: ((b - a) / 6) ** 2 for i, (a, _, b), _ in acts}
    critical = ["api", "backend", "audit", "deploy"]
    T, sd = sum(te[i] for i in critical), math.sqrt(sum(var[i] for i in critical))
    assert math.isclose(r.objective, T) and r.solution["critical_path"] == critical
    prob = 0.5 * (1 + math.erf((20 - T) / sd / math.sqrt(2)))
    assert math.isclose(r.details["prob_meet_deadline"], prob, rel_tol=1e-6)


def test_build_then_test_johnson():
    jobs = {"auth": (4, 6), "cart": (7, 3), "search": (3, 8), "billing": (6, 5), "notify": (2, 4), "catalog": (8, 2)}
    r = solve("flow_shop_johnson", {"jobs": [{"name": n, "m1": a, "m2": b} for n, (a, b) in jobs.items()]})

    def makespan(seq):
        t1 = t2 = 0
        for n in seq:
            t1 += jobs[n][0]
            t2 = max(t2, t1) + jobs[n][1]
        return t2
    assert math.isclose(r.objective, min(makespan(p) for p in itertools.permutations(jobs)))


def test_ci_queue_min_late_jobs():
    jobs = {"lint": (2, 3), "unit": (4, 6), "build": (6, 10), "e2e": (8, 14), "docs": (3, 9), "deploy": (5, 20),
            "scan": (7, 15)}
    r = solve("single_machine_sequencing", {"objective": "tardy_jobs", "jobs": [
        {"name": n, "processing_time": p, "due_date": d} for n, (p, d) in jobs.items()]})

    def tardy(seq):
        t, late = 0, 0
        for n in seq:
            t += jobs[n][0]
            late += t > jobs[n][1]
        return late
    assert r.objective == min(tardy(p) for p in itertools.permutations(jobs))


# ---------------------------------------------------------------- reliability and performance

def _erlang_c_wq(lam, mu, c):
    a, rho = lam / mu, lam / (c * mu)
    tail = a ** c / math.factorial(c) / (1 - rho)
    p_wait = tail / (sum(a ** k / math.factorial(k) for k in range(c)) + tail)
    return p_wait / (c * mu - lam)


def test_api_autoscaling_workers():
    lam, mu, target = 120, 25, 0.05
    needed = next(c for c in range(5, 30) if _erlang_c_wq(lam, mu, c) < target)
    for c in (needed - 1, needed):
        r = solve("queueing", {"model": "M/M/c", "arrival_rate": lam, "service_rate": mu, "servers": c})
        assert math.isclose(r.solution["Wq"], _erlang_c_wq(lam, mu, c), rel_tol=1e-6)
        assert (r.solution["Wq"] < target) == (c == needed)


@pytest.mark.parametrize("lam,mu,k", [(900, 1000, 100), (950, 1000, 10), (1200, 1000, 50)])
def test_broker_drop_rate(lam, mu, k):
    r = solve("queueing", {"model": "M/M/1/K", "arrival_rate": lam, "service_rate": mu, "capacity": k})
    rho = lam / mu
    assert math.isclose(r.solution["P_block"], (1 - rho) * rho ** k / (1 - rho ** (k + 1)), rel_tol=1e-4, abs_tol=1e-9)


def test_service_availability_markov():
    P = [[0.95, 0.04, 0.01], [0.30, 0.65, 0.05], [0.50, 0.10, 0.40]]
    r = solve("markov_chain", {"states": ["healthy", "degraded", "down"], "transition_matrix": P})
    A = np.vstack([np.asarray(P).T - np.eye(3), np.ones(3)])
    pi = np.linalg.lstsq(A, np.r_[0, 0, 0, 1], rcond=None)[0]
    ss = r.solution["steady_state"]
    assert np.allclose([ss["healthy"], ss["degraded"], ss["down"]], pi, atol=1e-8)
    assert math.isclose(r.solution["mean_recurrence_time"]["down"], 1 / pi[2], rel_tol=1e-6)


def test_bug_lifecycle_absorbing():
    states = ["new", "in_progress", "in_review", "reopened", "closed", "wont_fix"]
    P = np.array([[0.0, 0.8, 0.0, 0.0, 0.0, 0.2], [0.0, 0.3, 0.7, 0.0, 0.0, 0.0], [0.0, 0.15, 0.0, 0.05, 0.8, 0.0],
                  [0.0, 0.9, 0.0, 0.0, 0.0, 0.1], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], float)
    r = solve("markov_chain", {"states": states, "transition_matrix": P.tolist()})
    N = np.linalg.inv(np.eye(4) - P[:4, :4])
    steps, B = N.sum(1), N @ P[:4, 4:]
    got = r.solution["expected_steps_to_absorption"]
    assert np.allclose([got[s] for s in states[:4]], steps)
    assert math.isclose(r.solution["absorption_probabilities"]["new"]["closed"], B[0, 0], rel_tol=1e-9)


def test_spare_ssd_eoq():
    D, S, H, L, days = 1200, 80, 15, 10, 300
    r = solve("inventory_eoq", {"annual_demand": D, "order_cost": S, "holding_cost": H, "lead_time_days": L,
                                "working_days": days})
    assert math.isclose(r.solution["order_quantity"], math.sqrt(2 * D * S / H), rel_tol=1e-9)
    assert math.isclose(r.solution["reorder_point"], D / days * L, rel_tol=1e-9)


# ---------------------------------------------------------------- decisions and trade-offs

def test_architecture_decision():
    payoffs = [[400, 900, 1200], [200, 1000, 2000], [500, 800, 1100]]
    probs = [0.3, 0.5, 0.2]
    r = solve("decision_analysis", {"alternatives": ["monolith", "microservices", "serverless"],
                                    "states": ["low", "medium", "high"], "payoffs": payoffs,
                                    "probabilities": probs, "type": "profit"})
    emv = [float(np.dot(row, probs)) for row in payoffs]
    ev_pi = sum(p * max(col) for p, col in zip(probs, zip(*payoffs)))
    assert math.isclose(r.objective, max(emv))
    assert math.isclose(r.details["EVPI"], ev_pi - max(emv))


def test_security_defence_game():
    loss = np.array([[1, 6, 4], [5, 2, 4], [4, 5, 1]], float)
    rows, cols = ["harden_api", "harden_db", "harden_net"], ["attack_api", "attack_db", "attack_net"]
    r = solve("zero_sum_game", {"row_strategies": rows, "col_strategies": cols, "payoff_matrix": (-loss).tolist()})
    x = np.array([r.solution["row_strategy"][s] for s in rows])
    y = np.array([r.solution["col_strategy"][s] for s in cols])
    v = r.objective
    assert math.isclose(x.sum(), 1) and math.isclose(y.sum(), 1)
    assert np.all(x @ -loss >= v - 1e-7) and np.all(-loss @ y <= v + 1e-7)


# ---------------------------------------------------------------- tuning

def test_cache_and_pool_tuning():
    r = solve("nonlinear_programming", {
        "sense": "min", "objective": "200/cache_mb + 0.5*pool + 3000/pool",
        "variables": [{"name": "cache_mb", "low": 1, "up": 4096, "init": 512},
                      {"name": "pool", "low": 1, "up": 400, "init": 20}],
        "constraints": [{"expr": "cache_mb + 10*pool", "sense": "<=", "rhs": 4096}]})
    f = lambda p: 200 / (4096 - 10 * p) + 0.5 * p + 3000 / p
    ref = minimize_scalar(f, bounds=(1, 400), method="bounded", options={"xatol": 1e-10})
    assert math.isclose(r.objective, ref.fun, rel_tol=1e-6)


def test_retry_policy_genetic():
    r = solve("genetic_algorithm", {
        "sense": "min", "objective": "(timeout - 3)**2 + 4*(retries - 2)**2 + (batch - 64)**2 / 100", "seed": 0,
        "variables": [{"name": "timeout", "low": 0.5, "up": 10},
                      {"name": "retries", "low": 0, "up": 5, "type": "integer"},
                      {"name": "batch", "low": 8, "up": 256}],
        "population": 80, "generations": 200})
    assert r.objective < 0.1 and round(r.solution["retries"]) == 2
