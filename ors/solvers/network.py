"""Network optimisation: shortest path, max flow / min cut, min-cost flow, MST."""
from __future__ import annotations

import heapq
from collections import defaultdict, deque

import numpy as np
from scipy.optimize import linprog

from . import native
from .base import Progress, Solver, SolverResult, register, require

EDGE_DOC = '"edges": [{"from": str, "to": str, ...attributes}]'


def _edges(data, *attrs):
    require(data, "edges")
    out = []
    for k, e in enumerate(data["edges"]):
        if "from" not in e or "to" not in e:
            raise ValueError(f"edge #{k + 1} needs 'from' and 'to'")
        row = [str(e["from"]), str(e["to"])]
        for a, default in attrs:
            if a not in e and default is None:
                raise ValueError(f"edge {row[0]}->{row[1]} needs '{a}'")
            row.append(float(e.get(a, default)))
        out.append(row)
    return out


@register
class ShortestPath(Solver):
    name = "shortest_path"
    title = "Shortest Path (Dijkstra / Bellman-Ford)"
    category = "Network Optimization"
    description = "Dijkstra for non-negative weights, Bellman-Ford when negative arcs exist (detects negative cycles)."
    when_to_use = "Cheapest/fastest/shortest route between nodes, equipment replacement as a network, routing."
    input_doc = ('{ "edges": [{"from": "A", "to": "B", "weight": 4}], "source": "A", '
                 '"target": "F" (optional, else all nodes), "directed": true }')
    example = {"directed": False, "source": "A", "target": "F", "edges": [
        {"from": "A", "to": "B", "weight": 4}, {"from": "A", "to": "C", "weight": 2},
        {"from": "B", "to": "C", "weight": 1}, {"from": "B", "to": "D", "weight": 5},
        {"from": "C", "to": "E", "weight": 10}, {"from": "D", "to": "E", "weight": 2},
        {"from": "D", "to": "F", "weight": 6}, {"from": "E", "to": "F", "weight": 2}]}

    def validate(self, data):
        super().validate(data)
        require(data, "source")
        _edges(data, ("weight", None))

    def solve(self, data, progress: Progress) -> SolverResult:
        edges = _edges(data, ("weight", None))
        directed = bool(data.get("directed", True))
        adj = defaultdict(list)
        nodes = set()
        for u, v, w in edges:
            adj[u].append((v, w)); nodes |= {u, v}
            if not directed:
                adj[v].append((u, w))
        src, tgt = str(data["source"]), data.get("target")
        if src not in nodes:
            raise ValueError(f"source {src!r} is not in the graph")
        dist = {n: float("inf") for n in nodes}
        prev: dict[str, str | None] = {n: None for n in nodes}
        dist[src] = 0.0
        negative = any(w < 0 for _, _, w in edges)
        rs = native.lib()
        if rs is not None:
            order = list(dict.fromkeys(n for e in edges for n in e[:2]))
            idx = {n: i for i, n in enumerate(order)}
            arcs = [(idx[u], idx[v], w) for u in adj for v, w in adj[u]]
            d, p, algo, neg_cycle = rs.shortest_path(len(order), arcs, idx[src], progress.check)
            if neg_cycle:
                return SolverResult("unbounded", summary="Negative cycle reachable from source.")
            dist = dict(zip(order, d))
            prev = {n: (order[j] if j >= 0 else None) for n, j in zip(order, p)}
            progress.update(100, f"{algo} (Rust) finished")
        elif not negative:
            algo = "dijkstra"
            pq, done = [(0.0, src)], set()
            while pq:
                progress.check()
                d, u = heapq.heappop(pq)
                if u in done:
                    continue
                done.add(u)
                progress.update(100 * len(done) / len(nodes), f"Settled {u} at distance {d:g}")
                progress.metric(settled=len(done), frontier=len(pq))
                for v, w in adj[u]:
                    if d + w < dist[v]:
                        dist[v], prev[v] = d + w, u
                        heapq.heappush(pq, (dist[v], v))
        else:
            algo = "bellman_ford"
            arcs = [(u, v, w) for u in adj for v, w in adj[u]]
            for it in range(len(nodes) - 1):
                progress.check()
                changed = False
                for u, v, w in arcs:
                    if dist[u] + w < dist[v]:
                        dist[v], prev[v], changed = dist[u] + w, u, True
                progress.update(100 * (it + 1) / max(1, len(nodes) - 1), f"Relaxation pass {it + 1}")
                if not changed:
                    break
            for u, v, w in arcs:
                if dist[u] + w < dist[v] - 1e-12:
                    return SolverResult("unbounded", summary="Negative cycle reachable from source.")

        def path(t):
            p, cur = [], t
            while cur is not None:
                p.append(cur); cur = prev[cur]
            return p[::-1] if p and p[-1] == src else []

        if tgt is not None:
            tgt = str(tgt)
            if tgt not in nodes or dist[tgt] == float("inf"):
                return SolverResult("infeasible", summary=f"{tgt} unreachable from {src}")
            p = path(tgt)
            return SolverResult("optimal", dist[tgt], {"path": p, "distance": dist[tgt]},
                                {"algorithm": algo, "all_distances": dist, "engine": native.engine()},
                                f"Shortest {src}->{tgt}: {' -> '.join(p)} (length {dist[tgt]:g})")
        paths = {n: path(n) for n in nodes if dist[n] < float("inf")}
        return SolverResult("optimal", None, {"distances": dist, "paths": paths},
                            {"algorithm": algo, "engine": native.engine()},
                            f"Shortest-path tree from {src} computed with {algo}")


@register
class MaxFlow(Solver):
    name = "max_flow"
    title = "Maximum Flow / Minimum Cut (Edmonds-Karp)"
    category = "Network Optimization"
    description = "Augmenting-path max flow with BFS; returns arc flows and the minimum cut."
    when_to_use = "Maximum throughput of a pipeline/road/data network, bipartite matching, bottleneck detection."
    input_doc = '{ "edges": [{"from": "s", "to": "a", "capacity": 10}], "source": "s", "sink": "t" }'
    example = {"source": "S", "sink": "T", "edges": [
        {"from": "S", "to": "A", "capacity": 10}, {"from": "S", "to": "C", "capacity": 10},
        {"from": "A", "to": "B", "capacity": 4}, {"from": "A", "to": "C", "capacity": 2},
        {"from": "A", "to": "D", "capacity": 8}, {"from": "C", "to": "D", "capacity": 9},
        {"from": "D", "to": "B", "capacity": 6}, {"from": "B", "to": "T", "capacity": 10},
        {"from": "D", "to": "T", "capacity": 10}]}

    def validate(self, data):
        super().validate(data)
        require(data, "source", "sink")
        _edges(data, ("capacity", None))

    def solve(self, data, progress: Progress) -> SolverResult:
        edges = _edges(data, ("capacity", None))
        s, t = str(data["source"]), str(data["sink"])
        cap = defaultdict(float)
        adj = defaultdict(set)
        for u, v, c in edges:
            cap[(u, v)] += c
            adj[u].add(v); adj[v].add(u)
        if s not in adj or t not in adj:
            raise ValueError("source or sink not in the network")
        flow = defaultdict(float)
        total, it = 0.0, 0
        upper = sum(cap[(s, v)] for v in adj[s])
        while True:
            progress.check()
            parent = {s: None}
            q = deque([s])
            while q and t not in parent:
                u = q.popleft()
                for v in adj[u]:
                    if v not in parent and cap[(u, v)] - flow[(u, v)] > 1e-12:
                        parent[v] = u; q.append(v)
            if t not in parent:
                break
            v, bott, path = t, float("inf"), [t]
            while parent[v] is not None:
                u = parent[v]; bott = min(bott, cap[(u, v)] - flow[(u, v)]); v = u; path.append(u)
            v = t
            while parent[v] is not None:
                u = parent[v]; flow[(u, v)] += bott; flow[(v, u)] -= bott; v = u
            total += bott; it += 1
            progress.log(f"Augmenting path {it}: {' -> '.join(path[::-1])} (+{bott:g})")
            progress.metric(iteration=it, flow=total)
            progress.update(min(99, 100 * total / upper if upper else 0), f"Flow = {total:g}")
        reach = set(parent)
        cut = [{"from": u, "to": v, "capacity": c} for u, v, c in edges if u in reach and v not in reach]
        arc_flows = [{"from": u, "to": v, "flow": max(0.0, flow[(u, v)]), "capacity": c} for u, v, c in edges]
        progress.update(100, f"Max flow {total:g}")
        return SolverResult("optimal", total, {"max_flow": total, "arc_flows": arc_flows},
                            {"min_cut": cut, "source_side": sorted(reach), "augmenting_paths": it},
                            f"Maximum flow {total:g}; min cut: " +
                            ", ".join(f"{c['from']}->{c['to']}" for c in cut))


@register
class MinCostFlow(Solver):
    name = "min_cost_flow"
    title = "Minimum-Cost Network Flow (LP)"
    category = "Network Optimization"
    description = "Transshipment / min-cost flow with node supplies, demands, arc costs and capacities."
    when_to_use = ("Distribution with warehouses/transshipment points, supply chain flows with costs and "
                   "capacities, multi-echelon logistics.")
    input_doc = ('{ "supplies": {"node": +supply or -demand}, "edges": [{"from": str, "to": str, '
                 '"cost": number, "capacity": number (optional)}] }')
    example = {"supplies": {"F1": 50, "F2": 40, "W": 0, "C1": -30, "C2": -60},
               "edges": [{"from": "F1", "to": "W", "cost": 2, "capacity": 60},
                         {"from": "F2", "to": "W", "cost": 3},
                         {"from": "F1", "to": "C1", "cost": 7},
                         {"from": "W", "to": "C1", "cost": 2}, {"from": "W", "to": "C2", "cost": 1},
                         {"from": "F2", "to": "C2", "cost": 5}]}

    def validate(self, data):
        super().validate(data)
        require(data, "supplies")
        _edges(data, ("cost", None), ("capacity", float("inf")))

    def solve(self, data, progress: Progress) -> SolverResult:
        edges = _edges(data, ("cost", None), ("capacity", float("inf")))
        sup = {str(k): float(v) for k, v in data["supplies"].items()}
        imbalance = sum(sup.values())
        if imbalance < -1e-9:
            return SolverResult("infeasible", summary=f"Total demand exceeds total supply by {-imbalance:g}")
        if imbalance > 1e-9:  # excess supply goes to a zero-cost dummy sink
            progress.log(f"Supply exceeds demand by {imbalance:g}: adding dummy sink")
            sup["__dummy__"] = -imbalance
            edges = edges + [[n, "__dummy__", 0.0, float("inf")] for n, s_ in list(sup.items()) if s_ > 0]
        nodes = sorted(set(sup) | {u for u, *_ in edges} | {v for _, v, *_ in edges})
        A = np.zeros((len(nodes), len(edges)))
        idx = {n: i for i, n in enumerate(nodes)}
        for j, (u, v, *_r) in enumerate(edges):
            A[idx[u], j] = 1; A[idx[v], j] = -1
        b = np.array([sup.get(n, 0.0) for n in nodes])
        c = np.array([e[2] for e in edges])
        bounds = [(0, None if not np.isfinite(e[3]) else e[3]) for e in edges]
        progress.update(30, f"Solving flow LP ({len(edges)} arcs)")
        res = linprog(c, A_eq=A, b_eq=b, bounds=bounds, method="highs")
        if res.status != 0:
            return SolverResult("infeasible" if res.status == 2 else "error", summary=res.message)
        flows = [{"from": u, "to": v, "flow": f, "cost": cost}
                 for (u, v, cost, _c), f in zip(edges, res.x) if f > 1e-9 and v != "__dummy__"]
        progress.update(100, "Done")
        return SolverResult("optimal", res.fun, {"flows": flows}, {"unused_supply": imbalance, "node_duals": dict(zip(nodes, res.eqlin.marginals))},
                            f"Minimum total cost {res.fun:g}")


@register
class MinimumSpanningTree(Solver):
    name = "minimum_spanning_tree"
    title = "Minimum Spanning Tree (Kruskal)"
    category = "Network Optimization"
    description = "Kruskal with union-find on an undirected weighted graph."
    when_to_use = "Connect all sites at minimum total cost: cabling, pipelines, road or fibre networks, clustering."
    input_doc = '{ "edges": [{"from": "A", "to": "B", "weight": 7}] }'
    example = {"edges": [{"from": "A", "to": "B", "weight": 7}, {"from": "A", "to": "D", "weight": 5},
                         {"from": "B", "to": "C", "weight": 8}, {"from": "B", "to": "D", "weight": 9},
                         {"from": "B", "to": "E", "weight": 7}, {"from": "C", "to": "E", "weight": 5},
                         {"from": "D", "to": "E", "weight": 15}, {"from": "D", "to": "F", "weight": 6},
                         {"from": "E", "to": "F", "weight": 8}, {"from": "E", "to": "G", "weight": 9},
                         {"from": "F", "to": "G", "weight": 11}]}

    def validate(self, data):
        super().validate(data)
        _edges(data, ("weight", None))

    def solve(self, data, progress: Progress) -> SolverResult:
        edges = sorted(_edges(data, ("weight", None)), key=lambda e: e[2])
        parent = {}
        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        nodes = {u for u, _, _ in edges} | {v for _, v, _ in edges}
        tree, total = [], 0.0
        for u, v, w in edges:
            progress.check()
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv; tree.append({"from": u, "to": v, "weight": w}); total += w
                progress.log(f"Add {u}-{v} ({w:g})")
                progress.update(100 * len(tree) / max(1, len(nodes) - 1), f"{len(tree)} edges in tree")
        status = "optimal" if len(tree) == len(nodes) - 1 else "forest"
        return SolverResult(status, total, {"edges": tree}, {"nodes": len(nodes)},
                            f"MST weight {total:g} using {len(tree)} edges" +
                            ("" if status == "optimal" else " (graph disconnected: spanning forest)"))
