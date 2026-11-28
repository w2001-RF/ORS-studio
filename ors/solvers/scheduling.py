"""Project & machine scheduling: CPM/PERT, Johnson's rule, single-machine dispatch rules."""
from __future__ import annotations

import math
from collections import defaultdict, deque

from scipy.stats import norm

from .base import Progress, Solver, SolverResult, register, require


@register
class CPMPERT(Solver):
    name = "cpm_pert"
    title = "Project Scheduling (CPM / PERT)"
    category = "Scheduling"
    description = ("Forward/backward pass for earliest/latest times, slack and critical path. With three-point "
                   "estimates (PERT) also gives expected duration, variance and P(finish by deadline).")
    when_to_use = "Projects with activities and precedence: project duration, critical activities, completion probability."
    input_doc = ('{ "activities": [{"id": str, "duration": number OR "optimistic"/"most_likely"/"pessimistic": numbers, '
                 '"predecessors": [ids], "description": str}], "deadline": number (optional) }')
    example = {"deadline": 20, "activities": [
        {"id": "A", "optimistic": 2, "most_likely": 4, "pessimistic": 6, "predecessors": []},
        {"id": "B", "optimistic": 3, "most_likely": 5, "pessimistic": 9, "predecessors": []},
        {"id": "C", "optimistic": 4, "most_likely": 5, "pessimistic": 7, "predecessors": ["A"]},
        {"id": "D", "optimistic": 4, "most_likely": 6, "pessimistic": 10, "predecessors": ["A"]},
        {"id": "E", "optimistic": 4, "most_likely": 5, "pessimistic": 7, "predecessors": ["B", "C"]},
        {"id": "F", "optimistic": 3, "most_likely": 4, "pessimistic": 8, "predecessors": ["D"]},
        {"id": "G", "optimistic": 3, "most_likely": 5, "pessimistic": 8, "predecessors": ["E"]}]}

    def validate(self, data):
        super().validate(data)
        require(data, "activities")
        ids = {str(a.get("id")) for a in data["activities"]}
        for a in data["activities"]:
            require(a, "id")
            if "duration" not in a and not {"optimistic", "most_likely", "pessimistic"} <= a.keys():
                raise ValueError(f"activity {a['id']}: give 'duration' or the three PERT estimates")
            for p in a.get("predecessors", []):
                if str(p) not in ids:
                    raise ValueError(f"activity {a['id']}: unknown predecessor {p!r}")

    def solve(self, data, progress: Progress) -> SolverResult:
        acts = {str(a["id"]): a for a in data["activities"]}
        dur, var = {}, {}
        for k, a in acts.items():
            if "duration" in a:
                dur[k], var[k] = float(a["duration"]), 0.0
            else:
                o, m, p = float(a["optimistic"]), float(a["most_likely"]), float(a["pessimistic"])
                dur[k], var[k] = (o + 4 * m + p) / 6, ((p - o) / 6) ** 2
        preds = {k: [str(p) for p in a.get("predecessors", [])] for k, a in acts.items()}
        succ = defaultdict(list)
        indeg = {k: len(v) for k, v in preds.items()}
        for k, ps in preds.items():
            for p in ps:
                succ[p].append(k)
        order, q = [], deque(k for k, d in indeg.items() if d == 0)
        while q:
            u = q.popleft(); order.append(u)
            for v in succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(acts):
            raise ValueError("precedence graph contains a cycle")
        progress.update(30, "Forward pass")
        ES, EF = {}, {}
        for k in order:
            ES[k] = max((EF[p] for p in preds[k]), default=0.0); EF[k] = ES[k] + dur[k]
        T = max(EF.values())
        progress.update(60, "Backward pass")
        LS, LF = {}, {}
        for k in reversed(order):
            LF[k] = min((LS[s] for s in succ[k]), default=T); LS[k] = LF[k] - dur[k]
        table = [{"id": k, "duration": dur[k], "ES": ES[k], "EF": EF[k], "LS": LS[k], "LF": LF[k],
                  "slack": LS[k] - ES[k], "critical": abs(LS[k] - ES[k]) < 1e-9,
                  "variance": var[k]} for k in order]
        # one critical path (follow zero-slack successors)
        crit = [r["id"] for r in table if r["critical"]]
        path, cur = [], next((k for k in order if k in crit and not preds[k]), None)
        while cur:
            path.append(cur)
            cur = next((s for s in succ[cur] if s in crit and abs(ES[s] - EF[cur]) < 1e-9), None)
        details = {"schedule": table, "critical_activities": crit}
        summary = f"Project duration {T:g}; critical path {' -> '.join(path)}"
        if any(var.values()):
            sigma = math.sqrt(sum(var[k] for k in path))
            details["project_std_dev"] = sigma
            if data.get("deadline") is not None and sigma > 0:
                z = (float(data["deadline"]) - T) / sigma
                details["prob_meet_deadline"] = float(norm.cdf(z))
                details["z_score"] = z
                summary += f"; P(finish <= {data['deadline']}) = {norm.cdf(z):.1%}"
        progress.update(100, "Done")
        return SolverResult("optimal", T, {"project_duration": T, "critical_path": path}, details, summary)


@register
class JohnsonFlowShop(Solver):
    name = "flow_shop_johnson"
    title = "Two-machine Flow Shop (Johnson's rule)"
    category = "Scheduling"
    description = "Optimal job sequence minimising makespan when every job goes through machine 1 then machine 2."
    when_to_use = "n jobs, 2 machines in series, same order on both (e.g. cutting then painting): minimise makespan."
    input_doc = '{ "jobs": [{"name": str, "m1": time_on_machine1, "m2": time_on_machine2}] }'
    example = {"jobs": [{"name": "J1", "m1": 3, "m2": 6}, {"name": "J2", "m1": 7, "m2": 2},
                        {"name": "J3", "m1": 4, "m2": 7}, {"name": "J4", "m1": 5, "m2": 3},
                        {"name": "J5", "m1": 7, "m2": 4}]}

    def validate(self, data):
        super().validate(data)
        require(data, "jobs")
        for j in data["jobs"]:
            require(j, "name", "m1", "m2")

    def solve(self, data, progress: Progress) -> SolverResult:
        jobs = data["jobs"]
        first = sorted([j for j in jobs if j["m1"] <= j["m2"]], key=lambda j: j["m1"])
        last = sorted([j for j in jobs if j["m1"] > j["m2"]], key=lambda j: -j["m2"])
        seq = first + last
        t1 = t2 = 0.0
        gantt = []
        for j in seq:
            s1 = t1; t1 += j["m1"]
            s2 = max(t1, t2); t2 = s2 + j["m2"]
            gantt.append({"job": j["name"], "m1_start": s1, "m1_end": t1, "m2_start": s2, "m2_end": t2})
        idle = t2 - sum(j["m2"] for j in jobs)
        progress.update(100, "Done")
        return SolverResult("optimal", t2, {"sequence": [j["name"] for j in seq], "makespan": t2},
                            {"gantt": gantt, "machine2_idle_time": idle},
                            f"Sequence {' -> '.join(j['name'] for j in seq)}, makespan {t2:g}")


@register
class SingleMachine(Solver):
    name = "single_machine_sequencing"
    title = "Single-machine sequencing (SPT, WSPT, EDD, Moore-Hodgson)"
    category = "Scheduling"
    description = ("Compares dispatching rules; SPT minimises mean flow time, WSPT weighted completion, EDD max "
                   "lateness, Moore-Hodgson the number of tardy jobs.")
    when_to_use = "Order jobs on one machine/server/worker to minimise flow time, lateness or tardy jobs."
    input_doc = ('{ "jobs": [{"name": str, "processing_time": n, "due_date": n (optional), "weight": n (optional)}], '
                 '"objective": "mean_flow_time" | "weighted_completion" | "max_lateness" | "tardy_jobs" }')
    example = {"objective": "max_lateness", "jobs": [
        {"name": "A", "processing_time": 4, "due_date": 6}, {"name": "B", "processing_time": 2, "due_date": 4},
        {"name": "C", "processing_time": 6, "due_date": 18}, {"name": "D", "processing_time": 3, "due_date": 8},
        {"name": "E", "processing_time": 5, "due_date": 12}]}

    def validate(self, data):
        super().validate(data)
        require(data, "jobs")

    @staticmethod
    def _eval(seq):
        t, rows = 0.0, []
        for j in seq:
            t += j["processing_time"]
            due = j.get("due_date")
            rows.append({"job": j["name"], "completion": t,
                         "lateness": None if due is None else t - due,
                         "tardiness": None if due is None else max(0.0, t - due)})
        n = len(rows)
        has_due = all(r["lateness"] is not None for r in rows)
        return rows, {
            "mean_flow_time": sum(r["completion"] for r in rows) / n,
            "weighted_completion": sum(j.get("weight", 1) * r["completion"] for j, r in zip(seq, rows)),
            "max_lateness": max(r["lateness"] for r in rows) if has_due else None,
            "total_tardiness": sum(r["tardiness"] for r in rows) if has_due else None,
            "tardy_jobs": sum(r["tardiness"] > 0 for r in rows) if has_due else None}

    def solve(self, data, progress: Progress) -> SolverResult:
        jobs = data["jobs"]
        rules = {"SPT": sorted(jobs, key=lambda j: j["processing_time"]),
                 "WSPT": sorted(jobs, key=lambda j: j["processing_time"] / j.get("weight", 1))}
        if all("due_date" in j for j in jobs):
            rules["EDD"] = sorted(jobs, key=lambda j: j["due_date"])
            seq, t = [], 0.0          # Moore-Hodgson
            late = []
            for j in rules["EDD"]:
                seq.append(j); t += j["processing_time"]
                if t > j["due_date"]:
                    worst = max(seq, key=lambda x: x["processing_time"]); seq.remove(worst)
                    late.append(worst); t -= worst["processing_time"]
            rules["MOORE_HODGSON"] = seq + late
        comparison = {}
        for name, seq in rules.items():
            rows, metrics = self._eval(seq)
            comparison[name] = {"sequence": [j["name"] for j in seq], "metrics": metrics, "schedule": rows}
        objective = data.get("objective", "mean_flow_time")
        best_rule = {"mean_flow_time": "SPT", "weighted_completion": "WSPT", "max_lateness": "EDD",
                     "tardy_jobs": "MOORE_HODGSON"}.get(objective, "SPT")
        if best_rule not in comparison:
            best_rule = "SPT"
        best = comparison[best_rule]
        metric_key = "tardy_jobs" if objective == "tardy_jobs" else objective
        progress.update(100, "Done")
        return SolverResult("optimal", best["metrics"].get(metric_key),
                            {"rule": best_rule, "sequence": best["sequence"]}, {"comparison": comparison},
                            f"{best_rule} is optimal for {objective}: {' -> '.join(best['sequence'])}")
