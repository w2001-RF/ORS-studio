"""Background job manager: runs solvers in worker threads, records progress,
logs and metrics in real time, supports cancellation and persists every
run to disk (runs/<job_id>.json) so history survives restarts."""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .solvers import Cancelled, Progress, get_solver
from .solvers.base import _clean

QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED = "queued", "running", "completed", "failed", "cancelled"
FINAL = {COMPLETED, FAILED, CANCELLED}


@dataclass
class Job:
    id: str
    solver: str
    title: str
    input: dict[str, Any]
    status: str = QUEUED
    progress: float = 0.0
    message: str = "Waiting for a worker"
    logs: list[tuple[float, str]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    formulation: dict[str, Any] | None = None   # model produced by the AI agent, if any
    explanation: str | None = None              # AI interpretation of the result

    @property
    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed"] = self.elapsed
        return _clean(d)


class JobManager:
    MAX_LOGS, MAX_METRICS = 2000, 5000

    def __init__(self, max_workers: int = 2, storage_dir: str | Path = "runs"):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="or-solver")
        self._jobs: dict[str, Job] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self.max_workers, self.started_at = max_workers, time.time()
        self.storage = Path(storage_dir)
        self.storage.mkdir(parents=True, exist_ok=True)
        self._load_history()

    # ---- public API --------------------------------------------------------
    def submit(self, solver: str, data: dict[str, Any], title: str | None = None,
               formulation: dict[str, Any] | None = None) -> str:
        s = get_solver(solver)
        s.validate(data)  # fail fast, before queueing
        job = Job(id=uuid.uuid4().hex[:10], solver=solver, title=title or s.title, input=data,
                  formulation=formulation)
        with self._lock:
            self._jobs[job.id] = job
            self._cancel[job.id] = threading.Event()
        self._pool.submit(self._run, job.id)
        return job.id

    def get(self, job_id: str) -> Job | None:
        """A consistent copy: the worker thread keeps appending to the live job's logs and metrics."""
        with self._lock:
            j = self._jobs.get(job_id)
            return replace(j, logs=list(j.logs), metrics=list(j.metrics)) if j else None

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.to_dict() if j else None

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j or j.status in FINAL:
                return False
            self._cancel[job_id].set()
            if j.status == QUEUED:
                self._finish(j, CANCELLED, message="Cancelled before start")
            return True

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 0.1) -> Job:
        t0 = time.time()
        while True:
            j = self.get(job_id)
            if j is None:
                raise KeyError(job_id)
            if j.status in FINAL:
                return j
            if timeout is not None and time.time() - t0 > timeout:
                return j
            time.sleep(poll)

    def set_explanation(self, job_id: str, text: str) -> None:
        with self._lock:
            j = self._jobs[job_id]
            j.explanation = text
            self._persist(j)

    def delete(self, job_id: str) -> None:
        with self._lock:
            j = self._jobs.pop(job_id, None)
        if j:
            (self.storage / f"{job_id}.json").unlink(missing_ok=True)

    def cancel_all(self) -> int:
        """Cancel every queued or running job; returns how many were cancelled."""
        return sum(self.cancel(j.id) for j in self.list() if j.status not in FINAL)

    def purge(self, statuses: set[str] = FINAL, older_than_s: float = 0.0) -> int:
        """Delete finished jobs with one of `statuses` that finished more than `older_than_s` seconds ago."""
        cutoff = time.time() - older_than_s
        ids = [j.id for j in self.list() if j.status in statuses & FINAL and (j.finished_at or j.created_at) <= cutoff]
        for jid in ids:
            self.delete(jid)
        return len(ids)

    def stats(self, window_s: float = 3600.0) -> dict[str, Any]:
        """Engine health: queue depth, outcome counts, success rate, throughput and per-solver timings."""
        jobs, now = self.list(), time.time()
        counts = {s: sum(j.status == s for j in jobs) for s in (QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED)}
        done = counts[COMPLETED] + counts[FAILED]
        per: dict[str, dict[str, Any]] = {}
        for j in jobs:
            r = per.setdefault(j.solver, {"solver": j.solver, "runs": 0, "completed": 0, "failed": 0, "_t": []})
            r["runs"] += 1
            if j.status in (COMPLETED, FAILED):
                r[j.status] += 1
            if j.status == COMPLETED and j.started_at and j.finished_at:
                r["_t"].append(j.finished_at - j.started_at)
        for r in per.values():
            t = r.pop("_t")
            r["avg_s"] = round(sum(t) / len(t), 4) if t else None
            r["max_s"] = round(max(t), 4) if t else None
        return {"workers": self.max_workers, "uptime_s": now - self.started_at, "total": len(jobs), **counts,
                "success_rate": counts[COMPLETED] / done if done else None,
                "finished_last_window": sum(bool(j.finished_at and now - j.finished_at <= window_s) for j in jobs),
                "window_s": window_s, "per_solver": sorted(per.values(), key=lambda r: -r["runs"])}

    # ---- internals ---------------------------------------------------------
    def _event(self, job: Job, kind: str, payload: Any) -> None:
        with self._lock:
            if kind == "progress":
                if payload["pct"] is not None:
                    job.progress = payload["pct"]
                if payload["message"]:
                    job.message = payload["message"]
            elif kind == "log":
                job.logs.append((time.time(), str(payload)))
                if len(job.logs) > self.MAX_LOGS:
                    job.logs = job.logs[-self.MAX_LOGS:]
            elif kind == "metric":
                job.metrics.append({"t": round(time.time() - (job.started_at or time.time()), 4), **payload})
                if len(job.metrics) > self.MAX_METRICS:
                    job.metrics = job.metrics[::2]  # downsample, keep the shape of the curve

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in FINAL:
                return
            job.status, job.started_at, job.message = RUNNING, time.time(), "Starting"
            job.logs.append((time.time(), f"Started solver '{job.solver}'"))
        progress = Progress(lambda k, p: self._event(job, k, p), self._cancel[job_id])
        try:
            result = get_solver(job.solver).solve(job.input, progress)
            with self._lock:
                job.result = result.to_dict()
                job.progress = 100.0
                self._finish(job, COMPLETED, message=f"Finished: {result.status}")
        except Cancelled:
            with self._lock:
                self._finish(job, CANCELLED, message="Cancelled by user")
        except Exception as e:  # noqa: BLE001 - report every solver failure to the user
            with self._lock:
                job.error = f"{type(e).__name__}: {e}"
                job.logs.append((time.time(), traceback.format_exc(limit=4)))
                self._finish(job, FAILED, message=job.error)

    def _finish(self, job: Job, status: str, message: str) -> None:
        job.status, job.message, job.finished_at = status, message, time.time()
        job.logs.append((time.time(), message))
        self._persist(job)

    def _persist(self, job: Job) -> None:
        try:
            (self.storage / f"{job.id}.json").write_text(json.dumps(job.to_dict(), indent=1))
        except OSError:
            pass

    def _load_history(self) -> None:
        for f in self.storage.glob("*.json"):
            try:
                d = json.loads(f.read_text())
                d.pop("elapsed", None)
                d["logs"] = [tuple(x) for x in d.get("logs", [])]
                j = Job(**d)
                if j.status not in FINAL:
                    j.status, j.message = FAILED, "Interrupted (application restarted)"
                self._jobs[j.id] = j
                self._cancel[j.id] = threading.Event()
            except (OSError, ValueError, TypeError):
                continue
