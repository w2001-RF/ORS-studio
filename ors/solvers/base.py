"""Solver framework: common interface, progress reporting and registry."""
from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np


class Cancelled(Exception):
    """Raised inside a solver when the user cancels the job."""


class Progress:
    """Handed to every solver. Lets it report % done, messages, logs and metrics
    (iteration/objective/bound...) that the monitor turns into live charts."""

    def __init__(self, on_event: Callable[[str, Any], None] | None = None,
                 cancel_event: threading.Event | None = None):
        self._on_event = on_event or (lambda kind, payload: None)
        self._cancel = cancel_event or threading.Event()
        self._last_metric = 0.0

    def update(self, pct: float | None = None, message: str | None = None) -> None:
        self._on_event("progress", {"pct": None if pct is None else max(0.0, min(100.0, pct)),
                                    "message": message})

    def log(self, message: str) -> None:
        self._on_event("log", message)

    def metric(self, throttle: float = 0.0, **values: float) -> None:
        now = time.time()
        if throttle and now - self._last_metric < throttle:
            return
        self._last_metric = now
        self._on_event("metric", {k: _clean(v) for k, v in values.items()})

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled("Job cancelled by user")

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()


@dataclass
class SolverResult:
    status: str                       # optimal | feasible | infeasible | unbounded | error ...
    objective: float | None = None
    solution: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _clean(asdict(self))


def _clean(obj: Any) -> Any:
    """Make numpy / inf / nan values JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return round(f, 10)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class Solver(ABC):
    name: str = ""
    title: str = ""
    category: str = ""
    description: str = ""
    when_to_use: str = ""
    input_doc: str = ""
    example: dict[str, Any] = {}

    def validate(self, data: dict[str, Any]) -> None:
        """Raise ValueError with a precise message if `data` is malformed."""
        if not isinstance(data, dict):
            raise ValueError("solver input must be a JSON object")

    @abstractmethod
    def solve(self, data: dict[str, Any], progress: Progress) -> SolverResult: ...

    def catalog_entry(self, full: bool = False) -> dict[str, Any]:
        e = {"name": self.name, "title": self.title, "category": self.category,
             "when_to_use": self.when_to_use}
        if full:
            e.update(description=self.description, input_doc=self.input_doc, example=self.example)
        return e


REGISTRY: dict[str, Solver] = {}


def register(cls):
    inst = cls()
    if not inst.name:
        raise TypeError(f"{cls.__name__} has no name")
    REGISTRY[inst.name] = inst
    return cls


def get_solver(name: str) -> Solver:
    if name not in REGISTRY:
        raise KeyError(f"Unknown solver {name!r}. Available: {sorted(REGISTRY)}")
    return REGISTRY[name]


# ---- small validation helpers ---------------------------------------------
def require(data: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")


def as_matrix(value: Any, name: str) -> np.ndarray:
    try:
        m = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"'{name}' must be a numeric matrix") from e
    if m.ndim != 2 or m.size == 0:
        raise ValueError(f"'{name}' must be a non-empty 2-D matrix")
    return m
