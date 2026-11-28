"""Importing this package registers every solver in REGISTRY."""
from .base import REGISTRY, Cancelled, Progress, Solver, SolverResult, get_solver, register
from . import linear, network, combinatorial, scheduling, stochastic, decision, nonlinear  # noqa: F401
from . import metaheuristic  # noqa: F401  (registers only when mealpy is installed)


def catalog(full: bool = False) -> list[dict]:
    return [s.catalog_entry(full) for s in REGISTRY.values()]


__all__ = ["REGISTRY", "Cancelled", "Progress", "Solver", "SolverResult", "get_solver", "register", "catalog"]
