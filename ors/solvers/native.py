"""Optional Rust kernels (the `ors_native` extension built from native/ with maturin).

When the extension is installed the hot loops of some solvers (TSP Held-Karp and
2-opt/annealing, shortest paths) run in Rust; otherwise the pure-Python code runs.

Environment:  OR_NATIVE = auto (default) | off   - "off" forces the Python implementations
"""
from __future__ import annotations

import os
from types import ModuleType

try:
    import ors_native as _lib
except ImportError:  # not built: pure-Python fallback
    _lib = None


def lib() -> ModuleType | None:
    """The Rust module if it is installed and enabled, else None."""
    if os.getenv("OR_NATIVE", "auto").strip().lower() in ("off", "0", "false", "python"):
        return None
    return _lib


def engine() -> str:
    return f"Rust (ors_native {_lib.__version__})" if lib() else "Python"
