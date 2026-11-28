"""Compute backend selection: use a CUDA GPU through CuPy when one is available,
otherwise NumPy on the CPU.

Only array-parallel work benefits (e.g. scoring a whole genetic-algorithm
population at once). Exact solvers (HiGHS, DP, graph algorithms) stay on the CPU.

Environment:
  OR_DEVICE         auto (default) | cpu | gpu   - "gpu" warns and uses the CPU if no GPU works
  OR_GPU_MIN_BATCH  smallest batch sent to the GPU in auto mode (default 2048); smaller
                    batches are faster on the CPU because of host<->device transfer cost
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Backend:
    name: str          # "cupy" | "numpy"
    xp: Any            # array module with the NumPy API
    device: str        # human-readable device description
    min_batch: int = 0

    @property
    def is_gpu(self) -> bool:
        return self.name == "cupy"

    def asarray(self, a):
        return self.xp.asarray(a)

    def to_numpy(self, a) -> np.ndarray:
        return a.get() if self.is_gpu else np.asarray(a)


CPU = Backend("numpy", np, "CPU (NumPy)")


def _try_cupy(min_batch: int) -> Backend | None:
    try:
        import cupy as cp  # optional dependency: pip install cupy-cuda12x
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        float(cp.arange(4, dtype=cp.float64).sum())  # exercises driver, runtime and kernels
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        return Backend("cupy", cp, f"GPU {name} (CuPy)", min_batch)
    except Exception as e:  # noqa: BLE001 - any CUDA/driver problem means "no usable GPU"
        log.debug("CuPy GPU backend unavailable: %s", e)
        return None


@lru_cache(maxsize=None)
def get_backend() -> Backend:
    mode = os.getenv("OR_DEVICE", "auto").strip().lower()
    if mode == "cpu":
        return CPU
    min_batch = 0 if mode == "gpu" else int(os.getenv("OR_GPU_MIN_BATCH", "2048"))
    gpu = _try_cupy(min_batch)
    if gpu:
        log.info("Compute backend: %s", gpu.device)
        return gpu
    if mode == "gpu":
        log.warning("OR_DEVICE=gpu but no usable CUDA GPU/CuPy was found; using the CPU")
    return CPU


def backend_for(batch_size: int) -> Backend:
    """The GPU backend if available and the batch is large enough to pay off, else the CPU."""
    b = get_backend()
    return b if b.is_gpu and batch_size >= b.min_batch else CPU


def device_info() -> str:
    return get_backend().device
