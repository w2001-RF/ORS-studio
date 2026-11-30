"""Runtime facts for the admin console: host, memory, disk use of the run history and a masked config view.

Everything degrades to None when the platform cannot answer (e.g. no /proc on Windows); secrets are only
ever reported as set or unset, never by value."""
from __future__ import annotations

import os
import platform
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Any

SECRET_VARS = ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "OPENAI_API_KEY",
               "ANTHROPIC_API_KEY", "COMPAT_API_KEY")
CONFIG_VARS = ("ASSISTANT_PROVIDER", "MODELER_PROVIDER", "ASSISTANT_MODEL", "MODELER_MODEL", "GROQ_MODEL",
               "CLOUDFLARE_MODEL", "OPENAI_MODEL", "OPENAI_BASE_URL", "ANTHROPIC_MODEL",
               "OLLAMA_HOST", "OLLAMA_MODEL", "COMPAT_BASE_URL", "COMPAT_MODEL", "OR_MAX_WORKERS", "OR_RUNS_DIR",
               "OR_DEVICE", "OR_GPU_MIN_BATCH", "OR_NATIVE")
PACKAGES = ("streamlit", "numpy", "scipy", "pandas", "httpx", "authlib", "mealpy", "cupy-cuda12x")


def _read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def process_memory_mb() -> float | None:
    """Resident memory of this process (Linux /proc, which is what Streamlit Community Cloud runs)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def container_memory_mb() -> tuple[float | None, float | None]:
    """(used, limit) of the cgroup this app runs in, cgroup v2 first then v1; None when unknown or unlimited."""
    used = _read_int("/sys/fs/cgroup/memory.current") or _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    limit = _read_int("/sys/fs/cgroup/memory.max") or _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit and limit >= 1 << 60:  # v1 reports "unlimited" as a huge number
        limit = None
    mb = 1024 * 1024
    return (used / mb if used else None, limit / mb if limit else None)


def dir_usage(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    files = [f for f in p.glob("*.json") if f.is_file()] if p.is_dir() else []
    return {"path": str(p.resolve()), "files": len(files), "mb": sum(f.stat().st_size for f in files) / 1024 / 1024}


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def system_info() -> dict[str, Any]:
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    used, limit = container_memory_mb()
    return {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
            "load_avg": [round(x, 2) for x in load] if load else None, "threads": threading.active_count(),
            "process_mb": process_memory_mb(), "container_mb": used, "container_limit_mb": limit}


def config_overview() -> list[dict[str, str]]:
    rows = [{"variable": k, "value": "set" if os.getenv(k) else "not set", "kind": "secret"} for k in SECRET_VARS]
    rows += [{"variable": k, "value": os.getenv(k) or "", "kind": "config"} for k in CONFIG_VARS]
    return rows
