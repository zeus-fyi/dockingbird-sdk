"""Custom Metal 3 GPU kernels for Qwen4-35B-A3B on Apple Silicon MLX."""
from __future__ import annotations

import functools
import os
import re
import subprocess
import sys

_FALLBACK_GPU_CORES = 76


@functools.lru_cache(maxsize=1)
def _probe_apple_gpu_cores() -> int:
    """Query Apple Silicon GPU core count from IORegistry (`AGXAccelerator`)."""
    if sys.platform != "darwin":
        return _FALLBACK_GPU_CORES
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return _FALLBACK_GPU_CORES


def detect_gpu_cores(default: int | None = None) -> int:
    """Return active GPU threadgroup count (1 TG/core), clamped to [16, 256].

    Reads `FASTQWEN4_GPU_CORES` when set to a valid integer; ignores empty or
    non-numeric values (e.g. `"auto"`) and falls back to IORegistry detection.
    """
    raw = os.environ.get("FASTQWEN4_GPU_CORES", "").strip()
    if raw:
        try:
            return max(16, min(256, int(raw)))
        except ValueError:
            pass
    base = default if default is not None else _probe_apple_gpu_cores()
    return max(16, min(256, int(base)))


__all__ = ["detect_gpu_cores"]
