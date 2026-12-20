from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np


def profile_detector(
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    cube: np.ndarray,
    valid_mask: np.ndarray,
    repeats: int = 3,
) -> dict[str, float]:
    """Benchmark detector latency (ms) and throughput (MP/s)."""
    # Warm-up
    _ = fn(cube, valid_mask)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn(cube, valid_mask)
        times.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times))
    n_mp = (cube.shape[0] * cube.shape[1]) / 1e6
    return {
        "mean_ms": round(mean_ms, 2),
        "megapixels_per_sec": round(n_mp / (mean_ms / 1000.0), 3),
        "bands": int(cube.shape[-1]),
    }