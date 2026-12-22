#!/usr/bin/env python3
"""Edge latency, peak RSS memory, and Pd@Pfa=1% vs band-count ablation on VARNA real scenes.

Closes the open README gaps in VARNA:
  1. Macro ROC-AUC and Pd@Pfa=1% vs uniformly subsampled band fraction (100%, 50%, 25%, 12.5%)
     across all 14 real human-annotated scenes (13 ABU + HYDICE-urban) for blind Global RX
     and leak-free 50/50 spatial-holdout CEM.
  2. CPU wall-clock latency (p50/p95 ms) and peak RSS memory delta for a 100x100 scene
     and a full 512x512x83 AVIRIS-NG-shaped tile (Python NumPy reference).

Saves: outputs/edge_and_band_ablation.json
"""
from __future__ import annotations

import json
import pathlib
import resource
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_real_benchmarks import load_mat_scene  # noqa: E402
from src.detectors import cem_detector, global_rx  # noqa: E402
from src.rx_baseline import eval_at_fixed_pfa  # noqa: E402


def _eval_band_fraction(scenes: list[tuple[str, np.ndarray, np.ndarray]], frac: float) -> dict[str, Any]:
    rx_aucs, rx_pds = [], []
    cem_aucs, cem_pds = [], []
    band_counts = []

    for _name, cube, gt in scenes:
        b = cube.shape[2]
        k = max(8, int(round(b * frac)))
        idx = np.linspace(0, b - 1, k, dtype=int)
        sub = cube[:, :, idx]
        band_counts.append(len(idx))

        # 1. Blind Global RX
        rx_scores = global_rx(sub)
        rx_aucs.append(float(roc_auc_score(gt.ravel(), rx_scores.ravel())))
        rx_pds.append(float(eval_at_fixed_pfa(gt.ravel(), rx_scores.ravel(), (0.01,))["pd_at_pfa_1.0%"]))

        # 2. Leak-free 50/50 spatial-holdout CEM
        coords = np.argwhere(gt)
        mid = len(coords) // 2
        seed_coords = coords[:mid]
        eval_mask = np.ones_like(gt, dtype=bool)
        eval_mask[seed_coords[:, 0], seed_coords[:, 1]] = False
        target_sig = np.median(sub[seed_coords[:, 0], seed_coords[:, 1], :], axis=0)
        cem_scores = cem_detector(sub, target_sig)
        y_ev = gt[eval_mask].astype(int)
        s_ev = cem_scores[eval_mask]
        cem_aucs.append(float(roc_auc_score(y_ev, s_ev)))
        cem_pds.append(float(eval_at_fixed_pfa(y_ev, s_ev, (0.01,))["pd_at_pfa_1.0%"]))

    return {
        "band_fraction": frac,
        "mean_bands": round(float(np.mean(band_counts)), 1),
        "global_rx": {
            "macro_auc": round(float(np.mean(rx_aucs)), 4),
            "macro_pd_at_1pct_pfa": round(float(np.mean(rx_pds)), 4),
        },
        "cem_50_50_holdout": {
            "macro_auc": round(float(np.mean(cem_aucs)), 4),
            "macro_pd_at_1pct_pfa": round(float(np.mean(cem_pds)), 4),
        },
    }


def _bench_tile(shape: tuple[int, int, int], repeats: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    cube = rng.random(shape, dtype=np.float32)
    sig = rng.random(shape[2], dtype=np.float32)
    rss_before_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Warmup
    _ = cem_detector(cube, sig)
    lat_cem = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = cem_detector(cube, sig)
        lat_cem.append((time.perf_counter() - t0) * 1000.0)

    _ = global_rx(cube)
    lat_rx = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = global_rx(cube)
        lat_rx.append((time.perf_counter() - t0) * 1000.0)

    rss_after_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "shape": list(shape),
        "cube_mb_fp32": round(cube.nbytes / (1024.0 * 1024.0), 2),
        "cem_p50_ms": round(float(np.percentile(lat_cem, 50)), 2),
        "cem_p95_ms": round(float(np.percentile(lat_cem, 95)), 2),
        "global_rx_p50_ms": round(float(np.percentile(lat_rx, 50)), 2),
        "global_rx_p95_ms": round(float(np.percentile(lat_rx, 95)), 2),
        "process_peak_rss_mb": round(rss_after_mb, 1),
        "rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 1),
    }


def main() -> None:
    abu_dir = ROOT / "data" / "external" / "abu" / "repo"
    hydice_path = ROOT / "data" / "external" / "hydice" / "repo" / "HYDICE-urban.mat"
    paths = sorted(abu_dir.glob("*.mat")) + [hydice_path]
    scenes = [(p.stem, *load_mat_scene(p)) for p in paths]
    print(f"Loaded {len(scenes)} real hyperspectral scenes.")

    band_ablation = []
    for frac in (1.0, 0.5, 0.25, 0.125):
        row = _eval_band_fraction(scenes, frac)
        band_ablation.append(row)
        print(
            f"frac={frac:5.3f} (mean {row['mean_bands']:5.1f} bands) | "
            f"RX AUC={row['global_rx']['macro_auc']:.4f} Pd@1%={row['global_rx']['macro_pd_at_1pct_pfa']:.4f} | "
            f"CEM AUC={row['cem_50_50_holdout']['macro_auc']:.4f} Pd@1%={row['cem_50_50_holdout']['macro_pd_at_1pct_pfa']:.4f}"
        )

    tile_benchmarks = [
        _bench_tile((100, 100, 175), repeats=5),
        _bench_tile((512, 512, 83), repeats=3),
    ]
    for b in tile_benchmarks:
        print(
            f"Tile {b['shape']} ({b['cube_mb_fp32']} MB) | "
            f"CEM p50={b['cem_p50_ms']} ms p95={b['cem_p95_ms']} ms | "
            f"RX p50={b['global_rx_p50_ms']} ms p95={b['global_rx_p95_ms']} ms | "
            f"peak RSS={b['process_peak_rss_mb']} MB"
        )

    out = {
        "n_scenes": len(scenes),
        "band_count_ablation": band_ablation,
        "tile_latency_and_memory_cpu": tile_benchmarks,
        "note": "x86-64 CPU-only Python/NumPy reference. Real human-annotated targets from 13 ABU + HYDICE-urban.",
    }
    out_path = ROOT / "outputs" / "edge_and_band_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
