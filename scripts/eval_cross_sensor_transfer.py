#!/usr/bin/env python3
"""Cross-sensor & degradation transfer test across real VARNA scenes (ABU + HYDICE).

Tests whether blind Global RX and 50/50 spatial-holdout CEM / DualHead survive:
  1. Baseline (native real reflectance cube)
  2. Sensor SNR degradation (Gaussian noise sigma = 0.02, 0.05)
  3. Spectral-resolution mismatch (2x band binning / smoothing)
  4. Spatial-resolution degradation (2x downsampling + nearest upsample)

Saves: outputs/cross_sensor_transfer.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_real_benchmarks import load_mat_scene  # noqa: E402
from src.detectors import cem_detector, dual_head_fusion_detector, global_rx  # noqa: E402
from src.rx_baseline import eval_at_fixed_pfa  # noqa: E402


def _degrade(cube: np.ndarray, mode: str, seed: int = 42) -> np.ndarray:
    if mode == "native":
        return cube
    if mode == "noise_0.02":
        rng = np.random.default_rng(seed)
        return np.clip(cube + rng.normal(0.0, 0.02, cube.shape).astype(np.float32), 0.0, 1.0)
    if mode == "noise_0.05":
        rng = np.random.default_rng(seed)
        return np.clip(cube + rng.normal(0.0, 0.05, cube.shape).astype(np.float32), 0.0, 1.0)
    if mode == "spectral_bin_2x":
        b2 = (cube.shape[2] // 2) * 2
        return cube[:, :, :b2].reshape(cube.shape[0], cube.shape[1], b2 // 2, 2).mean(axis=3).astype(np.float32)
    if mode == "spatial_2x_blur":
        h2 = (cube.shape[0] // 2) * 2
        w2 = (cube.shape[1] // 2) * 2
        out = cube.copy()
        blk = cube[:h2, :w2, :].reshape(h2 // 2, 2, w2 // 2, 2, cube.shape[2]).mean(axis=(1, 3))
        out[:h2, :w2, :] = np.repeat(np.repeat(blk, 2, axis=0), 2, axis=1)
        return out.astype(np.float32)
    raise ValueError(f"Unknown mode: {mode}")


def _eval_mode(scenes: list[tuple[str, np.ndarray, np.ndarray]], mode: str) -> dict[str, Any]:
    rx_a, rx_p = [], []
    cem_a, cem_p = [], []
    dh_a, dh_p = [], []
    for _name, raw_cube, gt in scenes:
        cube = _degrade(raw_cube, mode)
        # Blind Global RX
        rs = global_rx(cube)
        rx_a.append(float(roc_auc_score(gt.ravel(), rs.ravel())))
        rx_p.append(float(eval_at_fixed_pfa(gt.ravel(), rs.ravel(), (0.01,))["pd_at_pfa_1.0%"]))
        # 50/50 holdout target signature
        coords = np.argwhere(gt)
        mid = len(coords) // 2
        seed_coords = coords[:mid]
        eval_mask = np.ones_like(gt, dtype=bool)
        eval_mask[seed_coords[:, 0], seed_coords[:, 1]] = False
        sig = np.median(cube[seed_coords[:, 0], seed_coords[:, 1], :], axis=0)
        y_ev = gt[eval_mask].astype(int)

        sc = cem_detector(cube, sig)[eval_mask]
        cem_a.append(float(roc_auc_score(y_ev, sc)))
        cem_p.append(float(eval_at_fixed_pfa(y_ev, sc, (0.01,))["pd_at_pfa_1.0%"]))

        sd = dual_head_fusion_detector(cube, sig)[eval_mask]
        dh_a.append(float(roc_auc_score(y_ev, sd)))
        dh_p.append(float(eval_at_fixed_pfa(y_ev, sd, (0.01,))["pd_at_pfa_1.0%"]))

    return {
        "mode": mode,
        "global_rx": {"macro_auc": round(float(np.mean(rx_a)), 4), "macro_pd_1pct": round(float(np.mean(rx_p)), 4)},
        "cem": {"macro_auc": round(float(np.mean(cem_a)), 4), "macro_pd_1pct": round(float(np.mean(cem_p)), 4)},
        "dual_head": {"macro_auc": round(float(np.mean(dh_a)), 4), "macro_pd_1pct": round(float(np.mean(dh_p)), 4)},
    }


def main() -> None:
    abu_dir = ROOT / "data" / "external" / "abu" / "repo"
    hydice_path = ROOT / "data" / "external" / "hydice" / "repo" / "HYDICE-urban.mat"
    scenes = [(p.stem, *load_mat_scene(p)) for p in sorted(abu_dir.glob("*.mat")) + [hydice_path]]
    modes = ["native", "noise_0.02", "noise_0.05", "spectral_bin_2x", "spatial_2x_blur"]
    rows = []
    for m in modes:
        r = _eval_mode(scenes, m)
        rows.append(r)
        print(
            f"{m:16s} | RX {r['global_rx']['macro_auc']:.4f}/{r['global_rx']['macro_pd_1pct']:.4f} "
            f"| CEM {r['cem']['macro_auc']:.4f}/{r['cem']['macro_pd_1pct']:.4f} "
            f"| DualHead {r['dual_head']['macro_auc']:.4f}/{r['dual_head']['macro_pd_1pct']:.4f}"
        )
    out = {"n_scenes": len(scenes), "results": rows}
    out_path = ROOT / "outputs" / "cross_sensor_transfer.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
