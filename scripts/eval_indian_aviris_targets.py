#!/usr/bin/env python3
"""Plug-and-play evaluator for human-annotated Indian AVIRIS-NG targets in VARNA.

Usage (once real Indian target pixels are annotated with verification provenance):
    python3 scripts/eval_indian_aviris_targets.py \
        --cube-npy data/indian_sector_a.npy \
        --annotations-csv data/indian_targets.csv

Expected CSV columns: row, col, label (1=target, 0=hard_neg optional), verification_method
Evaluates blind Global RX + leak-free 50/50 spatial-holdout CEM / Norm-ACE / DualHead.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detectors import cem_detector, dual_head_fusion_detector, global_rx, norm_ace_detector  # noqa: E402
from src.rx_baseline import eval_at_fixed_pfa  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate VARNA detectors on human-annotated Indian AVIRIS-NG targets.")
    ap.add_argument("--cube-npy", type=pathlib.Path, required=False, help="(H, W, B) float32 reflectance cube")
    ap.add_argument("--annotations-csv", type=pathlib.Path, required=False)
    ap.add_argument("--px-m", type=float, default=5.0, help="Ground sample distance in metres (AVIRIS-NG ~5 m)")
    ap.add_argument("--synthetic-demo", action="store_true", help="Run a randomized synthetic smoke test (NOT real validation).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=pathlib.Path, default=ROOT / "outputs" / "indian_aviris_validation.json")
    args = ap.parse_args()

    if args.synthetic_demo:
        rng = np.random.default_rng(args.seed)
        h, w, _b = 64, 64, 40
        cube = rng.normal(0.3, 0.04, (h, w, _b)).astype(np.float32)
        gt = np.zeros((h, w), dtype=bool)
        sig = rng.uniform(0.55, 0.85, _b).astype(np.float32)
        rr = rng.integers(4, h - 4, 24)
        cc = rng.integers(4, w - 4, 24)
        gt[rr, cc] = True
        cube[rr, cc, :] = 0.7 * cube[rr, cc, :] + 0.3 * sig
        methods = {"synthetic_injection"}
        data_mode = "SYNTHETIC_SMOKE_TEST_NOT_REAL_VALIDATION"
        cube_label, ann_label = f"synthetic_seed_{args.seed}", "synthetic_targets"
    else:
        if args.cube_npy is None or args.annotations_csv is None:
            ap.error("--cube-npy and --annotations-csv are required unless --synthetic-demo is set.")
        cube = np.load(args.cube_npy).astype(np.float32)
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
        h, w, _b = cube.shape
        gt = np.zeros((h, w), dtype=bool)
        methods = set()
        with args.annotations_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if int(r.get("label", 1)) == 1:
                    rr, cc = int(r["row"]), int(r["col"])
                    if 0 <= rr < h and 0 <= cc < w:
                        gt[rr, cc] = True
                if r.get("verification_method"):
                    methods.add(str(r["verification_method"]).strip())
        data_mode = "REAL_HUMAN_ANNOTATIONS"
        cube_label, ann_label = str(args.cube_npy), str(args.annotations_csv)

    coords = np.argwhere(gt)
    if len(coords) < 4:
        raise ValueError(f"Need at least 4 annotated target pixels for 50/50 split, got {len(coords)}.")

    # 1. Blind Global RX
    rx_scores = global_rx(cube)
    rx_eval = eval_at_fixed_pfa(gt.ravel(), rx_scores.ravel(), (0.01,))

    # 2. Leak-free 50/50 spatial holdout
    mid = len(coords) // 2
    seed_coords = coords[:mid]
    eval_mask = np.ones((h, w), dtype=bool)
    eval_mask[seed_coords[:, 0], seed_coords[:, 1]] = False
    target_sig = np.median(cube[seed_coords[:, 0], seed_coords[:, 1], :], axis=0)
    y_ev = gt[eval_mask].astype(int)

    detectors = {
        "cem": cem_detector(cube, target_sig),
        "norm_ace": norm_ace_detector(cube, target_sig),
        "dual_head": dual_head_fusion_detector(cube, target_sig),
    }
    known_results = {}
    area_km2 = (h * w * args.px_m * args.px_m) / 1e6
    for name, sc in detectors.items():
        s_ev = sc[eval_mask]
        m = eval_at_fixed_pfa(y_ev, s_ev, (0.01,))
        known_results[name] = {
            "roc_auc": round(float(roc_auc_score(y_ev, s_ev)), 4),
            "pd_at_1pct_pfa": round(float(m["pd_at_pfa_1.0%"]), 4),
            "fa_per_km2_at_1pct_pfa": round(0.01 * float((y_ev == 0).sum()) / max(area_km2, 1e-9), 2),
        }

    payload = {
        "data_mode": data_mode,
        "cube": cube_label,
        "annotations": ann_label,
        "verification_methods": sorted(methods),
        "shape": [h, w, _b],
        "area_km2": round(area_km2, 4),
        "n_target_px": int(len(coords)),
        "blind_global_rx": {
            "roc_auc": round(float(rx_eval["roc_auc"]), 4),
            "pd_at_1pct_pfa": round(float(rx_eval["pd_at_pfa_1.0%"]), 4),
        },
        "known_target_50_50_holdout": known_results,
    }
    if not args.synthetic_demo:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
