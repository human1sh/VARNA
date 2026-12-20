from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from sklearn.metrics import roc_auc_score

from src.band_drop import run_unsupervised_band_drop, select_uniform
from src.benchmark import profile_detector
from src.calibration import compare_calibration_methods
from src.data_loader import load_aviris_ng_tile
from src.detectors import (
    ace_detector,
    cem_detector,
    global_rx,
    pca_reconstruction_detector,
    subspace_local_rx,
)
from src.report import write_mission_report
from src.rx_baseline import eval_at_fixed_pfa
from src.target_injection import (
    build_camouflage_proxy_spectrum,
    extract_endmember_spectrum,
    inject_subpixel_targets,
)
from src.visualize import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VARNA — Tactical Hyperspectral ISR Evaluation Runner"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating the 8 diagnostic figures in outputs/.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    av = cfg["aviris"]
    wl_range = (av["wl_min_nm"], av["wl_max_nm"])

    sa, sb = av["scene_a"], av["scene_b"]
    cube_a, mask_a, wl = load_aviris_ng_tile(
        cfg["paths"]["scene_a_hdr"],
        row_slice=slice(sa["row_start"], sa["row_end"]),
        col_slice=slice(sa["col_start"], sa["col_end"]),
        wl_range_nm=wl_range,
    )
    cube_b, mask_b, _ = load_aviris_ng_tile(
        cfg["paths"]["scene_b_hdr"],
        row_slice=slice(sb["row_start"], sb["row_end"]),
        col_slice=slice(sb["col_start"], sb["col_end"]),
        wl_range_nm=wl_range,
    )

    # 1. Cross-scene calibration comparison (Global RX)
    g_a = global_rx(cube_a, mask_a)
    g_b = global_rx(cube_b, mask_b)
    calib = compare_calibration_methods(g_a, mask_a, g_b, mask_b, pfa=0.01)

    # 2. Sub-pixel target injection benchmark on real AVIRIS-NG (128x128 crop)
    crop = slice(192, 320)
    ca, ma = cube_a[crop, crop, :], mask_a[crop, crop]
    endmember = extract_endmember_spectrum(ca, ma, percentile=99.5)
    inj_rows = []
    for alpha in (0.05, 0.10, 0.20, 0.35):
        inj_cube, gt = inject_subpixel_targets(ca, ma, endmember, alpha=alpha, n_targets=60)
        s_glob = global_rx(inj_cube, ma)
        s_sub, _ = subspace_local_rx(inj_cube, n_components=12, outer_radius=7, valid_mask=ma)
        s_rec, _ = pca_reconstruction_detector(inj_cube, n_components=10, valid_mask=ma)
        y = gt[ma].astype(int)
        inj_rows.append(
            {
                "alpha": alpha,
                "global_rx_auc": float(roc_auc_score(y, s_glob[ma])),
                "subspace_lrx_auc": float(roc_auc_score(y, s_sub[ma])),
                "recon_auc": float(roc_auc_score(y, s_rec[ma])),
            }
        )

    # 3. Tactical matched-filter sub-pixel counter-camouflage benchmark
    #    (synthetic matte olive-proxy spectrum on real AVIRIS-NG terrain)
    camo_spec = build_camouflage_proxy_spectrum(wl)
    tactical_rows = []
    for cond_label, shadow_scale in (("Sunlit (1.0×)", 1.0), ("Shadow / Canopy (0.5×)", 0.5)):
        for alpha in (0.10, 0.20, 0.35):
            t_cube, t_gt = inject_subpixel_targets(
                ca,
                ma,
                camo_spec,
                alpha=alpha,
                n_targets=60,
                seed=77,
                shadow_scale=shadow_scale,
            )
            s_grx = global_rx(t_cube, ma)
            s_cem = cem_detector(t_cube, camo_spec, valid_mask=ma)
            s_ace = ace_detector(t_cube, camo_spec, valid_mask=ma)
            m_cem = eval_at_fixed_pfa(t_gt[ma], s_cem[ma], pfa_targets=(0.001, 0.01))
            m_ace = eval_at_fixed_pfa(t_gt[ma], s_ace[ma], pfa_targets=(0.001, 0.01))
            y_t = t_gt[ma].astype(int)
            tactical_rows.append(
                {
                    "condition": cond_label,
                    "shadow_scale": shadow_scale,
                    "alpha": alpha,
                    "global_rx_auc": float(roc_auc_score(y_t, s_grx[ma])),
                    "cem_auc": float(m_cem["roc_auc"]),
                    "cem_pd_1pct": float(m_cem["pd_at_pfa_1.0%"]),
                    "ace_auc": float(m_ace["roc_auc"]),
                    "ace_pd_1pct": float(m_ace["pd_at_pfa_1.0%"]),
                }
            )

    # 4. Real BAND-DROP (83 -> 45 / 25 / 10)
    band_drop = run_unsupervised_band_drop(cube_a, mask_a, cube_b, mask_b, budgets=(10, 25, 45))

    # 5. Onboard latency profiling (83 bands vs 45-band tactical downlink budget)
    idx_45 = select_uniform(cube_a.shape[-1], 45)
    latency = {
        "GlobalRX_Full": profile_detector(global_rx, cube_a, mask_a),
        "GlobalRX_45Band": profile_detector(global_rx, cube_a[:, :, idx_45], mask_a),
        "ACE_45Band": profile_detector(
            lambda c, m: ace_detector(c, camo_spec[idx_45], valid_mask=m),
            cube_a[:, :, idx_45],
            mask_a,
        ),
    }

    metrics = {
        "scene_a": {"name": sa["name"], "shape": list(cube_a.shape)},
        "scene_b": {"name": sb["name"], "shape": list(cube_b.shape)},
        "wavelength_nm": [float(wl[0]), float(wl[-1])],
        "calibration_global_rx": calib,
        "target_injection": inj_rows,
        "tactical_matched_filter": tactical_rows,
        "band_drop_real": band_drop,
        "latency": latency,
    }
    (out_dir / "metrics_v1.json").write_text(json.dumps(metrics, indent=2))
    write_mission_report(metrics, out_dir / "mission_report.md")
    print("Saved outputs/metrics_v1.json and outputs/mission_report.md")

    # 5. Generate all 8 publication-ready figures
    if not args.skip_plots:
        saved_figs = generate_all_figures(cube_a, mask_a, cube_b, mask_b, wl, metrics, out_dir)
        print(f"Generated {len(saved_figs)} figures in {out_dir}/:")
        for name in saved_figs:
            print(f"  - {name}")


if __name__ == "__main__":
    main()