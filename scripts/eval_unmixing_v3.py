from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_aviris_ng_tile
from src.unmixing import (
    extract_endmembers_vca,
    reconstruction_metrics,
    solve_elmm,
    solve_elmm_numpy,
    solve_fcls,
    solve_fcls_numpy,
)


def make_camouflage_swir_signature(wl_nm: np.ndarray) -> np.ndarray:
    """Physics-inspired olive-matte tactical paint spectrum across VNIR+SWIR (400-2450 nm).

    Includes visible olive reflectance (~550 nm), muted red-edge vs vegetation,
    and characteristic polymer/hydrocarbon SWIR absorption troughs (~1720 nm, ~2310 nm).
    """
    wl = np.asarray(wl_nm, dtype=np.float64)
    spec = (
        0.10
        + 0.09 * np.exp(-0.5 * ((wl - 555.0) / 55.0) ** 2)
        + 0.18 / (1.0 + np.exp(-(wl - 730.0) / 35.0))
        - 0.08 * np.exp(-0.5 * ((wl - 1720.0) / 45.0) ** 2)
        - 0.11 * np.exp(-0.5 * ((wl - 2310.0) / 60.0) ** 2)
        - 0.04 * np.exp(-0.5 * ((wl - 1180.0) / 50.0) ** 2)
    )
    return np.clip(spec, 0.03, 0.65)


def run_v3_benchmark(config_path: Path) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    swir_cfg = cfg["aviris_swir"]
    elmm_cfg = swir_cfg["elmm"]
    av = cfg["aviris"]

    tile_a, valid_a, wl = load_aviris_ng_tile(
        ROOT / cfg["paths"]["scene_a_hdr"],
        row_slice=slice(av["scene_a"]["row_start"], av["scene_a"]["row_end"]),
        col_slice=slice(av["scene_a"]["col_start"], av["scene_a"]["col_end"]),
        wl_range_nm=(swir_cfg["wl_min_nm"], swir_cfg["wl_max_nm"]),
        nodata=av["nodata"],
        drop_water_vapor_bands=swir_cfg["drop_water_vapor_bands"],
    )

    h, w, b = tile_a.shape
    pixels_all = tile_a.reshape(-1, b).astype(np.float64)
    valid_flat = valid_a.reshape(-1)
    valid_pixels = pixels_all[valid_flat]

    # 1. Extract background endmembers via VCA + append tactical camouflage endmember
    n_bg = int(swir_cfg["n_endmembers"]) - 1
    m_bg = extract_endmembers_vca(valid_pixels, n_endmembers=n_bg, seed=42)
    m_tgt = make_camouflage_swir_signature(wl)[:, None]
    endmembers = np.hstack([m_bg, m_tgt])  # (B, P), target is last column

    # 2. Controlled sub-pixel mixing & canopy shadow ablation on real Indian AVIRIS-NG terrain
    rng = np.random.default_rng(42)
    n_eval = 2000
    sample_idx = rng.choice(valid_pixels.shape[0], size=n_eval, replace=False)
    bg_samples = valid_pixels[sample_idx]
    # Fit clean background abundances on unshadowed pixels so ground-truth mixing is exact
    a_bg_clean = solve_fcls(bg_samples, m_bg, max_iter=150, tol=1e-6, use_cpp=True)
    y_bg_clean = a_bg_clean @ m_bg.T

    alphas = [0.15, 0.30, 0.50]
    psis = [1.0, 0.5, 0.25]
    ablation_rows: list[dict] = []

    for alpha in alphas:
        for psi_val in psis:
            y_mix = psi_val * ((1.0 - alpha) * y_bg_clean + alpha * m_tgt.T)
            a_fcls = solve_fcls(y_mix, endmembers, max_iter=200, tol=1e-6, use_cpp=True)
            a_elmm, psi_hat = solve_elmm(
                y_mix,
                endmembers,
                max_iter=int(elmm_cfg["max_iter"]),
                inner_pgd_steps=int(elmm_cfg["inner_pgd_steps"]),
                psi_min=float(elmm_cfg["psi_min"]),
                psi_max=float(elmm_cfg["psi_max"]),
                tol=float(elmm_cfg["tol"]),
                use_cpp=True,
            )
            mae_fcls = float(np.mean(np.abs(a_fcls[:, -1] - alpha)))
            mae_elmm = float(np.mean(np.abs(a_elmm[:, -1] - alpha)))
            psi_mae = float(np.mean(np.abs(psi_hat - psi_val)))
            rec_fcls = reconstruction_metrics(y_mix, endmembers, a_fcls, None)
            rec_elmm = reconstruction_metrics(y_mix, endmembers, a_elmm, psi_hat)

            ablation_rows.append(
                {
                    "alpha": alpha,
                    "psi": psi_val,
                    "fcls_tgt_mae": round(mae_fcls, 6),
                    "elmm_tgt_mae": round(mae_elmm, 6),
                    "mae_reduction_pct": round(
                        100.0 * (mae_fcls - mae_elmm) / max(mae_fcls, 1e-12), 2
                    ),
                    "elmm_psi_mae": round(psi_mae, 6),
                    "fcls_recon_rmse": round(rec_fcls["rmse"], 6),
                    "elmm_recon_rmse": round(rec_elmm["rmse"], 6),
                    "elmm_sam_deg": round(rec_elmm["sam_deg"], 4),
                }
            )

    # 3. Full 512x512 tile C++17 vs NumPy timing & parity benchmark
    t0 = time.perf_counter()
    a_full_cpp, psi_full_cpp = solve_elmm(
        pixels_all,
        endmembers,
        max_iter=int(elmm_cfg["max_iter"]),
        inner_pgd_steps=int(elmm_cfg["inner_pgd_steps"]),
        psi_min=float(elmm_cfg["psi_min"]),
        psi_max=float(elmm_cfg["psi_max"]),
        tol=float(elmm_cfg["tol"]),
        use_cpp=True,
    )
    t_cpp_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    a_full_np, psi_full_np = solve_elmm_numpy(
        pixels_all,
        endmembers,
        max_iter=int(elmm_cfg["max_iter"]),
        inner_pgd_steps=int(elmm_cfg["inner_pgd_steps"]),
        psi_min=float(elmm_cfg["psi_min"]),
        psi_max=float(elmm_cfg["psi_max"]),
        tol=float(elmm_cfg["tol"]),
    )
    t_np_ms = (time.perf_counter() - t0) * 1000.0

    # Also benchmark FCLS on 50k subset for parity check
    a_fcls_cpp_sub = solve_fcls(pixels_all[:10000], endmembers, max_iter=150, tol=1e-6, use_cpp=True)
    a_fcls_np_sub = solve_fcls_numpy(pixels_all[:10000], endmembers, max_iter=150, tol=1e-6)

    full_rec = reconstruction_metrics(
        pixels_all[valid_flat], endmembers, a_full_cpp[valid_flat], psi_full_cpp[valid_flat]
    )

    results = {
        "scene": av["scene_a"]["name"],
        "tile_shape": [h, w, b],
        "wl_range_nm": [float(wl[0]), float(wl[-1])],
        "n_valid_bands": int(b),
        "n_endmembers": int(endmembers.shape[1]),
        "full_tile_elmm_recon": {
            "rmse": round(full_rec["rmse"], 6),
            "sam_deg": round(full_rec["sam_deg"], 4),
        },
        "cpp_benchmark_512x512": {
            "numpy_ms": round(t_np_ms, 2),
            "cpp17_ms": round(t_cpp_ms, 2),
            "speedup": round(t_np_ms / max(t_cpp_ms, 1e-6), 2),
            "max_abs_diff_elmm_a": float(np.max(np.abs(a_full_cpp - a_full_np))),
            "max_abs_diff_elmm_psi": float(np.max(np.abs(psi_full_cpp - psi_full_np))),
            "max_abs_diff_fcls_a": float(np.max(np.abs(a_fcls_cpp_sub - a_fcls_np_sub))),
        },
        "shadow_subpixel_ablation": ablation_rows,
    }

    out_dir = ROOT / cfg["paths"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics_v3_unmixing.json", "w") as f:
        json.dump(results, f, indent=2)

    # 4. Generate fig17_vnir_swir_unmixing.png
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    # Panel 1: Recovered illumination map psi
    psi_map = psi_full_cpp.reshape(h, w)
    im0 = axes[0].imshow(psi_map, cmap="inferno", vmin=0.2, vmax=1.8)
    axes[0].set_title(f"ELMM Illumination Map $\\hat{{\\psi}}$ ({b} VNIR+SWIR bands)")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 2: Dominant background endmember abundance map
    dom_map = a_full_cpp[:, 0].reshape(h, w)
    im1 = axes[1].imshow(dom_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title("ELMM Endmember-1 Sub-Pixel Abundance $\\hat{a}_1$")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Shadow-attenuation target MAE (FCLS vs ELMM at alpha=0.30)
    sub = [r for r in ablation_rows if abs(r["alpha"] - 0.30) < 1e-6]
    x_psi = [r["psi"] for r in sub]
    y_fcls = [r["fcls_tgt_mae"] for r in sub]
    y_elmm = [r["elmm_tgt_mae"] for r in sub]
    axes[2].plot(x_psi, y_fcls, "o--", label="Classical FCLS", color="#d62728", linewidth=2)
    axes[2].plot(x_psi, y_elmm, "s-", label="VARNA v3.0 ELMM", color="#1f77b4", linewidth=2)
    axes[2].invert_xaxis()
    axes[2].set_xlabel("Canopy Shadow Factor $\\psi$ (Sunlit 1.0 → Deep Shadow 0.25)")
    axes[2].set_ylabel("Sub-Pixel Target Fill Fraction MAE ($\\alpha=0.30$)")
    axes[2].set_title("Shadow-Invariant Sub-Pixel Recovery")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "fig17_vnir_swir_unmixing.png", dpi=150)
    plt.close(fig)
    return results


if __name__ == "__main__":
    res = run_v3_benchmark(ROOT / "configs" / "config.yaml")
    print(json.dumps(res["cpp_benchmark_512x512"], indent=2))
    print("Full tile ELMM recon:", res["full_tile_elmm_recon"])
    for row in res["shadow_subpixel_ablation"]:
        if row["psi"] == 0.25:
            print(
                f"alpha={row['alpha']:.2f} @ psi=0.25: "
                f"FCLS MAE={row['fcls_tgt_mae']:.4f} vs ELMM MAE={row['elmm_tgt_mae']:.4f} "
                f"({row['mae_reduction_pct']}% reduction, psi MAE={row['elmm_psi_mae']:.4f})"
            )
