from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.band_drop import select_pca_loadings, select_uniform
from src.calibration import evt_threshold
from src.detectors import (
    ace_detector,
    cem_detector,
    global_rx,
    pca_reconstruction_detector,
    subspace_local_rx,
)
from src.target_injection import (
    build_camouflage_proxy_spectrum,
    extract_endmember_spectrum,
    inject_subpixel_targets,
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    }
)


def _pseudo_rgb(cube: np.ndarray) -> np.ndarray:
    b = cube.shape[-1]
    rgb = np.stack(
        [cube[:, :, int(b * 0.65)], cube[:, :, int(b * 0.35)], cube[:, :, int(b * 0.1)]],
        axis=-1,
    )
    lo, hi = np.percentile(rgb, (2, 98))
    return np.clip((rgb - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def generate_all_figures(
    cube_a: np.ndarray,
    mask_a: np.ndarray,
    cube_b: np.ndarray,
    mask_b: np.ndarray,
    wl: np.ndarray,
    metrics: dict,
    out_dir: Path,
) -> list[str]:
    """Generate all 13 Defence ISR publication-ready figures into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    g_a = global_rx(cube_a, mask_a)
    g_b = global_rx(cube_b, mask_b)
    thresh_1 = float(np.quantile(g_a[mask_a], 0.99))

    # --- Fig 1: Cross-Scene Spatial Panel ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for row, (label, cube, mask, scores) in enumerate(
        [
            (f"Scene A: {metrics['scene_a']['name']} (Apr 04)", cube_a, mask_a, g_a),
            (f"Scene B: {metrics['scene_b']['name']} (Apr 15)", cube_b, mask_b, g_b),
        ]
    ):
        rate = float((scores[mask] >= thresh_1).mean()) * 100.0
        axes[row, 0].imshow(_pseudo_rgb(cube))
        axes[row, 0].set_title(f"{label}\nPseudo-RGB (2–98% stretch)")
        im = axes[row, 1].imshow(np.log1p(scores), cmap="magma")
        axes[row, 1].set_title("log(1 + Global RX)")
        fig.colorbar(im, ax=axes[row, 1], fraction=0.046)
        axes[row, 2].imshow((scores >= thresh_1) & mask, cmap="hot")
        axes[row, 2].set_title(f"Alarms @ A's 1% Thresh ({thresh_1:.1f})\nRate: {rate:.2f}%")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("VARNA — Cross-Scene Global RX Anomaly Detection (477–888 nm)", y=0.98)
    fig.tight_layout()
    p = out_dir / "01_cross_scene_spatial_panel.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 2: Sub-Pixel Target Injection AUC + Endmember Spectrum ---
    crop = slice(192, 320)
    ca, ma = cube_a[crop, crop, :], mask_a[crop, crop]
    endmember = extract_endmember_spectrum(ca, ma, percentile=99.5)
    mean_spec = ca[ma].mean(axis=0)

    alphas = [r["alpha"] for r in metrics["target_injection"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(alphas, [r["subspace_lrx_auc"] for r in metrics["target_injection"]], "-o", lw=2.2, label="Subspace LRX (PCA-12)")
    ax1.plot(alphas, [r["global_rx_auc"] for r in metrics["target_injection"]], "--s", lw=1.8, label="Global RX (Ledoit-Wolf)")
    ax1.plot(alphas, [r["recon_auc"] for r in metrics["target_injection"]], ":^", lw=1.8, label="PCA Recon Error")
    ax1.axhline(0.5, color="gray", lw=1, linestyle=":")
    ax1.set_xlabel("Sub-Pixel Mixing Fraction ($\\alpha$)")
    ax1.set_ylabel("ROC-AUC")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title("Sub-Pixel Detection vs. Mixing Fraction")
    ax1.legend()

    ax2.plot(wl, mean_spec, lw=2, color="#1f77b4", label="Scene A Mean Background")
    ax2.plot(wl, endmember, lw=2, color="#d62728", label="Mahalanobis 99.5% Endmember")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Reflectance")
    ax2.set_title("Injected Target vs. Background Spectrum")
    ax2.legend()
    fig.tight_layout()
    p = out_dir / "02_subpixel_injection_auc.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 3: Log-FPR ROC Curves at alpha = 0.35 ---
    inj_cube, gt = inject_subpixel_targets(ca, ma, endmember, alpha=0.35, n_targets=60)
    y = gt[ma].astype(int)
    s_glob = global_rx(inj_cube, ma)[ma]
    s_sub, _ = subspace_local_rx(inj_cube, n_components=12, outer_radius=7, valid_mask=ma)
    s_rec, _ = pca_reconstruction_detector(inj_cube, n_components=10, valid_mask=ma)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, sc in [
        ("Subspace LRX (PCA-12)", s_sub[ma]),
        ("Global RX", s_glob),
        ("PCA Recon Error", s_rec[ma]),
    ]:
        fpr, tpr, _ = roc_curve(y, sc)
        ax.semilogx(np.clip(fpr, 1e-4, 1.0), tpr, lw=2.2, label=label)
    ax.axvline(0.01, color="black", linestyle="--", lw=1, label="Operational $P_{fa}=1\\%$")
    ax.set_xlabel("False Alarm Rate ($P_{fa}$, log scale)")
    ax.set_ylabel("Detection Probability ($P_d$)")
    ax.set_title("ROC Curves on Real AVIRIS-NG ($\\alpha = 0.35$)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = out_dir / "03_detector_roc_curves.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 4: Calibration Drift Mitigation Bar Chart ---
    calib = metrics["calibration_global_rx"]
    labels = ["Raw Transfer", "MAD-Z Transfer", "Per-Scene EVT"]
    keys = ["raw_transfer", "mad_z_transfer", "per_scene_evt"]
    rates = [calib[k]["scene_b_rate"] * 100.0 for k in keys]
    drifts = [calib[k]["drift_factor"] for k in keys]
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(labels, rates, color=colors, width=0.55)
    ax.axhline(1.0, color="black", linestyle="--", lw=1.4, label="Target $P_{fa} = 1.0\\%$")
    for bar, d in zip(bars, drifts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{d:.2f}×", ha="center", fontweight="bold")
    ax.set_ylabel("Actual Scene B Alarm Rate (%)")
    ax.set_title("Cross-Scene False-Alarm Drift Mitigation (Apr 04 → Apr 15)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "04_calibration_drift_mitigation.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 5: Score Distributions & EVT Tail Threshold ---
    evt_tb = evt_threshold(g_b, mask_b, pfa=0.01)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(np.clip(g_a[mask_a], 1, 500), bins=80, density=True, alpha=0.5, label="Scene A (Apr 04)")
    ax.hist(np.clip(g_b[mask_b], 1, 500), bins=80, density=True, alpha=0.5, label="Scene B (Apr 15)")
    ax.axvline(thresh_1, color="#d62728", lw=2, linestyle="--", label=f"Raw A 1% Thresh ({thresh_1:.1f})")
    ax.axvline(evt_tb, color="#2ca02c", lw=2, linestyle="-.", label=f"Scene B EVT Thresh ({evt_tb:.1f})")
    ax.set_yscale("log")
    ax.set_xlabel("Global RX Score (clipped to 500)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Global RX Tail Shift & CFAR Threshold Calibration")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "05_rx_score_distributions_evt.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 6: Real AVIRIS-NG BAND-DROP Pareto ---
    bd = metrics["band_drop_real"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for strat, ls, mk in [("Uniform", "-", "o"), ("PCA-Loadings", "--", "s")]:
        rows = sorted([r for r in bd if r["strategy"] == strat], key=lambda x: x["budget"])
        b_vals = [r["budget"] for r in rows]
        ax1.plot(b_vals, [r["spearman_b"] for r in rows], linestyle=ls, marker=mk, lw=2, label=f"{strat} (Scene B)")
        ax2.plot(b_vals, [r["drift_factor_1pct"] for r in rows], linestyle=ls, marker=mk, lw=2, label=strat)
    ax1.axhline(1.0, color="gray", lw=1, linestyle=":")
    ax1.set_xlabel("Downlink Band Budget")
    ax1.set_ylabel("Spearman $\\rho$ vs. 83-Band Full RX")
    ax1.set_title("BAND-DROP Rank Preservation")
    ax1.legend()

    ax2.axhline(1.0, color="black", lw=1, linestyle=":", label="Ideal (1.0×)")
    ax2.set_xlabel("Downlink Band Budget")
    ax2.set_ylabel("Cross-Scene Drift Factor @ $P_{fa}=1\\%$")
    ax2.set_title("BAND-DROP Cross-Scene Stability")
    ax2.legend()
    fig.tight_layout()
    p = out_dir / "06_band_drop_pareto.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 7: Onboard Latency & Throughput (incl. ACE_45Band) ---
    lat = metrics["latency"]
    names = ["GlobalRX\n(83 bands)", "GlobalRX\n(45 bands)", "ACE\n(45 bands)"]
    keys_lat = ["GlobalRX_Full", "GlobalRX_45Band", "ACE_45Band"]
    ms_vals = [lat[k]["mean_ms"] for k in keys_lat if k in lat]
    mp_vals = [lat[k]["megapixels_per_sec"] for k in keys_lat if k in lat]
    names = names[: len(ms_vals)]
    bar_colors = ["#4c78a8", "#54a24b", "#e45756"][: len(ms_vals)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    b1 = ax1.bar(names, ms_vals, color=bar_colors, width=0.52)
    for bar, v in zip(b1, ms_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 80, f"{v:.0f} ms", ha="center", fontweight="bold")
    ax1.set_ylabel("Mean Latency (ms / 512×512 tile)")
    ax1.set_title("Onboard Compute Latency (CPU)")

    b2 = ax2.bar(names, mp_vals, color=bar_colors, width=0.52)
    for bar, v in zip(b2, mp_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontweight="bold")
    ax2.set_ylabel("Throughput (Megapixels / sec)")
    speedup = lat["GlobalRX_Full"]["mean_ms"] / lat["GlobalRX_45Band"]["mean_ms"]
    ax2.set_title(f"Onboard Throughput ({speedup:.2f}× 45-Band Speedup)")
    fig.tight_layout()
    p = out_dir / "07_onboard_latency_throughput.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 8: Selected 45-Band Positions Overlay ---
    px = cube_a[mask_a]
    mu_a, std_a = px.mean(axis=0), px.std(axis=0)
    idx_u = select_uniform(len(wl), 45)
    idx_p = select_pca_loadings(cube_a, 45, valid_mask=mask_a)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(wl, mu_a, color="black", lw=1.8, label="Sector A Mean Spectrum")
    ax.fill_between(wl, mu_a - std_a, mu_a + std_a, color="gray", alpha=0.2, label="±1σ Envelope")
    ymax = float((mu_a + std_a).max()) * 1.05
    ax.vlines(wl[idx_u], 0, ymax * 0.12, color="#1f77b4", lw=1.2, label="Uniform (45 bands)")
    ax.vlines(wl[idx_p], ymax * 0.14, ymax * 0.26, color="#ff7f0e", lw=1.2, label="PCA-Loadings (45 bands)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("45-Band Tactical Downlink Allocation Across AVIRIS-NG VNIR Window")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p = out_dir / "08_spectral_band_selection_map.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 9: Synthetic Camouflage-Paint Proxy vs Real Terrain Spectrum ---
    camo_spec = build_camouflage_proxy_spectrum(wl)
    bg_mu = ca[ma].mean(axis=0)
    bg_std = ca[ma].std(axis=0)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(wl, bg_mu, color="#2ca02c", lw=2.2, label="Sector A Terrain Mean (AVIRIS-NG)")
    ax.fill_between(wl, np.clip(bg_mu - bg_std, 0, 1), bg_mu + bg_std, color="#2ca02c", alpha=0.18, label="±1σ Terrain Clutter")
    ax.plot(wl, camo_spec, color="#d62728", lw=2.4, linestyle="--", label="Synthetic Olive-Matte Proxy (unclassified)")
    ax.axvspan(690, 755, color="#ff7f0e", alpha=0.12, label="Red-Edge Contrast Zone (690–755 nm)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("Synthetic Camouflage Proxy vs. Real Indian Terrain Background")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p = out_dir / "09_camouflage_proxy_vs_terrain.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 10: Tactical ACE vs CEM vs Global RX (Sunlit vs Shadow/Canopy) ---
    tmf = metrics.get("tactical_matched_filter", [])
    if tmf:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
        for col, cond in enumerate(("Sunlit (1.0×)", "Shadow / Canopy (0.5×)")):
            rows = sorted([r for r in tmf if r["condition"] == cond], key=lambda x: x["alpha"])
            al = [r["alpha"] for r in rows]
            axes[0, col].plot(al, [r["ace_auc"] for r in rows], "-o", lw=2.2, color="#d62728", label="ACE (whitened GLRT)")
            axes[0, col].plot(al, [r["cem_auc"] for r in rows], "--s", lw=2.0, color="#1f77b4", label="CEM (matched filter)")
            axes[0, col].plot(al, [r["global_rx_auc"] for r in rows], ":^", lw=1.8, color="#7f7f7f", label="Global RX (blind)")
            axes[0, col].axhline(0.5, color="black", lw=0.8, linestyle=":")
            axes[0, col].set_ylim(0.15, 1.05)
            axes[0, col].set_title(f"{cond} — ROC-AUC")
            axes[0, col].set_ylabel("ROC-AUC")
            axes[0, col].legend(loc="lower right")

            axes[1, col].plot(al, [r["ace_pd_1pct"] for r in rows], "-o", lw=2.2, color="#d62728", label="ACE Pd @ Pfa=1%")
            axes[1, col].plot(al, [r["cem_pd_1pct"] for r in rows], "--s", lw=2.0, color="#1f77b4", label="CEM Pd @ Pfa=1%")
            axes[1, col].set_ylim(-0.05, 1.08)
            axes[1, col].set_title(f"{cond} — Tactical $P_d$ @ $P_{{fa}}=1\\%$")
            axes[1, col].set_xlabel("Sub-Pixel Target Fill Fraction ($\\alpha$)")
            axes[1, col].set_ylabel("Detection Probability ($P_d$)")
            axes[1, col].legend(loc="lower right")
        fig.suptitle("VARNA — Counter-Camouflage Detection: Sunlit vs. Under-Canopy Shadow", y=0.98)
        fig.tight_layout()
        p = out_dir / "10_tactical_ace_cem_sunlit_vs_shadow.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        saved.append(p.name)

    # --- Fig 11: Log-FPR Tactical ROC Curves @ alpha = 0.10 (Sunlit vs Shadow) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (cond_title, sh_scale) in zip(
        axes, [("Sunlit (1.0×), α = 0.10", 1.0), ("Shadow / Canopy (0.5×), α = 0.10", 0.5)]
    ):
        t_cube, t_gt = inject_subpixel_targets(
            ca, ma, camo_spec, alpha=0.10, n_targets=60, seed=77, shadow_scale=sh_scale
        )
        yt = t_gt[ma].astype(int)
        for label, sc, col, ls in [
            ("ACE (GLRT)", ace_detector(t_cube, camo_spec, valid_mask=ma)[ma], "#d62728", "-"),
            ("CEM (FIR)", cem_detector(t_cube, camo_spec, valid_mask=ma)[ma], "#1f77b4", "--"),
            ("Global RX", global_rx(t_cube, ma)[ma], "#7f7f7f", ":"),
        ]:
            fpr, tpr, _ = roc_curve(yt, sc)
            ax.semilogx(np.clip(fpr, 1e-4, 1.0), tpr, lw=2.2, color=col, linestyle=ls, label=label)
        ax.axvline(0.01, color="black", linestyle="--", lw=1.0, label="$P_{fa}=1\\%$")
        ax.set_title(cond_title)
        ax.set_xlabel("False Alarm Rate ($P_{fa}$, log scale)")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Detection Probability ($P_d$)")
    fig.suptitle("Sub-Pixel (10% Fill) Tactical ROC Curves on Real AVIRIS-NG Clutter", y=0.98)
    fig.tight_layout()
    p = out_dir / "11_tactical_matched_filter_roc.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 12: Spatial Counter-Camouflage Detection Gallery (128x128, alpha=0.10) ---
    t_cube_s, t_gt_s = inject_subpixel_targets(
        ca, ma, camo_spec, alpha=0.10, n_targets=60, seed=77, shadow_scale=1.0
    )
    sc_grx = global_rx(t_cube_s, ma)
    sc_cem = cem_detector(t_cube_s, camo_spec, valid_mask=ma)
    sc_ace = ace_detector(t_cube_s, camo_spec, valid_mask=ma)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))
    axes[0, 0].imshow(_pseudo_rgb(t_cube_s))
    rr, cc = np.where(t_gt_s)
    axes[0, 0].scatter(cc, rr, s=28, facecolors="none", edgecolors="cyan", linewidths=0.9)
    axes[0, 0].set_title("Sector A Crop + 60 Sub-Pixel\nTargets (α=0.10, cyan rings)")
    for ax, title, sc, cmap in [
        (axes[0, 1], "Global RX (blind)", np.log1p(sc_grx), "magma"),
        (axes[0, 2], "CEM Matched Filter", sc_cem, "viridis"),
        (axes[1, 0], "ACE Score Map (GLRT)", sc_ace, "inferno"),
        (axes[1, 1], "CEM Alarms @ Pfa=1%", (sc_cem >= np.quantile(sc_cem[ma], 0.99)) & ma, "hot"),
        (axes[1, 2], "ACE Alarms @ Pfa=1%", (sc_ace >= np.quantile(sc_ace[ma], 0.99)) & ma, "hot"),
    ]:
        im = ax.imshow(sc, cmap=cmap)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("VARNA — Spatial Counter-Camouflage Maps (α = 0.10, Sunlit Sector A)", y=0.98)
    fig.tight_layout()
    p = out_dir / "12_tactical_spatial_detection_map.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    # --- Fig 13: ACE Shadow Collapse Physics Diagnostic (0.5x, alpha = 0.20) ---
    t_sh, gt_sh = inject_subpixel_targets(
        ca, ma, camo_spec, alpha=0.20, n_targets=60, seed=77, shadow_scale=0.5
    )
    ace_sh = ace_detector(t_sh, camo_spec, valid_mask=ma)
    cem_sh = cem_detector(t_sh, camo_spec, valid_mask=ma)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.hist(ace_sh[ma & ~gt_sh], bins=50, density=True, alpha=0.55, color="#7f7f7f", label="Background Clutter")
    ax1.hist(ace_sh[gt_sh], bins=25, density=True, alpha=0.75, color="#d62728", label="Shadowed Targets (0.5×, α=0.20)")
    ax1.set_title("ACE Failure Mode: Mean-Centered Rotation")
    ax1.set_xlabel("ACE Score")
    ax1.set_ylabel("Density")
    ax1.legend()

    ax2.hist(cem_sh[ma & ~gt_sh], bins=50, density=True, alpha=0.55, color="#7f7f7f", label="Background Clutter")
    ax2.hist(cem_sh[gt_sh], bins=25, density=True, alpha=0.75, color="#1f77b4", label="Shadowed Targets (0.5×, α=0.20)")
    ax2.set_title("CEM Resilience: Uncentered Matched Filter")
    ax2.set_xlabel("CEM Score")
    ax2.legend()
    fig.suptitle("Why Tactical ATR Pairs ACE + CEM (Under-Canopy Shadow Diagnostic)", y=0.98)
    fig.tight_layout()
    p = out_dir / "13_ace_shadow_score_collapse_diagnostic.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p.name)

    return saved


if __name__ == "__main__":
    import yaml

    from src.data_loader import load_aviris_ng_tile

    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    metrics = json.loads(Path("outputs/metrics_v1.json").read_text())
    av = cfg["aviris"]
    wl_range = (av["wl_min_nm"], av["wl_max_nm"])
    sa, sb = av["scene_a"], av["scene_b"]

    ca, ma, wl = load_aviris_ng_tile(
        cfg["paths"]["scene_a_hdr"],
        row_slice=slice(sa["row_start"], sa["row_end"]),
        col_slice=slice(sa["col_start"], sa["col_end"]),
        wl_range_nm=wl_range,
    )
    cb, mb, _ = load_aviris_ng_tile(
        cfg["paths"]["scene_b_hdr"],
        row_slice=slice(sb["row_start"], sb["row_end"]),
        col_slice=slice(sb["col_start"], sb["col_end"]),
        wl_range_nm=wl_range,
    )
    names = generate_all_figures(ca, ma, cb, mb, wl, metrics, Path("outputs"))
    print(f"Generated {len(names)} figures:")
    for n in names:
        print(f"  - outputs/{n}")