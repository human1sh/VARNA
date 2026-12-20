from __future__ import annotations

from pathlib import Path


def write_mission_report(metrics: dict, out_path: Path) -> None:
    """Write a concise Defence ISR evaluation brief (unclassified public data)."""
    lines = [
        "# VARNA — Tactical Hyperspectral ISR Evaluation Brief",
        "",
        (
            "*Catching sub-pixel painted targets hidden in real Indian terrain—at 1% false "
            "alarms, under canopy shadow, and on half the downlink.*"
        ),
        "",
        (
            "> **Unclassified Notice:** Evaluated on public NASA–ISRO AVIRIS-NG flight lines "
            "over India. Sub-pixel targets and camouflage-paint proxies are synthetic linear "
            "mixtures on real background terrain; no operational or classified signatures are used."
        ),
        "",
        "## 1. Operational Flight Lines (VNIR Window)",
        f"- **Sector A (Calibration):** `{metrics['scene_a']['name']}` — `{metrics['scene_a']['shape']}`",
        f"- **Sector B (Cross-Sector Transfer):** `{metrics['scene_b']['name']}` — `{metrics['scene_b']['shape']}`",
        f"- **Spectral Window:** `{metrics['wavelength_nm'][0]:.1f}–{metrics['wavelength_nm'][1]:.1f} nm`",
        "",
        "## 2. Counter-Camouflage Sub-Pixel Target Detection (Sector A, Real Terrain + Synthetic Proxy)",
        "| Condition | Mixing $\\alpha$ | Global RX AUC | CEM AUC (`Pd@1%`) | ACE AUC (`Pd@1%`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in metrics.get("tactical_matched_filter", []):
        lines.append(
            f"| {row['condition']} | `{row['alpha']:.2f}` | `{row['global_rx_auc']:.4f}` | "
            f"`{row['cem_auc']:.4f}` (`{row['cem_pd_1pct']:.3f}`) | "
            f"**`{row['ace_auc']:.4f}`** (`{row['ace_pd_1pct']:.3f}`) |"
        )

    lines.extend(
        [
            "",
            "## 3. Blind Sub-Pixel Anomaly Detection (Unknown Target, Sector A)",
            "| Mixing $\\alpha$ | Global RX AUC | Subspace LRX AUC | Recon Err AUC |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    for row in metrics["target_injection"]:
        lines.append(
            f"| `{row['alpha']:.2f}` | `{row['global_rx_auc']:.4f}` | "
            f"`{row['subspace_lrx_auc']:.4f}` | `{row['recon_auc']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Cross-Sector CFAR False-Alarm Drift Mitigation (Target $P_{fa}=1.0\\%$)",
            "| Method | Sector B Rate | Drift Factor |",
            "| :--- | :---: | :---: |",
        ]
    )
    for name, vals in metrics["calibration_global_rx"].items():
        lines.append(
            f"| `{name}` | `{vals['scene_b_rate']*100:.2f}%` | **`{vals['drift_factor']:.2f}×`** |"
        )

    lines.extend(
        [
            "",
            "## 5. Contested-Bandwidth Onboard Latency (512×512 Tile, CPU)",
            "| Configuration | Latency (ms) | Throughput (MP/s) |",
            "| :--- | :---: | :---: |",
        ]
    )
    for label, prof in metrics["latency"].items():
        lines.append(
            f"| {label} ({prof['bands']} bands) | `{prof['mean_ms']:.2f}` | "
            f"`{prof['megapixels_per_sec']:.3f}` |"
        )

    out_path.write_text("\n".join(lines) + "\n")