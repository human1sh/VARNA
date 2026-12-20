from __future__ import annotations

import numpy as np
from scipy.stats import genpareto


def robust_mad_zscore(scores: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Scale scores per-scene using Median and Median Absolute Deviation (MAD)."""
    s = scores[valid_mask].astype(np.float64)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-8
    out = np.zeros_like(scores, dtype=np.float32)
    out[valid_mask] = ((s - med) / mad).astype(np.float32)
    return out


def evt_threshold(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    pfa: float = 0.01,
    tail_quantile: float = 0.90,
) -> float:
    """Fit a Generalized Pareto Distribution (GPD) to upper tail for CFAR thresholding."""
    s = scores[valid_mask].astype(np.float64)
    u = float(np.quantile(s, tail_quantile))
    exceed = s[s > u] - u
    if len(exceed) < 20:
        return float(np.quantile(s, 1.0 - pfa))

    shape, _, scale = genpareto.fit(exceed, floc=0.0)
    p_tail = 1.0 - tail_quantile
    ratio = max(p_tail / max(pfa, 1e-12), 1.0 + 1e-6)
    if abs(shape) < 1e-6:
        return u + scale * np.log(ratio)
    return float(u + (scale / shape) * (ratio**shape - 1.0))


def compare_calibration_methods(
    scores_a: np.ndarray,
    mask_a: np.ndarray,
    scores_b: np.ndarray,
    mask_b: np.ndarray,
    pfa: float = 0.01,
) -> dict[str, dict[str, float]]:
    """Compare raw, MAD-Z normalized, and per-scene EVT threshold transfer."""
    # 1. Raw threshold transfer
    raw_t = float(np.quantile(scores_a[mask_a], 1.0 - pfa))
    raw_b = float((scores_b[mask_b] >= raw_t).mean())

    # 2. Robust MAD-Z transfer
    za = robust_mad_zscore(scores_a, mask_a)
    zb = robust_mad_zscore(scores_b, mask_b)
    z_t = float(np.quantile(za[mask_a], 1.0 - pfa))
    z_b = float((zb[mask_b] >= z_t).mean())

    # 3. Per-scene EVT CFAR threshold
    evt_tb = evt_threshold(scores_b, mask_b, pfa=pfa)
    evt_b = float((scores_b[mask_b] >= evt_tb).mean())

    return {
        "raw_transfer": {"threshold": raw_t, "scene_b_rate": raw_b, "drift_factor": raw_b / pfa},
        "mad_z_transfer": {"threshold": z_t, "scene_b_rate": z_b, "drift_factor": z_b / pfa},
        "per_scene_evt": {"threshold": evt_tb, "scene_b_rate": evt_b, "drift_factor": evt_b / pfa},
    }