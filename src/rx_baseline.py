from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve


def global_rx(cube: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Global RX Mahalanobis distance with Ledoit-Wolf shrinkage covariance."""
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    mu = pixels.mean(axis=0)
    lw = LedoitWolf(assume_centered=False).fit(pixels)
    inv_cov = lw.precision_

    diff = pixels - mu
    scores_flat = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def local_rx(
    cube: np.ndarray,
    inner_radius: int = 2,
    outer_radius: int = 5,
    reg: float = 1e-3,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Dual-window Local RX anomaly detector with diagonal shrinkage."""
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    score_map = np.zeros((h, w), dtype=np.float32)
    padded = np.pad(
        cube.astype(np.float64),
        ((outer_radius, outer_radius), (outer_radius, outer_radius), (0, 0)),
        mode="reflect",
    )
    eye = np.eye(b, dtype=np.float64)

    size = 2 * outer_radius + 1
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.maximum(np.abs(yy - outer_radius), np.abs(xx - outer_radius))
    annulus = dist > inner_radius

    for r in range(h):
        for c in range(w):
            if not valid_mask[r, c]:
                continue
            patch = padded[r : r + size, c : c + size, :]
            bg = patch[annulus]
            mu = bg.mean(axis=0)
            diff_bg = bg - mu
            cov = (diff_bg.T @ diff_bg) / max(bg.shape[0] - 1, 1)
            cov += (reg * np.trace(cov) / b) * eye + 1e-8 * eye
            d = cube[r, c].astype(np.float64) - mu
            score_map[r, c] = float(d @ np.linalg.solve(cov, d))

    return score_map


def eval_at_fixed_pfa(
    y_true: np.ndarray,
    scores: np.ndarray,
    pfa_targets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, float]:
    """Compute ROC-AUC and Detection Probability (Pd) at fixed False Alarm Rates."""
    y = y_true.ravel().astype(int)
    s = scores.ravel().astype(np.float64)

    auc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)

    metrics: dict[str, float] = {"roc_auc": auc}
    for pfa in pfa_targets:
        idx = np.searchsorted(fpr, pfa, side="right") - 1
        metrics[f"pd_at_pfa_{pfa * 100:.1f}%"] = float(tpr[max(idx, 0)])
    return metrics


def eval_threshold_transfer(
    scores_a: np.ndarray,
    mask_a: np.ndarray,
    scores_b: np.ndarray,
    mask_b: np.ndarray,
    pfa_targets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, dict[str, float]]:
    """Measure cross-scene false-alarm drift when transferring Scene A thresholds to Scene B."""
    report: dict[str, dict[str, float]] = {}
    for pfa in pfa_targets:
        thresh = float(np.quantile(scores_a[mask_a], 1.0 - pfa))
        rate_b = float((scores_b[mask_b] >= thresh).mean())
        report[f"pfa_{pfa * 100:.1f}%"] = {
            "scene_a_threshold": thresh,
            "scene_a_rate": pfa,
            "scene_b_rate": rate_b,
            "drift_factor": rate_b / max(pfa, 1e-12),
        }
    return report