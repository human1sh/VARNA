from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif

from src.rx_baseline import eval_at_fixed_pfa, eval_threshold_transfer, global_rx


def select_uniform(n_bands: int, k: int) -> np.ndarray:
    return np.linspace(0, n_bands - 1, k, dtype=int)


def select_pca_loadings(
    cube: np.ndarray,
    k: int,
    n_components: int = 5,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    flat = cube[valid_mask] if valid_mask is not None else cube.reshape(-1, cube.shape[-1])
    pca = PCA(n_components=min(n_components, cube.shape[-1]), random_state=42)
    pca.fit(flat)
    importance = np.linalg.norm(pca.components_, axis=0)
    return np.sort(np.argsort(importance)[-k:])


def select_mutual_info(cube: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    flat = cube.reshape(-1, cube.shape[-1])
    y = mask.ravel().astype(int)
    mi = mutual_info_classif(flat, y, random_state=42)
    return np.sort(np.argsort(mi)[-k:])


def run_band_drop_study(
    cube: np.ndarray,
    gt_mask: np.ndarray,
    budgets: tuple[int, ...] = (10, 25, 45, 90),
) -> list[dict]:
    """Supervised synthetic band-drop study evaluated against ground truth anomalies."""
    n_bands = cube.shape[-1]
    full_m = eval_at_fixed_pfa(gt_mask, global_rx(cube))
    results = [{"budget": n_bands, "strategy": "Full", **full_m}]

    for k in budgets:
        if k >= n_bands:
            continue
        strategies = {
            "Uniform": select_uniform(n_bands, k),
            "PCA-Loadings": select_pca_loadings(cube, k),
            "Mutual-Info (oracle)": select_mutual_info(cube, gt_mask, k),
        }
        for name, idx in strategies.items():
            m = eval_at_fixed_pfa(gt_mask, global_rx(cube[:, :, idx]))
            results.append({"budget": k, "strategy": name, **m})
    return results


def run_unsupervised_band_drop(
    cube_a: np.ndarray,
    mask_a: np.ndarray,
    cube_b: np.ndarray,
    mask_b: np.ndarray,
    budgets: tuple[int, ...] = (10, 25, 45),
) -> list[dict]:
    """Evaluate real AVIRIS-NG band reduction via RX rank correlation & 1% drift."""
    n_bands = cube_a.shape[-1]
    full_a = global_rx(cube_a, valid_mask=mask_a)
    full_b = global_rx(cube_b, valid_mask=mask_b)
    full_drift = eval_threshold_transfer(full_a, mask_a, full_b, mask_b, (0.01,))["pfa_1.0%"][
        "drift_factor"
    ]

    results = [
        {
            "budget": n_bands,
            "strategy": "Full",
            "spearman_a": 1.0,
            "spearman_b": 1.0,
            "drift_factor_1pct": full_drift,
        }
    ]

    for k in budgets:
        if k >= n_bands:
            continue
        strategies = {
            "Uniform": select_uniform(n_bands, k),
            "PCA-Loadings": select_pca_loadings(cube_a, k, valid_mask=mask_a),
        }
        for name, idx in strategies.items():
            sa = global_rx(cube_a[:, :, idx], valid_mask=mask_a)
            sb = global_rx(cube_b[:, :, idx], valid_mask=mask_b)
            corr_a = float(spearmanr(full_a[mask_a], sa[mask_a]).statistic)
            corr_b = float(spearmanr(full_b[mask_b], sb[mask_b]).statistic)
            drift = eval_threshold_transfer(sa, mask_a, sb, mask_b, (0.01,))["pfa_1.0%"][
                "drift_factor"
            ]
            results.append(
                {
                    "budget": k,
                    "strategy": name,
                    "spearman_a": corr_a,
                    "spearman_b": corr_b,
                    "drift_factor_1pct": drift,
                }
            )
    return results