# src/target_injection.py
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf


def extract_endmember_spectrum(
    cube: np.ndarray,
    valid_mask: np.ndarray,
    percentile: float = 99.5,
) -> np.ndarray:
    """Extract a rare anomaly endmember using Mahalanobis distance from the scene background.

    Using Ledoit-Wolf shrinkage covariance avoids picking a bright/dark outlier
    aligned with the dominant principal component.
    """
    pixels = cube[valid_mask].astype(np.float64)
    mu = pixels.mean(axis=0)
    inv_cov = LedoitWolf(assume_centered=False).fit(pixels).precision_
    diff = pixels - mu
    mahal = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    target_dist = np.percentile(mahal, percentile)
    idx = int(np.argmin(np.abs(mahal - target_dist)))
    return pixels[idx].astype(np.float32)


def build_camouflage_proxy_spectrum(wl_nm: np.ndarray) -> np.ndarray:
    """Build a synthetic, unclassified VNIR camouflage-paint proxy spectrum.

    Models a flat low-reflectance olive-matte coating lacking the sharp
    chlorophyll red-edge (~700–750 nm) present in live vegetation. Strictly a
    synthetic physical proxy for controlled sub-pixel evaluation—NOT derived
    from any operational or classified material library.
    """
    wl = wl_nm.astype(np.float64)
    # Weak broad reflectance around 540 nm (olive tint) + flat NIR plateau
    # instead of the steep biological red-edge jump.
    olive_bump = 0.045 * np.exp(-0.5 * ((wl - 545.0) / 55.0) ** 2)
    gentle_slope = 0.06 + 0.05 * np.clip((wl - 475.0) / 415.0, 0.0, 1.0)
    spec = olive_bump + gentle_slope
    return np.clip(spec, 0.01, 0.95).astype(np.float32)


def inject_subpixel_targets(
    cube: np.ndarray,
    valid_mask: np.ndarray,
    endmember: np.ndarray,
    alpha: float = 0.15,
    n_targets: int = 80,
    seed: int = 42,
    shadow_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Implant sub-pixel targets via linear spectral mixing with optional shadow attenuation.

    x' = shadow_scale * ((1 - a) * x + a * t)
    Setting shadow_scale < 1.0 simulates oblique solar angles or under-canopy
    concealment to test detector illumination invariance.
    """
    rng = np.random.default_rng(seed)
    h, w, _ = cube.shape
    out = cube.copy()
    gt_mask = np.zeros((h, w), dtype=bool)

    valid_coords = np.argwhere(valid_mask)
    n_targets = min(n_targets, len(valid_coords))

    chosen = rng.choice(len(valid_coords), size=n_targets, replace=False)
    for idx in chosen:
        r, c = valid_coords[idx]
        mixed = (1.0 - alpha) * out[r, c] + alpha * endmember
        out[r, c] = shadow_scale * mixed
        gt_mask[r, c] = True

    return np.clip(out, 0.0, 1.0).astype(np.float32), gt_mask