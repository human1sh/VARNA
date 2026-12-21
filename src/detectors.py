from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


def global_rx(cube: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Global RX Mahalanobis distance with Ledoit-Wolf shrinkage covariance."""
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    mu = pixels.mean(axis=0)
    inv_cov = LedoitWolf(assume_centered=False).fit(pixels).precision_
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
    annulus = np.maximum(np.abs(yy - outer_radius), np.abs(xx - outer_radius)) > inner_radius

    for r in range(h):
        for c in range(w):
            if not valid_mask[r, c]:
                continue
            bg = padded[r : r + size, c : c + size, :][annulus]
            mu = bg.mean(axis=0)
            diff_bg = bg - mu
            cov = (diff_bg.T @ diff_bg) / max(bg.shape[0] - 1, 1)
            cov += (reg * np.trace(cov) / b) * eye + 1e-8 * eye
            d = cube[r, c].astype(np.float64) - mu
            score_map[r, c] = float(d @ np.linalg.solve(cov, d))

    return score_map


def subspace_local_rx(
    cube: np.ndarray,
    n_components: int = 12,
    inner_radius: int = 2,
    outer_radius: int = 7,
    reg: float = 1e-2,
    valid_mask: np.ndarray | None = None,
    pca_model: PCA | None = None,
) -> tuple[np.ndarray, PCA]:
    """PCA-subspace Local RX: fixes N ~ b covariance instability on full cubes."""
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    k = min(n_components, b)
    pixels = cube[valid_mask].astype(np.float64)
    if pca_model is None:
        pca_model = PCA(n_components=k, random_state=42).fit(pixels)

    proj = np.zeros((h, w, k), dtype=np.float32)
    proj[valid_mask] = pca_model.transform(pixels).astype(np.float32)
    scores = local_rx(
        proj,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        reg=reg,
        valid_mask=valid_mask,
    )
    return scores, pca_model


def pca_reconstruction_detector(
    cube: np.ndarray,
    n_components: int = 10,
    valid_mask: np.ndarray | None = None,
    pca_model: PCA | None = None,
) -> tuple[np.ndarray, PCA]:
    """Lightweight linear bottleneck reconstruction-error detector (autoencoder proxy)."""
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    if pca_model is None:
        pca_model = PCA(n_components=min(n_components, b), random_state=42).fit(pixels)

    recon = pca_model.inverse_transform(pca_model.transform(pixels))
    err = np.mean((pixels - recon) ** 2, axis=1)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = err.astype(np.float32)
    return score_map, pca_model


def ace_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Adaptive Coherence Estimator (ACE) for sub-pixel target detection.

    GLRT-derived CFAR detector computing the squared cosine similarity between
    the mean-centered pixel and target signature in the whitened background
    space. Invariant to scalar illumination/shadow attenuation:
        ACE(x) = ((t - mu)^T Sigma^-1 (x - mu))^2 /
                 [((t - mu)^T Sigma^-1 (t - mu)) * ((x - mu)^T Sigma^-1 (x - mu))]
    Uses Ledoit-Wolf shrinkage covariance for numerical stability.
    """
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    mu = pixels.mean(axis=0)
    inv_cov = LedoitWolf(assume_centered=False).fit(pixels).precision_

    s = target_spectrum.astype(np.float64) - mu
    s_inv = inv_cov @ s
    denom_s = float(s @ s_inv) + 1e-12

    diff = pixels - mu
    num = (diff @ s_inv) ** 2
    denom_x = np.einsum("ij,jk,ik->i", diff, inv_cov, diff) + 1e-12
    scores_flat = np.clip(num / (denom_s * denom_x), 0.0, 1.0)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def cem_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    valid_mask: np.ndarray | None = None,
    reg: float = 1e-3,
) -> np.ndarray:
    """Constrained Energy Minimization (CEM) FIR linear matched filter.

    Minimizes average output energy across the clutter background subject to
    unit response on the target signature d: w = (R^-1 d) / (d^T R^-1 d),
    where R = (1/N) X^T X is the sample autocorrelation matrix.
    """
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    corr = (pixels.T @ pixels) / max(pixels.shape[0], 1)
    corr += (reg * np.trace(corr) / b) * np.eye(b, dtype=np.float64) + 1e-8 * np.eye(b)

    d = target_spectrum.astype(np.float64)
    r_inv_d = np.linalg.solve(corr, d)
    denom = float(d @ r_inv_d) + 1e-12
    weights = r_inv_d / denom

    scores_flat = pixels @ weights
    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def sam_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Spectral Angle Mapper (SAM) cosine similarity score in [0, 1].

    Higher score means smaller spectral angle to the target spectrum.
    Strictly invariant to positive scalar illumination / canopy shadow scaling.
    """
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = cube[valid_mask].astype(np.float64)
    p_norm = _l2_normalize_rows(pixels)
    t = target_spectrum.astype(np.float64)
    t_norm = t / max(float(np.linalg.norm(t)), 1e-12)
    cos_sim = np.clip(p_norm @ t_norm, -1.0, 1.0)
    # Map cosine similarity to monotonic [0, 1] score (1 - angle/pi)
    angles = np.arccos(cos_sim)
    scores_flat = 1.0 - (angles / np.pi)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def norm_ace_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """L2-normalized ACE (Shadow-Invariant Adaptive Coherence Estimator).

    Projects both pixel spectra and the target signature onto the unit L2
    hypersphere BEFORE background mean-centering and Ledoit-Wolf whitening.
    Eliminates scalar illumination/canopy rotation orthogonality collapse
    (x -> c*x cancels identically for all c > 0).
    """
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = _l2_normalize_rows(cube[valid_mask].astype(np.float64))
    t_raw = target_spectrum.astype(np.float64)
    t_unit = t_raw / max(float(np.linalg.norm(t_raw)), 1e-12)

    mu = pixels.mean(axis=0)
    inv_cov = LedoitWolf(assume_centered=False).fit(pixels).precision_

    s = t_unit - mu
    s_inv = inv_cov @ s
    denom_s = float(s @ s_inv) + 1e-12

    diff = pixels - mu
    num = (diff @ s_inv) ** 2
    denom_x = np.einsum("ij,jk,ik->i", diff, inv_cov, diff) + 1e-12
    scores_flat = np.clip(num / (denom_s * denom_x), 0.0, 1.0)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def osp_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    n_bg_components: int = 8,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Orthogonal Subspace Projection (OSP) target detector.

    Annihilates the top-k principal background clutter subspace via
    P_U^perp = I - U U^T before applying the matched filter on unit-normalized
    spectra.
    """
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = _l2_normalize_rows(cube[valid_mask].astype(np.float64))
    t_raw = target_spectrum.astype(np.float64)
    t_unit = t_raw / max(float(np.linalg.norm(t_raw)), 1e-12)

    k = max(1, min(n_bg_components, b - 1))
    _, _, vt = np.linalg.svd(pixels, full_matrices=False)
    u = vt[:k].T  # (b, k)
    t_proj = t_unit - u @ (u.T @ t_unit)
    denom = float(np.linalg.norm(t_proj)) + 1e-12
    # Project pixels onto orthogonal complement of background subspace
    p_proj = pixels - (pixels @ u) @ u.T
    scores_flat = (p_proj @ t_proj) / denom

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = scores_flat.astype(np.float32)
    return score_map


def dual_head_fusion_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    valid_mask: np.ndarray | None = None,
    w_norm_ace: float = 0.6,
    w_cem: float = 0.4,
) -> np.ndarray:
    """Dual-head shadow-resilient target detector: z(Norm-ACE) + z(CEM).

    Combines unit-sphere whitened coherence (strictly invariant to canopy/shadow
    scaling) with uncentered FIR matched filtering (strong sunlit separation)
    using robust median/IQR z-normalization on valid pixels.
    """
    h, w, _ = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    s_ace = norm_ace_detector(cube, target_spectrum, valid_mask=valid_mask)
    s_cem = cem_detector(cube, target_spectrum, valid_mask=valid_mask)

    def _robust_z(arr: np.ndarray) -> np.ndarray:
        vals = arr[valid_mask].astype(np.float64)
        med = float(np.median(vals))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        scale = max(float(q75 - q25) / 1.349, 1e-6)
        return (vals - med) / scale

    fused = w_norm_ace * _robust_z(s_ace) + w_cem * _robust_z(s_cem)
    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = fused.astype(np.float32)
    return score_map


def _try_load_cpp_kernel():
    try:
        from cpp import varna_kernel  # type: ignore[import-not-found]

        return varna_kernel
    except ImportError:
        try:
            import varna_kernel  # type: ignore[import-not-found]

            return varna_kernel
        except ImportError:
            return None


def global_rx_fast(cube: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Global RX using C++17 pybind11 kernel when built, falling back to NumPy."""
    h, w, b = cube.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)

    pixels = np.ascontiguousarray(cube[valid_mask], dtype=np.float64)
    mu = pixels.mean(axis=0)
    inv_cov = np.ascontiguousarray(
        LedoitWolf(assume_centered=False).fit(pixels).precision_, dtype=np.float64
    )

    kernel = _try_load_cpp_kernel()
    if kernel is not None and pixels.shape[1] == b:
        scores_flat = kernel.mahalanobis_batch(pixels, mu, inv_cov)
    else:
        diff = pixels - mu
        scores_flat = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)

    score_map = np.zeros((h, w), dtype=np.float32)
    score_map[valid_mask] = np.asarray(scores_flat, dtype=np.float32)
    return score_map
