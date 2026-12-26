from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow importing compiled C++17 extension from cpp/
_CPP_DIR = Path(__file__).resolve().parent.parent / "cpp"
if str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

try:
    import varna_kernel as _cpp_kernel
except ImportError:
    _cpp_kernel = None


def _project_simplex_rows(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of v onto the probability simplex (Duchi et al., 2008)."""
    u = np.sort(v, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, v.shape[1] + 1, dtype=np.float64)[None, :]
    cond = u - cssv / ind > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(v.shape[0]), rho] / (rho + 1.0)
    return np.maximum(v - theta[:, None], 0.0)


def extract_endmembers_vca(
    pixels: np.ndarray,
    n_endmembers: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic Vertex Component Analysis (VCA) returning endmembers M of shape (B, P)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(pixels, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected pixels of shape (N, B)")
    n, _b = x.shape
    if n < n_endmembers:
        raise ValueError(f"Need at least {n_endmembers} pixels, got {n}")

    # Subsample deterministically if huge for fast SVD
    if n > 20000:
        idx_sub = rng.choice(n, size=20000, replace=False)
        x_sub = x[idx_sub]
    else:
        x_sub = x

    # Project onto top-P SVD subspace (uncentered to preserve origin/scaling geometry)
    _, _, vt = np.linalg.svd(x_sub, full_matrices=False)
    u_p = vt[:n_endmembers].T  # (B, P)
    y = x_sub @ u_p  # (N_sub, P)
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    y_norm = y / np.maximum(norms, 1e-12)

    indices = np.zeros(n_endmembers, dtype=np.int64)
    a_mat = np.zeros((n_endmembers, n_endmembers), dtype=np.float64)
    a_mat[-1, 0] = 1.0

    for i in range(n_endmembers):
        w = rng.normal(size=(n_endmembers, 1))
        f = w - a_mat @ np.linalg.pinv(a_mat) @ w
        f_norm = np.linalg.norm(f)
        if f_norm < 1e-12:
            f = w
            f_norm = np.linalg.norm(f)
        f = f / f_norm
        proj = np.abs((y_norm @ f).ravel())
        if i > 0:
            proj[indices[:i]] = -1.0
        idx = int(np.argmax(proj))
        indices[i] = idx
        a_mat[:, i] = y_norm[idx]

    return x_sub[indices].T.copy()  # (B, P)


def _lipschitz_step(endmembers: np.ndarray) -> float:
    gram = endmembers.T @ endmembers
    eig_max = float(np.linalg.eigvalsh(gram)[-1])
    return 1.0 / (eig_max + 1e-12)


def solve_fcls_numpy(
    pixels: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """Fully Constrained Least Squares (FCLS) via vectorized projected gradient descent."""
    y = np.asarray(pixels, dtype=np.float64)
    m = np.asarray(endmembers, dtype=np.float64)
    n, b = y.shape
    p = m.shape[1]
    if m.shape[0] != b:
        raise ValueError("Band dimension mismatch between pixels and endmembers")

    gram = m.T @ m
    mty = y @ m  # (N, P)
    step = _lipschitz_step(m)
    a = np.full((n, p), 1.0 / p, dtype=np.float64)

    for _ in range(max_iter):
        a_prev = a
        grad = a @ gram - mty
        a = _project_simplex_rows(a - step * grad)
        if float(np.max(np.abs(a - a_prev))) < tol:
            break
    return a


def solve_elmm_numpy(
    pixels: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 80,
    inner_pgd_steps: int = 10,
    psi_min: float = 0.05,
    psi_max: float = 2.5,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Illumination-invariant Extended Linear Mixing Model (ELMM) in NumPy."""
    y = np.asarray(pixels, dtype=np.float64)
    m = np.asarray(endmembers, dtype=np.float64)
    n, b = y.shape
    p = m.shape[1]
    if m.shape[0] != b:
        raise ValueError("Band dimension mismatch between pixels and endmembers")

    gram = m.T @ m
    mty = y @ m  # (N, P)
    step = _lipschitz_step(m)
    a = np.full((n, p), 1.0 / p, dtype=np.float64)

    # Initialize per-pixel illumination scaling psi
    s_dot_y = np.sum(a * mty, axis=1)
    s_dot_s = np.sum((a @ gram) * a, axis=1)
    psi = np.clip(s_dot_y / (s_dot_s + 1e-12), psi_min, psi_max)

    for _ in range(max_iter):
        a_prev = a
        psi_prev = psi
        inv_psi = 1.0 / np.maximum(psi, 1e-12)
        scaled_mty = mty * inv_psi[:, None]

        for _ in range(inner_pgd_steps):
            grad = a @ gram - scaled_mty
            a = _project_simplex_rows(a - step * grad)

        s_dot_y = np.sum(a * mty, axis=1)
        s_dot_s = np.sum((a @ gram) * a, axis=1)
        psi = np.clip(s_dot_y / (s_dot_s + 1e-12), psi_min, psi_max)

        diff = max(
            float(np.max(np.abs(a - a_prev))),
            float(np.max(np.abs(psi - psi_prev))),
        )
        if diff < tol:
            break

    return a, psi


def solve_fcls(
    pixels: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
    use_cpp: bool = True,
) -> np.ndarray:
    """Solve FCLS using the C++17 kernel when available, with NumPy fallback."""
    y = np.ascontiguousarray(pixels, dtype=np.float64)
    m = np.ascontiguousarray(endmembers, dtype=np.float64)
    if use_cpp and _cpp_kernel is not None and hasattr(_cpp_kernel, "solve_fcls_batch"):
        step = _lipschitz_step(m)
        return np.asarray(_cpp_kernel.solve_fcls_batch(y, m, step, max_iter, tol))
    return solve_fcls_numpy(y, m, max_iter=max_iter, tol=tol)


def solve_elmm(
    pixels: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 80,
    inner_pgd_steps: int = 10,
    psi_min: float = 0.05,
    psi_max: float = 2.5,
    tol: float = 1e-6,
    use_cpp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ELMM using the C++17 kernel when available, with NumPy fallback."""
    y = np.ascontiguousarray(pixels, dtype=np.float64)
    m = np.ascontiguousarray(endmembers, dtype=np.float64)
    if use_cpp and _cpp_kernel is not None and hasattr(_cpp_kernel, "solve_elmm_batch"):
        step = _lipschitz_step(m)
        a, psi = _cpp_kernel.solve_elmm_batch(
            y, m, step, max_iter, inner_pgd_steps, psi_min, psi_max, tol
        )
        return np.asarray(a), np.asarray(psi)
    return solve_elmm_numpy(
        y,
        m,
        max_iter=max_iter,
        inner_pgd_steps=inner_pgd_steps,
        psi_min=psi_min,
        psi_max=psi_max,
        tol=tol,
    )


def reconstruction_metrics(
    pixels: np.ndarray,
    endmembers: np.ndarray,
    abundances: np.ndarray,
    psi: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute spectral reconstruction RMSE and mean Spectral Angle Mapper (SAM, degrees)."""
    y = np.asarray(pixels, dtype=np.float64)
    recon = abundances @ endmembers.T
    if psi is not None:
        recon = recon * psi[:, None]
    rmse = float(np.sqrt(np.mean((y - recon) ** 2)))
    dot = np.sum(y * recon, axis=1)
    denom = np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(recon, axis=1), 1e-12)
    cos_sim = np.clip(dot / denom, -1.0, 1.0)
    sam_deg = float(np.mean(np.degrees(np.arccos(cos_sim))))
    return {"rmse": rmse, "sam_deg": sam_deg}
