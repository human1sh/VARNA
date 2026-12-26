from __future__ import annotations

import numpy as np

from src.unmixing import (
    extract_endmembers_vca,
    reconstruction_metrics,
    solve_elmm,
    solve_elmm_numpy,
    solve_fcls,
    solve_fcls_numpy,
)


def _make_synthetic_unmixing_problem(
    n_pixels: int = 200,
    n_bands: int = 120,
    n_endmembers: int = 4,
    psi_val: float = 0.25,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    wl = np.linspace(400.0, 2450.0, n_bands)
    # Distinct smooth endmember spectra across VNIR+SWIR
    centers = np.linspace(550.0, 2200.0, n_endmembers)
    endmembers = np.zeros((n_bands, n_endmembers), dtype=np.float64)
    for k, c in enumerate(centers):
        endmembers[:, k] = 0.12 + 0.55 * np.exp(-0.5 * ((wl - c) / 260.0) ** 2)
    abundances = rng.dirichlet(np.ones(n_endmembers), size=n_pixels)
    psi = np.full(n_pixels, psi_val, dtype=np.float64)
    pixels = (abundances @ endmembers.T) * psi[:, None]
    return pixels, endmembers, abundances, psi


def test_simplex_constraints_fcls_and_elmm() -> None:
    pixels, endmembers, _, _ = _make_synthetic_unmixing_problem(psi_val=0.6)
    a_fcls = solve_fcls(pixels, endmembers)
    a_elmm, psi_hat = solve_elmm(pixels, endmembers)

    assert np.all(a_fcls >= -1e-9)
    assert np.allclose(np.sum(a_fcls, axis=1), 1.0, atol=1e-6)
    assert np.all(a_elmm >= -1e-9)
    assert np.allclose(np.sum(a_elmm, axis=1), 1.0, atol=1e-6)
    assert np.all(psi_hat > 0.0)


def test_elmm_beats_fcls_under_deep_shadow() -> None:
    pixels, endmembers, a_true, psi_true = _make_synthetic_unmixing_problem(psi_val=0.25)
    a_fcls = solve_fcls(pixels, endmembers, max_iter=200)
    a_elmm, psi_hat = solve_elmm(pixels, endmembers, max_iter=120, inner_pgd_steps=15)

    mae_fcls = float(np.mean(np.abs(a_fcls - a_true)))
    mae_elmm = float(np.mean(np.abs(a_elmm - a_true)))
    psi_mae = float(np.mean(np.abs(psi_hat - psi_true)))

    assert mae_elmm < 0.02
    assert mae_elmm < 0.5 * mae_fcls
    assert psi_mae < 0.02

    rec = reconstruction_metrics(pixels, endmembers, a_elmm, psi_hat)
    assert rec["rmse"] < 1e-3
    assert rec["sam_deg"] < 0.5


def test_cpp_numpy_parity_fcls_and_elmm() -> None:
    pixels, endmembers, _, _ = _make_synthetic_unmixing_problem(n_pixels=128, psi_val=0.4)
    a_fcls_np = solve_fcls_numpy(pixels, endmembers, max_iter=150, tol=1e-7)
    a_fcls_cpp = solve_fcls(pixels, endmembers, max_iter=150, tol=1e-7, use_cpp=True)
    assert float(np.max(np.abs(a_fcls_np - a_fcls_cpp))) <= 1e-5

    a_elmm_np, psi_np = solve_elmm_numpy(
        pixels, endmembers, max_iter=80, inner_pgd_steps=10, tol=1e-7
    )
    a_elmm_cpp, psi_cpp = solve_elmm(
        pixels, endmembers, max_iter=80, inner_pgd_steps=10, tol=1e-7, use_cpp=True
    )
    assert float(np.max(np.abs(a_elmm_np - a_elmm_cpp))) <= 1e-5
    assert float(np.max(np.abs(psi_np - psi_cpp))) <= 1e-5


def test_vca_endmember_extraction_shape() -> None:
    pixels, _, _, _ = _make_synthetic_unmixing_problem(n_pixels=150, n_bands=80, psi_val=1.0)
    em = extract_endmembers_vca(pixels, n_endmembers=4, seed=42)
    assert em.shape == (80, 4)
    assert np.all(np.isfinite(em))
