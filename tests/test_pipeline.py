from __future__ import annotations

import numpy as np

from src.band_drop import (
    run_band_drop_study,
    run_unsupervised_band_drop,
    select_mutual_info,
    select_pca_loadings,
    select_uniform,
)
from src.data_loader import make_synthetic_scene
from src.detectors import ace_detector, cem_detector
from src.rx_baseline import eval_at_fixed_pfa, eval_threshold_transfer, global_rx, local_rx


def test_synthetic_scene_shapes_and_bounds() -> None:
    cube, gt_mask, wl = make_synthetic_scene(h=64, w=64, bands=135, n_anomalies=15, seed=7)
    assert cube.shape == (64, 64, 135)
    assert gt_mask.shape == (64, 64)
    assert wl.shape == (135,)
    assert cube.dtype == np.float32
    assert 0.0 <= float(cube.min()) <= float(cube.max()) <= 1.0
    assert int(gt_mask.sum()) > 0


def test_global_rx_and_fixed_pfa_metrics() -> None:
    cube, gt_mask, _ = make_synthetic_scene(h=64, w=64, bands=45, n_anomalies=20, seed=11)
    scores = global_rx(cube)
    assert scores.shape == (64, 64)
    assert np.all(np.isfinite(scores))

    metrics = eval_at_fixed_pfa(gt_mask, scores, pfa_targets=(0.01, 0.05))
    assert "roc_auc" in metrics
    assert "pd_at_pfa_1.0%" in metrics
    assert 0.7 <= metrics["roc_auc"] <= 1.0


def test_local_rx_and_threshold_transfer() -> None:
    cube_a, _, _ = make_synthetic_scene(h=24, w=24, bands=12, n_anomalies=5, seed=1)
    cube_b, _, _ = make_synthetic_scene(h=24, w=24, bands=12, n_anomalies=5, seed=2)
    mask = np.ones((24, 24), dtype=bool)
    sa = local_rx(cube_a, inner_radius=1, outer_radius=3, valid_mask=mask)
    sb = local_rx(cube_b, inner_radius=1, outer_radius=3, valid_mask=mask)
    assert sa.shape == (24, 24)
    assert np.all(np.isfinite(sa))
    drift = eval_threshold_transfer(sa, mask, sb, mask, pfa_targets=(0.05,))
    assert "pfa_5.0%" in drift
    assert drift["pfa_5.0%"]["drift_factor"] >= 0.0


def test_band_selectors_return_unique_sorted_indices() -> None:
    cube, gt_mask, _ = make_synthetic_scene(h=48, w=48, bands=60, n_anomalies=12, seed=3)
    for idx in (
        select_uniform(60, 15),
        select_pca_loadings(cube, 15),
        select_mutual_info(cube, gt_mask, 15),
    ):
        assert idx.shape == (15,)
        assert len(np.unique(idx)) == 15
        assert np.all(np.diff(idx) > 0)


def test_band_drop_study_runs_end_to_end() -> None:
    cube, gt_mask, _ = make_synthetic_scene(h=48, w=48, bands=60, n_anomalies=12, seed=5)
    results = run_band_drop_study(cube, gt_mask, budgets=(10, 25))
    assert len(results) == 7
    assert results[0]["strategy"] == "Full"

    mask = np.ones((48, 48), dtype=bool)
    real_res = run_unsupervised_band_drop(cube, mask, cube, mask, budgets=(10, 25))
    assert real_res[0]["spearman_a"] == 1.0


def test_ace_and_cem_detect_known_target() -> None:
    from src.target_injection import build_camouflage_proxy_spectrum, inject_subpixel_targets

    cube, _, wl = make_synthetic_scene(h=48, w=48, bands=40, n_anomalies=0, seed=19)
    mask = np.ones((48, 48), dtype=bool)
    target = build_camouflage_proxy_spectrum(wl)
    inj_cube, gt = inject_subpixel_targets(
        cube, mask, target, alpha=0.5, n_targets=20, seed=21, shadow_scale=1.0
    )

    ace_scores = ace_detector(inj_cube, target, valid_mask=mask)
    cem_scores = cem_detector(inj_cube, target, valid_mask=mask)

    assert ace_scores.shape == (48, 48)
    assert cem_scores.shape == (48, 48)
    assert np.all(np.isfinite(ace_scores)) and np.all(np.isfinite(cem_scores))
    assert 0.0 <= float(ace_scores.min()) <= float(ace_scores.max()) <= 1.0

    m_ace = eval_at_fixed_pfa(gt, ace_scores, pfa_targets=(0.01,))
    m_cem = eval_at_fixed_pfa(gt, cem_scores, pfa_targets=(0.01,))
    assert m_ace["roc_auc"] > 0.90
    assert m_cem["roc_auc"] > 0.90