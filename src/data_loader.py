from __future__ import annotations

from pathlib import Path

import numpy as np


def load_aviris_ng_tile(
    hdr_path: str | Path,
    row_slice: slice = slice(1000, 1512),
    col_slice: slice = slice(100, 612),
    wl_range_nm: tuple[float, float] | None = (472.4, 890.0),
    nodata: float = -9999.0,
    drop_water_vapor_bands: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-map an AVIRIS-NG ENVI reflectance cube and return a clean tile."""
    from spectral.io import envi

    img = envi.open(str(hdr_path))
    mmap = img.open_memmap(interleave="bip")
    wl = np.array([float(w) for w in img.metadata.get("wavelength", [])], dtype=np.float32)

    tile = np.array(mmap[row_slice, col_slice, :], dtype=np.float32)
    valid_mask = np.all(tile != nodata, axis=-1) & np.all(np.isfinite(tile), axis=-1)

    keep = np.ones(tile.shape[-1], dtype=bool)
    if wl.size == tile.shape[-1] and wl_range_nm is not None:
        keep &= (wl >= wl_range_nm[0]) & (wl <= wl_range_nm[1])

    if drop_water_vapor_bands and wl.size == tile.shape[-1]:
        bad = (
            ((wl >= 1340.0) & (wl <= 1460.0))
            | ((wl >= 1790.0) & (wl <= 1960.0))
            | (wl >= 2450.0)
        )
        keep &= ~bad

    tile = tile[:, :, keep]
    wl = wl[keep] if wl.size > 0 else np.arange(tile.shape[-1], dtype=np.float32)

    tile = np.clip(tile, 0.0, 1.0)
    tile[~valid_mask] = 0.0
    return tile, valid_mask, wl


def make_synthetic_scene(
    h: int = 128,
    w: int = 128,
    bands: int = 135,
    n_anomalies: int = 40,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a physics-inspired synthetic VNIR cube matching Firefly's window."""
    rng = np.random.default_rng(seed)
    wl = np.linspace(472.4, 890.0, bands, dtype=np.float32)

    # Smooth soil/vegetation background curve
    bg_spec = 0.22 + 0.38 * (1.0 / (1.0 + np.exp(-(wl - 700.0) / 18.0)))
    # Distinct narrowband artificial target signature
    anom_spec = (
        bg_spec
        + 0.26 * np.exp(-0.5 * ((wl - 580.0) / 14.0) ** 2)
        - 0.16 * np.exp(-0.5 * ((wl - 760.0) / 12.0) ** 2)
    )

    cube = np.broadcast_to(bg_spec, (h, w, bands)).copy()
    illum = rng.normal(1.0, 0.08, size=(h, w, 1))
    noise = rng.normal(0.0, 0.025, size=(h, w, bands))
    cube = cube * illum + noise

    gt_mask = np.zeros((h, w), dtype=np.uint8)
    ys = rng.integers(6, h - 6, size=n_anomalies)
    xs = rng.integers(6, w - 6, size=n_anomalies)
    for y, x in zip(ys, xs):
        alpha = rng.uniform(0.35, 1.0)  # sub-pixel mixing fraction
        cube[y, x] = (
            (1.0 - alpha) * cube[y, x]
            + alpha * anom_spec
            + rng.normal(0.0, 0.015, bands)
        )
        gt_mask[y, x] = 1

    cube = np.clip(cube, 0.0, 1.0).astype(np.float32)
    return cube, gt_mask, wl