from __future__ import annotations

from pathlib import Path

import numpy as np
from spectral.io import envi


def run_tiled_global_rx(
    hdr_path: str | Path,
    tile_size: int = 512,
    wl_range_nm: tuple[float, float] = (472.4, 890.0),
    nodata: float = -9999.0,
    max_tiles: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream an entire AVIRIS-NG flight line in memory-mapped tiles."""
    from src.detectors import global_rx

    img = envi.open(str(hdr_path))
    wl = np.array([float(w) for w in img.metadata["wavelength"]], dtype=np.float32)
    band_idx = np.where((wl >= wl_range_nm[0]) & (wl <= wl_range_nm[1]))[0]

    lines, samples, _ = img.shape
    mm = img.open_memmap(interleave="bip")
    full_scores = np.zeros((lines, samples), dtype=np.float32)
    full_mask = np.zeros((lines, samples), dtype=bool)

    tiles_done = 0
    for r0 in range(0, lines, tile_size):
        r1 = min(r0 + tile_size, lines)
        for c0 in range(0, samples, tile_size):
            c1 = min(c0 + tile_size, samples)
            tile = np.asarray(mm[r0:r1, c0:c1, :][:, :, band_idx], dtype=np.float32)
            mask = np.all(np.isfinite(tile) & (tile > nodata), axis=-1)
            if mask.sum() < 100:
                continue
            full_scores[r0:r1, c0:c1] = global_rx(tile, valid_mask=mask)
            full_mask[r0:r1, c0:c1] = mask
            tiles_done += 1
            if max_tiles is not None and tiles_done >= max_tiles:
                return full_scores, full_mask

    return full_scores, full_mask