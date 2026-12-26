# VARNA `v3.0`

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![NumPy](https://img.shields.io/badge/NumPy-Spectral%20DSP-013243.svg)](https://numpy.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/varna/)
**V**NIR–SWIR **A**nomaly, **R**eflectance & **N**arrowband **A**nalysis

[![CI](https://github.com/human1sh/VARNA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/VARNA/actions/workflows/ci.yml)

**Real targets validated on 14 public US hyperspectral scenes (`13 ABU` + `HYDICE-urban`); Indian `AVIRIS-NG` terrain tested with synthetic camouflage-paint targets — invariant under 4× canopy shadow and accelerated by a GIL-free C++17 kernel.**

*Tactical Hyperspectral ISR* pipeline for blind anomaly search, leak-free known-target counter-camouflage, shadow-invariant dual-head detection, cross-sector CFAR false-alarm control, contested-bandwidth downlink optimization, and C++17 edge execution — evaluated across:
- **2 real NASA–ISRO 2018 AVIRIS-NG flight lines over India:**
  - **Sector A (`ang20180404t043418`):** Apr 04, 2018 — UTM 44N (`477.0–887.7 nm`, 83 VNIR bands, `512×512` interior tile, 100% valid)
  - **Sector B (`ang20180415t052246`):** Apr 15, 2018 — UTM 45N (`rotation=42°`, `477.0–887.7 nm`, 83 VNIR bands, `512×512` interior tile, 99.8% valid)
- **14 real human-annotated hyperspectral target benchmarks (`1,560` target pixels, zero synthetic labels):**
  - **13 AVIRIS `ABU` scenes** (`abu-airport-1..4`, `abu-beach-1..4`, `abu-urban-1..5`) — real aircraft, boats, vehicles & structures
  - **`HYDICE-urban`** (`80×100×175` bands) — real airborne urban vehicle targets

> **Unclassified Notice:** Built exclusively on public NASA–ISRO AVIRIS-NG, AVIRIS `ABU`, and `HYDICE` data. Real human-annotated targets come from US `ABU` and `HYDICE-urban` scenes; Indian `AVIRIS-NG` scenes use synthetic olive-matte camouflage-paint proxies for controlled shadow-attenuation ablation (`1.0×` → `0.25×`). No operational, restricted, or classified military spectral libraries are used.

---

## `v3.0` Full VNIR+SWIR Illumination-Invariant Sub-Pixel Unmixing (`AVIRIS-NG India`)

Extending `v2.0` beyond VNIR-only (`83` bands) binary detection, `v3.0` ingests the full **VNIR+SWIR (`400–2450 nm`)** spectrum of Indian `AVIRIS-NG` (with atmospheric water-vapor band masking) and jointly recovers **sub-pixel target fill fractions ($\mathbf{a}_i$)** and **per-pixel canopy/terrain shadow scaling ($\psi_i$)** via the **Extended Linear Mixing Model (ELMM)** ($\mathbf{y}_i = \psi_i \mathbf{M}\mathbf{a}_i + \mathbf{e}_i$, $\mathbf{a}_i \ge 0, \sum a_{ik}=1$) accelerated in `cpp/varna_kernel.cpp`.

### Deep Canopy Shadow (`ψ = 0.25×`) Sub-Pixel Recovery (`outputs/metrics_v3_unmixing.json`)
| True Fill Fraction (`α`) | Classical `FCLS` MAE | **`VARNA v3.0 ELMM` MAE** | **Error Reduction** | Recovered `ψ` MAE |
| :---: | :---: | :---: | :---: | :---: |
| `0.15` | `0.1500` | **`0.0241`** | **`83.95%`** | `0.0119` |
| `0.30` | `0.3000` | **`0.0345`** | **`88.50%`** | `0.0131` |
| `0.50` | `0.5000` | **`0.0927`** | **`81.45%`** | `0.0222` |

- **Full `512×512` VNIR+SWIR Tile Reconstruction:** `RMSE = 0.010681`, mean Spectral Angle Mapper `SAM = 2.8924°`.
- **C++17 `pybind11` Kernel (`512×512` ELMM):** `29.67 s` vs. `78.30 s` NumPy (**`2.64×` speedup**), max parity diff `3.68e-6` (`a`) and `3.43e-6` (`ψ`).
- **Visualization:** `outputs/fig17_vnir_swir_unmixing.png` (recovered illumination map $\hat{\psi}$, sub-pixel abundance map $\hat{a}_1$, and `FCLS` vs. `ELMM` shadow-attenuation curve).

---

## `v2.0` Real Ground-Truth Results (`14` Scenes, `1,560` Target Pixels)

### 1. Blind Anomaly Detection (0 Labels Used)
| Detector | Macro ROC-AUC (14 scenes) | Macro `Pd @ Pfa=1%` | Notable Peaks |
| :--- | :---: | :---: | :--- |
| **`Global RX` (Ledoit-Wolf)** | **`0.9633`** | `0.4539` *(range `0.014–1.000`)* | `0.998` (`abu-beach-3`, `abu-urban-2`); **worst `Pd@1% = 0.014` (`abu-airport-1`)** |
| **`Subspace LRX` (PCA-10)** | `0.9244` | **`0.5286`** | `0.998` (`abu-beach-3`), **`0.997` (`HYDICE-urban`)** |
| `PCA Reconstruction` | `0.9535` | `0.4199` | Consistent secondary baseline |

### 2. Leak-Free Known-Target Detection (50/50 Spatial Holdout)
Target signature is computed strictly from the spatial median of the **first half** of target pixels and evaluated exclusively on the **held-out second half** plus all background pixels (zero test leakage).

| Detector | Macro ROC-AUC (14 scenes) | Macro `Pd @ Pfa=1%` | Illumination Invariant? |
| :--- | :---: | :---: | :---: |
| **`CEM` (uncentered FIR)** | **`0.8814`** | **`0.6535`** | No (`−0.238` AUC at `0.25×` shadow) |
| **`DualHead` (`0.6·Norm-ACE + 0.4·CEM`)** | `0.8760` | `0.5832` | **Yes (`−0.0028` AUC at `0.25×` shadow)** |
| **`Norm-ACE` (unit-sphere L2)** | `0.8350` | `0.4033` | **Yes (exact `0.0000` drop)** |
| `SAM` (spectral angle) | `0.8296` | `0.4514` | Yes |
| `ACE` (raw mean-centered) | `0.8034` | `0.3825` | Collapses under dark shift |
| `OSP` (subspace projection) | `0.7428` | `0.3905` | Yes (exact `0.0000` drop) |

> **Honest Takeaway:** `Norm-ACE` beats raw `ACE` by **`+0.0316` macro AUC** (winning on `10/14` real scenes). On unshadowed real scenes `CEM` beats `DualHead` on **`11/14`** scenes (`+0.0054` macro AUC); `DualHead` only wins on `3/14` (`HYDICE-urban +0.065`, `abu-beach-4 +0.041`, `abu-urban-1 +0.008`). Use **`CEM`** when illumination is stable, **`DualHead`** as shadow-invariance insurance (`+0.2383` AUC under `0.25×` canopy shadow), and **blind `Global RX` / `Subspace LRX`** when no target spectrum is available.

### Per-Scene Comparison & Failure Cases (`outputs/metrics_v2_real.json`)
*Leakage audit:* In `scripts/eval_real_benchmarks.py` (lines 141–155), `target_sig` is the spatial median of the first half (`seed_coords`) of target pixels only, and `eval_mask` strictly excludes all `seed_coords` pixels from scoring.

| Scene | `N` px | Blind `GlobalRX` AUC / `Pd@1%` | Blind `SubspaceLRX` AUC / `Pd@1%` | Target `CEM` AUC / `Pd@1%` | Target `DualHead` AUC / `Pd@1%` | `DH − CEM` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `abu-airport-1` | 144 | `0.893` / **`0.014`** | `0.948` / `0.507` | `0.949` / `0.556` | `0.868` / **`0.069`** | **`−0.082`** |
| `abu-airport-2` | 87 | `0.934` / `0.264` | `0.860` / `0.195` | `0.971` / `0.727` | `0.959` / `0.636` | `−0.012` |
| `abu-airport-3` | 170 | `0.949` / `0.229` | `0.903` / `0.412` | `0.929` / `0.600` | `0.916` / `0.518` | `−0.012` |
| `abu-airport-4` | 60 | `0.969` / `0.367` | `0.886` / `0.250` | `0.976` / `0.667` | `0.975` / `0.767` | `−0.001` |
| `abu-beach-1` | 19 | `0.971` / `0.684` | `0.903` / `0.684` | **`0.608`** / `0.400` | **`0.606`** / `0.400` | `−0.002` |
| `abu-beach-2` | 202 | `0.916` / **`0.040`** | `0.858` / `0.515` | `0.975` / `0.693` | `0.970` / `0.752` | `−0.005` |
| `abu-beach-3` | 11 | `0.998` / `1.000` | `0.998` / `0.909` | `1.000` / `1.000` | `0.999` / `1.000` | `−0.001` |
| `abu-beach-4` | 68 | `0.964` / `0.544` | `0.906` / `0.691` | `0.627` / `0.382` | `0.667` / `0.324` | **`+0.041`** |
| `abu-urban-1` | 67 | `0.995` / `0.776` | `0.991` / `0.836` | `0.851` / `0.647` | `0.859` / `0.529` | **`+0.008`** |
| `abu-urban-2` | 155 | `0.998` / `0.948` | `0.866` / `0.284` | `0.752` / `0.308` | `0.697` / **`0.154`** | **`−0.054`** |
| `abu-urban-3` | 52 | `0.963` / **`0.058`** | `0.969` / `0.538` | `0.998` / `0.962` | `0.997` / `0.962` | `0.000` |
| `abu-urban-4` | 272 | `0.983` / `0.500` | `0.940` / `0.445` | `0.943` / `0.765` | `0.927` / `0.654` | `−0.015` |
| `abu-urban-5` | 232 | `0.968` / `0.263` | `0.916` / `0.181` | `0.965` / `0.716` | `0.961` / `0.672` | `−0.004` |
| `HYDICE-urban` | 21 | `0.986` / `0.667` | `0.997` / `0.952` | `0.798` / `0.727` | `0.863` / `0.727` | **`+0.065`** |

- **Key failure modes:** `GlobalRX` collapses at low FAR (`Pd@1% < 0.06`) on `abu-airport-1`, `abu-beach-2`, and `abu-urban-3` despite high macro AUC. `DualHead` drops sharply behind `CEM` on `abu-airport-1` (`Pd@1% 0.556 → 0.069`) and `abu-urban-2` (`0.308 → 0.154`) when `Norm-ACE` under-performs (`0.612` / `0.552`). Both target-aware methods fail on `abu-beach-1` (`0.606–0.608`, only `19` target pixels split spatially).
- **Unproven:** No real human-annotated Indian-terrain targets yet; streaming memory/latency budget and real-world shadow ground-truth remain open.

### 3. Shadow-Invariance Stress Test (`α = 0.20`, `1.0× → 0.5× → 0.25×`)
| Illumination | `ACE` | **`Norm-ACE`** | `CEM` | **`OSP`** | **`DualHead`** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Sunlit (`1.0×`) | `0.9977` | `0.9894` | `0.9900` | `0.9867` | **`0.9927`** |
| Canopy (`0.5×`) | `1.0000` | `0.9894` | `0.9093` | `0.9867` | **`0.9910`** |
| Deep Shadow (`0.25×`) | `1.0000` | **`0.9894`** | `0.7516` | **`0.9867`** | **`0.9899`** |

### 4. C++17 `pybind11` GIL-Free Kernel (Exact Parity vs NumPy)
| Tile Shape (`N × B`) | NumPy `einsum` (ms) | **C++17 `pybind11` (ms)** | **Speedup** | Max `\|Δ\|` |
| :---: | :---: | :---: | :---: | :---: |
| `10k × 45` | `66.44` | **`29.16`** | **`2.28×`** | `3.27e-13` |
| `50k × 45` | `261.02` | **`68.81`** | **`3.79×`** | `3.27e-13` |
| **`262,144 × 45` (full `512×512`)** | `1,183.41` | **`341.82`** | **`3.46×`** | `4.26e-13` |
| `50k × 83` | `668.57` | **`282.35`** | **`2.37×`** | **`0.0`** |

### 5. Band-Count Compression (`Pd@1%`) & Tile Latency / Peak RSS (`scripts/eval_edge_and_band_ablation.py` → `outputs/edge_and_band_ablation.json`)
Uniformly subsampled bands across all `14` real human-annotated scenes (`13 ABU` + `HYDICE-urban`):

| Band Fraction (Mean Bands) | Blind `Global RX` AUC / `Pd@1%` | Holdout `CEM` AUC / `Pd@1%` | Takeaway |
| :--- | :---: | :---: | :--- |
| `100%` (`190.3` bands) | `0.9633` / `0.4539` | `0.8814` / `0.6535` | Full spectrum |
| `50%` (`95.1` bands, `2× ↓`) | **`0.9637`** / `0.4556` | `0.9027` / **`0.6710`** | Better SNR/cov conditioning |
| `25%` (`47.6` bands, `4× ↓`) | `0.9626` / **`0.4597`** | `0.9017` / `0.6437` | `4×` downlink cut, minimal drop |
| `12.5%` (`24.1` bands, `8× ↓`) | `0.9594` / `0.4579` | **`0.9117`** / `0.6277` | `8×` downlink cut, `-0.026` `Pd@1%` |

*CPU-only Python/NumPy edge budget (`resource.getrusage`):*
- **`100×100×175` (`6.68 MB`):** `CEM p50=7.98 ms / p95=10.59 ms` · `Global RX p50=934.6 ms / p95=1,073.4 ms` · peak RSS `772.5 MB`.
- **`512×512×83` (`83.0 MB`, AVIRIS-NG shape):** `CEM p50=473.5 ms / p95=509.8 ms` · `Global RX p50=4,357.8 ms / p95=4,421.9 ms` · peak RSS `946.6 MB`.

### 6. Cross-Sensor & Degradation Transfer (`scripts/eval_cross_sensor_transfer.py` → `outputs/cross_sensor_transfer.json`)
Macro `ROC-AUC / Pd@Pfa=1%` across all `14` real human-annotated scenes under sensor mismatch:

| Regime | Blind `Global RX` | Holdout `CEM` | Holdout `DualHead` | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `native` | **`0.9633 / 0.4539`** | `0.8814 / 0.6535` | `0.8760 / 0.5825` | Baseline |
| `noise_0.02` *(lower SNR)* | `0.8571 / 0.3809` | `0.8956 / 0.5831` | **`0.9396`** `/ 0.5480` | `RX` collapses (`−0.106` AUC); `DualHead` stays robust |
| `noise_0.05` *(heavy noise)* | `0.8226 / 0.2845` | `0.8905 / 0.4935` | **`0.9169`** `/ 0.4536` | `RX` drops `−0.141` AUC; `DualHead` leads AUC |
| `spectral_bin_2x` | **`0.9646 / 0.4678`** | **`0.9014 / 0.6689`** | **`0.8862 / 0.5858`** | All 3 improve from better SNR/conditioning |
| `spatial_2x_blur` | `0.9435 / 0.3849` | `0.9204 / 0.5563` | `0.8978 / 0.4647` | `Pd@1%` drops sharply across all 3 despite high AUC |

---

## AVIRIS-NG India Sector Results (`v1.0` Retained)

### Cross-Sector CFAR False-Alarm Drift (`Sector A → Sector B`, Target `Pfa = 1.0%`)
| Method | Sector B Rate | Drift Factor |
| :--- | :---: | :---: |
| `raw_transfer` | `3.26%` | `3.26×` |
| `mad_z_transfer` | `3.11%` | `3.11×` |
| **`per_scene_evt`** | **`0.88%`** | **`0.88×`** |

### Contested-Bandwidth Downlink (`BAND-DROP`: `83 → 45 / 25 / 10` VNIR Bands)
| Budget (Bands) | Strategy | Spearman ρ (Sector A) | Spearman ρ (Sector B) | Drift @ `Pfa = 1%` |
| :---: | :--- | :---: | :---: | :---: |
| **83** | Full | `1.000` | `1.000` | `3.26×` |
| **45** | Uniform | `0.845` | **`0.912`** | **`2.69×`** |
| **45** | PCA-Loadings | **`0.858`** | `0.902` | `3.37×` |
| **25** | Uniform | `0.709` | **`0.835`** | **`2.37×`** |
| **10** | Uniform | `0.505` | `0.725` | **`2.00×`** |

---

## Reproducibility & CI
```bash
# Build C++17 pybind11 kernel
cmake -B cpp/build -S cpp && cmake --build cpp/build -j4 && cp cpp/build/varna_kernel*.so cpp/

# Lint & test (exact parity + shadow invariance)
ruff check . && pytest -v

# Re-run 14-scene real benchmark & figures 14–16
python3 scripts/eval_real_benchmarks.py

# Re-run v3.0 full VNIR+SWIR ELMM unmixing benchmark & figure 17
python3 scripts/eval_unmixing_v3.py

# Re-run AVIRIS-NG India pipeline
python3 main.py --config configs/config.yaml
```
A `Dockerfile` and GitHub Actions workflow (`.github/workflows/ci.yml`) reproduce the C++17 build, `ruff`, and full `pytest` suite automatically.

---

## What a Hiring Team Can Reuse Tomorrow
- **Native Kernel:** `cpp/` GIL-free `pybind11` spectral kernel (`2.28–3.79×`, exact parity `0.0–4.26e-13`).
- **Verified Benchmarks:** `outputs/metrics_v2_real.json` (`14` real scenes), `outputs/edge_and_band_ablation.json` (`8×` band cut + latency/peak RSS), and `outputs/cross_sensor_transfer.json` (noise/spectral/spatial degradation).
- **Plug-and-Play Validation:** `scripts/eval_indian_aviris_targets.py` (drop in annotated Indian `AVIRIS-NG` targets; supports `--synthetic-demo --seed 7`).
