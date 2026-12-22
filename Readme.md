# VARNA `v2.0`
**V**NIR **A**nomaly, **R**eflectance & **N**arrowband **A**nalysis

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

## `v2.0` Real Ground-Truth Results (`14` Scenes, `1,560` Target Pixels)

### 1. Blind Anomaly Detection (0 Labels Used)
| Detector | Macro ROC-AUC (14 scenes) | Macro `Pd @ Pfa=1%` | Notable Peaks |
| :--- | :---: | :---: | :--- |
| **`Global RX` (Ledoit-Wolf)** | **`0.9633`** | `0.4539` | `0.998` (`abu-beach-3`, `abu-urban-2`), `0.995` (`abu-urban-1`) |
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

> **Honest Takeaway:** `Norm-ACE` beats raw `ACE` by **`+0.0316` macro AUC** (winning on `10/14` real scenes). On unshadowed real scenes `CEM` leads `DualHead` slightly (`+0.0054` AUC), while under deep `0.25×` canopy shadow `DualHead` outperforms `CEM` by **`+0.2383` AUC**.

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

# Re-run AVIRIS-NG India pipeline
python3 main.py --config configs/config.yaml
```
A `Dockerfile` and GitHub Actions workflow (`.github/workflows/ci.yml`) reproduce the C++17 build, `ruff`, and full `pytest` suite automatically.
