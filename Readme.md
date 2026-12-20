# VARNA
**V**NIR **A**nomaly, **R**eflectance & **N**arrowband **A**nalysis

**Catching sub-pixel painted targets hidden in real Indian terrain—at 1% false alarms, under canopy shadow, and on half the downlink.**

*Tactical Hyperspectral ISR* pipeline for sub-pixel counter-camouflage target detection, blind anomaly search, cross-sector CFAR false-alarm control, and contested-bandwidth downlink optimization — evaluated on two real **NASA–ISRO 2018 AVIRIS-NG** flight lines over India:
- **Sector A (`ang20180404t043418`):** Apr 04, 2018 — UTM 44N (`477.0–887.7 nm`, 83 VNIR bands, `512×512` interior tile, 100% valid)
- **Sector B (`ang20180415t052246`):** Apr 15, 2018 — UTM 45N (`rotation=42°`, `477.0–887.7 nm`, 83 VNIR bands, `512×512` interior tile, 99.8% valid)

> **Unclassified Notice:** Built exclusively on public NASA–ISRO AVIRIS-NG airborne data. Sub-pixel targets and olive-matte camouflage-paint proxies are synthetic linear mixtures implanted onto real terrain backgrounds. No operational, restricted, or classified military spectral libraries are used.

## Defence Mission Results

### 1. Counter-Camouflage Sub-Pixel Target Detection (`Sector A`, Real Terrain + Synthetic Proxy)
Compares blind anomaly detection (`Global RX`) against known-signature tactical matched filters (`CEM` and `ACE`) across sunlit (`1.0×`) and shadowed/under-canopy (`0.5×`) attenuation at low false-alarm rate (`Pd @ Pfa = 1%`):

| Condition | Mixing α | Global RX AUC | CEM AUC (`Pd@1%`) | ACE AUC (`Pd@1%`) |
| :--- | :---: | :---: | :---: | :---: |
| Sunlit (`1.0×`) | `0.10` | `0.6372` | `0.9459` (`0.150`) | **`0.9958`** (`0.967`) |
| Sunlit (`1.0×`) | `0.20` | `0.9430` | `0.9985` (`0.933`) | **`1.0000`** (`1.000`) |
| Sunlit (`1.0×`) | `0.35` | `0.9938` | `1.0000` (`1.000`) | **`1.0000`** (`1.000`) |
| Shadow / Canopy (`0.5×`) | `0.10` | `0.5260` | `0.8650` (`0.000`) | **`0.9372`** (`0.033`) |
| Shadow / Canopy (`0.5×`) | `0.20` | `0.3569` | **`0.9660`** (`0.050`) | `0.2899` (`0.000`) |
| Shadow / Canopy (`0.5×`) | `0.35` | `0.4291` | **`0.9997`** (`1.000`) | `0.9836` (`0.367`) |

> **Operational Takeaway:** At 10% sub-pixel fill in sunlit clutter, **ACE** lifts detection probability at `Pfa = 1%` from `0.150` (`CEM`) to **`0.967`**. Under `0.5×` shadow scaling, mean-centered **ACE** can dip when darkened target pixels rotate orthogonal to `t − μ` (e.g. `α = 0.20`), showing why tactical ATR pipelines pair **ACE** and uncentered **CEM** rather than relying on a single detector.

### 2. Blind Sub-Pixel Anomaly Detection (Unknown Target, `Sector A`)
| Mixing α | Global RX AUC | Subspace LRX AUC | Recon Err AUC |
| :---: | :---: | :---: | :---: |
| `0.05` | `0.4180` | **`0.5858`** | `0.4321` |
| `0.10` | `0.3317` | **`0.7169`** | `0.3445` |
| `0.20` | `0.2153` | **`0.8496`** | `0.2154` |
| `0.35` | `0.1688` | **`0.9286`** | `0.1317` |

### 3. Cross-Sector CFAR False-Alarm Drift (`Sector A → Sector B`, Target `Pfa = 1.0%`)
| Method | Sector B Rate | Drift Factor |
| :--- | :---: | :---: |
| `raw_transfer` | `3.26%` | `3.26×` |
| `mad_z_transfer` | `3.11%` | `3.11×` |
| **`per_scene_evt`** | **`0.88%`** | **`0.88×`** |

> **Why naive dual-window Local RX drifted harder:** With `outer_radius=5` and `inner_radius=2`, the annulus provides only `96` background pixels to invert an `83×83` covariance matrix (`N ≈ b`), inflating cross-sector variance. `Subspace LRX` (PCA projection) fixes the rank issue, and `per_scene_evt` tail calibration brings cross-sector false alarms back under budget.

### 4. Contested-Bandwidth Downlink (`BAND-DROP`: `83 → 45 / 25 / 10` VNIR Bands)
| Budget (Bands) | Strategy | Spearman ρ (Sector A) | Spearman ρ (Sector B) | Drift @ `Pfa = 1%` |
| :---: | :--- | :---: | :---: | :---: |
| **83** | Full | `1.000` | `1.000` | `3.26×` |
| **45** | Uniform | `0.845` | **`0.912`** | **`2.69×`** |
| **45** | PCA-Loadings | **`0.858`** | `0.902` | `3.37×` |
| **25** | Uniform | `0.709` | **`0.835`** | **`2.37×`** |
| **25** | PCA-Loadings | **`0.716`** | `0.809` | `3.27×` |
| **10** | Uniform | `0.505` | `0.725` | **`2.00×`** |
| **10** | PCA-Loadings | **`0.544`** | **`0.739`** | `2.69×` |

> **Takeaway:** Cutting `83 → 45` bands retains **`0.845–0.912`** Spearman rank correlation with the full-spectrum detector. **Uniform** sampling consistently produces lower cross-sector false-alarm drift than Sector A-fitted **PCA-Loadings** across every tested budget.

### 5. Onboard Latency Profile (`512×512` Tile, CPU)
| Configuration | Latency (ms) | Throughput (MP/s) |
| :--- | :---: | :---: |
| `GlobalRX_Full` (`83` bands) | `4105.45` | `0.064` |
| **`GlobalRX_45Band`** (`45` bands) | **`1420.10`** | **`0.185`** |
| **`ACE_45Band`** (`45` bands) | **`1505.35`** | **`0.174`** |

## Quick Start
```bash
ruff check . && pytest -v
python3 main.py --config configs/config.yaml
python3 main.py --config configs/config.yaml --skip-plots
```
