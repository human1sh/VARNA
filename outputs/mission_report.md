# VARNA — Tactical Hyperspectral ISR Evaluation Brief

> **Unclassified Notice:** Evaluated on public NASA–ISRO AVIRIS-NG flight lines over India. Sub-pixel targets and camouflage-paint proxies are synthetic linear mixtures on real background terrain; no operational or classified signatures are used.

## 1. Operational Flight Lines (VNIR Window)
- **Sector A (Calibration):** `ang20180404t043418` — `[512, 512, 83]`
- **Sector B (Cross-Sector Transfer):** `ang20180415t052246` — `[512, 512, 83]`
- **Spectral Window:** `477.0–887.7 nm`

## 2. Counter-Camouflage Sub-Pixel Target Detection (Sector A, Real Terrain + Synthetic Proxy)
| Condition | Mixing $\alpha$ | Global RX AUC | CEM AUC (`Pd@1%`) | ACE AUC (`Pd@1%`) |
| :--- | :---: | :---: | :---: | :---: |
| Sunlit (1.0×) | `0.10` | `0.6372` | `0.9459` (`0.150`) | **`0.9958`** (`0.967`) |
| Sunlit (1.0×) | `0.20` | `0.9430` | `0.9985` (`0.933`) | **`1.0000`** (`1.000`) |
| Sunlit (1.0×) | `0.35` | `0.9938` | `1.0000` (`1.000`) | **`1.0000`** (`1.000`) |
| Shadow / Canopy (0.5×) | `0.10` | `0.5260` | `0.8650` (`0.000`) | **`0.9372`** (`0.033`) |
| Shadow / Canopy (0.5×) | `0.20` | `0.3569` | `0.9660` (`0.050`) | **`0.2899`** (`0.000`) |
| Shadow / Canopy (0.5×) | `0.35` | `0.4291` | `0.9997` (`1.000`) | **`0.9836`** (`0.367`) |

## 3. Blind Sub-Pixel Anomaly Detection (Unknown Target, Sector A)
| Mixing $\alpha$ | Global RX AUC | Subspace LRX AUC | Recon Err AUC |
| :---: | :---: | :---: | :---: |
| `0.05` | `0.4180` | `0.5858` | `0.4321` |
| `0.10` | `0.3317` | `0.7169` | `0.3445` |
| `0.20` | `0.2153` | `0.8496` | `0.2154` |
| `0.35` | `0.1688` | `0.9286` | `0.1317` |

## 4. Cross-Sector CFAR False-Alarm Drift Mitigation (Target $P_{fa}=1.0\%$)
| Method | Sector B Rate | Drift Factor |
| :--- | :---: | :---: |
| `raw_transfer` | `3.26%` | **`3.26×`** |
| `mad_z_transfer` | `3.11%` | **`3.11×`** |
| `per_scene_evt` | `0.88%` | **`0.88×`** |

## 5. Contested-Bandwidth Onboard Latency (512×512 Tile, CPU)
| Configuration | Latency (ms) | Throughput (MP/s) |
| :--- | :---: | :---: |
| GlobalRX_Full (83 bands) | `4105.45` | `0.064` |
| GlobalRX_45Band (45 bands) | `1420.10` | `0.185` |
| ACE_45Band (45 bands) | `1505.35` | `0.174` |
