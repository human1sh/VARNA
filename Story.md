# D2_VARNA — Project Story

## 1. Our Motivation & Story (Why We Were Curious)

Every project in our portfolio returns to one core thesis: **recovering physical information from complex satellite & sensor measurements.** `VARNA` (**V**NIR–SWIR **A**nomaly, **R**eflectance & **N**arrowband **A**nalysis) started from curiosity about hyperspectral imaging—what separates real material physics from illumination and clutter when hundreds of narrow bands replace RGB.

Early on, we challenged our own framing: *is VARNA better suited for civilian monitoring, or can it be genuinely Defence-purposed?* That pivot forced sharp focus. We committed `D2_VARNA` strictly to **tactical hyperspectral ISR**: catching sub-pixel painted targets hidden in Indian terrain at `1%` false alarms, under canopy shadow, and on half the downlink—using unclassified NASA–ISRO `AVIRIS-NG` India scenes (`Sector A` `ang20180404t043418`, `Sector B` `ang20180415t052246`) and `14` human-annotated US benchmarks (`13 ABU` + `HYDICE-urban`, `1,560` target pixels).

---

## 2. Formulating & Creating D2_VARNA

We evolved `VARNA` across three physical iterations:

- **`v1.0` (Cross-Sector CFAR & Contested Downlink):** Transferring from `Sector A` (UTM 44N) to rotated `Sector B` (UTM 45N, `42°`) spiked raw false-alarm drift to `3.26×` (`3.26%` vs. `1.0%` target `Pfa`). We added per-scene Extreme Value Theory (`per_scene_evt`) calibration and `BAND-DROP` compression (`83 → 45 / 25 / 10` VNIR bands).
- **`v2.0` (Leak-Free Benchmarks, Shadow Stress & C++17 Kernel):** To avoid synthetic optimism, we tested blind (`Global RX`, `Subspace LRX`) and leak-free `50/50` holdout target detectors (`CEM`, `Norm-ACE`, `DualHead`) on the `14` real scenes, stress-tested `0.25×` canopy shadow (`α = 0.20`), ran cross-sensor degradation tests, and built a GIL-free C++17 `pybind11` kernel (`cpp/varna_kernel.cpp`).
- **`v3.0` (Full VNIR+SWIR Physical Unmixing):** Binary detection discards *how much* target fills a pixel and *why* it appears dark. In `v3.0`, we moved from `83` VNIR bands (`477.0–887.7 nm`) to full `400–2450 nm` VNIR+SWIR (`~330–350` bands after masking `1340–1450 nm` and `1790–1960 nm` water-vapor absorption) via the **Extended Linear Mixing Model (ELMM)**, $\mathbf{y}_i = \psi_i \mathbf{M}\mathbf{a}_i + \mathbf{e}_i$ ($\mathbf{a}_i \ge \mathbf{0}$, $\mathbf{1}^\top \mathbf{a}_i = 1$), jointly recovering sub-pixel fill fractions $\mathbf{a}_i$ and shadow scaling $\psi_i$ with Duchi simplex projection.

---

## 3. Results & Conclusions

- **Real Ground-Truth & Failure Honesty (`v2.0`):** On the `14` real scenes, `Global RX` hit `0.9633` macro ROC-AUC (`0.4539` `Pd@1%`) but collapsed at low FAR on `abu-airport-1` (`0.014`) and `abu-beach-2` (`0.040`). In `50/50` holdout, `CEM` led unshadowed scenes (`0.8814` AUC, `0.6535` `Pd@1%`) but fell `−0.238` AUC at `0.25×` shadow (`0.7516`), while `DualHead` (`0.6·Norm-ACE + 0.4·CEM`) stayed invariant (`0.9927 → 0.9899`) and beat `Global RX` under `noise_0.05` (`0.9169` vs. `0.8226`). Halving bands (`2×` downlink cut) lifted `CEM` to `0.9027` AUC (`0.6710` `Pd@1%`), and an `8×` cut kept `0.9117` AUC.
- **Cross-Sector Calibration (`v1.0`):** `per_scene_evt` cut `Sector A → B` false alarms from `3.26%` to `0.88%` (`0.88×` drift).
- **Sub-Pixel Shadow Recovery (`v3.0`):** Under `0.25×` shadow on Indian `AVIRIS-NG` terrain (synthetic olive-matte camouflage proxies), `ELMM` cut target abundance `MAE` vs. `FCLS` by `83.95%` (`α=0.15`), `88.50%` (`α=0.30`), and `81.45%` (`α=0.50`), recovering $\psi$ within `0.0119–0.0222` `MAE` (`512×512` `RMSE = 0.010681`, `SAM = 2.8924°`).
- **C++17 Acceleration:** Our `pybind11` kernel delivered `2.28–3.79×` detection speedup (`|Δ| ≤ 4.26e-13`) and `2.64×` `512×512` `ELMM` speedup (`29.67 s` vs. `78.30 s`, `|Δ| ≤ 3.68e-6`).
- **Open Gap:** Public human-annotated Indian-terrain tactical targets do not yet exist; validating beyond synthetic paint proxies remains open.

---

## 4. How This Fits Us & Indian Spacetech Startups

`D2_VARNA` directly embodies our core thesis—**recovering physical information from complex satellite & sensor measurements**—by inverting reflectance, water-vapor masks, illumination scaling ($\psi_i$), and simplex abundances ($\mathbf{a}_i$) with deterministic C++17 parity.

In India's spacetech and defence ecosystem, `VARNA` aligns directly with:
- **Pixxel (#1 match):** Mirrors Pixxel's VNIR–SWIR hyperspectral stack—unmixing, cross-scene radiometric calibration, and downlink band budgets.
- **Tonbo Imaging:** Fits Tonbo's tactical EO/IR and hyperspectral ISR mission—`1%` FAR counter-camouflage, shadow invariance, and edge C++17 execution.
- **DRDO Dare to Dream & iDEX Open Challenge:** Addresses sovereign tactical ISR—sub-pixel target recovery over Indian terrain under contested downlinks without foreign stacks.
