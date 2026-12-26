# Project Specification: VARNA v3.0 — Full VNIR+SWIR Illumination-Invariant Sub-Pixel Unmixing & Tactical ISR

## 1. Objective & Scope
- **Goal**: Expand `VARNA v2.0` from VNIR-only (`477–888 nm`) binary detection into a **full VNIR+SWIR (`380–2510 nm`) physical-information-recovery engine** on sovereign **ISRO–NASA AVIRIS-NG India** flight lines that jointly recovers **sub-pixel material/target fill fractions ($\mathbf{a}_i$)** and **per-pixel canopy/topographic illumination scaling ($\psi_i$)** via the **Extended Linear Mixing Model (ELMM)**, accelerated by the existing GIL-free **C++17 `pybind11` kernel**.
- **Success Criteria**:
  1. **Full VNIR+SWIR Ingestion (Zero New Foreign Dependencies)**: Load full `380–2510 nm` reflectance cubes from the local Indian AVIRIS-NG scenes (`ang20180404t043418`, `ang20180415t052246`) with automated atmospheric water-vapor band masking (`1340–1450 nm`, `1790–1960 nm`, and edge bands `<400 nm` / `>2450 nm`).
  2. **Illumination-Invariant Sub-Pixel Recovery (`ELMM` vs. Classical `FCLS`)**:
     - Under controlled sub-pixel mixing (`α ∈ {0.15, 0.30, 0.50}`) and canopy shadow attenuation (`ψ ∈ {1.0, 0.5, 0.25}`), **ELMM** must reduce target abundance `MAE` by **`>= 50%`** vs. classical `FCLS` at `ψ = 0.25×` shadow while recovering $\psi_i$ within `MAE <= 0.05`.
     - Strict simplex constraints enforced: $a_{ik} \ge 0$ and $\sum_{k=1}^{P} a_{ik} = 1$ (max violation `< 1e-6`).
  3. **C++17 Kernel Acceleration & Exact Parity**: Add a GIL-free C++17 batched `FCLS` / `ELMM` solver to `cpp/varna_kernel.cpp` achieving **`>= 3×` speedup** over NumPy/SciPy on a `512×512` tile with max absolute abundance difference `<= 1e-5`.
  4. **Zero Regression on `v2.0`**: All existing `v2.0` detection, shadow-invariance, C++17 parity, and CI tests (`ruff check . && pytest -v`) remain 100% green.
- **Non-Goals**:
  - No HySIS dependency (archival/unavailable) and no foreign commercial/methane-specific pipelines.
  - No deep-learning black-box unmixing that violates physical simplex/radiometric constraints.
  - No classified military spectral libraries (unclassified public AVIRIS-NG + synthetic camouflage-paint proxies only).

## 2. Architecture & Data Flow
- **Inputs / Data**:
  - **ISRO–NASA AVIRIS-NG India (`data/ang20180404t043418_rfl_v2s1/`, `data/ang20180415t052246_rfl_v2s1/`)**: `512×512×B` (`B ≈ 330–350` valid VNIR+SWIR bands after water-vapor masking), float32 reflectance with `nodata = -9999.0`.
  - **Endmember Extraction**: Unsupervised geometric endmember extraction (**N-FINDR / VCA** with `P` background endmembers, default `P = 4–6`) + optional known target/camouflage endmember $\mathbf{m}_{\text{tgt}} \in \mathbb{R}^B$.
  - **Existing `v2.0` Real Benchmarks (`data/external/`)**: Retained untouched for regression testing.
- **Core Logic / Equations**:
  1. **Classical Linear Mixing Model (FCLS Baseline)**:
     $$\mathbf{y}_i = \mathbf{M}\mathbf{a}_i + \mathbf{e}_i, \quad \mathbf{a}_i \ge \mathbf{0}, \quad \mathbf{1}^\top \mathbf{a}_i = 1$$
     where $\mathbf{y}_i \in \mathbb{R}^B$ is pixel $i$'s reflectance spectrum and $\mathbf{M} \in \mathbb{R}^{B \times P}$ is the endmember matrix. Fails under shadow because $\psi_i \mathbf{M}\mathbf{a}_i$ violates sum-to-one scaling.
  2. **Extended Linear Mixing Model (ELMM — Illumination-Invariant)**:
     $$\mathbf{y}_i = \psi_i \mathbf{M}\mathbf{a}_i + \mathbf{e}_i, \quad \psi_i > 0, \quad \mathbf{a}_i \ge \mathbf{0}, \quad \mathbf{1}^\top \mathbf{a}_i = 1$$
     Solved via deterministic alternating minimization (or projected-gradient / ADMM with Duchi simplex projection):
     - **Abundance update** (given $\psi_i$):
       $$\mathbf{a}_i^{(t+1)} = \Pi_{\Delta}\!\left(\mathbf{a}_i^{(t)} - \eta \mathbf{M}^\top (\psi_i \mathbf{M}\mathbf{a}_i^{(t)} - \mathbf{y}_i)\right)$$
     - **Illumination scaling update** (closed-form given $\mathbf{a}_i$, with $\mathbf{s}_i = \mathbf{M}\mathbf{a}_i$):
       $$\psi_i^{(t+1)} = \max\!\left(\psi_{\min},\; \frac{\mathbf{s}_i^\top \mathbf{y}_i}{\mathbf{s}_i^\top \mathbf{s}_i + \epsilon}\right)$$
  3. **Physical Verification Metrics**:
     - Abundance `MAE` / `RMSE` vs. ground-truth fill fraction $\alpha$ across `ψ ∈ {1.0, 0.5, 0.25}`.
     - Illumination recovery `MAE` ($|\hat{\psi}_i - \psi_i|$).
     - Spectral Reconstruction `RMSE` and Spectral Angle Mapper (`SAM`, degrees) between $\mathbf{y}_i$ and $\hat{\psi}_i \mathbf{M}\hat{\mathbf{a}}_i$.
     - Edge throughput (`ms/tile`) and peak RSS (`MB`) comparing Python vs. C++17 `pybind11`.
- **Outputs**:
  - `outputs/metrics_v3_unmixing.json`: Quantitative `FCLS` vs. `ELMM` ablation across `α` and `ψ`, plus C++17 vs. NumPy timing & parity.
  - `outputs/fig17_vnir_swir_unmixing.png`: Side-by-side abundance maps ($\hat{a}_{\text{tgt}}$), recovered illumination map ($\hat{\psi}$), and shadow-attenuation `MAE` curve (`FCLS` vs. `ELMM`).

## 3. File Map & Verification
- `configs/config.yaml`: Add `aviris_swir` section (`wl_min_nm: 400.0`, `wl_max_nm: 2450.0`, water-vapor mask intervals, `elmm` solver hyperparameters).
- `src/data_loader.py`: Extend band filtering to support full VNIR+SWIR with configurable water-vapor exclusion windows while keeping `v2.0` VNIR defaults backward-compatible.
- `src/unmixing.py`: Implement `extract_endmembers_vca`, `solve_fcls_numpy`, `solve_elmm_numpy`, and C++17 dispatch wrapper (`solve_elmm`) with reconstruction `RMSE`/`SAM` metrics.
- `cpp/varna_kernel.cpp`: Add GIL-free C++17 `solve_elmm_batch` and `solve_fcls_batch` (with Duchi simplex projection) exposed via `pybind11`.
- `scripts/eval_unmixing_v3.py`: Reproducible CLI script running full VNIR+SWIR Indian AVIRIS-NG unmixing, shadow-invariance ablation (`1.0× → 0.5× → 0.25×`), C++17 benchmark, and figure/JSON generation.
- `tests/test_unmixing_v3.py`: Unit tests for simplex constraints, exact `ψ` recovery under `0.25×` shadow, `ELMM` vs. `FCLS` advantage, and C++17 vs. NumPy numerical parity (`<= 1e-5`).
- **Verification**:
  ```bash
  cmake -B cpp/build -S cpp && cmake --build cpp/build -j4 && cp cpp/build/varna_kernel*.so cpp/
  ruff check . && pytest -v
  python3 scripts/eval_unmixing_v3.py
  ```
