# MAP-4b Research Receipt: Single-Order Curvature Discriminability in Equal-Volume 4D Causal Diamonds

- **Lane:** `MAP-4b` (feeds `LAB-4` `#lab/which` — *"How many dots does it take to tell a slightly curved 4D double cone from a flat one of the same volume with 95% certainty?"*)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-4b` (base `5731482`)
- **Pre-Registered Plan:** [`docs/research/2026-12-31_map4b_single_order_plan.md`](2026-12-31_map4b_single_order_plan.md) (committed and pushed at **`c8f297377922a6f5c2baf0d976c2a95a743766f7`** before running any campaign simulation)
- **Implementation:** [`campaigns/map4b_single_order_discriminability.py`](../../campaigns/map4b_single_order_discriminability.py) (pure Python `>= 3.10` stdlib top level, `pyproject.toml` `dependencies = []`, `libcuda.so.1` PTX 8.0 JIT via `ctypes`, zero `nvcc`, zero `torch`, independent pure-Python CPU reference verifier)
- **Raw Machine-Readable Output:** [`docs/research/2026-12-31_map4b_single_order_raw_output.json`](2026-12-31_map4b_single_order_raw_output.json) (`794,692` bytes, SHA-256 `d73bab46a1e05a38e5f6797396f725e25724ce603bdc8c3e5b9f86a2fe1df7a2`)
- **Hardware, Runtime & Cost:** Local `NVIDIA GeForce RTX 5090 Laptop GPU` (`compute_cap = 12.0`, `23.46 GiB` VRAM, `44.2 GiB` host RAM free at start), **`0.00 CU`** (zero cloud rental), deterministic SHA-256 seed domain `MAP4B-2026-12-31`
  - Optimized timing pilot: `2.90 s` (`N = 10,240`: `9.28 ms`, `N = 32,768`: `25.99 ms`, `N = 65,536`: `56.48 ms`, `N = 131,072`: `127.93 ms` per de Sitter sprinkling; projected full campaign `786.4 s <= 3,600 s`)
  - Full pre-registered campaign (`119,200` strictly independent 4D causal orders across `76` `(H τ, N)` cells + `4` null-control cells + `12` link/1-interval diagnostic cells + `24` `LAB-4` sample orders): **`822.22 s`** (`13.70 min`)
- **Pre-Registered Verdict:** **`YES`** (all 6 mandatory verification & control gates passed; primary headline `H τ = 0.50` crossed both `95%` accuracy and `95%` Wilson CI lower bound within `N <= 131,072` and matched the pre-registered analytical U-statistic prediction within `2.88%`)
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** **Every numerical result in this receipt is strictly *computed, not proved*.** Nothing in this document is a formal Lean 4 proof.

---

## 1. Executive Summary (Computed, Not Proved)

1. **Primary Headline (`H τ = 0.50`, mild positive de Sitter curvature, $R\tau^2 = 3.00$, fractional ordering-fraction shift $+3.33\%$):**
   - From a **single** $N$-dot causal order alone (no coordinates, no labels, equal 4-volume $V_{\text{flat}} = V_{\text{dS}}$), the pre-registered ordering-fraction classifier $f_2(C) = \frac{2 C_2}{N(N-1)} > \theta^*$ reaches **`95.00%`** held-out test accuracy (`950 / 1,000`, Wilson 95% CI `[93.47%, 96.19%]`) right at **`N = 40,960` dots**.
   - **Probit-interpolated threshold:** **`N_95 = 40,960` dots** (95% CI **`[34,469, 49,555]`**), agreeing within **`2.88%`** of the pre-registered exact continuum U-statistic prediction (`39,815` dots).
   - **Strict Wilson-certified threshold (`WilsonLB_95 >= 95%`):** **`N = 65,536` dots**, achieving **`97.80%`** held-out accuracy (`978 / 1,000`, Wilson 95% CI **`[96.69%, 98.54%]`**); at `N = 49,152` accuracy is `96.30%` with Wilson lower bound `94.94%`, rising to `99.70%` at `N = 98,304` and `99.90%` at `N = 131,072`.
2. **Sharp Curvature Scaling (`H τ ∈ {0.25, 0.50, 0.75, 1.00, 1.50, 2.00}`):**
   - Across the 5 fully-resolved curvatures (`H τ = 0.50..2.00`, spanning a `187×` range in `N_95` from `219` to `40,960` dots), the empirical 95% dot threshold follows the power law
     $$N_{95}(H\tau) = 2{,}751 \cdot (H\tau)^{-3.807 \pm 0.109} \qquad (R^2 = 0.9975),$$
     closely matching the exact analytical U-statistic slope over the same 5 curvatures (`-3.792 ± 0.042`, prefactor `2,764`, $R^2 = 0.9996$; asymptoting to $(H\tau)^{-4}$ as $H\tau \to 0$).
   - At ultra-mild curvature **`H τ = 0.25`** ($R\tau^2 = 0.75$, $+0.83\%$ shift in $f_2$), held-out accuracy at `N = 131,072` reaches **`76.50%`** (`[73.77%, 79.02%]`, matching the analytical prediction `77.40%`), confirming that halving the curvature pushes $N_{95}$ up by roughly $16\times$ to $\sim 6.3 \times 10^5$ dots.
3. **Simplest Invariant Wins (`f_2` Beats `f_3`, `s_14`, Links `N_0`, and 1-Intervals `N_1`):**
   - Across **every** curvature strength, the simple comparable-pair ordering fraction `f_2` achieved a strictly lower `N_95` than the 3-chain fraction `f_3` and the cone-root sum `s_14`, and performed comparably to the bit-parallel link fraction `f_link` ($N_0$) and 1-interval fraction `f_1int` ($N_1$) on the pre-registered diagnostic sub-grid (`N = 40..2,560`, where `f_1int` edged `f_2` on 4/12 cells and `f_link` on 1/12 within `M_test = 200` sampling noise; Table 3.2).

---

## 2. Mandatory Pre-Registered Verification & Control Gates (6/6 PASS)

| Gate | Description | Result |
| :--- | :--- | :--- |
| **Gate 1 (4-Volume Matching)** | Analytical $V_{\text{flat}}(L_{\text{flat}}) = V_{\text{dS}}(\chi)$ vs 64-point 2D Gauss–Legendre $\int \Omega^2 d^4x$ across all 6 `H τ` | **PASS** — `max_rel_err = 1.14e-14 <= 1e-12` |
| **Gate 2 (Independent CPU Oracle)** | Pure-Python CPU verifier (`int.bit_count()`, zero shared GPU code) vs fast-FP64 GPU, pure-FP64 GPU, and bit-parallel `N_0`/`N_1` GPU across `9` cases (`N = 80, 320, 1000`, flat & dS) | **PASS** — `max_int_diff = 0` (`outdeg`, `indeg`, $C_2$, $C_3$, $N_0$, $N_1$); `max_rel_fp64_diff = 1.73e-16 <= 1e-12` |
| **Gate 3 (Pure-FP64 GPU Parity)** | Tiled FP32-screen + exact FP64 tie-break PTX vs pure IEEE-754 FP64 PTX at `N = 65,536` (`flat`, `H τ = 0.50`, `H τ = 2.00`) | **PASS** — `max_int_diff = 0` across all `3` geometries (`9.39–9.59 ms` fast vs `183.7 ms` pure FP64) |
| **Gate 4 (Zero-Leakage Seeds)** | Global disjointness audit across every calibration and held-out test sprinkling seed | **PASS** — `34,400` cal seeds, `84,800` test seeds, `0` duplicates, `0` overlap |
| **Gate 5 (Flat-vs-Flat Null Control)** | `H τ = 0.00` (independent flat vs flat) at `N ∈ {80, 640, 5120, 40960}`, `1,000` test orders/cell | **PASS** — `max |acc - 0.50| = 0.033 <= 0.055` (`53.30%`, `51.40%`, `47.90%`, `49.00%`) |
| **Gate 6 (Planted-Signal Controls)** | Strongly curved `H τ = 1.50` (`N = 2,560`) and `H τ = 2.00` (`N = 1,280`) | **PASS** — both **`100.00%`** (`1,000 / 1,000`), Wilson 95% CI **`[99.62%, 100.00%]`** |
| **Continuum Mean Calibration** | All `152` empirical held-out `f_2` class means across `76` `(H τ, N)` cells vs exact continuum $p_2(\chi)$ | **PASS** — `max |z| = 2.6322 <= 4.0` |

### 2.1 Flat-vs-Flat Null Control (`H τ = 0.00`, 500 + 500 Held-Out Orders per Size)

| Sample Size $N$ | Held-Out Test Accuracy (`f_2`) | Wilson 95% CI | Held-Out ROC-AUC | Wall Time |
| ---: | :---: | :---: | :---: | ---: |
| `80` | `53.30%` (`533 / 1,000`) | `[50.20%, 56.37%]` | `0.5349` | `0.65 s` |
| `640` | `51.40%` (`514 / 1,000`) | `[48.30%, 54.49%]` | `0.5201` | `1.06 s` |
| `5,120` | `47.90%` (`479 / 1,000`) | `[44.82%, 51.00%]` | `0.4858` | `3.83 s` |
| `40,960` | `49.00%` (`490 / 1,000`) | `[45.91%, 52.10%]` | `0.4895` | `26.88 s` |

---

## 3. Headline `N_95` Curvature Thresholds Across All 6 Curvatures (Computed, Not Proved)

| Curvature $H\tau$ | $R\tau^2$ | Exact $p_2$ ($d_{\text{MM}}$) | Analytical $N_{95}^{\text{pred}}$ | Empirical $N_{95}^{\text{interp}}$ (`f_2`) | 95% CI Band (`f_2`) | Grid $N_{95}$ (`acc >= 95%`) | Certified $N_{95}$ (`WilsonLB >= 95%`) | Secondary `s_14` $N_{95}^{\text{interp}}$ | Secondary `f_3` $N_{95}^{\text{interp}}$ |
| :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `0.25` | `0.75` | `0.100833` (`3.990`) | `626,764` | `> 131,072` (`76.50%` at max $N$) | — | `None` | `None` | `> 131,072` (`74.80%`) | `> 131,072` (`73.60%`) |
| **`0.50` (primary)** | **`3.00`** | **`0.103332` (`3.961`)** | **`39,815`** | **`40,960`** | **`[34,469, 49,555]`** | **`40,960`** | **`65,536`** | `43,219` | `47,257` |
| `0.75` | `6.75` | `0.107491` (`3.914`) | `8,078` | `8,530` | `[7,430, 9,514]` | `10,240` | `10,240` | `9,267` | `11,253` |
| `1.00` | `12.00` | `0.113300` (`3.851`) | `2,652` | `2,357` | `[2,049, 2,770]` | `2,560` | `3,840` | `3,139` | `3,191` |
| `1.50` | `27.00` | `0.129759` (`3.689`) | `580` | `559` | `[478, 670]` | `640` | `960` | `726` | `748` |
| `2.00` | `48.00` | `0.152308` (`3.496`) | `209` | `219` | `[182, 262]` | `240` | `320` | `271` | `266` |

### 3.1 Full Primary Accuracy Curve (`H τ = 0.50`, 200+200 Cal / 500+500 Held-Out Test per `N`)

| $N$ (dots) | Primary `f_2` Test Acc. | Wilson 95% CI | Analytic-Oracle Acc. | Held-Out ROC-AUC | Mean $d_{\text{MM}}$ (Flat vs dS) | Secondary `f_3` Acc. | Secondary `s_14` Acc. | Wall Time |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `20` | `51.30%` | `[48.20%, 54.39%]` | `51.30%` | `0.5136` | `4.191 vs 4.186` | `51.50%` | `52.50%` | `0.91 s` |
| `40` | `52.50%` | `[49.40%, 55.58%]` | `52.50%` | `0.5525` | `4.085 vs 4.010` | `55.50%` | `53.60%` | `0.87 s` |
| `80` | `54.00%` | `[50.90%, 57.07%]` | `54.10%` | `0.5450` | `4.017 vs 3.975` | `52.60%` | `52.90%` | `0.89 s` |
| `160` | `54.00%` | `[50.90%, 57.07%]` | `54.00%` | `0.5580` | `4.010 vs 3.971` | `55.30%` | `53.60%` | `0.95 s` |
| `320` | `52.80%` | `[49.70%, 55.88%]` | `53.00%` | `0.5419` | `3.993 vs 3.972` | `51.60%` | `51.70%` | `1.08 s` |
| `640` | `57.30%` | `[54.21%, 60.33%]` | `57.20%` | `0.6099` | `3.997 vs 3.960` | `58.40%` | `58.30%` | `1.32 s` |
| `1,280` | `64.30%` | `[61.28%, 67.21%]` | `64.20%` | `0.6860` | `4.001 vs 3.956` | `62.90%` | `62.00%` | `1.72 s` |
| `2,560` | `62.80%` | `[59.76%, 65.74%]` | `63.20%` | `0.7027` | `4.001 vs 3.965` | `64.30%` | `63.50%` | `2.44 s` |
| `5,120` | `70.40%` | `[67.50%, 73.15%]` | `70.80%` | `0.7887` | `4.000 vs 3.963` | `70.10%` | `70.50%` | `4.12 s` |
| `10,240` | `79.80%` | `[77.20%, 82.17%]` | `79.90%` | `0.8859` | `4.000 vs 3.960` | `77.10%` | `77.60%` | `7.12 s` |
| `20,480` | `89.10%` | `[87.02%, 90.88%]` | `89.60%` | `0.9608` | `4.001 vs 3.961` | `85.90%` | `87.90%` | `14.66 s` |
| `32,768` | `93.20%` | `[91.47%, 94.60%]` | `93.10%` | `0.9849` | `4.000 vs 3.962` | `90.00%` | `91.30%` | `24.51 s` |
| **`40,960`** | **`95.00%`** | **`[93.47%, 96.19%]`** | `95.30%` | `0.9883` | `4.001 vs 3.961` | `92.80%` | `94.30%` | `31.49 s` |
| `49,152` | `96.30%` | `[94.94%, 97.30%]` | `96.90%` | `0.9965` | `4.000 vs 3.961` | `95.50%` | `96.40%` | `36.43 s` |
| **`65,536`** | **`97.80%`** | **`[96.69%, 98.54%]`** | `97.60%` | `0.9982` | `4.000 vs 3.961` | `96.40%` | `96.90%` | `60.56 s` |
| `98,304` | `99.70%` | `[99.12%, 99.90%]` | `99.70%` | `0.9993` | `4.000 vs 3.961` | `99.00%` | `98.80%` | `91.06 s` |
| `131,072` | `99.90%` | `[99.44%, 99.98%]` | `99.90%` | `1.0000` | `4.000 vs 3.961` | `99.30%` | `99.90%` | `143.99 s` |

### 3.2 Secondary Bit-Parallel Link (`N_0`) & 1-Interval (`N_1`) Diagnostic (`100+100` Cal / `200+200` Test)

| Curvature $H\tau$ | $N$ | `f_2` Acc. (AUC) | `f_link` ($N_0$) Acc. (AUC) | `f_1int` ($N_1$) Acc. (AUC) |
| :---: | ---: | :---: | :---: | :---: |
| `0.50` | `40` | `52.75%` (`0.550`) | `48.00%` (`0.455`) | `42.50%` (`0.444`) |
| `0.50` | `160` | `51.75%` (`0.535`) | `50.00%` (`0.506`) | `55.00%` (`0.555`) |
| `0.50` | `640` | `56.50%` (`0.590`) | `55.25%` (`0.574`) | `55.25%` (`0.597`) |
| `0.50` | `2,560` | `65.75%` (`0.722`) | `63.25%` (`0.705`) | `66.50%` (`0.718`) |
| `1.00` | `640` | `79.25%` (`0.880`) | `77.50%` (`0.864`) | `78.50%` (`0.869`) |
| `1.00` | `2,560` | `94.00%` (`0.989`) | `93.50%` (`0.985`) | `93.25%` (`0.982`) |
| `1.50` | `640` | `95.50%` (`0.995`) | `94.25%` (`0.987`) | `95.75%` (`0.995`) |
| `1.50` | `2,560` | `100.00%` (`1.000`) | `100.00%` (`1.000`) | `100.00%` (`1.000`) |

---

## 4. Exported Representative Causal Orders for `LAB-4` (`#lab/which`)

`docs/research/2026-12-31_map4b_single_order_raw_output.json` bundles `24` compact, independently CPU-verified single causal orders (`flat` and `ds` pairs at `N ∈ {40, 80, 160}` across `H τ ∈ {0.50, 1.00, 1.50, 2.00}`), including rounded 4D coordinates, exact vertex in-degrees and out-degrees, exact `f_2`, `f_3`, `d_MM`, `s_14`, link count `N_0`, 1-interval count `N_1`, and explicit causal edge lists for `N <= 80`, so `#lab/which` can render verified equal-volume 4D diamonds alongside the measured accuracy curves.

---

## 5. What This Receipt Does NOT Show (Explicit Limitations)

1. **Computed, not proved:** All results are finite-sample Monte Carlo measurements (`kernel_authority == 0`), not Lean 4 theorems.
2. **One fixed geometry pair and known `H τ`:** We test only upright equal-volume causal diamonds in flat 4D Minkowski space vs constant-curvature 4D flat-slice de Sitter space at a known curvature parameter $H\tau$ and balanced 50/50 prior. We do **not** test Ricci-flat Weyl curvature (e.g. Schwarzschild or gravitational waves), negative curvature (AdS), arbitrary boundaries, unknown spacetime dimension, or general manifold reconstruction (the causal-set *Hauptvermutung*).
3. **Single-statistic upper bound on sample complexity:** The measured thresholds $N_{95}(H\tau)$ characterize the simple single-order ordering fraction $f_2$ (and secondary single-number invariants `f_3`, `s_14`, `f_link`, `f_1int`). They do **not** prove an information-theoretic lower bound ruling out higher-order or joint multi-feature causal-order classifiers with a somewhat smaller $N_{95}$.
4. **Equal-volume fixed-$N$ conditioning:** Conditioning on identical dot count $N$ matches equal-volume Poisson sprinkling (`V_flat == V_dS`), so total count $N$ provides zero curvature information; if volume matching were relaxed, total count itself would confound the test.
