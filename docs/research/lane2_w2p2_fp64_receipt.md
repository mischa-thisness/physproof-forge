# Wave 2 Phase 2 Strict-FP64 Charm-Loop Sensitivity, IPM-BOED & Pure-Init E4 Execution Receipt

> **Track:** Track 3 (Lane 2 — `U1` Colab Strict `FP64`, `JAX_ENABLE_X64=1`) · **Session:** `exp-w2-fp64-u1` (`compute_pool = "U1"`)  
> **Epistemic Boundary:** All numerical profile-likelihood sweeps, 4-chain `BlackJAX` NUTS posteriors, FP64-vs-FP32 drift metrics, and differentiable `IPM-BOED` rankings below carry **`epistemic_class = "CLASS_C_EMPIRICAL_UNVERIFIED_BY_KERNEL"`** (`trust_tier = "class_c_empirical_unverified_by_kernel"`, `kernel_authority = 0`). The two emitted zero-Mathlib `import Init` Lean 4 `E4` certificates (`LandauerRawTrajectoryCert`, `AlphaRecoilTabletopCert`) carry **`epistemic_class = "CLASS_A_CANDIDATE_PURE_INIT_E4"`** (`kernel_authority = 0` until independently exported & checked by the target Lean 4 kernel and `nanoda_lib` Wasm).  
> **Honest FP64 Hardware & Sibling-Isolation Disclosure:** On `U1`, Google Colab `A100` (`--gpu A100 --high-mem` and `--gpu A100`, `11.77 CU/hr`) and `H100` (`14.50 CU/hr`) assignment endpoints returned `HTTP 503 Service Unavailable`. Strictly upholding the `T4`/`L4`/`G4`/`TPU v6e` FP64 hardware ban and `0%` local workstation GPU policy (matching Wave 3 `C4 + B4` / `C2` governance), `exp-w2-fp64-u1` executed strict-`FP64` (`JAX_ENABLE_X64=1`, `assert jnp.array(1.0).dtype == jnp.float64`, `1.0 + 1e-15 - 1.0 = 1.110e-15`) on `U1` Colab `cpu-highram` (`x86_64_native_ieee754_float64`, `8 vCPU`, `51.0 GiB`, `0.26 CU/hr`, `gpu_fallback_reason = "colab_a100_h100_http_503_service_unavailable"`). Payload runtime: **`50.757 s`** (**`0.00367 CU`** payload / `< 0.02 CU` total VM wall-clock vs. `12.0 CU` budget ceiling). **Teardown & Sibling Safety:** ONLY `exp-w2-fp64-u1` was stopped (`bitflux-colab --slot u1 stop -s exp-w2-fp64-u1`); pre-existing `U1` sibling session `physproof-gut-pci` remained active and untouched throughout.

---

## 1. Runtime Stack, Hardware & `float64` vs `float32` Precision Drift Audit

- **Verified Permissive Stack (`G0-SPDX` clean, ephemeral Colab runtime only; root `pyproject.toml` `dependencies = []` preserved):** `jax==0.11.1`, `jaxlib==0.11.1`, `blackjax==1.7.1`, `wilson==2.5.2`, `flavio==2.8.0`, `numpy==2.4.6`, `scipy==1.16.3`.
- **8-Observable `flavio` Correlated Covariance Audit (`MVW2_8_OBSERVABLES`):**
  - Dimension: `8 × 8` (`BR(Bs->mumu)`, `BR(B0->mumu)`, `BR(B->Xsgamma)`, `<P5p>[4,6]`, `<FL>[4,6]`, `<dBR/dq2>(B+->K*mumu)[2,4]`, `[4,6]`, `<dBR/dq2>(Bs->phimumu)[1,6]`).
  - Symmetry: `max|C - C^T| = 0.0` · Correlation min eigenvalue: `0.657447` (`corr_cond = 2.581`) · Raw unit-scaled condition number: **`7.880 × 10^17`** (`BR(B0->mumu)` variance `2.405 × 10^-20` vs. $O(1)$ angular observables).

| Numerical Precision Metric (`JAX_ENABLE_X64=1` vs `float32`) | Strict `float64` | `float32` | `f32 / f64` Degradation |
| :--- | :---: | :---: | :---: |
| Raw `8×8` covariance inversion residual $\|C C^{-1} - I\|_\infty$ | **`1.605 × 10^-9`** | **`1.6512`** *(catastrophic breakdown)* | **`1.03 × 10^9×`** |
| Whitened correlation inversion residual $\|R R^{-1} - I\|_\infty$ | **`4.441 × 10^-16`** | `2.384 × 10^-7` | **`5.37 × 10^8×`** |
| 20-step HMC leapfrog time-reversibility drift $\|q_{\text{rt}} - q_0\|_2$ | **`8.327 × 10^-17`** | `2.980 × 10^-8` | **`3.58 × 10^8×`** |
| Profile $\Delta\chi^2$ at `(-1.15, -0.10)` | `14.607603` | `14.607607` | `|\Delta| = 3.83 × 10^-6` |
| Fisher $\log\det(\mathcal{F})$ (`cond = 344.86`) | `-0.677227` | `-0.677219` | `|\Delta| = 7.58 × 10^-6` |

- **Takeaway:** Because $B_s \to \mu^+\mu^-$ / $B^0 \to \mu^+\mu^-$ branching ratios span $\sim 10^{-10}$ alongside $O(1)$ angular observables, raw covariance inversion catastrophically breaks down in `float32` (`residual = 1.6512`), confirming why strict `float64` + scale-invariant correlation whitening is mandatory.

---

## 2. `u1_lmu_ltau` Charm-Loop Systematic Sensitivity (`delta_C9_charm in [-0.6, +0.6]`)

Vectorized strict-`float64` profile-likelihood sweep (`281 × 161 = 45,241` UV grid points per $\delta C_9^{\text{charm}}$ slice across `g_eff in [-0.35, +0.35]`, `M in [1.5, 15.0] TeV`; `588,133` total points per model) combining correlated 8-observable `flavio` 2nd-order WET response, 2-bin LHC high-$p_T$ dilepton channel, active WP25 Muon $g-2$, and PDG 2026 `S007NE` $N_\nu$:

| $\delta C_9^{\text{charm}}$ | `u1_lmu_ltau` $\Delta\chi^2$ vs SM *(dispersive)* | `u1_lmu_ltau` $\Delta\chi^2$ vs SM *(flat)* | `uv_lq_s3` $\Delta\chi^2$ vs SM *(dispersive)* | `uv_lq_u1` $\Delta\chi^2$ vs SM *(dispersive)* | `u1_lmu_ltau` Best $C_9^{\text{NP}}$ | Best $(g_{\text{eff}}, M/\text{TeV})$ |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`-0.6`** | **`7.359`** | **`6.873`** | `19.500` | `19.466` | `-1.0072` | `(-0.350, 2.482)` |
| `-0.5` | `8.611` | `8.151` | `19.809` | `19.775` | `-1.0981` | `(-0.350, 2.377)` |
| `-0.4` | `9.924` | `9.509` | `20.110` | `20.076` | `-1.1971` | `(-0.350, 2.277)` |
| `-0.3` | `11.289` | `10.942` | `20.404` | `20.369` | `-1.2865` | `(-0.348, 2.181)` |
| `-0.2` | `12.704` | `12.446` | `20.693` | `20.658` | `-1.3824` | `(-0.350, 2.119)` |
| `-0.1` | `14.163` | `14.019` | `20.979` | `20.944` | `-1.4856` | `(-0.348, 2.029)` |
| **`0.0`** | **`15.659`** | **`15.659`** | `21.266` | `21.230` | **`-1.5964`** | `(-0.350, 1.972)` |
| `+0.1` | `17.193` | `17.366` | `21.554` | `21.518` | `-1.6910` | `(-0.350, 1.916)` |
| `+0.2` | `18.758` | `19.139` | `21.848` | `21.811` | `-1.7911` | `(-0.350, 1.861)` |
| `+0.3` | `20.355` | `20.976` | `22.147` | `22.110` | `-1.8703` | `(-0.348, 1.809)` |
| `+0.4` | `21.981` | `22.883` | `22.456` | `22.419` | `-1.9811` | `(-0.348, 1.757)` |
| `+0.5` | `23.635` | `24.858` | `22.777` | `22.740` | `-2.0684` | `(-0.350, 1.732)` |
| **`+0.6`** | **`25.317`** | **`26.908`** | `23.113` | `23.076` | **`-2.1598`** | `(-0.348, 1.683)` |

- **4-Chain Strict-`FP64` `BlackJAX 1.7.1` NUTS Posterior (`1,500` warmup + `3,000` draws × `4` chains = `12,000` draws/model, `0` divergences):**
  - **`u1_lmu_ltau` (`C10 = 0`):** $C_9^{\text{NP}} = -1.4257 \pm 0.4353$, $\delta C_9^{\text{charm}} = -0.0358 \pm 0.2927$, **strong anti-correlation $\rho(C_9^{\text{NP}}, \delta C_9^{\text{charm}}) = -0.5999$**, `max Split R-hat = 1.000635`, `min ESS = 4,533.7`, acceptance `0.9262`.
  - **`uv_zprime_leptoquark` (`scalar_lq_s3`, `C10 = -C9`):** $C_9^{\text{NP}} = -0.4071 \pm 0.0949$, $\delta C_9^{\text{charm}} = -0.4232 \pm 0.2644$, correlation $\rho = -0.0761$ (`BR(Bs->mumu)` decouples $C_{10}$ from charm!), `max Split R-hat = 1.000439`, `min ESS = 10,440.3`, acceptance `0.9028`.
- **Physical Verdict (`HOLD` Maintained):** A plausible negative hadronic charm-loop shift ($\delta C_9^{\text{charm}} = -0.6$) slashes `u1_lmu_ltau`'s $\Delta\chi^2$ advantage over SM by more than $50\%$ (`15.659 -> 7.359` dispersive / `6.873` flat), and the joint posterior exhibits $\rho = -0.60$ degeneracy. `u1_lmu_ltau` remains strictly on **Class-C Blind-Review `HOLD`** until LFUV observables directly separate $C_9^{\text{NP}}$ from $\delta C_9^{\text{charm}}$.

---

## 3. Differentiable `IPM-BOED` Optimal Next-Experiment Design Rankings ($\xi^*$)

Evaluated in strict `float64` with `jax.grad` continuous channel-allocation optimization over the 3D parameter space $\theta = (C_9^{\text{NP}}, C_{10}^{\text{NP}}, \delta C_9^{\text{charm}})$ conditioned on the `BlackJAX` posterior prior, computing exact Schur-complement nuisance-marginalized $\text{EIG}(C_9^{\text{NP}} \mid \text{charm})$, 3D D-optimality $\log\det(\mathcal{F})$, and unbiased multi-bandwidth RBF $\text{MMD-IPM}(H_1^{\text{NP}}, H_0^{\text{charm}})$ (`512` whitened predictive draws per hypothesis):

| Rank | Candidate Experimental Design | $\text{EIG}_{\text{marg}}(C_9^{\text{NP}})$ Nom $\to$ Opt (nats) | Schur Fisher Gain $\Delta I_{\text{eff}}(C_9)$ | 3D D-Opt $\log\det(\mathcal{F})$ | Unbiased RBF $\text{MMD-IPM}$ | Composite `IPM-BOED` | Dominant `jax.grad` Channel |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`#1` ($\xi^*$)** | **`Belle II R_K* + q^2-binned angular` (50 $\text{ab}^{-1}$, incl. $Q_5$)** | `1.3657` $\to$ **`2.0216`** | **`+295.68`** | `13.159` | **`0.5556`** | **`2.5772`** | **`Q_5[1.1,6.0]` (`85.7%`), `R_K*[1.1,6.0]` (`7.1%`)** |
| **`#2`** | **`LHCb Upgrade II B_s -> mu mu + q^2-binned P5'` (300 $\text{fb}^{-1}$)** | `1.0168` $\to$ **`1.2100`** | `+54.08` | **`13.669`** | **`0.5987`** | **`1.8087`** | **`R_K*[1.1,6.0]` (`49.1%`), `BR(Bs->mumu)` (`32.8%`)** |
| `#3` | `DESI Full-Shape + CMB-S4` ($\Delta N_{\text{eff}} + w_0 w_a$) | `0.00035` | `+0.0037` | `7.340` | `0.0350` | `0.0354` | `Delta_N_eff_CMBS4` *(orthogonal)* |
| `#4` | `Tabletop Rb-87 / Cs-133 alpha-recoil` | `0.00000` | `+0.0000` | `7.340` | `0.0125` | `0.0125` | `alpha_inv_1e9` *(orthogonal QED)* |
| `#5` | `MUonE (HVP) + Fermilab Final g-2` | `0.00001` | `+0.0001` | `7.340` | `0.0000` | `0.0000` | `Delta_a_mu_1e11` *(light $Z'$ only)* |

- **Key `IPM-BOED` Discovery:** Differentiable `jax.grad` allocation automatically concentrates `85.7%` of Belle II weight onto **$Q_5 = P_5'^\mu - P_5'^e$** (`[1.1, 6.0] GeV^2`) and `7.1%` onto **$R_{K^*}$** (`[1.1, 6.0] GeV^2`), because both LFUV channels cancel lepton-flavor-universal $\delta C_9^{\text{charm}}$ identically (`EIG_marg(C9)` jumps `+48%` from `1.366` to `2.022 nats`). Meanwhile, `LHCb Upgrade II` attains the highest 3D D-optimality (`13.669`) by pinning $C_{10}$ via `BR(Bs->mumu)` (`32.8%` weight) alongside `R_K*` (`49.1%`).

---

## 4. Planted Covariance-Transpose & Non-PSD Negative Controls (`3/3 KILLED`)

Verified both inside the `U1` strict-FP64 runtime and in zero-dependency stdlib `wave2/ipm_boed_fp64.py`:

| Planted Negative-Control Mutant | Corruption Injected | Fail-Closed Guard Error Triggered | Status |
| :--- | :--- | :--- | :---: |
| `asymmetric_cov_transpose` | `C[i,j] += 0.05 * sigma_i * sigma_j` (`C != C^T`) | `cov_guard_transpose_asymmetry` (`rel_asym = 5.000e-2 > 1.0e-12`) | **REJECTED (`KILLED`)** |
| `sign_flipped_nonpsd` | `C[i,j] = C[j,i] = -1.25 * sigma_i * sigma_j` | `cov_guard_non_psd` (`min_corr_eig = -0.2870 <= 1.0e-10`) / `cov_guard_degenerate_correlation` | **REJECTED (`KILLED`)** |
| `desi_flavour_row_transpose` | DESI Lya `z=2.330` `(DH, DM)` values swapped under canonical labels w/ unpermuted covariance | `cov_guard_diagonal_transpose_mismatch` & `cov_guard_desi_z233_transpose` (`DM <= 3*DH`) | **REJECTED (`KILLED`)** |

---

## 5. Two New Zero-Mathlib Pure-`Init` `E4` Raw-Data Certificates (`CLASS_A_CANDIDATE_PURE_INIT_E4`)

Implemented in pure Python stdlib (`wave2/ipm_boed_fp64.py`) with exact rational/integer verification and standalone zero-Mathlib `import Init`, `0 sorry`, `decide`-only Lean 4 emitters (independently syntax/kernel smoke-tested on both Lean `v4.36.0` and `v4.37.0` with exit code `0`; `kernel_authority = 0` until exported via `lean4export` and checked by `nanoda_lib` Wasm):

### 5.1 `LandauerRawTrajectoryCert`
- **Certified Rational $\ln 2$ Bracket (8-term monotone arctanh series in `Fraction`):** `693147 / 10^6 < ln(2) < 693148 / 10^6`.
- **Published Peer-Reviewed Trajectories (zero raw archives; scaled by $10^6$ in $k_B T$):**
  - Bérut et al. (Nature 483, 187–189, 2012, `doi:10.1038/nature10872`): asymptotic `0.710000 ± 0.050000 k_B T` (`W_mean >= ln2_hi`, `W - sigma >= 0.95 * ln2_hi`, `PASS`), finite-time $\tau = 5\text{ s}$ `1.050000 ± 0.070000 k_B T` (`W - 3*sigma = 0.840000 >= ln2_hi`, `PASS`).
  - Jun, Gavrilov & Bechhoefer (PRL 113, 190601, 2014, Table I, `doi:10.1103/PhysRevLett.113.190601`): asymptotic `0.710000 ± 0.030000 k_B T` (`W_mean >= ln2_hi`, `W - sigma = 0.680000 >= 0.98 * ln2_hi`, `PASS`), finite-time $4\tau_0$ `0.860000 ± 0.030000 k_B T` (`W - 3*sigma = 0.770000 >= ln2_hi`, `PASS`).
  - Exact inverse-variance combined asymptotic mean: `0.710000 ± 0.025725 k_B T` (`> 1.0243 k_B T ln 2`).
- **Planted Sub-Landauer Negative Controls (`2/2 REJECTED`):** `mutantSubLandauerAsymptotic` (`0.520000 ± 0.030000 k_B T`, `> 5 sigma` violation below `ln2_lo`) and `mutantSubLandauerFiniteTime` (`0.700000 ± 0.030000 k_B T`, fails `3 sigma` finite-time margin) both evaluate `checkLandauerTrajectory = false` (`by decide`).

### 5.2 `AlphaRecoilTabletopCert`
- **4-Way Fine-Structure Constant Tension Dataset (exact integer-scaled by $10^9$, zero floats):**
  - `Rb87_Morel2020` (Morel et al., Nature 588, 61–65, 2020, `doi:10.1038/s41586-020-2964-7`): `137.035999206(11)` (`137035999206`, `sigma = 11`).
  - `Cs133_Parker2018` (Parker et al., Science 360, 191–195, 2018, `doi:10.1126/science.aap7706`): `137.035999046(27)` (`137035999046`, `sigma = 27`).
  - `Ae_Fan2023_QED` (Fan, Myers, Sukra & Gabrielse, PRL 130, 071801, 2023, `doi:10.1103/PhysRevLett.130.071801`): `137.035999166(15)` (`137035999166`, `sigma = 15`).
  - `CODATA2022_RMP97` (Mohr et al., Rev. Mod. Phys. 97, 025002, 2025, `doi:10.1103/RevModPhys.97.025002`): `137.035999177(21)` (`137035999177`, `sigma = 21`).
- **Exact Division-Free Integer Cross-Multiplication Theorems (`by decide`):**
  - **Rb-87 vs Cs-133:** $z^2 = 512/17$ (**`5.48795 sigma > 5.4 sigma`**; `100 * 160^2 = 2,560,000 > 54^2 * 850 = 2,478,600`).
  - **Cs-133 vs Fan 2023 $a_e$ QED:** $z^2 = 800/53$ (**`3.88514 sigma > 3.8 sigma`**).
  - **Rb-87 vs Fan 2023 $a_e$ QED:** $z^2 = 800/173$ (**`2.15041 sigma > 2.1 sigma`**); Fan 2023 strictly brackets Cs-133 and Rb-87 and agrees with CODATA 2022 within `0.426 sigma <= 1 sigma`.
  - **Global 3-Experiment Independent $\chi^2$ (2 dof):** exact rational **`963,200 / 31,051 = 31.019935 > 31`** (Birge ratio `3.938`).
- **Planted Zero-Tension Negative Control (`1/1 REJECTED`):** `mutantZeroTensionRb87`/`mutantZeroTensionCs133` (both collapsed to `137035999166`) evaluates `checkFourWayAlphaTension = false` (`by decide`).

---

## 6. First Unjustified Step & Zero-PII Attestation

- **First Unjustified Step (Weakest Off-Kernel Assumption):** Off-kernel Class C quadratic WET Taylor expansion + parameterized dispersive $c\bar{c}$ charm-loop pole model + projected future experimental noise covariances (not formally verified in Lean 4 kernel).
- **Verification Gate:** `python -m unittest tests/test_ipm_boed_fp64.py -v` and `python -m guards.spdx_audit --repo . --check-pyproject --check-source` — zero PII, zero third-party core imports, zero banned SPDX/dataset tokens.
