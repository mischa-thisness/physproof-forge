# Lane-2 Phase 2 Execution Receipt: Strict-FP64 Global `smelli` + `CLASS` `C4` $\Delta N_{\rm eff}$ & `PhysProof` `v4.36.0 -> v4.37.0` Sandbox Audit

> **Track:** Track 2 (Lane 2 — `U1` Strict-FP64 Physics) + Track 4 (Read-Only `PhysProof` `v4.37.0` Sandbox Dry-Run)  
> **Session:** `exp-w2-p2-u1` (`compute_pool = "U1"`, zero-PII live telemetry streamed to `https://physproof.thisness.us/` room `lab` + Bitflux `cloud_emit_event`)  
> **Epistemic Boundary (Class-C Quarantine):** All numerical likelihood scans, `smelli` global covariance audits, non-factorizable charm-loop profiles, `BlackJAX` NUTS / Student-$t_6$ Laplace-IS posteriors, and `CLASS`/`JAX` $\Delta N_{\rm eff}$ cosmology bounds carry **`epistemic_class = "class_c_empirical_quarantined"`** (`trust_tier = "class_c_empirical_unverified_by_kernel"`, `kernel_authority = 0`), wrapped in a `guards/pple_receipt.py`-validated Class-C receipt via `wave2/charm_loop_fp64_audit.py`. Zero Class-C results are presented as Class-A Lean 4 theorems.  
> **Honest FP64 Hardware & Sibling-Isolation Disclosure:** On `U1`, Google Colab `A100` (`--gpu A100 --high-mem` and `--gpu A100`, `11.77 CU/hr`) and `H100` (`--gpu H100`, `14.50 CU/hr`) assignment endpoints returned `HTTP 503 Service Unavailable`. Strictly upholding the `T4`/`L4`/`G4`/`TPU` FP64 hardware ban, `exp-w2-p2-u1` executed strict-`FP64` (`JAX_ENABLE_X64=1`, `probe_dtype = "float64"`, `1.0 + 1e-15 - 1.0 = 1.110e-15`) on `U1` Colab `cpu-highram` (`x86_64` native IEEE-754 `float64`, `8 vCPU`, `50.99 GiB`, `0.26 CU/hr`, `gpu_fallback_reason = "colab_a100_h100_http_503_service_unavailable"`). Combined Part 1 (`823.6 s`) + Part 2 (`71 s` total dry-run) payload spend was **`~0.065 CU`** (`< 0.15 CU` total VM wall-clock vs. `15.0 CU/run` circuit breaker). **Teardown & Sibling Safety:** ONLY `exp-w2-p2-u1` was stopped (`bitflux-colab --slot u1 stop -s exp-w2-p2-u1` -> `Session terminated`); pre-existing `U1` sibling sessions `physproof-gut-pci` and `physproof-v437` remained active and untouched throughout.

---

## Part 1 — Strict-`FP64` Wave 2 Phase 2 (`smelli` 568-Obs Global + Charm-Loop Profiling + `CLASS` `C4` $\Delta N_{\rm eff}$)

### 1.1 Clean-Room Ephemeral Stack & Global `smelli` Observable Inventory

- **Colab Runtime Stack (ephemeral VM only; root `pyproject.toml` `dependencies = []` preserved):** `jax==0.11.1`, `jaxlib==0.11.1`, `blackjax==1.7.1`, `flavio==2.8.0`, `wilson==2.5.2`, `smelli==2.4.3`, `classy==3.4.5.0`, `numpy==2.4.6`, `scipy==1.16.3`. Zero banned packages installed or imported.
- **Full `smelli.GlobalLikelihood()` Inventory:**
  - **Total Global Observables (SMEFT Warsaw at $\mu = M_Z$):** **`568` observables** across `2` correlated fast likelihoods (`fast_likelihood_quarks.yaml`: `306 × 306`, `fast_likelihood_leptons.yaml`: `7 × 7`) and `11` non-fast likelihoods (`likelihood_bcpv`, `likelihood_bqnunu`, `likelihood_eeww`, `likelihood_ewpt`, `likelihood_higgs`, `likelihood_lept`, `likelihood_lfu_fccc`, `likelihood_lfu_fcnc`, `likelihood_lfv`, `likelihood_rd_rds`, `likelihood_zlfv`: `255` observables).
  - **WET Low-Energy Subset ($\mu = 4.8\text{ GeV}$, `9` WET-safe likelihoods, exact QCD charm-loop basis):** **`456` observables** (excluding strictly SMEFT-only `eeww`, `ewpt`, `higgs`, `zlfv` so low-energy QCD charm loops never spuriously run into $Z$-pole EWPO).
  - **Physics Sector Breakdown (`568` total):** `317` $b \to s \ell\ell$, `123` $b \to c \ell\nu$ & semileptonic, `98` other quark flavor/mixing/CPV, `18` EWPO, `12` leptons.
  - **Sensitivity Breakdown (`568` total):** `177` $C_9^\mu$-sensitive, `178` lepton-universal charm-sensitive, `186` $q^2$-binned $b \to s \ell\ell$ observables (carrying explicit $\bar{q}_i^2 / m_B^2$ leverage with $m_B = 5.27966\text{ GeV}$), and **`19` LFUV charm-cancelling observables** (including LHCb updated `R_K[1.1, 6.0] = 0.949 ± 0.047` and `R_K*[0.1, 1.1] = 0.927 ± 0.097`).

### 1.2 Exact Nonlinear `smelli` Global Scan (`u1_lmu_ltau`: $C_9^\mu$, $C_{10}^\mu = 0$)

Calibrated exact SMEFT Warsaw matching `(lq1_2223, qe_2322)` at $\mu = 91.1876\text{ GeV} \to$ WET `(C9_bsmumu = 1.000000, C10_bsmumu = 2.01e-14)` at $\mu = 4.8\text{ GeV}$:

| $C_9^\mu$ ($C_{10}^\mu = 0$) | Exact WET (`456`-obs) $\Delta\chi^2_{\text{vs SM}}$ | Exact SMEFT (`568`-obs) $\Delta\chi^2_{\text{vs SM}}$ | `fast_quarks` $\Delta\ln L$ | `lfu_fcnc` ($R_K/R_{K^*}$) $\Delta\ln L$ | Interpretation |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `-1.40` | `+5.7200` | `+5.7322` | `+15.901` | **`-18.761`** | Over-penalized by LFUV $R_K, R_{K^*}$ |
| `-0.80` | `-25.6027` | `-25.6290` | `+18.289` | `-5.487` | Strong muon pull, `-11.0` $\Delta\chi^2$ LFUV tension |
| **`-0.6515`** *(MAP)* | **`-27.1286`** | **`-27.1626`** | — | — | Unprofiled global best fit (`5.21 sigma`, `|drift| = 0.759 <= 2.0`) |
| `-0.60` | `-27.0368` | `-27.0739` | `+15.870` | `-2.351` | Near unprofiled minimum |
| `-0.40` | `-23.5587` | `-23.5984` | `+12.006` | `-0.227` | Minimal LFUV penalty |
| `0.00` *(SM)* | `0.0000` | `0.0000` | `0.000` | `0.000` | Standard Model baseline ($\chi^2_{\text{SM}} = 652.407$) |
| `+0.20` | `+21.2935` | `+21.3470` | `-8.229` | `-2.418` | Disfavored by both sectors |

- **2D Leptoquark Reference (`C_9^mu = -0.40, C_10^mu = +0.40`):** Exact WET $\Delta\chi^2 = -21.5151$, exact SMEFT (`568`-obs) $\Delta\chi^2 = -21.6124$.
- **Exact Quadratic Surrogate Verification (`K2` Gate `<= 2.0`):** At $C_9^\mu = -0.80$, strict-FP64 whitened quadratic $\Delta\chi^2 = -26.6082$ vs. exact WET `-25.6027` (`|\Delta| = 1.005 <= 2.0`); at $C_9^\mu = -0.6515$, `27.8874` vs. exact WET `27.1286` (`|\Delta| = 0.759 <= 2.0`).

### 1.3 Strict-`FP64` vs `FP32` Full-Covariance Condition-Number & Inversion-Drift Audit

| Precision Metric (`568 × 568` Global & `306 × 306` Quarks) | Strict `float64` | `float32` | Degradation / Verdict |
| :--- | :---: | :---: | :--- |
| `306 × 306` quarks raw covariance condition number $\kappa_2(C)$ | `7.669 × 10^87` | Overflows (`NaN`/`1e30`) | Raw inversion catastrophic without whitening |
| `568 × 568` global raw covariance condition number $\kappa_2(C)$ | `5.596 × 10^76` | Overflows (`NaN`/`1e30`) | Raw `FP32` $\Delta\chi^2$ collapses to `NaN` |
| Whitened correlation condition number $\kappa_2(R)$ (`min eig`) | `65,668.35` (`4.658 × 10^-4`) | `65,668.35` | Strictly PD (`0.0` jitter applied) |
| `306 × 306` whitened correlation $\|R R^{-1} - I\|_\infty$ | **`5.569 × 10^-13`** | `4.902 × 10^-5` | **`8.80 × 10^7×` worse in `FP32`** |
| `568 × 568` whitened correlation $\|R R^{-1} - I\|_\infty$ | **`1.891 × 10^-13`** | `4.743 × 10^-5` | **`2.51 × 10^8×` worse in `FP32`** |
| Whitened $\Delta\chi^2(C_9^\mu = -0.80)$ (`FP64` vs `FP32`) | `-26.60816294` | `-26.60821533` | `|\Delta| = 5.239 × 10^-5` (raw `FP32`: `NaN`) |

- **Takeaway:** Because `smelli` spans rare branching ratios ($\sim 10^{-11}$) alongside $O(10^2)$ widths/asymmetries, unwhitened covariance inversion fails catastrophically in `float32` (overflowing to `NaN`), and even after scale-invariant correlation whitening, `float32` degrades inversion accuracy by **`2.5 × 10^8×`** (`4.74 × 10^-5` vs. `1.89 × 10^-13`). Strict `float64` + correlation Cholesky whitening is mandatory.

### 1.4 Non-Factorizable Charm-Loop Profiling ($\delta C_9^{\text{had}}(q^2) = a_0 + a_1 q^2 / m_B^2$, $\rho_{\text{had}} \in [-0.8, 0.0]$)

Profiling lepton-flavor-universal hadronic charm shifts with conservative dispersive/LCSR nuisance scales $(\sigma_{a_0} = 0.30, \sigma_{a_1} = 0.50)$ across $\rho_{\text{had}} = \text{Corr}(a_0, a_1) \in [-0.8, 0.0]$ (plus wide-prior stress test $\sigma_{a_0} = 0.60, \sigma_{a_1} = 1.00$):

| $\rho_{\text{had}}$ | Unprofiled $\Delta\chi^2$ (`a0=a1=0`) | SM+Charm $\Delta\chi^2$ | Profiled `u1_lmu_ltau` $\Delta\chi^2$ over SM+Charm | $1$-dof Significance | Profiled $C_9^\mu$ | Profiled $(a_0, a_1)$ | Posterior $\rho(C_9^\mu, a_0)$ |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `-0.80` | `27.887` | `22.874` | `10.735` | `3.28 sigma` | `-0.463 ± 0.147` | `(-0.484, +0.455)` | `-0.464` |
| `-0.70` | `27.887` | `24.762` | `9.282` | `3.05 sigma` | `-0.440 ± 0.150` | `(-0.502, +0.380)` | `-0.484` |
| **`-0.60`** *(focal)* | **`27.887`** | **`26.005`** | **`8.345`** | **`2.89 sigma`** | **`-0.423 ± 0.152`** | **`(-0.513, +0.317)`** | **`-0.498`** |
| `-0.40` | `27.887` | `27.468` | `7.243` | `2.69 sigma` | `-0.401 ± 0.155` | `(-0.521, +0.213)` | `-0.517` |
| `-0.20` | `27.887` | `28.194` | `6.665` | `2.58 sigma` | `-0.389 ± 0.157` | `(-0.516, +0.124)` | `-0.529` |
| `0.00` | `27.887` | `28.502` | `6.362` | `2.52 sigma` | `-0.382 ± 0.158` | `(-0.502, +0.039)` | `-0.538` |
| **`-0.60` (wide)** | `27.887` | `34.443` | **`3.624`** | **`1.90 sigma`** | **`-0.298 ± 0.161`** | `(-0.800, +0.488)` | **`-0.562`** |

### 1.5 Two-Sampler Agreement (`BlackJAX` 4-Chain Strict-`FP64` NUTS vs. Student-$t_6$ Laplace/IS at $\rho_{\text{had}} = -0.60$)

Both independent samplers ran in strict `float64` (`4 × 3,000 = 12,000` post-warmup NUTS draws after `1,500` warmup steps vs. `32,768`-draw Student-$t_6$ Self-Normalized Importance Sampling):

| Model & Parameter | `BlackJAX` NUTS (`12,000` draws) Mean ± Std | NUTS `[5%, 50%, 95%]` | Student-$t_6$ Laplace/IS (`32,768` draws) Mean ± Std | Split $\hat{R}$ | ESS | KS Dist (`NUTS` vs `IS`) | Max Quantile Diff ($\sigma$) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **3D `u1_lmu_ltau`: $C_9^\mu$** | **`-0.4301 ± 0.1535`** | `[-0.686, -0.427, -0.186]` | `-0.4280 ± 0.1526` | `1.000727` | `6,986.5` | `0.009348` | `0.0344` |
| **3D `u1_lmu_ltau`: $a_0$** | `-0.5043 ± 0.2094` | `[-0.847, -0.505, -0.154]` | `-0.5092 ± 0.2094` | `1.001053` | `5,567.1` | `0.013429` | `0.0438` |
| **3D `u1_lmu_ltau`: $a_1$** | `+0.3082 ± 0.3642` | `[-0.294, +0.311, +0.900]` | `+0.3139 ± 0.3665` | `1.000678` | `6,311.5` | `0.012594` | `0.0473` |
| **4D `(C9,C10)`: $C_9^\mu$** | **`-0.1897 ± 0.1989`** | `[-0.516, -0.187, +0.137]` | `-0.1903 ± 0.1982` | `1.000232` | `6,051.6` | `0.007479` | `0.0277` |
| **4D `(C9,C10)`: $C_{10}^\mu$** | `+0.2083 ± 0.1129` | `[+0.025, +0.207, +0.398]` | `+0.2085 ± 0.1136` | `1.000424` | `6,784.9` | `0.007338` | `0.0133` |
| **4D `(C9,C10)`: $a_0$** | `-0.6283 ± 0.2238` | `[-1.001, -0.628, -0.262]` | `-0.6244 ± 0.2225` | `1.000612` | `5,782.7` | `0.013586` | `0.0348` |
| **4D `(C9,C10)`: $a_1$** | `+0.3571 ± 0.3613` | `[-0.243, +0.363, +0.946]` | `+0.3507 ± 0.3652` | `1.000127` | `6,538.2` | `0.014938` | `0.0354` |

- **Convergence & Agreement Gate (`PASS`):** `0` divergences on both models, `max Split R-hat = 1.001053` (3D) / `1.000612` (4D) — well below `1.01`; IS Kish ESS = `29,785.7` (`90.9%`) in 3D and `28,901.3` (`88.2%`) in 4D; `max KS = 0.0134` (3D) / `0.0149` (4D) and `max quantile discrepancy <= 0.047 sigma`.
- **Honest `u1_lmu_ltau` Physical Verdict: `HOLD`:**
  1. Profiling $\delta C_9^{\text{had}}(q^2) = a_0 + a_1 q^2 / m_B^2$ over the full `568`-observable `smelli` likelihood absorbs **`70.1%`** of `u1_lmu_ltau`'s unprofiled $\Delta\chi^2$ (`27.89 -> 8.34`, `2.89 sigma` at $\rho_{\text{had}} = -0.60$), with persistent posterior degeneracy $\rho(C_9^\mu, a_0) = -0.501$.
  2. Under a conservative wide charm prior ($\sigma_{a_0} = 0.60, \sigma_{a_1} = 1.00$), the residual pull collapses to **`1.90 sigma`** ($\Delta\chi^2 = 3.62$).
  3. Freeing $C_{10}^\mu$ in 4D pulls $C_9^\mu$ to **`-0.190 ± 0.199`** (`0.95 sigma` from SM zero), while $B_s \to \mu^+\mu^-$ absorbs $C_{10}^\mu = +0.208 \pm 0.113$ and charm absorbs $a_0 = -0.628 \pm 0.224$.
  4. Heavy-TeV $U(1)_{L_\mu - L_\tau}$ is neither discovered (`< 3 sigma` profiled) nor globally excluded (it evades light-$Z'$ cosmology bounds), so `u1_lmu_ltau` **honestly remains `HOLD`** pending Belle II LFUV $Q_5 / R_{K^*}$ (ranked `#1` $\xi^*$ in Lane 2 Phase 1).

### 1.6 `C4` Strict-`FP64` $\Delta N_{\rm eff}$ + DESI DR2 BAO / CMB Sound-Horizon Joint Constraint

- **Exact Solver:** `CLASS v3.4.5.0` (`classy`) calibrated strict-`FP64` `JAX` flat-$\Lambda$CDM + $\Delta N_{\rm eff}$ FLRW/sound-horizon solver (`64`-pt / `96`-pt Gauss-Legendre in `float64`), combining DESI DR2 `13`-point correlated BAO (`arXiv:2503.14738`), compressed CMB shift parameters $(\theta_*, \omega_b, \omega_{bc})$, and CMB Silk-damping $N_{\rm eff} = 2.99 \pm 0.17$.
- **Live `CLASS v3.4.5.0` Cross-Validation (`max_rel_err = 3.57 × 10^-4` across $\Delta N_{\rm eff} \in [0, 0.50]$):**

| $\Delta N_{\rm eff}$ | $N_{\rm eff}$ | `CLASS` $r_d$ (Mpc) | `CLASS` $r_{s,*}$ (Mpc) | `CLASS` $z_{\text{rec}}$ | `CLASS` $\theta_s$ | `JAX` FP64 Max Rel Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `3.044` | `147.0971` | `144.5313` | `1088.784` | `0.01045041` | `1.97 × 10^-5` |
| `0.15` | `3.194` | `146.3492` | `143.7891` | `1088.919` | `0.01039769` | `1.06 × 10^-4` |
| `0.30` | `3.344` | `145.6142` | `143.0598` | `1089.054` | `0.01034589` | `1.60 × 10^-5` |
| `0.50` | `3.544` | `144.6537` | `142.1068` | `1089.232` | `0.01027820` | `3.57 × 10^-4` |

- **4-Chain Strict-`FP64` `BlackJAX` NUTS Posterior (`10,000` draws, `0` divergences, `max Split R-hat = 1.000345`, `min ESS = 2,958.6`, `21.34 s`):**
  - $\Omega_m = 0.29589 \pm 0.00399$, $H_0 = 69.282 \pm 0.504\text{ km s}^{-1}\text{ Mpc}^{-1}$, $\omega_b = 0.022300 \pm 0.000139$, unconstrained $N_{\rm eff} = 3.2088 \pm 0.0792$.
  - **Physical Extra-Radiation Bound ($\Delta N_{\rm eff} \ge 0$):** **$\Delta N_{\rm eff} \le 0.2973$ at $95\%$ CL** (strictly satisfying $\Delta N_{\rm eff} \le 0.30$!).
  - **Acoustic Sound-Horizon Shift:** $r_d(\Delta N_{\rm eff} = 0) = 147.3922\text{ Mpc} \to r_d(+0.30) = 145.9064\text{ Mpc}$ ($\Delta r_d = -1.4858\text{ Mpc}$, $\partial \ln r_d / \partial \ln N_{\rm eff} = -0.10779$).
  - **Link to `u1_lmu_ltau` Thermalization:** For a light $U(1)_{L_\mu - L_\tau}$ $Z'$ reaching kinetic equilibrium with $\nu_\mu, \nu_\tau$ ($g_{\mu-\tau} \gtrsim 4\times 10^{-4}$), $\Delta N_{\rm eff} \le 0.297$ at $95\%$ CL excludes $M_{Z'} \lesssim 10\text{ MeV}$ (Escudero et al. 2019, JHEP 03 (2019) 071), cleanly severing the light-$Z'$ $(g-2)_\mu$ corner while leaving heavy-TeV $Z'$ ($M_{Z'} \gtrsim 1\text{ TeV}$, $\Delta N_{\rm eff} \approx 0$) governed by flavor + LHC + trident data.

### 1.7 Planted Statistical & Covariance Mutant Kills (`4/4 KILLED`, `>= 3/3` Required)

| Mutant ID | Corruption Injected | Fail-Closed Guard Triggered | Status |
| :--- | :--- | :--- | :---: |
| `transposed_corr_matrix` | Asymmetric correlation perturbation `C[i,j] += 0.08 * s_i * s_j` | `cov_guard_transpose_asymmetry` (`rel_asym = 8.0e-2 > 1.0e-12`) | **KILLED** |
| `zeroed_charm_loop_nuisance` | Collapsed hadronic widths `sigma_a0 = sigma_a1 = 0` (`+19.54` spurious $\Delta\chi^2$ bias) | `charm_nuisance_zeroed_violation` (stdlib) & nuisance floor guard | **KILLED** |
| `fp32_truncation_injection` | IEEE-754 `float32` covariance inversion on multi-scale `BR(Bs->mumu)` + angular block | `fp32_truncation_residual_violation` (`raw_res_f32 = 1e30`, `corr_res_f32 = 4.74e-5 >> 1e-10`) | **KILLED** |
| `non_converged_sampler` | Injected `max_split_rhat = 1.18`, `max_ks = 0.14` | `two_sampler_rhat_violation` + `two_sampler_ks_violation` | **KILLED** |

---

## Part 2 — Track 4 Read-Only Sandbox (`PhysProof` `Lean v4.36.0 -> v4.37.0` + `TauCeti` Migration Audit)

Executed strictly inside ephemeral `U1` Colab `/tmp/physproof-v437-sandbox` (shallow clone of `PhysProof` `@335e1ce4393f`, `2026-12-17`; zero edits to any local workspace).

### 2.1 Live `PhysProof` Inventory & `v4.37.0` Toolchain Dry-Run

- **Source Pin:** `leanprover/lean4:v4.36.0` · **Target Tested:** `Lean (version 4.37.0, x86_64-unknown-linux-gnu, commit 8ace68f13a4e75a6...)`, `Lake version 5.0.0-src+8ace68f`.
- **Corpus Snapshot:** `10,861` `.lean` files (`2,656,483` LOC): `8,917` pure-`Init` / zero-Mathlib files, `1,944` Mathlib-dependent files, `59` `sorry`s across `27` files, `76` `axiom` declarations across `38` files, `2` `native_decide`/`bv_decide` files (`LiveAxiomInventory.lean`, `AssertNativeCount.lean`), `74` `maxHeartbeats` overrides.
- **`lakefile.toml` Compatibility (`v4.37.0`):** `lake check-build` with `lean-toolchain` bumped to `leanprover/lean4:v4.37.0` exited **`0`** (`0` schema warnings or errors across `PhysProof`, `EllipticPdes`, `OAI`, `OAIMath`, and `piso-audit`).
- **Empirical `leanprover/lean4:v4.37.0` Compilation Dry-Run (`20/20 PASS`, `0` Warnings, `0` Deprecations, `0` Errors):**
  - `PhysProof/Util/{ProjectScope, AssertPureKernel, ZeroAxiomKit}.lean` (`3/3` PASS, `0w/0d/0e`, `1.68 s`)
  - **All `11/11` zero-Mathlib `PhysProof/Validation/RawData/*.lean` modules PASS (`0w/0d/0e`, `9.00 s`):** `MicroKernel`, `E4DischargeCore`, `AlphaRecoilTabletopCert`, `CmsDimuonBMinusLCert`, `CosmologyLDLCert`, `LandauerRawTrajectoryCert`, `LvkKerrAreaCert`, `NeutrinoOscillationPoissonCert`, `NistBell2015Cert`, `QpuShotCert`, `StorzSuperconductingBellCert`. *(The remaining `2/13` files in `Validation/RawData/` — `BellBridge.lean` and `RawDataDischarge.lean` — import `Mathlib` and follow the lockstep `mathlib4 v4.37.0` bump.)*
  - **All `3/3` `PhysProof/Targets/TheoryCerts/*` modules PASS (`0w/0d/0e`, `1.73 s`):** `Contract.lean`, `Mvw2Pilot/Cert.lean`, `UvZPrimeLeptoquark/Cert.lean`.
  - Standalone checks `PhysProof/Axioms/DegenerateStatements.lean` and `PhysProof/ThirdParty/DeepMind/Chaitin/{Pairing, Syntax}.lean` (`3/3` PASS, `0w/0d/0e`).

### 2.2 Upstream `v4.37.0` Ecosystem & `Connection.lean` / `TauCeti` Axiom-Diet Audit

| Upstream Dependency (`lakefile.toml`) | Current `PhysProof` Pin | Live `v4.37.0` Availability | Migration Action |
| :--- | :--- | :---: | :--- |
| `leanprover-community/mathlib4` | `v4.36.0` (`fc4f59e5`) | **`v4.37.0` tag LIVE** | Bump `rev = "v4.37.0"` + fetch `.olean` cache |
| `TauCetiProject/TauCeti` | `v4.36.0` (`d91980bd`) | **`v4.37.0` tag LIVE** (`main` on `v4.37.0`) | Bump `rev = "v4.37.0"`; note `public import` syntax in `TauCeti v4.37.0` |
| `leanprover/lean4-cli` (`Cli`) | `v4.36.0` (`50810f72`) | **`v4.37.0` tag LIVE** | Updates transitively via `lake update` |
| `mischa-thisness/physproof-system` (`PhysProofISA`, `PhysProofSoC`) | `1a09ef11` | **Already `Lean v4.37.0`** | Lockstep aligned on upgrade (`P7.2` unblocked) |

- **`PhysProof/Geometry/FiberBundle/Connection.lean` (`767` LOC) Exact Findings:**
  - **2 `sorry`s:** `horizontalLift_exists_unconditional` (L605–613) and `horizontalLift_unique` (L615–624).
  - **2 Fiber-Bundle Smoothness Placeholder Axioms:** `LieAlgValued1FormIsSmooth.placeholder` (`Connection.lean`) and `LieAlgValued2FormIsSmooth.placeholder` (`Curvature.lean`).
  - **Verified `TauCeti v4.37.0` Target Replacement:** `TauCeti.Geometry.Manifold.FiberBundle.Principal.Connection` (`structure IsConnectionForm`) and `TauCeti.Geometry.Manifold.FiberBundle.Principal.Connection.Horizontal.Lift` (`TauCeti.PrincipalBundle.IsConnectionForm.existsUnique_isHorizontalMap`, `exists_contMDiff_isHorizontalMap`, `horizontalLift`, `eq_horizontalLift`) exist verbatim at tag `v4.37.0` and directly retire both `Connection.lean` `sorry`s and both smoothness axioms!
- **Outbound `TauCeti` / `Physlib` PR Export Readiness (`4/4` Preset Slices from `tools/export_tauceti_pr.py`):**

| Preset Slice | Modules | Total LOC | `<= 1,000` LOC/file & `<= 3,000` LOC/PR | `sorry`s | Axioms | `native_decide` | Export Status |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `T1-1-mathlib-gaps` | `7/7` | `1,440` | PASS | `0` | `0` | `0` | **EXPORT READY** |
| `T1-2-forward-cone-gluing` | `5/5` | `2,415` | PASS | `0` | `0` | `0` | **EXPORT READY** |
| `T1-3-symplectic-noether` | `6/6` | `2,078` | PASS | `0` | `0` | `0` | **EXPORT READY** |
| `T1-4-physlib-quantum-sdp-lr` | `2/2` | `1,596` | PASS | `0` | `0` | `0` | **EXPORT READY** |
| **Total** | **`20/20`** | **`7,529`** | **PASS** | **`0`** | **`0`** | **`0`** | **`4/4` READY** |

### 2.3 Concrete `PhysProof` `v4.36.0 -> v4.37.0` Migration Checklist (`goals/Lean-v437.toml` `P3.2`)

1. **Toolchain & Manifest Bump:** Update `lean-toolchain` to `leanprover/lean4:v4.37.0` and bump `mathlib` + `TauCeti` `rev = "v4.37.0"` in `lakefile.toml`; run `lake update` + `lake exe cache get` on Colab High-RAM.
2. **Pure-Init Gate First (Already Green):** Confirm `11/11` `Validation/RawData/*` + `3/3` `Targets/TheoryCerts/*` compile with `0` warnings/deprecations (already empirically verified above).
3. **Vendored Library Check:** Verify `EllipticPdes` (`41` files), `OAI` (`869` files, previously patched `v4.34.1 -> v4.36.0`), and `OAIMath` against `mathlib4 v4.37.0` API diffs; watch the `74` `maxHeartbeats` overrides for tactic-timing drift.
4. **TauCeti `public import` Interop:** `TauCeti v4.37.0` uses Lean `v4.37` `public import` module headers; ensure `PhysProof/ThirdParty/DeepMind/GaugePiThree/Connections.lean` and `ConnectionAffineWitnesses.lean` elaborate cleanly against `TauCeti v4.37.0`.
5. **Retire `Connection.lean` `sorry`s & Smoothness Axioms:** Bridge `PhysProof.Geometry.FiberBundle.Connection` to `TauCeti.Geometry.Manifold.FiberBundle.Principal.Connection.Horizontal.Lift` (`IsConnectionForm.existsUnique_isHorizontalMap`, `horizontalLift`, `eq_horizontalLift`) to eliminate L613/L624 `sorry`s and both `LieAlgValued{1,2}FormIsSmooth.placeholder` axioms (`76 -> 74` axioms, `59 -> 57` sorrys).
6. **Lockstep Silicon Coupling (`P7.2`):** Verify `PhysProofISA` and `PhysProofSoC` (`physproof-system`, already on `v4.37.0`) against `RootGates` and all `3` build shards, then refresh the `.olean` release cache.
7. **Outbound `TauCeti` PRs:** Run `tools/export_tauceti_pr.py --preset all` against the upgraded `v4.37.0` tree (`4/4` slices already `0` sorry / `0` axiom / within LOC caps).

---

## First Unjustified Step & Verification Gate

- **First Unjustified Step (Class-C Boundary):** Off-kernel Class-C global `568`-observable `smelli` 2nd-order WET Taylor expansion + parameterized non-factorizable $q^2$-linear charm-loop nuisance prior ($a_0 + a_1 q^2 / m_B^2$, $\sigma_{a_0} = 0.30, \sigma_{a_1} = 0.50$) + compressed CMB/BAO $\Delta N_{\rm eff}$ likelihood (not formally verified in the Lean 4 kernel).
- **Local Verification Commands:** `python -m unittest tests.test_charm_loop_fp64_audit -v` and `python -m guards.spdx_audit --repo . --check-pyproject --check-source`.
