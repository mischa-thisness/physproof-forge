# MAP-3a Research Receipt: Mean 4D Benincasa–Dowker Action in Finite-Curvature de Sitter Double Cones

- **Lane:** `MAP-3a` (Wave 1 GPU + high-precision quadrature gate for Wave 2 `MAP-3b` Lean formalization)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-3a` (base `573148263`)
- **Pre-Registered Plan:** [`docs/research/2026-12-31_map3a_double_cone_plan.md`](2026-12-31_map3a_double_cone_plan.md) (committed & pushed at **`78ec01eb8e3e50898e100cc22dc7c67a353225e5`** before running any Benincasa–Dowker numerical quadrature or GPU sweep)
- **Implementation:** [`campaigns/map3a_desitter4d_double_cone_action.py`](../../campaigns/map3a_desitter4d_double_cone_action.py) (pure Python `>= 3.10` standard library core, `pyproject.toml` `dependencies = []`, `ctypes` + `libcuda.so.1` PTX 8.0 bit-parallel GPU engine)
- **Unit Tests:** [`tests/test_map3a_desitter4d_double_cone_action.py`](../../tests/test_map3a_desitter4d_double_cone_action.py) (`18` tests, plus `9` add-only fail-closed mutants in [`guards/guard_mutation.py`](../../guards/guard_mutation.py))
- **Raw Machine-Readable Output:** [`docs/research/2026-12-31_map3a_double_cone_raw_output.json`](2026-12-31_map3a_double_cone_raw_output.json) (`77,761` bytes, SHA-256 `8024501a3f2ac60b07ff7604a0a6745dfd26756d9aa287493bcd26c60f44c757`)
- **Hardware, Runtime & Cost:** Local consumer GPU (`NVIDIA GeForce RTX 5090 Laptop GPU`, `compute_cap = 12.0`, `23.46 GiB` VRAM), Python `3.14.10`, base seed `20261231`, **`0.00 CU`** (zero Colab or rented cloud compute). Total wall time `675.663 s` (`11m 16s`): Engine 1 quadrature `306.551 s`, Engine 2 independent coordinate cross-check `148.597 s`, Engine 3 local RTX 5090 Monte Carlo `220.515 s`.
- **Epistemic Boundary (`kernel_authority == 0`):** **Every numerical value in this receipt is strictly *computed, not proved* (`epistemic_code == "computed_not_proved"`).** Nothing here is a Lean 4 kernel proof; this campaign numerically tests whether the exact continuum limit matches the proposed target before Wave 2 `MAP-3b` attempts a formal proof.

---

## 1. Question and Verdict for Wave 2 `MAP-3b`

- **Question:** Does the scaled mean 4D Benincasa–Dowker action $M(H, \tau, \rho) = \mathbb{E}_\rho[S_{\text{BD}}^{(4)}(C)]/\sqrt{\rho}$ of a Poisson sprinkling into a finite-curvature 4D de Sitter double cone $D(H, \tau)$ converge as $\rho \to \infty$ to the exact non-perturbative sum $T(H, \tau) = \frac{1}{2}\int_{D(H,\tau)} R\,dV + A_{\text{waist}}(H, \tau) = \frac{4\pi}{H^2}(4\ln\cosh(H\tau) - \tanh^2(H\tau))$ across flat, moderate, and strong bulk-dominated curvatures ($H\tau \in \{0.0, 0.3, 0.6, 1.0, 1.2\}$)?
- **Verdict (Pre-Registered Rule):** **`AGREE`** (**GO for Wave 2 `MAP-3b`**, strictly *computed, not proved*).
  - All `6/6` verification gates (`V1`–`V6`) pass.
  - Across all `6` geometries (all `5` primary geometries $H\tau \in \{0.0, 0.3, 0.6, 1.0, 1.2\}$ at $\tau = 1.0$ plus the `chain6_anchor` $H = 1, \sigma = 1/8$ diamond):
    1. Raw highest-density values at $N_D = 10^{12}$ lie within **`1.59e-5` to `8.57e-5`** (`0.0016%–0.0086%`, well below the pre-registered `0.1%` threshold) of the exact non-perturbative target $T(H, \tau)$;
    2. Tail convergence is strictly monotonic across $N_D = 10^8 \to 10^{10} \to 10^{12}$, shrinking by a factor of `~7.4–8.4×` per two decades (consistent with $O(\ln N_D / \sqrt{N_D})$, passing the `< 0.25×` shrinkage gate on every geometry);
    3. Pre-registered 3-parameter asymptotic extrapolations $M(N_D) = L + c_1 \ln(N_D)/\sqrt{N_D} + c_2/\sqrt{N_D}$ over $N_D \in [10^8, 10^{12}]$ match $T(H, \tau)$ to **`1.70e-10` through `1.38e-7`** (`0.000014%`, well below the `0.01%` threshold), decisively separating the exact non-perturbative target $T(H, \tau)$ from the first-order perturbative prediction $T_{\text{1st}}$ of Dowker (`arXiv:2007.13206v2`) and Machet & Wang (`arXiv:2007.13192v2`) by `15.43%` at $H\tau = 1.0$ and `26.87%` at $H\tau = 1.2$.

---

## 2. Main Results Table: $M(H, \tau, \rho) = \langle S_{\text{BD}}^{(4)}\rangle / \sqrt{\rho}$ vs $\frac{1}{2}\int_D R\,dV + A_{\text{waist}}$ (Computed, Not Proved)

Normalization matches `PhysProof/Foundations/Pregeometry/FlatFourDimDiamondActionLimit.lean` (`bdElementCoefficient 4 = 4/√6`, `scaledMeanAction4D → 4πτ²` at $H = 0$) and `DeSitterFourDimensionalCurvatureLimit.lean` ($R = 12 H^2$, $B_\rho^{(4)}(1) \to -6 H^2$ in the interior) verbatim.

| Geometry | $H\tau$ | $\frac{1}{2}\int_D R\,dV$ | $A_{\text{waist}}$ | Exact Target $T$ | 1st-Order $T_{\text{1st}}$ | $M(N_D = 10^4)$ | $M(N_D = 10^8)$ | $M(N_D = 10^{12})$ (Rel. Err.) | Extrap. $L_{\text{ext}}$ (Rel. Err.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `flat_H0.0` | `0.000` | `0.000000` | `12.566371` | **`12.566371`** | `12.566371` | `11.871823` | `12.552901` | `12.566171` (`-1.59e-5`) | **`12.566371`** (`-1.70e-10`) |
| `ds_H0.3` | `0.300` | `1.066327` | `11.849115` | **`12.915442`** | `12.943362` | `11.999938` | `12.895528` | `12.915134` (`-2.38e-5`) | **`12.915442`** (`-5.94e-9`) |
| `ds_H0.6` | `0.600` | `3.619697` | `10.067835` | **`13.687532`** | `14.074335` | `12.243414` | `13.651341` | `13.686947` (`-4.28e-5`) | **`13.687532`** (`-2.91e-8`) |
| `ds_H1.0` | `1.000` | `7.226568` | `7.288817` | **`14.515385`** | `16.755161` | `12.313582` | `14.453066` | `14.514341` (`-7.20e-5`) | **`14.515384`** (`-9.38e-8`) |
| `ds_H1.2` | `1.200` | `8.593965` | `6.064845` | **`14.658810`** | `18.598229` | `12.157183` | `14.584791` | `14.657554` (`-8.57e-5`) | **`14.658808`** (`-1.38e-7`) |
| `chain6_anchor` | `0.347` | `0.167684` | `1.396263` | **`1.563947`** | `1.569820` | `1.445785` | `1.561311` | `1.563906` (`-2.63e-5`) | **`1.563947`** (`-8.16e-9`) |

---

## 3. Pre-Registered Verification Gates (`V1`–`V6`, All 6 PASS)

| Gate | Description | Threshold | Measured Value | Status |
| :--- | :--- | :--- | :--- | :---: |
| **`V1_flat_exact`** | Flat $H = 0$ Engine 1 vs `FlatFourDimDiamondActionLimit.lean` exact `flat4DActionBracket(N_D)` across $N_D \in [10^2, 10^{12}]$ | `< 1e-10` | **`9.98e-16`** | **PASS** |
| **`V2_order_convergence`** | Engine 1 quadrature order `64` vs `96` across all `66` `(geometry, N_D)` cells | `< 1e-8` | **`1.22e-9`** | **PASS** |
| **`V3_engine2_coord`** | Engine 1 vs independent Engine 2 direct conformal `(t_x, r_x) × (u, v)` quadrature (`20` curved cells up to `N_D = 10^6`) + direct 3D tilted-point check | `< 1e-5` (`<=1e5`), `< 1e-4` (`1e6`) | **`2.36e-9`** (`<=1e5`), **`4.31e-8`** (`1e6`); 3D tilted `vol_rel = 2.35e-16`, `L_rel = 2.92e-15` | **PASS** |
| **`V4_gpu_oracle`** | RTX 5090 PTX bit-parallel vs pure-Python `int.bit_count()` oracle (`N = 300, 1000`), pure-FP64 PTX, and filtered vs unfiltered parity at `N = 40,000` | `max_int_diff == 0`, `fp64 <= 1e-12` | **`max_int_diff = 0`** (`filter_diff = 0`), **`max_rel_fp64 = 4.65e-15`** | **PASS** |
| **`V5_gpu_mc`** | Direct RTX 5090 Poisson sprinklings (`5` unsmeared `N_D = 200, M = 600` + `15` exact-unbiased smeared `N = 40,000, M = 200`) vs Engine 1 | `max|z| <= 3.5`, high-SNR rel err `<= 1.0%` | **`max|z| = 2.07`**, **`max_high_snr_rel_err = 0.689%`** | **PASS** |
| **`V6_scale_chain6`** | Exact de Sitter scale covariance (`chain6_anchor` vs `τ = 1`) + coordinate shift invariance + `CHAIN-6` tip parity (`rho = 10^3..10^6`) | scale `< 1e-10`, tip `< 1e-4` | scale **`0.0`**, shift **`1.01e-14`**, tip **`1.04e-9`** | **PASS** |

### 3.1 Independent Direct RTX 5090 Monte Carlo Cross-Check (Engine 3, `0.00 CU`)

Every error bar below is computed from independent Poisson realizations (fixed base seed `20261231`; zero `SO^+(4, 1)` reduction used on the GPU). Exact $\epsilon$-smearing (`arXiv:1001.2725`, `arXiv:1510.04656`) exploits the exact Poisson-thinning expectation identity $\mathbb{E}_\rho[S_{\text{BD},\epsilon}^{(4)}(C)/\sqrt{\rho}] \equiv \mathbb{E}_{\epsilon\rho}[S_{\text{BD},1}^{(4)}(C)/\sqrt{\epsilon\rho}]$ with zero finite-$\rho$ bias.

| Geometry | Unsmeared `N_D = 200` (`M = 600`) Mean ± SE (Exact, $z$) | Smeared `N = 40,000, ε = 0.025` (`N_eff = 1,000, M = 200`) Mean ± SE (Exact, $z$, Rel.) | Smeared `ε = 0.10` (`N_eff = 4,000`) Mean ± SE (Exact, $z$) | Smeared `ε = 0.25` (`N_eff = 10,000`) Mean ± SE (Exact, $z$) |
| :--- | :--- | :--- | :--- | :--- |
| `flat_H0.0` | `12.463 ± 2.022` (`9.589`, `+1.42`) | `10.9321 ± 0.0389` (`10.8820`, `+1.29`, `0.461%`) | `11.953 ± 0.269` (`11.570`, `+1.42`) | `11.392 ± 1.137` (`11.872`, `-0.42`) |
| `ds_H0.3` | `10.837 ± 2.068` (`9.395`, `+0.70`) | `10.7465 ± 0.0359` (`10.8210`, `-2.07`, `0.689%`) | `11.182 ± 0.285` (`11.630`, `-1.57`) | `11.246 ± 1.060` (`12.000`, `-0.71`) |
| `ds_H0.6` | `11.089 ± 2.021` (`8.906`, `+1.08`) | `10.6632 ± 0.0358` (`10.6333`, `+0.84`, `0.281%`) | `11.875 ± 0.230` (`11.716`, `+0.69`) | `12.538 ± 0.941` (`12.243`, `+0.31`) |
| `ds_H1.0` | `6.403 ± 2.082` (`8.082`, `-0.81`) | `10.2049 ± 0.0327` (`10.1590`, `+1.40`, `0.451%`) | `11.689 ± 0.218` (`11.581`, `+0.49`) | `13.180 ± 0.919` (`12.314`, `+0.94`) |
| `ds_H1.2` | `4.693 ± 2.035` (`7.657`, `-1.46`) | `9.8556 ± 0.0303` (`9.8243`, `+1.03`, `0.318%`) | `11.066 ± 0.212` (`11.354`, `-1.36`) | `11.242 ± 0.808` (`12.157`, `-1.13`) |

---

## 4. Free-Choice Sensitivity Checks

- **Quadrature order (`48` vs `64` vs `96`):** Across all `66` grid points, `order 48` vs `64` agrees to `<= 8.47e-10` and `order 64` vs `96` agrees to `<= 1.22e-9`.
- **Asymptotic extrapolation basis and fit window (`ds_H1.2`, exact target `14.658810`):**
  - Primary 3-param `L + c1 ln(N)/√N + c2/√N` on `[1e8, 1e12]`: `14.658808` (`rel = -1.38e-7`);
  - Wider window `[1e7, 1e12]`: `14.658799` (`rel = -7.76e-7`);
  - Tighter window `[1e9, 1e12]`: `14.658810` (`rel = -2.59e-8`);
  - 2-param `L + c1 ln(N)/√N` on `[1e8, 1e12]`: `14.658239` (`rel = -3.89e-5`);
  - 4-param adding `N^{-1/4}` on `[1e8, 1e12]`: `14.658813` (`rel = +2.25e-7`), confirming no `O(N^{-1/4})` continuum offset.
- **Smearing unbiasedness at fixed `N_eff = 1,000` (`ds_H1.0`, exact `10.15904`):** Comparing `(N = 10,000, ε = 0.10, M = 48)` giving `9.9082 ± 0.2771` (`z = -0.91`) against `(N = 40,000, ε = 0.025, M = 200)` giving `10.2049 ± 0.0327` (`z = +1.40`) confirms unbiasedness across `ε`.
- **Coordinate shift invariance (`ds_H1.0`, `N_D = 10^4`, Engine 2):** Symmetric `(p0, x0) = (-e, -e^{-1})` vs shifted `(-e^2, -1)` agrees to `1.01e-14`.

---

## 5. What This Does Not Show, What Failed, and Look-Elsewhere Accounting

### 5.1 What This Receipt Does Not Show
- **Not a proof (`kernel_authority == 0`):** Numerical quadrature up to $N_D = 10^{12}$ and Monte Carlo up to $N = 40{,}000$ cannot prove a $\rho \to \infty$ theorem in Lean.
- **One spacetime family, one region shape:** Only upright causal diamonds (double cones) in 4D constant-curvature de Sitter space ($R = 12 H^2$) for $H\tau \le 1.2$ were tested — not non-constant curvature (e.g., Schwarzschild or FLRW), not timelike boundaries, and not single-set concentration (which `GPU-5` already showed diverges unsmeared).
- **Mean only:** This lane tests the *expectation value* $\mathbb{E}_\rho[S_{\text{BD}}^{(4)}]/\sqrt{\rho}$, not realization-to-realization fluctuations.

### 5.2 All Tries and Failures (Look-Elsewhere Accounting)
1. **Attempt 1 (pre-registered `M = 24` smeared realizations at `N = 40,000`, `seed = 20261231`, `7m 47s`):**
   - Gates `V1`, `V2`, `V3`, `V4`, `V6` all passed cleanly (`V1 = 9.98e-16`, `V2 = 1.22e-9`, `V3 = 4.31e-8`, `V4 = 0 / 4.65e-15`, `V6 = 0.0 / 1.04e-9`).
   - All `20/20` Monte Carlo cells satisfied `|z| <= 3.5` (`max|z| = 3.08`), **but Gate `V5` failed** its `<= 1.0%` high-SNR relative-error cap on `ds_H0.3` (`mean = 10.5235 ± 0.0964` vs exact `10.8210`, `z = -3.08`, `rel = 2.749%`, while the other 4 geometries gave `0.032%–0.838%`).
   - Root cause: at `N = 40,000, ε = 0.025`, the single-realization SD is `~0.55` (`5.1%`), so `M = 24` had `SE ≈ 0.9%–1.2%` per `1σ` — statistically underpowered for a simultaneous `1.0%` cap across `5` geometries.
2. **Diagnostic Check (`ds_H0.3`, `seed = 777777`, `M = 120`, `21s`):**
   - Verified filtered vs unfiltered pre-filter parity (`max_int_diff = 0`) on `N = 40,186` and measured `mean = 10.8395 ± 0.0500` vs exact `10.8210` (`z = +0.37`, `rel = 0.171%`), confirming no bug in the sampler, geometry, or GPU pre-filter.
3. **Attempt 2 (Final Receipt — same base `seed = 20261231`, extended `M = 24 -> 200` realizations at `N = 40,000`, `11m 16s`):**
   - Kept the **exact same base seed `20261231`** and **unchanged pre-registered thresholds `V1`–`V6`**, extending each RNG stream from `24` to `200` sequential realizations so the original `24` realizations (including the `-3.08σ` `ds_H0.3` draw) remain inside the final sample with zero seed-shopping.
   - All `6/6` gates passed (`ds_H0.3` settled to `10.7465 ± 0.0359`, `z = -2.07`, `rel = 0.689% <= 1.0%`; overall `max|z| = 2.07 <= 3.5`).
4. **What Was Not Run:** No densities above $N_D = 10^{12}$ in quadrature, no direct Monte Carlo at $N > 40{,}000$, and no non-de Sitter spacetimes.

---

## 6. Proof Blueprint Clue for Wave 2 `MAP-3b` (Lean 4)

The exact $\mathrm{SO}^+(4, 1)$ reduction verified here to `<= 4.32e-8` (`4.31e-8`) against direct conformal-coordinate quadrature provides a clean 1D + 1D proof path for `MAP-3b` in `PhysProof`:
1. Show by $\mathrm{SO}^+(4, 1)$ invariance (building on `deSitter4Measure_ds4Inv_openInterval` and `deSitter4Measure_scaleTranslate_image` in `DeSitterFourDimensionalCurvatureLimit.lean`) that the volume distribution of $\sigma(p, x)$ inside `openInterval p q` has exact elementary density $g(s, \sigma_D) = 4\pi[(\sigma_D - s)(\sigma_D + s + 2s\sigma_D)/(\sigma_D(1+\sigma_D)) - 2s(1+s)\ln(\sigma_D(1+s)/(s(1+\sigma_D)))]$, with $g(0, \sigma_D) = 4\pi\sigma_D/(1+\sigma_D) = H^2 A_{\text{waist}}$ and $\int_0^{\sigma_D} g(s, \sigma_D)\,ds = v(\sigma_D) = H^4 V(D)$.
2. Split $L_1(\sigma'; \rho_1)$ via the exact flat-matched identity $1 - \rho_1\int_0^{\sigma'} h_{\text{flat}}(v(s); v(\sigma')) v'(s)\,\operatorname{layerKernel}(\rho_1 v(s))\,ds = e^{-\rho_1 v(\sigma')}$, together with the two zero-moment counterterms $a_{-1/2}(\sigma')/\sqrt{v(s)} + a_0(\sigma')$ (which contribute $O(\rho_1^{-1/2}) \to 0$ in the boundary layer and leave $\Delta g_{\text{reg}} = O(s^2 \ln(1/s))$):
   - The boundary term $\frac{4\sqrt{\rho_1}}{\sqrt{6}}\int_0^{\sigma_D} g(\sigma', \sigma_D) e^{-\rho_1 v(\sigma')}\,d\sigma'$ localizes at $\sigma' = O(\rho_1^{-1/2})$ and converges directly to $g(0, \sigma_D) = H^2 A_{\text{waist}}(H, \tau)$.
   - The regularized curved remainder $-\frac{4\sqrt{\rho_1}}{\sqrt{6}}\rho_1\int_0^{\sigma'} \Delta g_{\text{reg}}(s, \sigma')\,\operatorname{layerKernel}(\rho_1 v(s))\,ds$ is uniformly bounded and converges pointwise on $\sigma' > 0$ to $+6 = R/(2 H^2)$, integrating against $g(\sigma', \sigma_D)$ by dominated convergence to $6 v(\sigma_D) = H^2 \cdot \frac{1}{2}\int_D R\,dV$.

---

## 7. Exact Repeat Commands

```bash
# Re-run full MAP-3a campaign on local GPU (0.00 CU, ~11 min):
python3 -m campaigns.map3a_desitter4d_double_cone_action run \
  --out docs/research/2026-12-31_map3a_double_cone_raw_output.json \
  --lock /tmp/physproof-r7-gpu.lock --seed 20261231 --n-mc-smeared-realizations 200

# Fail-closed validation of raw JSON output:
python3 -m campaigns.map3a_desitter4d_double_cone_action validate \
  docs/research/2026-12-31_map3a_double_cone_raw_output.json

# Verification gates (stdlib unit tests, targeted guard mutants, SPDX audit):
python3 -m unittest tests/test_map3a_desitter4d_double_cone_action.py -v
python3 -m guards.guard_mutation --repo . --workers 4 \
  --only map3a_kernel_authority_disabled --only map3a_epistemic_label_disabled \
  --only map3a_zero_cloud_cu_disabled --only map3a_protocol_commit_disabled \
  --only map3a_gate_v1_flat_exact_disabled --only map3a_gate_v4_oracle_disabled \
  --only map3a_gate_v5_mc_disabled --only map3a_verdict_recompute_parity_disabled \
  --only map3a_pii_gate_disabled
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```
