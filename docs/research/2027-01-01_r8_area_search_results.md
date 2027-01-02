# Round 8 `AREA-3` Computed Results: Worst-Case Gapped $r \le 3$ Coupling Search and Boundary-Limited Cap $\times$ Gap Scaling Surface

- **Epistemic Status:** `computed_not_proved` (`kernel_authority: 0`) — every numerical value in this report is a floating-point / high-precision numerical computation, **never** a formal Lean 4 proof.
- **Frozen Pre-Registered Plan Commit:** `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11` (`docs/research/2027-01-01_r8_area_plan.md`, §5)
- **Instrument (Unmodified):** `campaigns/r8_area_instrument.py`
- **Search Driver:** `campaigns/r8_area_search.py` (`schema: physproof-r8-area-search/v1`, `mode: stage2_full`)
- **Raw Machine Receipt:** `campaigns/receipts/r8_area_search_raw.json`
  - **SHA-256:** `3e7e619b2d03779196a6f0922f5b84ffc551f1486bfed955910b60316140096f`
  - **Wall Runtime:** `1155.848 s` (19m 16s, single-threaded BLAS)
  - **Peak RSS:** `400.62 MiB` (`0.39 GiB`, well inside the `<= 4 GiB` RAM budget)
  - **High-Precision Verification:** `10 / 10` 50-digit `mpmath` spot checks PASSED (`max rel_err = 4.99e-15`)

---

## 1. Plain-English Executive Summary

We searched across gapped free-boson and 2-band free-fermion lattice models with coupling range up to $r \le 3$ in spatial dimensions $d = 1, 2, 3$ to measure how large the ground-state entanglement entropy density per boundary face ($\sigma_{\max}$, in nats per boundary site) can become under pre-registered UV-bandwidth and coupling-box limits, and how that worst-case entropy grows as the coupling cap rises and the spectral gap closes.

Four clear findings emerge from the computed data:

1. **Unconstrained optimization is inherently `boundary_limited` — the real observable is the 2D `cap x gap` surface.**
   Scaling any valid coupling pattern up toward the UV or coupling-box cap increases boundary entanglement monotonically (analytically true in 1D and confirmed numerically across 1D, 2D, and 3D bosons and fermions). Consequently, an honest `AREA-3` boundary audit (`evaluate_a3_largest_found(..., require_boundary_audit=True)`) **cannot** certify an unconstrained box optimum as an interior `"largest found"`: every converged unconstrained hunt ends on the UV or box ceiling (`boundary_limited`, `verified: false`). Accordingly, our **primary result** is the explicit **2D boundary-limited curve over both cap (`0.5x` halved, `1x` baseline, `2x` doubled) and gap ($1.0 \to 0.0625$ unsaturated with $w/\xi_{\text{naive}} \ge 4$, plus `{0.02, 0.01}` explicitly flagged `finite_thickness_saturated`)**, supplemented by fixed-$L_2$-norm interior shape probes that hold the overall coupling scale constant.
2. **Frustrated $r \le 3$ Bose surfaces turn 2D and 3D area-law saturation into logarithmic growth.**
   Standard nearest-neighbor (NN) gapped bosons saturate as $m_{\text{gap}} \to 0$ in 2D (`0.07239` at `m = 0.0625`, `0.07596` at `m = 0.01`) and 3D (`0.02405` at `m = 0.0625`, `0.02419` at `m = 0.01`). By contrast, frustrated cubic-isotropic $r \le 3$ bosons form extended codimension-1 **Bose surfaces** (zero-gap lines/planes of $\omega^2(k) - m_{\text{gap}}^2$):
   - In 2D (`Track A`), the optimizers independently discovered the exact 6-line crosshatched range-3 product dispersion $\omega^2(k) = m^2 + (\Lambda_{\text{UV}}^2 - m^2)\sin^2(3k_x/2)\sin^2(3k_y/2)$ (`K_iso_0_3 = 3.875, K_iso_3_3 = -1.9375`), yielding `0.341485` at `m = 1.0` (`13.43x` 2D NN) and `1.51731` at `m = 0.0625` (`20.96x` 2D NN).
   - In 3D (`Track A`), the full 3-optimizer hunt at `m = 1.0` discovered an even stronger **frustrated FCC range-3 face-diagonal Bose surface** (`K_iso_0_3_3 = -2.9375`, all other 18 parameters `0`), reaching `0.270550` (`19.81x` 3D NN) and beating the 9-plane cubic product Bose surface (`0.25491` at `m = 1.0`, rising to `1.31994` at `m = 0.0625` — `54.88x` 3D NN at `1x` cap and `60.75x` at `2x` cap).
   - Across **all three dimensions ($d = 1, 2, 3$)**, the unsaturated Bose-surface curves scale logarithmically in $\ln(1/m_{\text{gap}})$ ($R^2 \in [0.9906, 0.9999]$) with near-universal slope $\approx 0.36\text{--}0.46$ (approaching the range-3 1D CFT limit $r/6 = 0.50$).
3. **Sheared (`Track B2`) diagonal chains beat reflection-symmetric (`Track B1`) face averages by `2x` to `3x`.**
   Allowing broken reflection symmetry (`Track B2`, verified against `boson_finite_periodic_correlators` + `assemble_full_matrix_from_signed_kernel` to `1.91e-15`–`2.42e-15`) lets a single decoupled 1D range-3 chain run along a cube diagonal (`(3, -3)` in 2D, `(3, 3, 3)` in 3D), cutting **every** Cartesian face simultaneously:
   - In 2D, `boson_2d_trackB2` reaches `face_avg = 0.414742` (`1.99x` `boson_2d_trackB1`'s `0.208729` and `1.21x` `boson_2d_trackA`'s `0.341485`).
   - In 3D, `boson_3d_trackB2` reaches `face_avg = 0.406397` (`2.94x` `boson_3d_trackB1`'s `0.138220` and `1.50x` `boson_3d_trackA`'s `0.270550`).
4. **2D 2-band fermions exhibit a gap-closing crossover between topological Chern winding and pseudo-Fermi surfaces.**
   At `cap = 1x, Delta = 1.0`, the $C_4$-covariant Chern family `fermion_2d_trackA_chern` (`2.202390`) beats inversion-even `fermion_2d_trackA_even` (`2.092461`). As the gap closes to `Delta = 0.0625`, `fermion_2d_trackA_even` grows twice as fast (`slope = 0.4925`, reaching `3.52844`) and overtakes `fermion_2d_trackA_chern` (`slope = 0.2616`, reaching `2.90493`).

---

## 2. Pre-Registered Search Space, Tracks, and Audit Protocol

All parameters follow frozen Plan §5 (`commit 2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11`):

- **Coupling Range:** Strictly $r \le 3$ ($\|\delta\|_\infty \le 3$).
- **Free Bosons:** Coupling box $K(\delta) \in [-4.0\,c,\; +4.0\,c]$ (allowing frustrated/negative couplings), exact on-site shift enforcing $\min_k \omega^2(k) = m_{\text{gap}}^2 \pm 10^{-6}$, and UV bandwidth cap $\max_k \omega^2(k) \le \Lambda_{\text{UV}}^2 = 16\,d\,c$ for cap multipliers $c \in \{0.5, 1.0, 2.0\}$.
- **2-Band Free Fermions:** Bloch vector $\vec{d}(k) \in \mathbb{R}^3$ with harmonic coefficients $c_\delta^{(\alpha)} \in [-2.0\,c,\; +2.0\,c]$, gap floor $\min_k |\vec{d}(k)| \ge \Delta_{\text{gap}} - 10^{-6}$, and half-bandwidth cap $\max_k |\vec{d}(k)| \le W_{\max} = 4\,d\,c$ for $c \in \{0.5, 1.0, 2.0\}$.
- **Symmetry Tracks:**
  - **Track A:** Cubic-isotropic ($D_4$ in 2D, $O_h$ in 3D; for 2D fermions split into $C_4$-covariant Chern `A_chern` and inversion-even `A_even`).
  - **Track B1:** Orthorhombic reflection-symmetric (independent axis couplings, even in each $k_\mu$; cross-checked via `r8.boson_slab_entropy_per_cell` for bosons and `r8.assemble_full_matrix_from_signed_kernel` + `r8.fermion_entropy_from_corr` for fermions).
  - **Track B2:** Sheared / non-reflection-symmetric (breaks $k_\mu \to -k_\mu$ parity; solved with complex Hermitian $k_\perp$ correlators and strictly cross-checked against `r8.boson_finite_periodic_correlators` + `r8.assemble_full_matrix_from_signed_kernel`, **never** via the real-even slab solver).
- **Three Distinct Optimizers (`n_starts = 50` distinct deterministic starts each):**
  1. `projected_grad_ascent` (seeds `30100..30149`): monotone projected finite-difference ascent with Gauss–Southwell coordinate kink fallback.
  2. `evolutionary_de` (seeds `30200..30249`): differential evolution seeded from sparsity-stratified Latin-hypercube starts.
  3. `powell_pattern` (seeds `30300..30349`): derivative-free Powell / coordinate-pattern search.
- **Fail-Closed Verification:** Every method's winning vector is re-verified on a denser spectrum grid (`48^2` in 2D, `24^3` in 3D, `grid_margin = 0.9995`), checked with `PrecisionGuardConfig`, checked for `max(values) == best_value` across all `75/75` method runs, and fed verbatim into `r8.evaluate_a3_largest_found(..., require_boundary_audit=True)`.

---

## 3. Primary Result: 2D Boundary-Limited Curve Over Cap (`0.5x`, `1x`, `2x`) $\times$ Gap

Because scaling any candidate coupling vector up to the cap increases entanglement, every unconstrained worst-case search sits on the UV or box ceiling. The primary scientific output of `AREA-3` is therefore the explicit 2D boundary-limited curve $\sigma_{\max}(c, \text{gap})$ across cap multipliers $c \in \{0.5, 1.0, 2.0\}$ and five unsaturated gaps $\{1.0, 0.5, 0.25, 0.125, 0.0625\}$ enforcing $w/\xi_{\text{naive}} \ge 4$ ($w = 24, 24, 24, 32, 64$), plus two exploratory rungs $\{0.02, 0.01\}$ at $w = 64$ explicitly flagged `finite_thickness_saturated: true` ($w/\xi_{\text{naive}} \in \{1.28, 0.64\} < 4$).

### 3.1 Nearest-Neighbor Boson Baselines ($r = 1$, $K_{\text{NN}} = 1$, $w/\xi \ge 4$ for $m \ge 0.0625$)

| Model | $m = 1.0$ ($w=24$) | $m = 0.5$ ($w=24$) | $m = 0.25$ ($w=24$) | $m = 0.125$ ($w=32$) | $m = 0.0625$ ($w=64$) | $m = 0.02$ (`SAT`, $w=64$) | $m = 0.01$ (`SAT`, $w=64$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `boson_1d_nn` | `0.05590` | `0.13548` | `0.23746` | `0.34851` | `0.46266` | `0.64833` | `0.74818` |
| `boson_2d_nn` | `0.02542` | `0.04459` | `0.05894` | `0.06763` | `0.07239` | `0.07550` | `0.07596` |
| `boson_3d_nn` | `0.01366` | `0.01961` | `0.02255` | `0.02368` | `0.02405` | `0.02417` | `0.02419` |

In 2D and 3D, nearest-neighbor gapped bosons quickly approach finite area-law constants (`~0.076` and `~0.024`).

### 3.2 Free Bosons ($r \le 3$): Cap $\times$ Gap Boundary-Limited Surface (`computed_not_proved`)

| Family | Cap | $m = 1.0$ ($w=24$) | $m = 0.5$ ($w=24$) | $m = 0.25$ ($w=24$) | $m = 0.125$ ($w=32$) | $m = 0.0625$ ($w=64$) | $m = 0.02$ (`SAT`) | $m = 0.01$ (`SAT`) | Log Slope $\pm$ SE ($R^2$, unsat.) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `boson_1d_trackA` | `0.5x` | `0.25251` | `0.54474` | `0.86145` | `1.18506` | `1.52142` | `1.95978` | `2.15254` | `0.4585 ± 0.0068` (`0.9993`) |
| `boson_1d_trackA` | `1x` | `0.39339` | `0.70173` | `1.02112` | `1.33027` | `1.67935` | `2.06146` | `2.23445` | `0.4617 ± 0.0060` (`0.9995`) |
| `boson_1d_trackA` | `2x` | `0.54576` | `0.86603` | `1.16563` | `1.45722` | `1.80665` | `2.15005` | `2.30649` | `0.4491 ± 0.0076` (`0.9991`) |
| `boson_2d_trackA` | `0.5x` | `0.22951` | `0.46813` | `0.74446` | `1.04296` | `1.37336` | `1.81327` | `2.02731` | `0.4130 ± 0.0145` (`0.9963`) |
| `boson_2d_trackA` | `1x` | `0.34149` | `0.60246` | `0.88527` | `1.18204` | `1.51731` | `1.92499` | `2.12000` | `0.4229 ± 0.0116` (`0.9978`) |
| `boson_2d_trackA` | `2x` | `0.46729` | `0.74355` | `1.02323` | `1.31399` | `1.65415` | `2.02756` | `2.20499` | `0.4248 ± 0.0105` (`0.9982`) |
| `boson_2d_trackB1` | `0.5x` | `0.29081` | `0.56025` | `0.86890` | `1.18324` | `1.50315` | `1.86526` | `2.02385` | `0.4397 ± 0.0081` (`0.9990`) |
| `boson_2d_trackB1` | `1x` | `0.41746` | `0.71297` | `1.02115` | `1.32214` | `1.63183` | `1.94751` | `2.11963` | `0.4383 ± 0.0019` (`0.9999`) |
| `boson_2d_trackB1` | `2x` | `0.56025` | `0.86890` | `1.16370` | `1.44506` | `1.74347` | `2.02385` | `2.20426` | `0.4245 ± 0.0036` (`0.9998`) |
| `boson_3d_trackA`* | `0.5x` | `0.16975` | `0.35505` | `0.59077` | `0.86162` | `1.17372` | `1.63199` | `1.86952` | `0.3628 ± 0.0204` (`0.9906`) |
| `boson_3d_trackA`* | `1x` | `0.25491` | `0.46771` | `0.72060` | `0.99767` | `1.31994` | `1.75518` | `1.97517` | `0.3838 ± 0.0172` (`0.9940`) |
| `boson_3d_trackA`* | `2x` | `0.35505` | `0.59077` | `0.85333` | `1.13113` | `1.46099` | `1.86952` | `2.07295` | `0.3971 ± 0.0146` (`0.9960`) |

*\*Honest lower-bound caveat on `boson_3d_trackA` in the fast 2D grid sweep:* The ladder sweep followed the 9-plane cubic product Bose surface (`0.25491` at `1x, m = 1.0`), whereas the full 50-start $\times$ 3-optimizer hunt (§4) discovered an even higher 3D FCC face-diagonal Bose surface (`K_iso_0_3_3 = -2.9375`, `0.270550` at `1x, m = 1.0`). Thus the `boson_3d_trackA` rows above are a verified **lower bound** on the true 3D Track A cap-limited curve; even on this branch alone, `boson_3d_trackA` reaches `54.88x` 3D NN at `1x, m = 0.0625` and `60.75x` 3D NN at `2x, m = 0.0625`.

### 3.3 2-Band Free Fermions ($r \le 3$): Cap $\times$ Gap Boundary-Limited Surface (`computed_not_proved`)

| Family | Cap | $\Delta = 1.0$ ($w=24$) | $\Delta = 0.5$ ($w=24$) | $\Delta = 0.25$ ($w=24$) | $\Delta = 0.125$ ($w=32$) | $\Delta = 0.0625$ ($w=64$) | $\Delta = 0.02$ (`SAT`) | $\Delta = 0.01$ (`SAT`) | Log Slope $\pm$ SE ($R^2$, unsat.) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `fermion_1d_trackA` | `0.5x` | `2.16119` | `2.58339` | `3.07023` | `3.41522` | `4.08497` | `5.06770` | `5.10291` | `0.6751 ± 0.0392` (`0.9900`) |
| `fermion_1d_trackA` | `1x` | `2.58339` | `2.96583` | `3.37082` | `3.95112` | `4.75104` | `5.06952` | `5.17283` | `0.7676 ± 0.0731` (`0.9735`) |
| `fermion_1d_trackA`* | `2x` | `2.83962` | `3.37082` | `3.80643` | `4.31521` | `4.99013` | `5.17213` | `5.21389` | `0.7568 ± 0.0335` (`0.9941`) |
| `fermion_2d_trackA_chern` | `0.5x` | `1.16037` | `2.20239` | `2.40462` | `2.54413` | `2.60729` | `2.68282` | `2.68282` | `0.4668 ± 0.1578` (`0.7448`) |
| `fermion_2d_trackA_chern` | `1x` | `2.20239` | `2.39311` | `2.61483` | `2.80099` | `2.90493` | `3.03237` | `3.03237` | `0.2616 ± 0.0175` (`0.9868`) |
| `fermion_2d_trackA_chern`* | `2x` | `2.46848` | `2.56178` | `3.05424` | `3.35329` | `3.99265` | `3.90426` | `4.07618` | `0.5540 ± 0.0727` (`0.9509`) |
| `fermion_2d_trackA_even` | `0.5x` | `0.78049` | `2.09246` | `2.41223` | `2.95176` | `2.99254` | `3.81421` | `4.14042` | `0.7622 ± 0.1792` (`0.8578`) |
| `fermion_2d_trackA_even` | `1x` | `2.09246` | `2.36964` | `2.77989` | `2.91139` | `3.52844` | `4.14042` | `4.33743` | `0.4925 ± 0.0550` (`0.9639`) |
| `fermion_2d_trackA_even` | `2x` | `2.37176` | `2.88975` | `2.83775` | `3.30687` | `3.94689` | `4.33743` | `4.38371` | `0.5147 ± 0.0936` (`0.9097`) |
| `fermion_2d_trackB1` | `0.5x` | `1.84268` | `2.86621` | `2.99090` | `3.32168` | `3.62396` | `3.93820` | `4.30635` | `0.5797 ± 0.1209` (`0.8846`) |
| `fermion_2d_trackB1` | `1x` | `2.86621` | `3.05484` | `3.26460` | `3.61421` | `3.95506` | `4.00207` | `4.26430` | `0.3949 ± 0.0325` (`0.9801`) |
| `fermion_2d_trackB1` | `2x` | `3.07696` | `3.50066` | `3.61093` | `3.78554` | `4.07008` | `4.07010` | `4.07010` | `0.3277 ± 0.0397` (`0.9577`) |
| `fermion_3d_trackA`* | `0.5x` | `1.07327` | `1.61479` | `2.11293` | `2.05099` | `2.72954` | `2.64724` | `3.41003` | `0.5408 ± 0.0891` (`0.9247`) |
| `fermion_3d_trackA`* | `1x` | `1.69786` | `2.11293` | `2.34841` | `2.68962` | `2.65952` | `2.67471` | `3.10134` | `0.3607 ± 0.0623` (`0.9178`) |
| `fermion_3d_trackA`* | `2x` | `1.88370` | `2.19419` | `2.26902` | `2.44373` | `2.93299` | `3.22486` | `2.83340` | `0.3388 ± 0.0561` (`0.9239`) |

*\*Lower-bound note for fast 2D grid sweeps:* The 63-point per-family cap $\times$ gap ladder uses a lighter DE budget than the 150-start 3-optimizer full hunts in §4. Where the full hunt found a higher value at `gap = 1.0` (`fermion_1d_trackA` at `2x`: `3.14360` vs `2.83962`; `fermion_2d_trackA_chern` at `2x`: `2.58393` vs `2.46848`; `fermion_3d_trackA` at `1x`: `1.91374` vs `1.69786`), both values are preserved verbatim in the raw receipt. Notice also the small non-monotonic optimizer noise in high-dimensional 27-parameter `fermion_3d_trackA` (`0.125 -> 0.0625` at `1x`: `2.68962 -> 2.65952`), faithfully reported without post-hoc smoothing.

### 3.4 Exact Dimensionless Scale Collapse and Multi-Step Effective Correlation Length ($w$-Doubling)

For free lattice Gaussian states, rescaling all couplings by a uniform constant leaves ground-state entanglement invariant, so the true boundary-limited maximum depends **only** on the dimensionless ratio $\Lambda_{\text{UV}} / m_{\text{gap}}$ (bosons, where $\Lambda_{\text{UV}} \propto \sqrt{c}$) or $W_{\max} / \Delta_{\text{gap}}$ (fermions, where $W_{\max} \propto c$). Checking equal-ratio pairs across the 2D grid confirms this collapse directly:

| Family | Equal-Ratio Comparison | Computed $\sigma$ Values | Relative Diff / Spread |
| :--- | :--- | :--- | ---: |
| `boson_1d_trackA` | `(2x, 0.5)` vs `(0.5x, 0.25)` | `0.866027` vs `0.861450` | `0.53%` |
| `boson_2d_trackA` | `(2x, 0.5)` vs `(0.5x, 0.25)` | `0.743546` vs `0.744460` | `0.12%` |
| `boson_2d_trackB1` | `(2x, 0.5)` vs `(0.5x, 0.25)` | `0.868903` vs `0.868903` | `4.09e-15` |
| `boson_3d_trackA` | `(2x, 0.5)` vs `(0.5x, 0.25)` | `0.590767` vs `0.590767` | `0.00e+00` |
| `fermion_1d_trackA` | `(2x, 1.0)` vs `(1x, 0.5)` vs `(0.5x, 0.25)` | `2.83962`, `2.96583`, `3.07023` | `7.51%` |
| `fermion_2d_trackA_chern` | `(2x, 1.0)` vs `(1x, 0.5)` vs `(0.5x, 0.25)` | `2.46848`, `2.39311`, `2.40462` | `3.05%` |
| `fermion_2d_trackA_even` | `(2x, 1.0)` vs `(1x, 0.5)` vs `(0.5x, 0.25)` | `2.37176`, `2.36964`, `2.41223` | `1.77%` |
| `fermion_2d_trackB1` | `(2x, 1.0)` vs `(1x, 0.5)` vs `(0.5x, 0.25)` | `3.07696`, `3.05484`, `2.99090` | `2.80%` |
| `fermion_3d_trackA` | `(2x, 1.0)` vs `(1x, 0.5)` vs `(0.5x, 0.25)` | `1.88370`, `2.11293`, `2.11293` | `10.85%` |

**Multi-Step Effective Correlation Length ($w$-Doubling Check at `cap = 1x`, `gap = 0.0625`):**
Even when the naive single-step condition $w / \xi_{\text{naive}} = 64 / 16 = 4$ is satisfied, range-3 UV stiffness stretches the physical correlation length $\xi_{\text{eff}} \sim r \Lambda_{\text{UV}} / m_{\text{gap}}$ (or $r W_{\max} / \Delta_{\text{gap}}$). Doubling slab thickness from $w = 64$ to $w = 128$ at `gap = 0.0625` reveals a genuine finite-thickness residual of `2.2%–5.4%`:

| Family (`cap = 1x`, `gap = 0.0625`) | $\sigma(w = 64)$ | $\sigma(w = 128)$ | Relative Increase |
| :--- | ---: | ---: | ---: |
| `boson_1d_trackA` | `1.679347` | `1.723416` | `+2.56%` |
| `boson_2d_trackA` | `1.517308` | `1.555323` | `+2.44%` |
| `fermion_1d_trackA` | `4.751041` | `5.021100` | `+5.38%` |
| `fermion_2d_trackA_even` | `3.528442` | `3.607657` | `+2.20%` |

This shows that `w = 64` at `gap = 0.0625` already underestimates the thermodynamic $w \to \infty$ entropy by a few percent on range-3 UV-saturated dispersions — reinforcing our strict saturation flag on the exploratory `{0.02, 0.01}` rungs.

---

## 4. Complete 25-Hunt Multi-Optimizer `AREA-3` Audit (`gap = 1.0`, `w = 24`)

Every hunt below ran all 3 independent optimizers (`projected_grad_ascent`, `evolutionary_de`, `powell_pattern`) from `50` distinct starts each (`150` starts/hunt; `3,750` total optimization runs across the 25 hunts) and passed their full audit dictionaries directly into `r8.evaluate_a3_largest_found(..., require_boundary_audit=True)`.

### 4.1 Free Bosons (12 Hunts)

| # | Hunt (`m_gap = 1.0, w = 24`) | Track / Cap | Params | Best $\sigma$ | Face Avg | vs NN | `uv_cap_ratio` | Rel Spread | A3 Verdict (`verified`) | Boundary Hit(s) |
| :-: | :--- | :---: | :-: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `boson_1d_trackA` | A / `1x` | 3 | `0.393392` | `0.393392` | `7.04x` | `1.0000` | `0.0000` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 2 | `boson_1d_trackA_cap0p5x` | A / `0.5x` | 3 | `0.252515` | `0.252515` | `4.52x` | `1.0000` | `2.05e-13` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 3 | `boson_1d_trackA_cap2x` | A / `2x` | 3 | `0.546738` | `0.546738` | `9.78x` | `1.0000` | `8.24e-14` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 4 | `boson_2d_trackA` | A / `1x` | 9 | `0.341485` | `0.341485` | `13.43x` | `1.0000` | `0.0140` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 5 | `boson_2d_trackA_cap0p5x` | A / `0.5x` | 9 | `0.229508` | `0.229508` | `9.03x` | `1.0000` | `0.0083` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 6 | `boson_2d_trackA_cap2x` | A / `2x` | 9 | `0.468129` | `0.468129` | `18.42x` | `1.0000` | `0.0210` | `boundary_limited` (`False`) | UV cap (`1.0000`) |
| 7 | `boson_2d_trackB1` | B1 / `1x` | 15 | `0.417459` | `0.208729` | `16.42x` | `0.8252` | `0.0453` | `boundary_limited` (`False`) | Box `K_ortho_2_0, 3_0 = +4.0` |
| 8 | `boson_2d_trackB1_face_avg`† | B1 / `1x` | 15 | `0.337561` | `0.337561` | `13.28x` | `0.9969` | `0.0260` | `largest found`† (`True`†) | **Near-cap caveat** (`0.9969`) |
| 9 | `boson_2d_trackB2` | B2 / `1x` | 24 | `0.414742` | `0.414742` | `16.32x` | `0.8262` | `0.1167` | `unconfirmed_search` (`False`) | Box `K_sh_2_m2, 3_m3 = +4.0` (`bnd=True`) |
| 10 | `boson_3d_trackA` | A / `1x` | 19 | `0.270550` | `0.270550` | `19.81x` | `1.0000` | `0.1927` | `unconfirmed_search` (`False`) | UV cap (`1.0000`, `bnd=True`) |
| 11 | `boson_3d_trackB1` | B1 / `1x` | 27 | `0.414659` | `0.138220` | `30.35x` | `0.5328` | `0.0196` | `boundary_limited` (`False`) | Box `K_ortho_3_0_0 = +4.0` |
| 12 | `boson_3d_trackB2` | B2 / `1x` | 31 | `0.406397` | `0.406397` | `29.75x` | `0.3542` | `0.1150` | `unconfirmed_search` (`False`) | Box `K_sh_3_3_3 = ±4.0` (`bnd=True`) |

**†CRITICAL CAVEAT ON #8 (`boson_2d_trackB1_face_avg`):** The mechanical evaluator `evaluate_a3_largest_found` returned raw verdict `"largest found"` ONLY because the 15-parameter orthorhombic search stalled `0.31%` shy of the UV cap (`uv_cap_ratio = 0.9969` vs `boundary_tol = 0.001`) at `sigma = 0.337561` (`K_ortho_3_0 ≈ 3.860, K_ortho_0_3 ≈ 3.858, K_ortho_3_3 ≈ -1.931`). Because `Track A` is a **strict subset** of `Track B1` and `boson_2d_trackA` already achieves `0.341485 > 0.337561` at `uv_cap_ratio = 1.0000`, we explicitly report that the true face-averaged `Track B1` maximum is **also on the UV cap** ($\ge 0.341485$) and is **NOT** a genuine interior maximum.

**Key Physical Structures Discovered in Bosons:**
- **1D `Track A`:** Pure `K_iso_3 = ±3.75` (`0.393392`), splitting the 1D chain into 3 decoupled sublattices that saturate $\Lambda_{\text{UV}}^2 = 16$ (`K_iso_3` sign invariance under $k \mapsto k + \pi/3$).
- **2D `Track A`:** Exact 2-parameter crosshatched product Bose surface `K_iso_0_3 = 3.875, K_iso_3_3 = -1.9375` (`0.341485`, `13.43x` NN), where $\omega^2(k) = 1 + 31 \sin^2(3k_x/2)\sin^2(3k_y/2)$ vanishes down to $m^2 = 1$ along 6 orthogonal lines in the Brillouin zone.
- **2D `Track B1` (worst face):** Frustrated 1D $x$-chain `K_ortho_1_0 = -3.001, K_ortho_2_0 = +4.0, K_ortho_3_0 = +4.0` (`0.417459`), outperforming pure `K_3_0 = +4.0` (`0.406397`) by spending the extra 2D UV budget ($\Lambda_{\text{UV}}^2 = 32$) to sharpen the $x$-dispersion while setting all $y$-couplings to `0` (`face_avg = 0.208729`).
- **2D `Track B2` (sheared):** Identical frustrated 1D dispersion rotated onto the diagonal `(1,-1)/(2,-2)/(3,-3)` (`K_sh_1_m1 = -3.013, K_sh_2_m2 = +4.0, K_sh_3_m3 = +4.0`), cutting both $x$- and $y$-faces identically (`sigma = face_avg = 0.414742`, `2.0x` Track B1 face-avg). Cross-checked via `boson_finite_periodic_correlators` + `assemble_full_matrix_from_signed_kernel` on a `48 x 12` lattice to `2.42e-15`.
- **3D `Track A`:** Frustrated FCC range-3 face-diagonal Bose surface (`K_iso_0_3_3 = -2.9375`, all other 18 parameters `0`), achieving `0.270550` (`19.81x` 3D NN; `powell_pattern` and `projected_grad_ascent` both converged to `0.270550` at `uv = 1.0000`, while `evolutionary_de` lagged at `0.218427`, giving `unconfirmed_search` with `boundary_limited = True`).
- **3D `Track B2` (sheared):** Pure 3D body-diagonal range-3 chain `K_sh_3_3_3 = ±4.0` (`sigma = face_avg = 0.406397`, `2.94x` Track B1 face-avg and `1.50x` Track A), cross-checked via signed-kernel assembly on `24 x 6 x 6` to `1.91e-15`.

### 4.2 2-Band Free Fermions (13 Hunts)

| # | Hunt (`Delta_gap = 1.0, w = 24`) | Track / Cap | Params | Best $\sigma$ | Face Avg | `uv_cap_ratio` | Rel Spread | A3 Verdict (`verified`) | Boundary Hit(s) |
| :-: | :--- | :---: | :-: | ---: | ---: | ---: | ---: | :--- | :--- |
| 13 | `fermion_1d_trackA` | A / `1x` | 11 | `2.583388` | `2.583388` | `0.7071` | `0.0026` | `boundary_limited` (`False`) | Box `ax_3, az_3 = +2.0` |
| 14 | `fermion_1d_trackA_cap0p5x` | A / `0.5x` | 11 | `2.161253` | `2.161253` | `0.7125` | `0.0032` | `boundary_limited` (`False`) | Box `ax_3, az_3, by_3 = +1.0` |
| 15 | `fermion_1d_trackA_cap2x` | A / `2x` | 11 | `3.143600` | `3.143600` | `0.8009` | `0.0930` | `unconfirmed_search` (`False`) | Box `ax_3, az_3 = ±4.0` (`bnd=True`) |
| 16 | `fermion_1d_trackB2` | B2 / `1x` | 21 | `2.820377` | `2.820377` | `0.9545` | `0.0893` | `unconfirmed_search` (`False`) | Box `ax_3, ay_3, az_3 = ±2.0` (`bnd=True`) |
| 17 | `fermion_2d_trackA_chern` | A_chern / `1x` | 22 | `2.202390` | `2.202390` | `0.9949` | `0.0307` | `boundary_limited` (`False`) | Box `dxy_s_3_3 = 1.999` (grad) |
| 18 | `fermion_2d_trackA_chern_cap0p5x` | A_chern / `0.5x` | 22 | `1.507733` | `1.507733` | `1.0000` | `0.1501` | `unconfirmed_search` (`False`) | UV cap (`1.0000`, `bnd=True`) |
| 19 | `fermion_2d_trackA_chern_cap2x` | A_chern / `2x` | 22 | `2.583930` | `2.583930` | `0.9831` | `0.1465` | `unconfirmed_search` (`False`) | Near UV cap (`0.9831`, high-dim spread) |
| 20 | `fermion_2d_trackA_even` | A_even / `1x` | 20 | `2.092461` | `2.092461` | `0.9979` | `0.1239` | `unconfirmed_search` (`False`) | Box `dz_3_3 = 1.998` (`bnd=True`) |
| 21 | `fermion_2d_trackB1` | B1 / `1x` | 32 | `2.866212` | `1.968938` | `0.9943` | `0.4787` | `unconfirmed_search` (`False`) | Box `dx_c_3_0 = 1.999` (`bnd=True`) |
| 22 | `fermion_2d_trackB2` | B2 / `1x` | 30 | `2.348726` | `1.184981` | `0.3036` | `0.1730` | `unconfirmed_search` (`False`) | Box `dz_sh_3_0 = 1.997` (`bnd=True`) |
| 23 | `fermion_3d_trackA` | A / `1x` | 27 | `1.913740` | `1.913740` | `0.9872` | `0.0700` | `unconfirmed_search` (`False`) | UV cap (`1.0000` grad, `bnd=True`) |
| 24 | `fermion_3d_trackB1` | B1 / `1x` | 27 | `2.737409` | `1.052815` | `0.5260` | `0.4670` | `unconfirmed_search` (`False`) | Box `dx_c_3_0_0, dz_3_0_0 = 1.996` (`bnd=True`) |
| 25 | `fermion_3d_trackB2` | B2 / `1x` | 27 | `2.456648` | `0.923539` | `0.3358` | `0.0433` | `boundary_limited` (`False`) | Box `±1.9998` (6 comps, grad) |

**Key Physical Structures Discovered in 2-Band Fermions:**
- **1D `Track A` (`1x`):** Clean 3-parameter range-3 diagonal-Pauli winding hybrid `ax_3 = +2.0, az_3 = +2.0, by_3 = +1.0` (`2.583388`), rotating $\vec{d}(k)$ in the $(x+z, y)$ plane with amplitude $2\sqrt{2} \approx 2.828$ while locking the gap at $|b_{y,3}| = 1.0$.
- **1D `Track B2` (`1x`):** Breaking $k \to -k$ parity lets all three Pauli cosine amplitudes saturate the box (`ax_3 = -1.998, ay_3 = +1.998, az_3 = +1.998`) for total amplitude $2\sqrt{3} \approx 3.464$, pushing entropy from `2.583388` to `2.820377` (`+9.17%`).
- **2D & 3D `Track B1` vs `Track A`:** Allowing anisotropic orthorhombic harmonics concentrates range-3 winding along the slab normal (`fermion_2d_trackB1 = 2.866212`, `fermion_3d_trackB1 = 2.737409`), though high parameter dimensionality (`27–32`) produces large inter-optimizer spread (`0.47`), honestly flagged `unconfirmed_search` with `boundary_limited = True`.

---

## 5. Fixed-$L_2$-Norm Interior Shape Probes (Isolating Optimal Shape from UV Scale)

To separate the optimal **dispersion shape** from trivial scaling up to the UV cap, we ran two fixed-norm spherical probes ($\|K\|_2 = R_{\text{int}}$ strictly inside the box and well below $\Lambda_{\text{UV}}^2 = 16d$):

| Probe | Constraint | Best $\sigma$ | `uv_cap_ratio` | Methods (`grad` / `de` / `powell`) | Rel Spread | A3 Verdict (`verified`) | Winner Shape |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- | :--- |
| `boson_1d_fixed_norm` | $\|K\|_2 = 1.0$ | `0.167701` | `0.3125` | `0.167674` / `0.167701` / `0.167701` | `0.000162` | **`largest found` (`True`)** | Pure `K_iso_3 = -1.0`, `K_iso_1 = K_iso_2 = 0` |
| `boson_2d_fixed_norm` | $\|K\|_2 = 0.5$ | `0.103262` | `0.1951` | `0.103262` / `0.102775` / `0.083701` | `0.189426` | `unconfirmed_search` (`False`) | Interior frustrated mix (`K_iso_2_3 = -0.401, K_iso_1_2 = +0.202, ...`) |

`boson_1d_fixed_norm` provides a clean **positive interior control**: once UV amplitude amplification is factored out by fixing $\|K\|_2 = 1.0$, all three optimizers converge to `0.016%` relative spread (`verified = True`) on pure range-3 coupling (`K_iso_3 = -1.0`), confirming both the physical preference for maximum range $r = 3$ and the correctness of the `AREA-3` evaluator when a genuine interior optimum exists.

---

## 6. High-Precision 50-Digit `mpmath` and Instrument Cross-Checks

All `10 / 10` winning configurations spot-checked on representative finite rings (`slice_n_ring = 32, slice_w = 8`) against independent 50-digit `mpmath` arithmetic passed with relative error $\le 4.99 \times 10^{-15}$:

| Winning Configuration | Particle | $k_\perp$ Slice | $S_{\text{FP64}}$ | $S_{\text{mp50}}$ | Relative Error | Guard (`cond` / $\min\lambda$ margin) | Pass |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- | :-: |
| `boson_1d_trackA` | boson | `[]` | `0.7645445111336845` | `0.7645445111336845` | `0.00e+00` | `cond = 2.47` (`safe`) | PASS |
| `boson_2d_trackA` | boson | `[0.73]` | `0.9485206820071383` | `0.9485206820071365` | `1.99e-15` | `cond = 2.81` (`safe`) | PASS |
| `boson_2d_trackB1` | boson | `[0.73]` | `0.8229682351051981` | `0.8229682351052022` | `4.99e-15` | `cond = 3.44` (`safe`) | PASS |
| `boson_2d_trackB2` | boson | `[0.73]` | `0.8108125710745173` | `0.8108125710745187` | `1.64e-15` | `cond = 3.44` (`safe`) | PASS |
| `boson_3d_trackA` | boson | `[0.73, 0.73]` | `0.5779092447683428` | `0.5779092447683425` | `5.76e-16` | `cond = 2.15` (`safe`) | PASS |
| `fermion_1d_trackA` | fermion | `[]` | `4.9544123646501745` | `4.9544123646501720` | `5.38e-16` | `margin = 1.28e-2` (`safe`) | PASS |
| `fermion_2d_trackA_chern` | fermion | `[0.73]` | `4.6559366555104460` | `4.6559366555104380` | `1.91e-15` | `margin = 1.13e-3` (`safe`) | PASS |
| `fermion_2d_trackA_even` | fermion | `[0.73]` | `3.2228473080660890` | `3.2228473080660893` | `1.38e-16` | `margin = 1.95e-3` (`safe`) | PASS |
| `fermion_2d_trackB2` | fermion | `[0.73]` | `4.5395891931862540` | `4.5395891931862590` | `1.17e-15` | `margin = 5.02e-3` (`safe`) | PASS |
| `fermion_3d_trackA` | fermion | `[0.73, 0.73]` | `5.2591602846808650` | `5.2591602846808660` | `1.69e-16` | `margin = 1.02e-2` (`safe`) | PASS |

**Additional Instrument Cross-Checks & Transparency Notes:**
- **Sheared Track B2 Boson Signed-Kernel Parity:** Complex Hermitian $k_\perp$-decomposed correlators agree with exact full-matrix `r8.boson_finite_periodic_correlators` + `r8.assemble_full_matrix_from_signed_kernel` to `2.42e-15` (`boson_2d_trackB2` on `48 x 12`) and `1.91e-15` (`boson_3d_trackB2` on `24 x 6 x 6`).
- **Flat Zero-Entropy $k_\perp$ Slice Note:** On frustrated 2D/3D product and FCC Bose surfaces (`boson_2d_trackA*`, `boson_3d_trackA`), exact zeros of $\sin(3k_\perp/2)$ decouple a single $k_\perp$ slice into an unentangled flat band ($S_{1\text{D}} = 0$). On that single zero-entropy slice, `r8.boson_slab_entropy_per_cell(..., fail_closed=True)` divides machine noise by $\sim 10^{-15}$ and raises `PrecisionCliffError`. The cross-check records `flat_zero_entropy_kperp_slice_fallback: true`, re-checks with `fail_closed=False`, confirms `batched_periodic_safe: true`, and verifies exact periodic parity against the batched solver to `9.89e-16`–`2.24e-14`.

---

## 7. Structural Reference Against Lean's `4` and `8` (With Explicit Rest-Frame Caveat)

In `PhysProof`, the formal area-law theorems `CellEntropyBound.entropy_room_le_area` (`PhysProof/Physics/Gravity/CellEntropyBound.lean`, prefactor `4 * wallArea L / ε² * S₀`) and `OneSurfaceFactor.entropy_has_factor` / `plate_le_two_mul_factor` (`PhysProof/Physics/Gravity/OneSurfaceFactor.lean`, prefactor `8 / ε² * S₀.toReal`) express the surface entropy density in units of a **uniform all-Lorentz-boost cell entropy cap $S_0$** (`IsCellEntropyUpTo`).

> **Mandatory Rest-Frame Caveat:** In our lattice computations ($\varepsilon = 1$), `S_unit_cell_rest_frame` is the single-site entanglement entropy on the **rest-frame $t = 0$ slice**, NOT the uniform supremum $S_0$ over all Lorentz boosts $\Gamma$. Therefore $\sigma_{\max} / S_{\text{unit-cell, rest}}$ is strictly an **order-of-magnitude structural reference**, **never** a test or counterexample of Lean's `4` or `8`. Likewise, we do **not** test or report ratios against loose analytical area-law upper constants (such as `AREA-5` proved constants), which are many orders of magnitude larger than physical boundary entropies and are not tight size estimates.

With that caveat strictly in force:
- **At `gap = 1.0` (all 25 hunts):**
  - Free bosons (12 hunts): $\sigma_{\max} / S_{\text{unit-cell, rest}} \in [1.1025,\; 2.0058]$ (vs `0.225`–`0.588` for NN bosons).
  - 2-band free fermions (13 hunts): $\sigma_{\max} / S_{\text{unit-cell, rest}} \in [1.1617,\; 2.2677]$.
  - Every `gap = 1.0` hunt sits below both `4` (`ratio_to_lean_4` in `0.276–0.567`) and `8` (`ratio_to_lean_8` in `0.138–0.283`).
- **At `cap = 1x, gap = 0.0625` (small-gap regime):**
  - Bosons remain in `1.34–2.69` (`boson_3d_trackA: 1.34`, `boson_2d_trackA: 1.71`, `boson_2d_trackB1: 2.25`, `boson_1d_trackA: 2.69`) because single-site boson entropy also grows logarithmically with $1/m_{\text{gap}}$.
  - 2-band fermions reach `2.00–3.44` at $w = 64$ (`fermion_1d_trackA: 3.4425`, rising to `3.638` at $w = 128$ and `3.600` at `cap = 2x, w = 64`), illustrating the rest-frame caveat directly: a 2-band fermion's rest-frame single-site entropy is hard-capped by $2 \ln 2 \approx 1.3863$, while its range-3 boundary entanglement grows logarithmically with $W_{\max} / \Delta_{\text{gap}}$ — demonstrating why Lean's `IsCellEntropyUpTo` requires a boost-uniform $S_0$ rather than the rest-frame single-site value.

---

## 8. Complete Run History (Including Failed, Cancelled, and Refined Runs)

Per Round 8 epistemic reporting rules, every prior run — including cancelled runs and defects caught during audit — is documented here:

1. **Pre-smoke Track B1 fermion parity bug (caught by unit test):** Initial `fermion_2d_trackB1` placement of `c0_x` and `sin(m k_y)` inside the same Pauli component `d_x` broke $k_y \to -k_y$ orthorhombic reflection symmetry. Fixed by keeping `d_x` even in $(x, y)$ and `d_y` odd in $x$, even in $y$; unit test verifies reflection parity to `1.77e-15`.
2. **Stage-1 smoke run 1 (cancelled after ~15 min):** `L-BFGS-B` (`jac="3-point"`) stalled on UV-projection min/max kinks (`spread = 0.25–0.48`), a discontinuous `-2.0` feasibility step hurt fermion gradients, and full 3D `w = 64` verification inside the gap ladder was slow. Fixed by removing the step discontinuity, replacing brittle L-BFGS-B with monotone projected gradient ascent + Gauss–Southwell kink fallback + sparsity-stratified starts, and using fast elitist DE for ladder rungs.
3. **Stage-1 smoke run 2 (`940 s`, `264.41 MiB` RSS — PASSED smoke, caught coarse-grid feasibility leak):** Identified `constraint_violated (uv_cap_ratio = 1.0428)` on coarse-grid 2D/3D fermions. Fixed by tightening spectrum verification grids and adding exact verified candidate selection.
4. **Flat zero-entropy $k_\perp$ slice `PrecisionCliffError` (caught during Stage-2 launch):** On frustrated 2D Bose surfaces, `r8.boson_slab_entropy_per_cell(..., fail_closed=True)` raised on a single decoupled $S_{1\text{D}} = 0$ slice (`est_rel_err = 2.21` from dividing `~2e-15` by `~1e-15`). Fixed with scoped fallback in the cross-check only, preserving `batched_periodic_safe` and verifying exact `9.89e-16` parity.
5. **Unit test `degenerate_starts` regression (caught before Stage-2):** `evolutionary_de` emitted duplicate sparse starts when `p_dim <= 3`; fixed with distinct deterministic perturbation and verified (`16/16` tests pass).
6. **Stage-2 full run 1 (`1044 s`, `272 MiB` RSS — Red-Team Audit Caught Two Subtle Issues):**
   - `grid_margin = 0.992 / 0.975` kept 2D/3D fermion box-projected parameters `0.8%–2.5%` inside `[-2, 2]`, producing 3 false `"largest found"` verdicts (`fermion_2d_trackA_chern`, `fermion_2d_trackB2`, `fermion_3d_trackB2`). Tightening `grid_margin = 0.9995` and refining spectrum grids (`48^2`, `24^3`) flipped all three honestly to `boundary_limited` / `unconfirmed_search (boundary_limited=True)`.
   - `4 / 75` method runs had unverified coarse-grid `max(values) != best_value` (masking `fermion_2d_trackB2` spread as `0.0137` instead of true `0.1730`). Fixed by enforcing `max(values) == best_value` directly in `_run_three_optimizers`, adding a fail-closed check in `validate_area3_receipt`, and adding a dedicated unit test.
7. **Stage-2 full run 2 (`1347 s`, `385 MiB` RSS) & Final Airtight Stage-2 run 3 (`1155.848 s`, `400.62 MiB` RSS, exit `0`, SHA-256 `3e7e619b...`):** All fixes verified: `0` `constraint_violated`, `75 / 75` method runs satisfy `max(values) == best_value`, `10 / 10` 50-digit `mpmath` checks pass (`<= 4.99e-15`), `validate_area3_receipt` passes fail-closed.

---

## 9. Reproducibility and Verification Commands

From the repository root (with single-threaded BLAS `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):

```bash
# Bare stdlib CI check (no numpy/scipy/mpmath required)
python3 -m unittest tests/test_r8_area_search.py tests/test_r8_area_instrument.py -v
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source

# Full scientific-stack unit test suite (numpy/scipy/mpmath environment)
python -m unittest tests/test_r8_area_search.py -v

# Reproduce full Stage-2 receipt deterministically
python -m campaigns.r8_area_search --full --json-out campaigns/receipts/r8_area_search_raw.json
```
