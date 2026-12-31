# GPU-5 Pilot Plan — Single-Set Variance & Smearing Scaling in 4D de Sitter Spacetime (for CHAIN-6)

- **Lane:** `GPU-5` (`physproof-forge`, branch `gemini/r6-gpu-5`)
- **Date Committed:** `2026-12-30` (committed before any Colab GPU session launch)
- **Epistemic Boundary:** `kernel_authority == 0`. Every numerical result produced by this lane is strictly labelled **"computed, not proved"** (`epistemic_label == "computed_not_proved"`). No formal kernel proof is claimed; the outputs calibrate against CHAIN-6's exact expectation integrals and measure realization-to-realization scatter to determine which single-set concentration theorem is worth attempting in Lean.

## 1. Scientific Questions

1. **CHAIN-6 Exact Calibration:** On the flat-slice 4D de Sitter causal diamond $D = I^+(p) \cap I^-(x_{\text{tip}})$ with $H = 1$, $p = (-2, \vec{0})$, $x_{\text{tip}} = (-1, \vec{0})$, metric $g_{\mu\nu}(y) = (H t)^{-2} \eta_{\mu\nu}$ ($R = 12 H^2 = 12$, exact diamond volume $V_D = \frac{4\pi}{3}(\ln\frac{9}{8} - \frac{1}{9}) \approx 0.027947292182$, matching `DeSitterFourDimensionalCurvatureLimit.lean`), does our IEEE-754 FP64 Poisson sprinkling and 64-bit bit-parallel (`uint64_t` `__popcll`) causal interval counter:
   - match an independent pure-Python `int.bit_count()` reference engine with `0` integer discrepancies,
   - reproduce the exact past-layer expectations $\mathbb{E}[N_k(x_{\text{tip}})]$ ($k = 0, 1, 2, 3$) and CHAIN-6 calibration means of $B_\rho^{(4)}(1)(x_{\text{tip}})$ at $\rho \in \{10^3, 10^4, 10^5, 10^6\}$ (`-4.0578, -5.1911, -5.6685, -5.8694` $\to -6.0$), and
   - reproduce the exact Sorkin / Benincasa–Dowker / Belenchia–Benincasa–Dowker (`arXiv:1001.2725`, `arXiv:1510.04656`) smearing identity $\mathbb{E}[B_{\rho,\epsilon}^{(4)}(1)(x_{\text{tip}})] = \bar{B}_{\epsilon\rho}^{(4)}(1)(x_{\text{tip}})$ across effective densities $\rho_k = \epsilon\rho \in \{10^3, 10^4, 10^5, 10^6\}$?
2. **Realization-to-Realization Scatter & Smearing Scaling up to $N = 10^6$ Dots:** Across densities from $\rho = 10^3$ up to $E[N] = 10^6$ dots ($\rho \approx 3.578 \times 10^7$) and smearing scales $\epsilon = (\ell/\ell_k)^4 \in [10^{-5}, 1]$:
   - how strongly do single sprinklings scatter (SD, variance, IQR, 5%–95% quantiles, skewness, excess kurtosis) for the single-tip operator $B_{\rho,\epsilon}^{(4)}(\phi)(x_{\text{tip}})$ ($\phi \equiv 1$, $\phi_{\text{w}} = t + 1 + x_1^2$, $\phi_{\text{nz}} = 1 + x_1^2$), the compact-interior Einstein–Hilbert action estimator $\hat{I}_{\text{EH},\epsilon}(C; K)$ on $K = \{t \in [-1.45, -1.25], \|\vec{x}\| \le 0.12\} \subset D$ (matching CHAIN-6 Theorem 9, pure bulk $\int_K R \, dV = 12 V_K$), and the full-diamond Benincasa–Dowker action $S_{\text{BD},\epsilon}^{(4)}(C)$ and $\hat{I}_{\text{EH},\epsilon}(C; D) = \frac{2}{\sqrt{\rho}} S_{\text{BD},\epsilon}^{(4)}(C)$;
   - what are the empirical scaling exponents $(\gamma, \beta)$ in $\operatorname{SD} \propto \rho^{\gamma} \epsilon^{\beta}$ and the resulting critical smearing threshold $\alpha_c = \gamma / \beta$ for $\epsilon(\rho) \propto \rho^{-\alpha}$ so that both bias and single-set variance vanish simultaneously as $\rho \to \infty$?

## 2. Quantitative Pilot Gate (`PilotRegistration`)

- **Queue & Hardware Lock:** Executed strictly through `campaigns/r6_gpu_queue.py::R6GpuQueue` (`PaidSession`-only rental, `U1 -> U2 -> U3`, strictly `H100 -> A100` for `fp64` — `T4`, `L4`, `G4`, `TPU` forbidden, single zero-PII telemetry stream labelled `U1|U2|U3`).
- **Planned Pilot Budget Cap:** `<= 8.0 CU` (strictly `<= 9.0 CU` and `<= 10.0 CU` pilot ceiling; reserves strictly untouched).
- **Queue-Enforced Quantitative Metric & Threshold:**
  - `metric_name`: `"pilot_checks_passed"`
  - `comparison_op`: `">="`
  - `threshold`: `5.0` (all five quantitative checks below must pass simultaneously)
- **The Five Quantitative Checks:**
  1. `oracle_bit_exact`: `0` integer discrepancies (`max_int_diff == 0`) on single-tip out-degrees $n(y_i, x_{\text{tip}})$, full-diamond interval histograms $N_n(C)$, and interior-cylinder histograms $N_{K,n}(C)$ against the independent pure-Python `int.bit_count()` oracle on calibration sprinklings ($N = 280$ and $N = 1{,}000$), with FP64 relative error `<= 1e-12`.
  2. `filter_equiv`: At $\rho = 10^6$ ($E[N] \approx 27{,}947$), the Chernoff-verified de Sitter volume pre-filter + early-exit bit-parallel action matches unfiltered full bit-parallel counting with `0` integer discrepancies on $n \le 3$ and $n \le 500$ and relative error `<= 1e-12` at $\epsilon = 0.1$.
  3. `chain6_calibration`: All individual layer expectations $\mathbb{E}[N_0..N_3]$ and unsmeared/smeared CHAIN-6 calibration means (`-4.0578, -5.1911, -5.6685, -5.8694`) satisfy `|z| <= 3.5`, and the high-SNR smeared anchor ($\rho = 10^6, \rho_k = 10^3, \epsilon = 10^{-3}, M = 200$) matches `-4.0578` within `<= 15%` relative error.
  4. `throughput_n1e6`: Pilot completes `>= 5` independent realizations at $E[N] = 10^6$ dots (single-tip operator + untruncated interior-box $K$ action + unsmeared full-diamond action) and `20` untruncated realizations at $E[N] = 10^5$, projecting the full production sweep in `<= 250.0 CU` (`<= 50%` of GPU-5's `500 CU` ceiling).
  5. `clean_and_budget`: `0` non-finite values (`NaN`/`Inf`), GPU verified `h100` or `a100`, pilot spend `<= 10.0 CU`, and confirmed VM teardown with `0` leaked machines.

## 3. STOP Criterion

Stop immediately and do NOT run the production sweep if ANY of the following occurs:
- `pilot_checks_passed < 5`, OR
- Any non-zero integer discrepancy vs the stdlib bit-parallel oracle or unfiltered bit-parallel cross-check, OR
- Any calibration failure (`|z| > 4.0`) or FP64 hardware lock breach or non-finite value, OR
- Projected production sweep exceeds `400.0 CU` (`80%` of GPU-5's `500 CU` ceiling) without a verified algorithmic fix, OR
- Any unconfirmed VM stop or shared-ledger halt occurs.
