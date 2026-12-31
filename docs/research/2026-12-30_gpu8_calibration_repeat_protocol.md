# GPU-8 Fixed-Beforehand Calibration Repeat Protocol: 18D `affine_ensemble_5x` In-Distribution False-Rejection Test

- **Lane:** `GPU-8` (`physproof-forge`, branch `gemini/r6-gpu-8`, base `37ec04f`)
- **Date Pre-Registered:** `2026-12-30` (committed and pushed in its own standalone commit BEFORE executing any repeat trial)
- **Epistemic Status:** Strictly **`class_c_empirical_quarantined`** (`trust_tier = "class_c_empirical_unverified_by_kernel"`, `kernel_authority = 0`). Every number produced by this campaign is **"computed, not proved"** and carries zero Lean 4 or `nanoda_lib` kernel authority.
- **Zero-Tampering Commitment:** Every threshold, simulator parameter, estimator hyperparameter, trial count, and seed schedule below is frozen in this commit. **The threshold will NOT be moved, hyperparameters will NOT be tuned to pass, no run or trial will be filtered or dropped, and the raw result will be reported verbatim whether `affine_ensemble_5x` passes or fails the `5.0%` gate.**

---

## 1. Prior Failure Under Investigation (`10 / 150` vs. `<= 5.0%`)

In the `2026-12-28` re-measurement (`docs/research/2026-12-28_empirical_and_metal_remeasurement_receipt.{md,json}`, Section 7.2, raw output `u1_sbi_18d.json` SHA-256 `98ec7a6a27bffcccc9c65cd4dff961d7e972f6e4fc53e55f96ef6cbcee595ff0`, executed by `wave2/sbi_flow_boed_18d.py::build_u3_sbi_flow_training_script` at commit `5ff313c`, byte-identical to `37ec04f`):

- Live `flavio==2.8.0` + `wilson==2.5.2` anchored `6` of `28` observables (the remaining `22` come from seeded random linear-quadratic matrices, `param_dim = 18`, `obs_dim = 28`).
- `cfm_flow_matching` passed all `4/4` validator gates with `6 / 150` true in-distribution cases rejected (`id_false_rejection_rate = 0.04000 <= 0.05`, exact Clopper–Pearson 95% CI `[0.01482, 0.08503]`, `id_median_chi2 = 13.575`).
- **`affine_ensemble_5x` failed the in-distribution false-rejection gate** with **`10 / 150`** true cases rejected (`id_false_rejection_rate = 0.06667 > 0.05`, `id_median_chi2 = 14.821`, `ood_exact_ll_rejection_rate = 1.0`, `exact_ll_mode_recall = 1.0`, `sbi_18d_valid = false`, error `affine_ensemble_5x:ood_misspecification_gate_failed`).
- Because `N = 150` is small, `10 / 150` is statistically ambiguous relative to the `5.0%` limit:
  - Exact one-sided upper tail under $H_0: p = 0.05$: $P(X \ge 10 \mid n = 150, p = 0.05) = 0.219116$ (`21.91%`).
  - Exact two-sided binomial $p$-value vs. $p_0 = 0.05$: $p = 0.344709$ (`34.47%`).
  - Exact Clopper–Pearson 95% CI for `10 / 150`: **`[0.032430, 0.119184]`** (`[3.24%, 11.92%]`).
  - Exact Clopper–Pearson 99% CI for `10 / 150`: **`[0.025229, 0.137283]`** (`[2.52%, 13.73%]`).
- Meanwhile, the elevated median best-sample residual $\chi^2$ (`14.821` for `affine_ensemble_5x`, `13.575` for `cfm_flow_matching`, vs. theoretical $\chi^2_{10}$ median `9.342`) reflects the finite-sample (`K = 510`) Monte Carlo maximization gap in 18 dimensions, leaving open whether the true in-distribution false-rejection rate of `affine_ensemble_5x` at the locked cutoff is genuinely above `5.0%` or below/near `5.0%`.

**Question to Answer:** At the exact unchanged threshold and exact unchanged `affine_ensemble_5x` architecture/training setup from `wave2/sbi_flow_boed_18d.py`, what is the true in-distribution false-rejection rate across several thousand trials, and does it remain above `5.0%` once finite-trial sampling noise is reduced by an order of magnitude?

---

## 2. Exact Locked Thresholds, Simulator & Estimator Parameters (IMMUTABLE)

Every constant below is copied verbatim from `wave2/sbi_flow_boed_18d.py` (`37ec04f`) and enforced fail-closed by `campaigns/gpu8_sbi18d_calibration_repeat.py` (with unit tests and single-guard mutants in `guards/guard_mutation.py`):

| Parameter | Locked Value | Source in `wave2/sbi_flow_boed_18d.py` |
|---|---|---|
| Target estimator | `affine_ensemble_5x` | `REQUIRED_ESTIMATOR_NAMES` (L99) |
| Parameter / observable / residual dimensions | `param_dim = 18`, `obs_dim = 28`, `df_resid = 10` | `calibrate_real_physics_jacobian` (L561), `evaluate_estimator` (L747) |
| Exact per-trial $\chi^2$ quantile & cutoff | `chi2_quantile = 0.995`, **`chi2_threshold = 25.18817957197117`** (`stats.chi2.ppf(0.995, df=10)`, reported rounded as `25.188` under key `chi2_99_threshold`) | `evaluate_estimator` (L750, L783) |
| Per-trial rejection statistic | `best_chi2 = -2.0 * max_k exact_loglik_np(d_k, x_obs, spec)` | `evaluate_estimator` (L754–L757) |
| Per-trial rejection rule | Strict inequality **`best_chi2 > 25.18817957197117`** | `evaluate_estimator` (L765) |
| Allowed false-rejection ceiling | **`ID_MAX_FALSE_REJECTION = 0.05`** (`5.0%`) | `ID_MAX_FALSE_REJECTION` (L114), `validate_sbi18d_calibration_report` (L171) |
| Posterior draws requested / effective | `n_draws_requested = 512` $\to$ `per = 512 // 5 = 102` per member $\to$ **`510` effective draws/trial** (exact unchanged `affine_sampler` behavior) | `evaluate_estimator` (L746), `affine_sampler` (L833–L836) |
| In-distribution trial mixture | **`20%` SM null** ($\theta = 0$) + **`80%` BSM prior** ($\theta \sim \mathcal{N}(0, 0.85^2 I_{18})$), preserving `30 / 150` + `120 / 150` verbatim | `evaluate_estimator` (L743) |
| Physics anchor requirement | Live `flavio==2.8.0` + `wilson==2.5.2` anchoring all `6` $b \to s \ell\ell$ observables (`flavio_live_anchored = true`, zero fallback allowed) | `calibrate_real_physics_jacobian` (L563–L596) |
| Simulator seed & training draws | `sim_seed = 20261220`, `n_train = 100_000`, `prior_std = 0.85`, `batch_size = 2048` | `main` (L797–L807) |
| `affine_ensemble_5x` architecture & training | `5` members of `AffineCouplingFlow(dim=18, ctx_dim=28, n_layers=8, hidden=256)`, `SiLU`, alternating parity masks, `tanh(s) * 1.5`, `AdamW(lr=1.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=36)`, `36` epochs, `clip_grad_norm_(5.0)` | `AffineCouplingFlow` (L641–L680), `main` (L810–L829) |

**Clarification on Historical Field Name:** In `wave2/sbi_flow_boed_18d.py`, the JSON field was named `chi2_99_threshold` while the code explicitly computed `float(stats.chi2.ppf(0.995, df=10)) = 25.18817957197117` (rounded to `25.188`). This repeat locks the **exact numerical cutoff `25.18817957197117`** computed by the code — not `chi2.ppf(0.99, df=10) = 23.209` and not any raised threshold.

---

## 3. Fixed Pre-Registered Trial Counts & Deterministic Seed Schedule

### 3.1 Experiment 1 — Primary Pre-Registered Headline Repeat (`N = 5,000` Trials, Exact Original Training Seeds)
- **Model:** `affine_ensemble_5x` trained with the exact original seeds (`sim_seed = 20261220`, `train_data_seed = 20261220`, `member_seeds = (1000, 1001, 1002, 1003, 1004)`).
- **Trial count:** **`N = 5,000`** true in-distribution cases (`1,000` SM null + `4,000` BSM prior, exact `20% / 80%` mixture).
  - Standard error at $p = 0.05$: `0.308 percentage points` (95% CI half-width $\approx \pm 0.62\text{ pp}$).
  - Exact critical count for `ci95_lo > 0.05` (exact one-sided $p < 0.025$): `k >= 282 / 5,000` (`5.6400%`).
  - Exact statistical power to confirm $p > 0.05$ at $\alpha_{\text{one-sided}} = 0.025$ if true $p = 10/150 = 6.6667\%$: **`99.87%`** (`0.998677`); if true $p = 6.00\%$: **`86.51%`**.
- **Per-trial deterministic seed schedule (every single trial seed logged and verified fail-closed):**
  - Trial index `i in 0 .. 4999`:
    - `trial_seed = 2026123000 + i` (`2026123000 .. 2026127999`).
    - `stratum = "sm_null"` for `0 <= i < 1000`; `stratum = "bsm_prior"` for `1000 <= i < 5000`.
    - Data draw $(\theta_i, x_i)$ uses `np.random.default_rng(trial_seed)`.
    - Posterior latent noise $z \in \mathbb{R}^{5 \times 102 \times 18}$ uses `np.random.default_rng(trial_seed + 10_000_000)` (`float32`, identically distributed to `torch.randn`, independent of batch size and device).
- **Separate Original-`N=150` Reproduction Sanity Check (`original_n150_repro_check`):**
  - On the same trained primary ensemble, also evaluate the original `N = 150` evaluation sequence (`rng = default_rng(77)` after the `300`-trial SBC/TARP draws) and record it separately (never merged into the `5,000`-trial headline).

### 3.2 Experiment 2 — Multi-Training Replicate Check (`R = 4` Independent Full Retrainings, `4,000` Additional Trials)
To separate single-training-seed fluctuation from systematic behavior of `affine_ensemble_5x`, `4` additional independent full trainings of `affine_ensemble_5x` (exact same architecture, `n_train = 100,000`, `36` epochs, exact same `chi2_threshold = 25.18817957197117`) are fixed beforehand:

| Replicate ID | `train_data_seed` | `member_seeds` | `N` (`SM` + `BSM`) | Contiguous `trial_seed` Range |
|---|---:|---|---:|---|
| `primary` (Exp 1) | `20261220` | `(1000, 1001, 1002, 1003, 1004)` | `5,000` (`1,000 + 4,000`) | `2026123000 .. 2026127999` |
| `rep_1` | `20261231` | `(2000, 2001, 2002, 2003, 2004)` | `1,000` (`200 + 800`) | `2026130000 .. 2026130999` |
| `rep_2` | `20261232` | `(3000, 3001, 3002, 3003, 3004)` | `1,000` (`200 + 800`) | `2026131000 .. 2026131999` |
| `rep_3` | `20261233` | `(4000, 4001, 4002, 4003, 4004)` | `1,000` (`200 + 800`) | `2026132000 .. 2026132999` |
| `rep_4` | `20261234` | `(5000, 5001, 5002, 5003, 5004)` | `1,000` (`200 + 800`) | `2026133000 .. 2026133999` |

- **Total pre-registered `affine_ensemble_5x` trials across all 5 ensembles:** **`9,000` trials** (`1,800` SM null + `7,200` BSM prior).
- **Mandatory completeness rule:** All `5` ensembles and all `9,000` pre-registered trial seeds MUST appear in the final report; omitting any replicate or any trial fails the guard closed.

### 3.3 Experiment 3 — Secondary Side-by-Side Reference (`cfm_flow_matching`, `N = 5,000` Identical Trials + `1,000` OOD Check)
- Train `cfm_flow_matching` with its exact original seeds (`train_data_seed = 20261220`, `cfm_seed = 2026`, `55` epochs, `24`-step midpoint RK2, `512` draws/trial) and evaluate it on the exact same `5,000` trial seeds (`2026123000 .. 2026127999`) at the exact same locked cutoff `25.18817957197117`.
- Also evaluate `1,000` OOD `+6.5 sigma` null-space injection trials (`trial_seed = 2026140000 .. 2026140999`) on both the primary `affine_ensemble_5x` and `cfm_flow_matching` to confirm OOD rejection power remains intact alongside ID-FPR.
- **Strictly secondary:** `cfm_flow_matching` and OOD numbers never alter or rescue the primary `affine_ensemble_5x` verdict.

---

## 4. Exact Statistical Analysis & Pre-Registered Mechanical Verdicts

All hypothesis tests and confidence intervals are computed in pure Python standard library (`campaigns/gpu8_sbi18d_calibration_repeat.py`, zero normal approximation):

1. **Empirical false-rejection rate:** $\hat{p} = k / N$, where $k = \sum_{i=0}^{N-1} \mathbf{1}[\text{best\_chi2}_i > 25.18817957197117]$.
2. **Exact binomial tests against $p_0 = 0.05$:**
   - Exact one-sided upper tail: $p_{\text{upper}} = P_{X \sim \text{Bin}(N, 0.05)}(X \ge k)$.
   - Exact one-sided lower tail: $p_{\text{lower}} = P_{X \sim \text{Bin}(N, 0.05)}(X \le k)$.
   - Exact two-sided binomial $p$-value (likelihood-ordering definition matching `scipy.stats.binomtest`):
     $$p_{\text{two-sided}} = \sum_{j:\, P(X=j) \le P(X=k)(1+10^{-12})} P_{X \sim \text{Bin}(N, 0.05)}(X = j).$$
3. **Exact Clopper–Pearson 95% and 99% confidence intervals:** `[ci95_lo, ci95_hi]` and `[ci99_lo, ci99_hi]` via exact inversion of the regularized incomplete beta tail $I_p(k, N - k + 1) = \alpha / 2$.
4. **Stratum & Distribution Breakdown (Diagnostic Only, Never Alters Threshold):**
   - Separate exact counts, rates, and 95%/99% CIs for `sm_null` (`1,000` primary / `1,800` pooled) and `bsm_prior` (`4,000` primary / `7,200` pooled).
   - Quantiles (`q50`, `q90`, `q95`, `q99`, `max`) of `best_chi2` and `true_chi2`, plus `exact_ll_mode_recall` (`-2 * (best_ll - true_ll) <= 4.0`).
5. **Pre-Registered Verdict Rules (Applied Mechanically to Primary `N = 5,000` `affine_ensemble_5x`):**
   - **Literal validator gate (`validate_sbi18d_calibration_report` rule):**
     - `GATE_PASS` iff `k / 5000 <= 0.05` (`k <= 250`).
     - `GATE_FAIL` iff `k / 5000 > 0.05` (`k >= 251`).
   - **Statistical calibration verdict (`calibration_verdict`, based on exact Clopper–Pearson 95% CI vs. `0.05`):**
     - `EXCEEDS_5PCT_CONFIRMED`: `ci95_lo > 0.05` (`k >= 282 / 5,000`, entire 95% CI strictly above `5.0%`; false-rejection failure is genuine, not finite-sample luck).
     - `BELOW_OR_AT_5PCT_CONFIRMED`: `ci95_hi <= 0.05` (`k <= 219 / 5,000`, entire 95% CI at or below `5.0%`; prior `10 / 150` failure was finite-sample fluctuation).
     - `STRADDLES_5PCT_BOUNDARY`: `ci95_lo <= 0.05 < ci95_hi` (`220 <= k <= 281 / 5,000`; true rate lies near the `5.0%` boundary and is reported with its exact CI and pooled `9,000`-trial CI).

---

## 5. Compute Target & Budget Discipline

- **Primary Compute Target (`0.00 CU`, Preferred):** Local workstation GPU (`NVIDIA GeForce RTX 5090 Laptop GPU`, 24 GB VRAM, FP32 PyTorch training/sampling + FP64 exact likelihood evaluation in NumPy), executed strictly **after** concurrent release builds finish.
  - Historical baseline timing: `111.4 s` for 1 `affine_ensemble_5x` training on Colab `NVIDIA L4` (`1,681.9 s` on CPU).
  - Projected wall time on local RTX 5090 Laptop GPU for all `5` `affine_ensemble_5x` trainings + `1` `cfm_flow_matching` training + `15,000` total trial evaluations (`9,000` primary/replicates + `5,000` CFM + `1,000` OOD): **`~4–6 minutes`** at **`0.00 CU`** (saving 100% of GPU-8's `50 CU` Colab ceiling, honoring the policy that repeat measurements fitting on the local workstation run locally rather than on Colab).
- **Fallback Compute Target (ONLY if local `flavio==2.8.0`/`wilson==2.5.2` wheel setup or local GPU execution is blocked):** Single Colab `G4`/`L4` run via `campaigns/r6_gpu_queue.py::R6GpuQueue` (`U1`, pilot ceiling `<= 9.0 CU`, expected `< 0.5 CU` / `~10–12 minutes` on `L4`), launched ONLY after queue clearance.
  - If the Colab fallback is used, the `PilotRegistration` quantitative gate checks **run completeness and locked-threshold integrity** (`valid_trials_completed >= 5000`), never whether `affine_ensemble_5x` passes `5%`. No second run is launched to chase a different number.
- **Reporting Rule:** Every executed run (primary, replicates, CFM reference, and any failed/aborted attempt) is logged and reported verbatim with commit SHA, exact package versions, GPU/CPU hardware, wall time, seed ranges, and raw JSON/JSONL SHA-256 checksums.
