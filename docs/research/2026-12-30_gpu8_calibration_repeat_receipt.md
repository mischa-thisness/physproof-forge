# GPU-8 Execution Receipt: High-N Repeat of the Failed 18D `affine_ensemble_5x` Calibration Test

> **Date:** `2026-12-30` · **Protocol Locked Before Execution:** [`2026-12-30_gpu8_calibration_repeat_protocol.md`](2026-12-30_gpu8_calibration_repeat_protocol.md) (standalone commit `4d7c1ed`, pushed before running any trial; locked manifest `protocol_sha256 = d4588094de1c2f6b103535afc19b33e7fc53e2f9aac9af612aa3a15682073499`) · **Compute:** Local `NVIDIA GeForce RTX 5090 Laptop GPU` (`0.00 CU`, `783.159 s` total wall time) · **Epistemic Status:** Strictly **`class_c_empirical_quarantined`** (`trust_tier = "class_c_empirical_unverified_by_kernel"`, `kernel_authority = 0`) — **computed, not proved**.

---

## 1. Plain-Words Answer

On `2026-12-28`, `affine_ensemble_5x` failed the 18D in-distribution calibration gate by rejecting **`10 / 150` (`6.667%`)** true in-distribution cases against the `5.0%` ceiling (`ID_MAX_FALSE_REJECTION = 0.05`) at the locked cutoff `chi2_threshold = 25.18817957197117` (`scipy.stats.chi2.ppf(0.995, df=10)`, strict `>`).

Repeating that exact test **without moving any threshold or changing any architecture, training hyperparameter, draw count (`510`), or mixture (`20%` SM null + `80%` BSM prior)**:

1. **Exact reproduction of the prior `10 / 150` draw:** On the primary trained `affine_ensemble_5x` ensemble (exact original seeds `20261220` and `1000..1004`, live `flavio==2.8.0`/`wilson==2.5.2`), re-running the original `seed = 77` `N = 150` sample reproduced **`10 / 150` (`6.667%`, `id_median_chi2 = 14.916`)** — confirming the `2026-12-28` failure (`10 / 150`, `id_median_chi2 = 14.821`) was not a hardware or CPU anomaly.
2. **Primary `N = 5,000` repeat on that same trained ensemble (`trial_seed = 2026123000..2026127999`):** **`146 / 5,000` rejected (`2.920%`)**, exact Clopper–Pearson 95% CI **`[2.471%, 3.425%]`**, 99% CI **`[2.342%, 3.590%]`**, exact two-sided binomial $p = 4.859 \times 10^{-13}$ vs. `5.0%` — **`GATE_PASS` / `BELOW_OR_AT_5PCT_CONFIRMED`**.
3. **Four independent full retraining replicates (`4 x 1,000` trials, `9,000` total `affine_ensemble_5x` trials across `5` ensembles):** Every ensemble (`5/5`) fell between **`2.60%` and `3.30%`** (inter-ensemble SD `0.30 pp`), with pooled total **`267 / 9,000` (`2.967%`)**, exact Clopper–Pearson 95% CI **`[2.626%, 3.338%]`**, 99% CI **`[2.525%, 3.458%]`**, exact two-sided binomial $p = 1.888 \times 10^{-21}$ vs. `5.0%`.
4. **Why the original `10 / 150` happened:** At an underlying rate of `p = 267 / 9000 = 2.967%`, a single `150`-trial sample has exact probability $P(X \ge 10 \mid n = 150, p = 0.02967) = 0.014489$ (`1.45%`) of hitting `10` or more rejections. Thus the `10 / 150` failure on `seed = 77` was an unlucky finite-sample draw, not an underlying false-rejection rate above `5.0%`.
5. **Secondary `cfm_flow_matching` reference on the exact same `5,000` trials:** **`131 / 5,000` (`2.620%`)**, 95% CI **`[2.195%, 3.101%]`**, `15.6×` faster to train (`9.23 s` vs. `144.09 s`).

---

## 2. Exact Measurements (Locked Threshold `chi2 > 25.18817957197117`, Ceiling `<= 5.0%`)

**Metric definitions:**
- **`best_chi2`:** `-2.0 * max_k exact_loglik_np(d_k, x_obs, spec)` over `510` draws (`5 x 102`) for `affine_ensemble_5x` and `512` draws for `cfm_flow_matching`.
- **Rejection rule (locked):** trial is falsely rejected iff `best_chi2 > 25.18817957197117` (`stats.chi2.ppf(0.995, df=10)`).
- **`CP 95% CI` / `CP 99% CI`:** exact two-sided Clopper–Pearson confidence intervals via regularized incomplete beta inversion.
- **`p (2-sided)` / `p (<= k)`:** exact binomial $p$-values against $H_0: p_0 = 0.05$ (full float64 precision shown below; note that `round(p, 12)` in the raw worker JSON prints `0.0` for $p < 5 \times 10^{-13}$).
- **Verdict (`calibration_verdict`, fixed in `4d7c1ed`):** `BELOW_OR_AT_5PCT_CONFIRMED` iff `CP95_hi <= 0.05`; `EXCEEDS_5PCT_CONFIRMED` iff `CP95_lo > 0.05`; `STRADDLES_5PCT_BOUNDARY` otherwise.

### 2.1 Primary Repeat, Independent Retraining Replicates, Pooled Total & Secondary Reference

| Run / Ensemble | `train_data_seed` · `member_seeds` | Seed Range | Rejected / `N` | Empirical FPR | Exact CP 95% CI | Exact CP 99% CI | Exact $p$ (2-sided vs `0.05`) | Median `best_chi2` | Verdict |
|---|---|---|---:|---:|---|---|---:|---:|---|
| *Prior `2026-12-28` CPU* | `20261220` · `1000..1004` | `rng(77)` | `10 / 150` | `6.667%` | `[3.243%, 11.918%]` | `[2.523%, 13.728%]` | `0.3447` | `14.821` | `GATE_FAIL` (`STRADDLES`) |
| *`orig_n150_repro` (RTX 5090)* | `20261220` · `1000..1004` | `rng(77)` | `10 / 150` | `6.667%` | `[3.243%, 11.918%]` | `[2.523%, 13.728%]` | `0.3447` | `14.916` | Exact `10/150` repro |
| **`primary` (`affine_ensemble_5x`)** | `20261220` · `1000..1004` | `2026123000..2026127999` | **`146 / 5,000`** | **`2.920%`** | **`[2.471%, 3.425%]`** | **`[2.342%, 3.590%]`** | **`4.859e-13`** | `14.279` | **`BELOW_OR_AT_5PCT_CONFIRMED`** |
| `rep_1` (`affine_ensemble_5x`) | `20261231` · `2000..2004` | `2026130000..2026130999` | `29 / 1,000` | `2.900%` | `[1.951%, 4.138%]` | `[1.710%, 4.559%]` | `1.367e-03` | `14.612` | `BELOW_OR_AT_5PCT_CONFIRMED` |
| `rep_2` (`affine_ensemble_5x`) | `20261232` · `3000..3004` | `2026131000..2026131999` | `33 / 1,000` | `3.300%` | `[2.282%, 4.603%]` | `[2.020%, 5.043%]` | `1.103e-02` | `14.425` | `BELOW_OR_AT_5PCT_CONFIRMED` |
| `rep_3` (`affine_ensemble_5x`) | `20261233` · `4000..4004` | `2026132000..2026132999` | `26 / 1,000` | `2.600%` | `[1.705%, 3.787%]` | `[1.482%, 4.191%]` | `2.019e-04` | `14.535` | `BELOW_OR_AT_5PCT_CONFIRMED` |
| `rep_4` (`affine_ensemble_5x`) | `20261234` · `5000..5004` | `2026133000..2026133999` | `33 / 1,000` | `3.300%` | `[2.282%, 4.603%]` | `[2.020%, 5.043%]` | `1.103e-02` | `14.147` | `BELOW_OR_AT_5PCT_CONFIRMED` |
| **`POOLED` (5 ensembles)** | All 5 pre-registered | All `9,000` contiguous | **`267 / 9,000`** | **`2.967%`** | **`[2.626%, 3.338%]`** | **`[2.525%, 3.458%]`** | **`1.888e-21`** | `14.15–14.61` | **`BELOW_OR_AT_5PCT_CONFIRMED`** |
| `cfm_flow_matching` (secondary ref) | `20261220` · `2026` | `2026123000..2026127999` | `131 / 5,000` | `2.620%` | `[2.195%, 3.101%]` | `[2.073%, 3.259%]` | `4.074e-17` | `13.958` | `BELOW_OR_AT_5PCT_CONFIRMED` |

- **Inter-ensemble spread (`affine_ensemble_5x`, `5` ensembles):** `min = 2.600%`, `median = 2.920%`, `max = 3.300%`, sample SD `0.298 percentage points` (smaller than the `0.54 pp` pure binomial SD for `N = 1,000` at `p = 0.03`, indicating minimal training-seed variance).

### 2.2 Stratum Breakdown (`SM Null` vs. `BSM Prior`), Recall & OOD Diagnostics

| Scope | `SM Null` (`theta = 0`) | `BSM Prior` (`theta ~ N(0, 0.85^2 I_18)`) | Exact-LL Mode Recall | OOD `+6.5σ` Null-Space Rejection (`N=1,000`) | `best_chi2` `(q50 / q95 / q99 / max)` | `true_chi2` `(q50 / q95)` |
|---|---|---|---|---|---|---|
| `primary` (`affine_ensemble_5x`) | `28 / 1,000` (`2.80%`, 95% CI `[1.87%, 4.02%]`) | `118 / 4,000` (`2.95%`, 95% CI `[2.45%, 3.52%]`) | `1.000000` (`5,000/5,000`) | `993 / 1,000` (`99.30%`, med `54.79`) | `14.28 / 23.45 / 28.54 / 39.04` | `27.15 / 41.17` |
| `POOLED` (`5` `affine_ensemble_5x`) | `51 / 1,800` (`2.83%`, 95% CI `[2.12%, 3.71%]`) | `216 / 7,200` (`3.00%`, 95% CI `[2.62%, 3.42%]`) | `1.000000` (`9,000/9,000`) | — | — | — |
| `cfm_flow_matching` (ref) | `26 / 1,000` (`2.60%`, 95% CI `[1.71%, 3.79%]`) | `105 / 4,000` (`2.63%`, 95% CI `[2.15%, 3.17%]`) | `1.000000` (`5,000/5,000`) | `992 / 1,000` (`99.20%`, med `54.72`) | `13.96 / 23.13 / 28.03 / 38.68` | `27.15 / 41.17` |

- `SM null` (`2.83%`) and `BSM prior` (`3.00%`) have virtually identical false-rejection rates, showing no quadratic-tail blowup on `BSM prior` draws.
- `true_chi2` quantiles (`q50 = 27.15`, `q95 = 41.17`) match exact $\chi^2_{28}$ (`q50 = 27.34`, `q95 = 41.34`) cleanly.

---

## 3. Honest Limits & Scientific Interpretation

1. **Why the true rate is `~2.97%` at a `99.5%` $\chi^2_{10}$ cutoff (`0.5%` theoretical MLE tail):** `chi2_threshold = 25.18818` is the `99.5%` quantile of exact $\chi^2_{10}$. In 18 dimensions, maximizing exact log-likelihood over `K = 510` finite posterior draws leaves a `~4.9`-unit median Monte Carlo gap above the exact $\chi^2_{10}$ MLE (`median best_chi2 = 14.28` vs. $\chi^2_{10}$ median `9.34`). That gap raises the empirical false-rejection rate from `0.5%` to **`~2.97%`** — roughly `6×` the asymptotic MLE tail, yet still comfortably below the validator's `5.0%` ceiling (`ID_MAX_FALSE_REJECTION = 0.05`).
2. **Simulator scope:** The 18D → 28-obs forward operator is linear-quadratic: `6` of `28` observables come from live `flavio==2.8.0`/`wilson==2.5.2`, and the remaining `22` come from seeded random matrices (`wave2/sbi_flow_boed_18d.py`). This result characterizes `affine_ensemble_5x` on that simulator and does not establish calibration on general nonlinear physics simulators.
3. **Epistemic boundary:** Strictly `class_c_empirical_quarantined` (`kernel_authority == 0`). Every number here is **computed, not proved**; zero Lean 4 or `nanoda_lib` theorems depend on it.
4. **Prior `2026-12-28` receipt stays untouched:** The `2026-12-28` run genuinely got `10 / 150` on `seed = 77` (reproduced here identically) and its historical verdict remains reported as originally recorded.

---

## 4. Reproducibility, Checksums & Verification Gates

- **Execution command (single run, zero retries):**
  ```bash
  python3 -m campaigns.gpu8_sbi18d_calibration_repeat --emit-worker <worker.py> --out-json <report.json> --out-jsonl <trials.jsonl> --compute-target local_rtx5090_gpu --compute-pool LOCAL
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TORCH_NUM_THREADS=4 <venv-python> <worker.py>
  python3 -m campaigns.gpu8_sbi18d_calibration_repeat --validate <report.json>
  ```
- **Exact recorded versions:** `Python 3.12.16`, `PyTorch 2.16.0+cu132`, `CUDA 13.2`, `NumPy 2.6.0`, `SciPy 1.18.1`, `flavio 2.8.0`, `wilson 2.5.2`, `NVIDIA GeForce RTX 5090 Laptop GPU`.
- **Fail-closed validator:** `validate_gpu8_repeat_report(<report.json>)` returned **`{"ok": true, "errors": []}`** across all `9,000` contiguous per-trial records and all `5` ensembles.
- **Artifact checksums (SHA-256):**
  - Committed summary receipt JSON (includes all `5` ensemble tables, exact full-precision p-values, all `5` `trial_log_sha256` digests, and all `267` rejected trial records): [`2026-12-30_gpu8_calibration_repeat_receipt.json`](2026-12-30_gpu8_calibration_repeat_receipt.json)
  - Emitted worker script (`gpu8_worker.py`): `203e9ca4d19c1ab9460c37d88072cc5892e10870e4408bf0d96df902adf0c731`
  - Full raw 9,000-trial report (`2,481,126 B`, archived outside git): `bc01a653671bb3fffe3f91d6e9f95f7d67a0ad795cc985bd3159db8c4863a5c6`
  - Full raw 9,000-trial JSONL (`1,850,911 B`, `9,000` lines, archived outside git): `d5c68b9e2b3a473346cbd1709b42c50e5d3d9a5bdc2a9605efaec0e0495142a5`
  - Per-ensemble `trial_log_sha256`:
    - `primary` (`5,000` trials): `1239678d6d1d9dfdd47852b2b5172aa435930afbf5298ed62a7620b9063c927e`
    - `rep_1` (`1,000` trials): `a6b71205a5bf0a2e13a9ba68ccc55f88d595c94847e14272c140bc0d22fee365`
    - `rep_2` (`1,000` trials): `b2b9cecb5472ff47b3e8b00465e03793fd545461a9d671f217f0f9051200e531`
    - `rep_3` (`1,000` trials): `24f31d371f80b75dc9feab37b12cce3a1251b093af3eac18cff9b5bbc6ca93af`
    - `rep_4` (`1,000` trials): `82cec586c7e5c6c625576daf60a3c399f2d43492e75fb54c5c0bd74bdc79d096`
- **Repository Gates:** `test_gpu8_sbi18d_calibration_repeat.py` (`11/11` PASS), `guards.guard_mutation --workers 4` (`354/354` killed, `0` survived), `guards.spdx_audit --check-pyproject --check-source` (PASS, `deps=[]`), zero-PII scan CLEAN.
