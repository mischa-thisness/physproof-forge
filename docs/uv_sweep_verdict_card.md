# Wave 2 Real UV/BSM Candidate Discovery Verdict Card — `UvZPrimeLeptoquark`

**Overall Gate Status:** `PASS (TECH GATES) / HOLD (NON-NULL CLAIM PENDING BLIND REVIEW)` · **Outcome:** `candidate_survived_pending_blind_review` · **Class-C Trust Tier:** `class_c_empirical_unverified_by_kernel` · **Cumulative Trials:** `4` (`-1.38629 nats` look-elsewhere penalty)

## 1. Real UV/BSM 4-Diagnostic Occam Panel (12 Observables: 8 `flavio` + 2 placeholder `pyhf` bins + WP25 `g-2` + PDG 2026 `N_nu`)

| UV Model (`g_eff in [-0.35, +0.35]`, `M in [1.5, 15] TeV`) | `log B_10` (`nautilus` / `dynesty`) | Drift (nats) | `±1` Dec (`0.1x / 1x / 10x`) | `d_G` | Profile `dChi2` | `dMDL` (UV-SM) | Trial-Adj `log B_10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `u1_lmu_ltau` *(top)* | `+2.8016` (`+2.9309`) | `0.1293` | `+0.004` / `+2.802` / `+3.538` (flip=`False`) | `5.234` | `+13.401` | `-2.829` (`U1_LMU_LTAU`) | `+1.4153` |
| `u1_b_minus_l` | `-0.0063` (`+0.0154`) | `0.0217` | `+0.004` / `-0.006` / `-1.284` (flip=`True`) | `0.249` | `+1.454` | `+3.837` (`SM_NULL`) | `-1.3926` |
| `scalar_lq_s3` | `+0.4416` (`+0.5116`) | `0.0700` | `-0.008` / `+0.442` / `-0.325` (flip=`True`) | `1.919` | `+4.570` | `+1.586` (`SM_NULL`) | `-0.9447` |
| `vector_lq_u1` | `+0.4168` (`+0.4119`) | `0.0048` | `+0.000` / `+0.417` / `-0.349` (flip=`True`) | `1.892` | `+4.541` | `+2.294` (`SM_NULL`) | `-0.9695` |

- **Planted SM-Null Control (`u1_lmu_ltau` on SM-exact synthetic data):** `log B_10 = -0.1132` (`dynesty = -0.1276`, drift `0.0144 nats`), `dMDL = +3.871` (`SM_NULL`) — **0 false BSM hits (`PASS`)**.
- **Honest Empirical Verdict:** All 4 templates use strictly symmetric priors around SM null (`g_eff = 0`, zero sign-selection bias) and apply the uniform global 4-model look-elsewhere penalty (`-1.3863 nats`) to every model. Under global trial adjustment, `SM_NULL` beats `u1_b_minus_l` (held down by the two-bin high-`pT` channel, whose yields are placeholders without a source, so this is no LHC limit), `scalar_lq_s3`, and `vector_lq_u1` (restricted by `BR(Bs->mumu)`), while `u1_lmu_ltau` drops to `+1.4153 nats` (`< +2.0 nats` Bayes threshold) with `d_G > 2` non-Gaussian boundary curvature and omitted hadronic `c cbar` charm-loop form-factor uncertainties — triggering a mandatory Blind Review `HOLD` (`promotion_allowed = False`).

## 2. Post-Hoc Exact Shimmed `smelli v2.4.3` Single-Point Audit (`fork -> spawn`, `BLAS=1`)

| Mode | `(C9, C10)` | Fast Quad 8-Obs `dChi2` | Exact `flavio` 8-Obs | Exact `smelli` Matched 8-Obs | `|Drift|` (`<= 2.0`) | `smelli` Global 306-Obs `dChi2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sm_null` | `(+0.0000, +0.0000)` | `-0.0000` | `-0.0000` | `-0.0000` | `0.00000` | `-0.00` |
| `u1_lmu_ltau` | `(-1.5609, -0.0000)` | `-13.3362` | `-13.3127` | `-13.4832` | `0.14700` | `-25.78` |
| `u1_b_minus_l` | `(-0.2206, -0.0000)` | `-2.8409` | `-2.8428` | `-2.8793` | `0.03843` | `-14.77` |
| `scalar_lq_s3` | `(-0.3613, +0.3613)` | `-4.5361` | `-4.5614` | `-5.0558` | `0.51971` | `-37.82` |
| `vector_lq_u1` | `(-0.3590, +0.3590)` | `-4.5360` | `-4.5608` | `-5.0528` | `0.51675` | `-37.69` |

- **Gate K2-Epistemic:** Max `|dChi2 drift| = 0.519711` across `5` modes in `72.621 s` (`<= 2.0`: `PASS`).

## 3. Class A Kernel Verification, Negative Controls & Split `PPLE v1` Attestation

| Gate Pillar | Observed Telemetry | Threshold | Status |
| :--- | :--- | :--- | :---: |
| **Stage 1 Grammar** | `BasisGen v1.0.4` SMEFT dim<=6 (`88` classes in `453.25 ms`); 4/4 UV spectra signed `$SU(3)_C$` cubic + 12-sum `$U(1)'$` anomaly-free | Zero MSVC, 0 GPL | `PASS` |
| **Cert #1 (`Mvw2Pilot`) Wasm** | `212.17 ms`, `4.8053 MiB` raw (`1921` decls), `axioms=['Classical.choice', 'Quot.sound', 'propext']` | `< 5000 ms`, `< 5 MiB`, std axioms | `PASS` |
| **Cert #2 (`UvZPrimeLeptoquark`) Wasm** | `247.78 ms`, `4.8084 MiB` raw (`1922` decls), `axioms=['Classical.choice', 'Quot.sound', 'propext']` | `< 5000 ms`, `< 5 MiB`, std axioms | `PASS` |
| **Cert #2 `v2` Pin** | `cone=35` decls, `statement_and_defs_sha256=26389bfd68d6bfe1...` | `rsi_guard verify-pin` exit 0 | `PASS` |
| **Negative Controls (5/5)** | `U(1)_{B-L}` w/o `nu_R` rejected (`[U(1)']^3=-648`), broken `Y` rejected, `c_ll=-4` rejected, light WP20 `Z'` refuted (`+3.306 sigma`), light Dirac `nu_R` refuted (`+34.2838 sigma`) | 100% mutant rejection | `PASS` |
| **Split `PPLE v1` + `engine-attest`** | `engine.bin` (`1119 B`, `rc=0`), `engine-nodes-1.bin` (`978 B`, `rc=0`); `engine-attest` Node `DRY_RUN=true` (`2/2` closures + `2/2` binaries, zero keys) | `validate_pple == 0`, exit 0 | `PASS` |
| **Blind Review & Saturation** | `blind_review_gate=blocked_awaiting_blind_review_and_clean_room_repro` (`claims_non_null=True`, `promotion_allowed=False`); `saturation=active` (`1` order-invariant 4-template batch round) | Route around claimant on non-null | `HOLD` |

- **First Unjustified Step (Weakest Off-Kernel Assumption):** Off-kernel Class C tree-level UV matching (u1_lmu_ltau: g_eff=-0.3500, M=1.99 TeV) onto 8-observable quadratic WET + 2-bin pyhf (fixed nominal background nuisances gamma=1.0) + WP25 g-2 + PDG26 N_nu (prior +/-1-dec sign flip=NO, post-hoc smelli max drift=0.519711 dChi2; omits 1-loop SMEFT RGE running, hadronic charm-loop non-local form-factor uncertainties, and direct collider resonance shapes).

> **Epistemic Boundary:** Only Cert #1 (`Mvw2Pilot/Cert.lean`) and Cert #2 (`UvZPrimeLeptoquark/Cert.lean`) algebraic/anomaly/positivity/baseline refutation bundles are kernel-verified Class A theorems (`nanoda_lib 0.4.33`). All nested-sampling Bayes factors, `pyhf` yields, `d_G`, MDL, and `smelli` diagnostics are off-kernel Class C empirical computations (`class_c_empirical_unverified_by_kernel`).
