# Wave 2 MVW2 Human Verdict Card — `Mvw2Pilot`

**Overall Gate Status:** `PASS — GATE G1-MVW2 CLEARED` · **Class-C Trust Tier:** `class_c_empirical_unverified_by_kernel` · **Cumulative Trials:** `1` (`-0.0 nats` look-elsewhere penalty)

| Pillar | Metric | Observed Value | Gate Threshold | Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. Stage 1 Grammar** | `BasisGen v1.0.4` SMEFT dim<=6 | `88` invariant classes in `445.34 ms` | Zero-MSVC, 0 GPL | `PASS` |
| **2. Class A Kernel** | Lean 4.36 + `nanoda_lib 0.4.33` Wasm | `210.78 ms`, `4.7962 MiB`, `60.14 MB` RSS, `axioms=['Classical.choice', 'Quot.sound', 'propext']` | `< 5000 ms`, `< 5 MiB`, `< 256 MB`, standard axioms | `PASS` |
| **3. Planted Controls** | 4/4 Kernel + Empirical Controls | `4/4` (SM Null PASS; Anomalous Y, Positivity Flip, Obsolete WP20 `+249e-11` REJECTED) | `4/4` (0 passing mutants) | `PASS` |
| **4. Synthetic Null** | 4D WET Null `log B_10` (`nautilus` vs `dynesty`) | `log B_10 = -2.56982` (`±1 dec`: `-0.11579` / `-11.06849`), drift `0.0882 nats`, MDL `SM_NULL` | `log B_10 < +2.0` (0 false BSM), drift `<= 1.5 nats` | `PASS` |
| **5. Real 8-Obs Data** | Live `flavio`+`pyhf`+`PDG26`+`WP25` (`anesthetic d_G`) | `log B_10 = 1.48988`, `d_G = 3.23292`, `dChi2 = 12.14366`, drift `0.10929 nats`, prior flip `True` | Two-sampler drift `<= 1.5 nats` | `PASS` |
| **6. Post-Hoc `smelli`** | Top surviving posterior modes (`fork->spawn`, BLAS=1) | Max `|dChi2_fast - dChi2_smelli_matched| = 1.310823` across `3` modes (`44.797 s`) | `<= 2.0 dChi2` | `PASS` |
| **7. Split `PPLE v1`** | `edge.wasm::validate_pple` + Zero-PII Receipt | `validate_pple_rc = 0` (`247 B`), `0` PII findings | `rc == 0`, exact `trust_tier` | `PASS` |

> **Epistemic Boundary:** Only Row 2 & Row 3 (`PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean`) are kernel-verified Class A theorems (`nanoda_lib 0.4.33`). Rows 4–6 are off-kernel Class C empirical diagnostics (`class_c_empirical_unverified_by_kernel`).
