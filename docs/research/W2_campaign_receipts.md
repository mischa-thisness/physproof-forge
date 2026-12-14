# Wave 2 Empirical Campaign Execution Receipts (`C1`, `C5`, `C3a`, `C3b`)

> **Charter:** Executive Council Decision Record `CNL-20261214-15F6` (`APPROVE_WITH_GATES`, 7/7)  
> **Compute Discipline:** 100% Colab-first (`0%` daytime local GPU load), `0` GPUs during WAN downloads, dedicated isolated expedition VMs (`exp-c1-nist`, `exp-c5-qpu`, `exp-c5-qpu-detail`, `exp-c3a-cern`) with boot-time detached in-VM TTL self-kill watchdogs + sibling-safe caller `finally:` teardown (`0` disruption to active sibling sessions).  
> **Actual Wave 2 Colab CU Spend:** `~0.58 CU` total (vs. `2.50 CU` Wave 2 allocation and `40.0 CU` Waves 0–3 program ceiling; live reserve `5,015.32 CU >= 3,500.00 CU` floor).  
> **SPDX Firewall (`G0-SPDX`):** `0 B` of raw experimental archives, non-CC0 datasets, or PII committed to `PhysProof`, `physproof-forge`, or public R2. All `CC-BY-4.0` QPU archive checksums and DOIs are pinned in [`../attributions/C5_ATTRIBUTION.json`](../attributions/C5_ATTRIBUTION.json).

---

## 1. Campaign `C1` — NIST Shalm 2015 / Bierhorst 2018 Photonic Bell (`etier=4`)

- **Module:** `campaigns/c1_nist_bell.py` · **Session:** `exp-c1-nist` (`cpu-highram`, `3m25s`, `~0.015 CU`, cleanly torn down)
- **License Basis:** `17 U.S.C. § 105` (`zeroBundledRawData = true`; `0 B` raw HDF5 stored in repos/R2)
- **Quarantine & Bias Catch:**
  - `03_31_..._training...hdf5` (`BAD SET, DO NOT ANALYZE`) hard-blocked fail-closed (`c1_blocked_training_run`, mutation-tested).
  - `01_11_...run4.afterTimingfix...hdf5` (`2,026,925,834 B`, `337,818,639` pulses, `sha256 = 8e03940944cf29ae8574e25ea993f90327361cd7b23616de38d1a884110cc7bf`, `merkle_8MiB = f6278b013d8c85add30ebd1623895dc6f1b3ab6c162b889191476235c899b400`) quarantined strictly as upstream PEF calibration (`W_0 = 1` excluded). Observed documented `0.91%` Alice RNG setting bias (`170,445,811` vs. `167,372,707` + `121` double-fires mapped `3 -> 0`). Conditioning strictly on each `(x, y)` block on `01_11` eliminated setting-bias betting with zero holdout lookahead.
- **Exact LHV-Admissible Rational `Fin 16` PEF (`D = 1,000,000,000`, `max_vertex_sum = 3,999,999,998 <= 4,000,000,000` across all 16 deterministic LHV strategies, raw `0xFFFF` all-16-bit clicks, `idx = 8*x + 4*y + 2*a + b`):**
  `[999999689, 994048072, 997129622, 1004952632, 999999926, 1000466027, 989095367, 1003336095, 1000001887, 992178877, 998610561, 1004562178, 999998495, 999532394, 1001389821, 987149093]`
- **`K = 1` Cross-Run Holdout Exact `DyadicLB128` Ville Results (`0` float64 drift):**

| Run ID | Bytes | Aligned Pulses | SHA-256 (prefix) | 8 MiB WebCrypto Merkle Root (prefix, chunks) | `log10(W)` LB | Anytime-Valid Ville `p <=` |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `17_04_completeblind` | `2,600,519,664` | `356,464,574` | `7df9c85f9b1167f8…` | `1507a25c9a6d0004…` (`311`) | **`+7.4743`** | **`3.355e-08`** |
| `02_54` | `1,328,501,209` | `203,681,462` | `c24da944771422a0…` | `d145c9bc6bf3f284…` (`159`) | **`+2.9187`** | **`1.206e-03`** |
| `19_45_nolightconeshift` | `1,261,984,692` | `182,659,855` | `3c53402c093cd65e…` | `bfb4656597d06609…` (`151`) | **`+2.3078`** | **`4.922e-03`** |
| `03_43_afterfixingModeLocking` | `736,902,908` | `107,109,596` | `94af31f6f8cadda9…` | `cf6484f4ccf44c9c…` (`88`) | **`+0.6373`** | **`2.305e-01`** |
| **Combined 4-Holdout Sequential Product** | **`5,927,908,473`** | **`849,915,487`** | — | — | **`+13.3381`** | **`4.591e-14`** |
| **100M LHV Uniform Negative Control** | — | `100,000,000` | — | — | **`-0.0326`** | **`1.0` (PASS)** |

---

## 2. Campaign `C5` — 6 `CC-BY-4.0` QPU Hardware Shot Archives (`etier=5`)

- **Module:** `campaigns/c5_qpu_shots.py` · **Sessions:** `exp-c5-qpu` + `exp-c5-qpu-detail` (`cpu-highram`, `0` GPUs during WAN, `~0.08 CU`, cleanly torn down)
- **Attribution & SPDX Firewall:** All 6 `CC-BY-4.0` Zenodo archives (`1.31 GB` combined) verified via exact MD5 match + SHA-256 in [`../attributions/C5_ATTRIBUTION.json`](../attributions/C5_ATTRIBUTION.json) (`0 B` raw data in `PhysProof`/R2; NC-ND & PDF-only non-shot records blocked fail-closed and mutation-tested).
- **Verified Hardware Summaries & Finite-Shot Slacks ($\delta = 10^{-4}$):**
  1. **Zenodo `24031814` (OSIRIS `ibm_fez` v2.0, `285,606 B`, `sha256 = 320115b06dff708c…`):** `632,832` physical shots, `arm_a_fidelity = 0.919434`, `arm_b_fidelity = 0.794922`, `hoeffding_eps = 0.002797`. Yields exact rational Watrous dual-SDP witness **`p_err = 806/10000`**, **`z_diag = 834/10000`**, **`choi_psd_min_eig_slack = 7/2500 > 0`**, certifying **`403/2500 <= ||Phi - Id||_diamond <= 417/2500`** (`0.1612 <= diamond <= 0.1668`); planted infeasible dual mutant `z_diag = 805/10000` fails closed (`min_eig_slack = -1/10000 < 0`).
  2. **Zenodo `14641262` (QuEra Aquila `run1s1.json`, `714,911 B`, `sha256 = 2dfd0939880d5472…`):** `1,000` shots × `10` atoms, **`preSequence` defect mask applied** (`946/1000` perfect loads, $\eta = 0.9943$), unmasked Rydberg excitation `0.781400` vs. masked `0.780147` (`defect_bias = 0.001253`, `max_nn_correlator_bias = 0.001809`), `hoeffding_eps = 0.070369`.
  3. **Zenodo `17817109` (Trapped-Ion Fermi-Hubbard `fermionic_dynamics.zip`, `111,888,154 B`, `sha256 = e0b35369617bc4ec…`):** `6,400` shots across `4` `.h5` files, `hoeffding_eps = 0.027816`, Lieb-Robinson connected spin correlators decaying across `r = 1..8`: `0.8609, 0.3116, 0.3050, 0.3217, 0.2863, 0.3128, 0.2847, 0.2659`.
  4. **Zenodo `23339851` (IBM Geometric Heat Pump `geopump.tgz`, `5,553,775 B`, `sha256 = e4ff6c88f2f3acd9…`):** `12` `.npz` files, `18,000` shots, `p1 ∈ [0.723479, 0.735785]`, binary KL to mixed `[0.149333, 0.166959]` bits, `hoeffding_eps = 0.016586`.
  5. **Zenodo `20768087` (IBM Heron `ibm_fez.tar.gz`, `9,021,652 B`, `sha256 = 61ce8e64d45efb1b…`):** `205` files (`123` `.json` incl. `d=11` repetition-code `bitstrings.json` `2,048` shots/chain + `82` `.qasm`).
  6. **Zenodo `23683180` (Classical Shadows `shadow_chain_data.tar.gz`, `1,046,666,657 B`, `md5 = db13404faf9182ffb463fb9550853749`, `sha256 = d98bf24dad2765aa…`):** `11` nested model archives verified intact.

---

## 3. Campaign `C3a` — CERN `CC0-1.0` CMS Run 2 DoubleMuon NanoAODv9 (`etier=4`)

- **Module:** `campaigns/c3a_cern_dimuon.py` · **Session:** `exp-c3a-cern` (`cpu-highram`, `19m17s`, `~0.085 CU`, `0` GPUs during WAN, cleanly torn down)
- **Stream & Disk Safety:** `57/57` files (`recid 30522` Run2016G + `recid 30555` Run2016H, `88,254,727,094 B` = `88.25 GB`, `0` errors) streamed via 4-worker native `xrdcp` (`root://eospublic.cern.ch:1094`) at **`78.88 MB/s` sustained** with immediate `/tmp/c3a_cern/*.root` eviction (`< 50 GB` watermark; `uproot` HTTP Range reads banned fail-closed).
- **Exact Counts & Look-Elsewhere Effect:**
  - `94,148,416` CMS events scanned -> `12,222,327` tight isolated opposite-sign dimuon pairs (`pT > 20 GeV, |eta| < 2.4, tightId, pfRelIso04 < 0.25`); Z-boson peak (`[85, 97] GeV`): `9,324,495` pairs (`76.3%`).
  - CMS 3-parameter PDF Drell-Yan continuum fit (`[200, 3000] GeV`, `c0 = -8.8905, c1 = -3.7308, c2 = 20.6186`): `u_max = 3.8532` (`1.963σ` local at `1449.14 GeV`, `p_local = 0.02483`), `N(u0 = 1.0) = 3` upcrossings -> Gross–Vitells **`p_global <= 0.7452`** (`<= 745191/1000000`, `no_global_5sigma_excess = true`).
- **Exact Rational `u1_b_minus_l` Exclusions vs. `u1_lmu_ltau` HOLD:**
  - **Background-Free (`b >= 0`, ZERO fit assumption):** `[2000, 3000] GeV` has **`n_obs = 0` events** -> `P(N = 0 | s >= 3) <= 49788/1000000 < 0.05` (95% CL) and `M = 2.1 TeV, g_{B-L} = 0.50 (s >= 6)` -> **`P(N = 0 | s >= 6) <= 2479/1000000 < 0.0025`** (99.75% CL); `[1800, 2000] GeV` has **`n_obs = 2` events** -> `P(N <= 2 | s >= 7) <= 29637/1000000 < 0.05`.
  - **Drell-Yan Backgrounded (`g_{B-L} = 0.20, L = 16.3 fb^-1`):** `500 GeV` (`n_obs = 1,450`, `b_est = 1,479.5`, `s = 293.4`) -> **`CL_s <= 1.07e-13` (EXCLUDED)**; `1000 GeV` (`n_obs = 89`, `b_est = 79.7`, `s = 39.1`) -> **`CL_s <= 0.0194 < 0.05` (EXCLUDED)**; `1500 GeV` (`n_obs = 18`, `b_est = 16.94`, `s = 6.85`) -> `CL_s = 0.2281` (**NOT excluded at `g = 0.20`**, honestly reported).
  - **`u1_lmu_ltau` Policy:** Strictly **`HOLD`** (`0` valence-quark charges in `UvZPrimeLeptoquark/Cert.lean`).

---

## 4. Campaign `C3b` — Decoupled `G1-Human` HEPData `ins2904423` Harness (`etier=5`)

- **Module:** `campaigns/c3b_hepdata_pyhf.py`
- **Gate Status:** `GATED (G1-Human)` — zero automated `hepdata.net` requests, zero Cloudflare Turnstile bypass. Fail-closed `verify_g1_human_staged_workspace` enforces human-downloaded HistFactory JSON + 64-hex SHA-256 pin + `ATTRIBUTION.json` + `G0-SPDX` check + asymptotic `CL_s` evaluation for `5 TeV` `scalar_lq_s3` / `vector_lq_u1` while keeping `u1_lmu_ltau` strictly on **HOLD** (unit- and mutation-tested).
