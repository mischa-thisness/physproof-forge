# Wave 2 Empirical Campaign Execution Receipts (`C1`, `C5`, `C3a`, `C3b`)

> **Charter:** Executive Council Decision Record `CNL-20261214-15F6` (`APPROVE_WITH_GATES`, 7/7)  
> **Compute Discipline:** 100% Colab-first (`0%` daytime local GPU load), `0` GPUs during WAN downloads, dedicated isolated expedition VMs (`exp-c1-nist`, `exp-c5-qpu`, `exp-c5-qpu-detail`, `exp-c5-qpu-fix`, `exp-c3a-cern`) with boot-time detached in-VM TTL self-kill watchdogs + sibling-safe caller `finally:` teardown (`0` disruption to active sibling sessions).  
> **Actual Wave 2 Colab CU Spend:** `~0.60 CU` total (vs. `2.50 CU` Wave 2 allocation and `40.0 CU` Waves 0–3 program ceiling; live reserve `5,015.09 CU >= 3,500.00 CU` floor).  
> **SPDX Firewall (`G0-SPDX`):** `0 B` of raw experimental archives, non-CC0 datasets, or PII committed to `PhysProof`, `physproof-forge`, or public R2. All `CC-BY-4.0` QPU archive checksums and DOIs are pinned in [`../attributions/C5_ATTRIBUTION.json`](../attributions/C5_ATTRIBUTION.json).

---

## 1. Campaign `C1` — NIST Shalm 2015 / Bierhorst 2018 Photonic Bell (`etier=4`)

- **Module:** `campaigns/c1_nist_bell.py` · **Session:** `exp-c1-nist` (`cpu-highram`, `3m25s`, `~0.015 CU`, cleanly torn down)
- **License Basis:** `17 U.S.C. § 105` (`zeroBundledRawData = true`; `0 B` raw HDF5 stored in repos/R2)
- **Quarantine & Biased-Setting LHV Admissibility (`tau = 1/2000 = 5/10000 = 5.0e-4`):**
  - `03_31_..._training...hdf5` (`BAD SET, DO NOT ANALYZE`) hard-blocked fail-closed (`c1_blocked_training_run`, mutation-tested).
  - `01_11_...run4.afterTimingfix...hdf5` (`2,026,925,834 B`, `337,818,639` pulses, `sha256 = 8e03940944cf29ae8574e25ea993f90327361cd7b23616de38d1a884110cc7bf`, `merkle_8MiB = f6278b013d8c85add30ebd1623895dc6f1b3ab6c162b889191476235c899b400`) quarantined strictly as upstream PEF calibration (`W_0 = 1` excluded). Observed documented `0.91%` Alice RNG setting bias (`170,445,811` vs. `167,372,707` + `121` double-fires mapped `3 -> 0`). Conditioning strictly on each `(x, y)` block on `01_11` eliminated setting-bias betting with zero holdout lookahead.
  - Because empirical setting spreads across the 4 holdouts range from `3.88e-5` (`02_54`) to `1.29e-4` (`19_45`), the PEF is optimized and verified by exact integer cross-multiplication across ALL **`10 × 16 = 160` biased-setting LHV corners** (`MicroKernel.IsLhv16VertexAdmissible nistCal0111Bet 1 2000`, `settingCornerDen 2000 = 16,000,000`, `tau = 5.0e-4`, covering the worst holdout empirical spread by **`3.88×`**; empirical setting-bias envelope enforced fail-closed).
- **Exact Biased-Setting LHV-Admissible Rational `Fin 16` PEF (`D = 1,000,000,000`, `tau = 1/2000`, `max_vertex_sum = 16,000,000,000,000,000 <= 16,000,000,000,000,000` across all `160` corners, raw `0xFFFF` clicks, `idx = 8*x + 4*y + 2*a + b`):**
  `[1000000000, 996454406, 998516338, 1003916936, 1000000000, 1000000000, 992521769, 1001477739, 1000000000, 994583701, 999999996, 1003531435, 1000000000, 1000000000, 1000000003, 991044033]`
- **`K = 1` Cross-Run Holdout Exact `DyadicLB128` Ville Results (`tau = 1/2000`, `0` float64 drift):**

| Run ID | Bytes | Aligned Pulses | Empirical `max\|P(x,y)-1/4\|` | 8 MiB WebCrypto Merkle Root (prefix, chunks) | `log10(W)` LB (`tau=1/2000`) | Anytime-Valid Ville `p <=` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `17_04_completeblind` | `2,600,519,664` | `356,464,574` | `8.36e-05` | `1507a25c9a6d0004…` (`311`) | **`+4.8371`** | **`1.455e-05`** |
| `02_54` | `1,328,501,209` | `203,681,462` | `3.88e-05` | `d145c9bc6bf3f284…` (`159`) | **`+1.9010`** | **`1.256e-02`** |
| `19_45_nolightconeshift` | `1,261,984,692` | `182,659,855` | `1.29e-04` | `bfb4656597d06609…` (`151`) | **`+1.3335`** | **`4.640e-02`** |
| `03_43_afterfixingModeLocking` | `736,902,908` | `107,109,596` | `1.10e-04` | `cf6484f4ccf44c9c…` (`88`) | **`+0.5591`** | **`2.760e-01`** |
| **Combined 4-Holdout Product (`full16`)** | **`5,927,908,473`** | **`849,915,487`** | `<= 1.29e-04` | — | **`+8.6306`** | **`2.341e-09`** |
| **Combined 4-Holdout Product (`win5`)** | **`5,927,908,473`** | **`849,915,487`** | `<= 1.29e-04` | — | **`+6.4744`** | **`3.354e-07`** |
| **100M LHV Uniform & Biased-Corner Controls (`160/160` corners)** | — | `100,000,000` | `5.00e-04` | — | **`<= 0.0000`** | **`1.0` (PASS)** |

- **Ultra-Conservative `tau = 1/1000` (`1.0e-3`, `7.8×` worst holdout spread) Sensitivity Audit:** `17_04` `log10(W) = +2.2583` (`p <= 5.52e-3`), Combined 4-holdout `log10(W) = +3.9395` (`p <= 1.15e-4`).

---

## 2. Campaign `C5` — 6 `CC-BY-4.0` QPU Hardware Shot Archives (`etier=5`)

- **Module:** `campaigns/c5_qpu_shots.py` · **Sessions:** `exp-c5-qpu` + `exp-c5-qpu-detail` + `exp-c5-qpu-fix` (`cpu-highram`, `0` GPUs during WAN, `~0.10 CU`, cleanly torn down)
- **Attribution & SPDX Firewall:** All 6 `CC-BY-4.0` Zenodo archives (`1.31 GB` combined) verified via exact MD5 match + SHA-256 in [`../attributions/C5_ATTRIBUTION.json`](../attributions/C5_ATTRIBUTION.json) (`0 B` raw data in `PhysProof`/R2; NC-ND & PDF-only non-shot records blocked fail-closed and mutation-tested). `5/6` archives parsed to raw hardware bitstrings/shots; `1/6` (`23683180`) honestly marked `checksum_verified_only` with `null` empirical metrics (nested archives contain untrusted `.pkl` binaries blocked from unpickling by security policy; zero-sample vacuity fail-closed and mutation-tested).
- **Verified Hardware Summaries & Deduplicated Finite-Shot Slacks ($\delta = 10^{-4}$):**
  1. **Zenodo `24031814` (OSIRIS `ibm_fez` v2.0, `285,606 B`, `sha256 = 320115b06dff708c…`):** Deduplicated strictly by `job_id` across 3 distinct jobs (`156,672` unique shots total; duplicate ledger/receipt/result JSONs excluded). `OSIRIS-HP-002` (`job_id = dbnchbgqtr0c73acppe0`, `36` circuits = `73,728` shots across 4 arms) yields `Arm A` (`3` blocks × `3` bases `XX/YY/ZZ` = `9` circuits × `2,048` shots = **`18,432` un-duplicated Arm A shots**, `M = 6,144` shots/basis) Bell fidelity `F_arm_a = 0.919434` (`<XX>=0.867513`, `<YY>=-0.881185`, `<ZZ>=0.929036`). Exact 3-basis Hoeffding radius `eps = sqrt(3 * ln(2/1e-4) / (8 * 6144)) = 0.024586`. Yields exact rational Watrous dual-SDP witness strictly for the **effective 1-qubit Pauli-noise model parameterized by `p_err = 1 - F_arm_a`** (not full process tomography): **`p_err = 806/10000`**, **`z_diag = 1052/10000`**, **`choi_psd_min_eig_slack = 123/5000 > 0`**, certifying **`403/2500 <= ||Phi_p - Id||_diamond <= 263/1250`** (`0.1612 <= diamond <= 0.2104`); planted infeasible dual mutant `z_diag = 805/10000` fails closed (`min_eig_slack = -1/10000 < 0`).
  2. **Zenodo `20768087` (IBM Heron `ibm_fez.tar.gz`, `9,021,652 B`, `sha256 = 61ce8e64d45efb1b…`):** Parsed all `41` `bitstrings.json` files (`per_shot_cregs`, `82` repetition-code circuits across `d=3..11`, `164,864` hardware shots, **`31,051,776` real syndrome bits**, `6,032,412` syndrome `1`-bits, raw mean syndrome bit rate `0.194269`, `hoeffding_eps_per_circuit_2048 = 0.049172`, `hoeffding_eps_pooled = 0.005480`).
  3. **Zenodo `14641262` (QuEra Aquila `run1s1.json`, `714,911 B`, `sha256 = 2dfd0939880d5472…`):** `1,000` shots × `10` atoms, **`preSequence` defect mask applied** (`946/1000` perfect loads, $\eta = 0.9943$), unmasked Rydberg excitation `0.781400` vs. masked `0.780147` (`defect_bias = 0.001253`, `max_nn_correlator_bias = 0.001809`), `hoeffding_eps = 0.070369`.
  4. **Zenodo `17817109` (Trapped-Ion Fermi-Hubbard `fermionic_dynamics.zip`, `111,888,154 B`, `sha256 = e0b35369617bc4ec…`):** `6,400` shots across `4` `.h5` files, `hoeffding_eps = 0.027816`, Lieb-Robinson connected spin correlators decaying across `r = 1..8`: `0.8609, 0.3116, 0.3050, 0.3217, 0.2863, 0.3128, 0.2847, 0.2659`.
  5. **Zenodo `23339851` (IBM Geometric Heat Pump `geopump.tgz`, `5,553,775 B`, `sha256 = e4ff6c88f2f3acd9…`):** `12` `.npz` files, `18,000` shots, `p1 ∈ [0.723479, 0.735785]`, binary KL to mixed `[0.149333, 0.166959]` bits, `hoeffding_eps = 0.016586`.
  6. **Zenodo `23683180` (Classical Shadows `shadow_chain_data.tar.gz`, `1,046,666,657 B`, `md5 = db13404faf9182ffb463fb9550853749`, `sha256 = d98bf24dad2765aa…`):** `status = checksum_verified_only` — full `1.05 GB` archive MD5/SHA-256 verified intact; streaming member #1 (`./afmh_reduced_results.tar.gz`) confirmed nested archives store Python `.pkl` binaries (`15` `.pkl` files, unpickling blocked by security policy); empirical metrics strictly `null`.

---

## 3. Campaign `C3a` — CERN `CC0-1.0` CMS Run 2 DoubleMuon NanoAODv9 (`etier=4` bg-free / `etier=5` DY fit)

- **Module:** `campaigns/c3a_cern_dimuon.py` · **Session:** `exp-c3a-cern` (`cpu-highram`, `19m17s`, `~0.085 CU`, `0` GPUs during WAN, cleanly torn down)
- **Stream & Disk Safety:** `57/57` files (`recid 30522` Run2016G + `recid 30555` Run2016H, `88,254,727,094 B` = `88.25 GB`, `0` errors) streamed via 4-worker native `xrdcp` (`root://eospublic.cern.ch:1094`) at **`78.88 MB/s` sustained** with immediate `/tmp/c3a_cern/*.root` eviction (`< 50 GB` watermark; `uproot` HTTP Range reads banned fail-closed).
- **Exact Counts & Look-Elsewhere Effect:**
  - `94,148,416` CMS events scanned -> `12,222,327` tight isolated opposite-sign dimuon pairs (`pT > 20 GeV, |eta| < 2.4, tightId, pfRelIso04 < 0.25`); Z-boson peak (`[85, 97] GeV`): `9,324,495` pairs (`76.3%`).
  - CMS 3-parameter PDF Drell-Yan continuum fit (`[200, 3000] GeV`, `c0 = -8.8905, c1 = -3.7308, c2 = 20.6186`): `u_max = 3.8532` (`1.963σ` local at `1449.14 GeV`, `p_local = 0.02483`), `N(u0 = 1.0) = 3` upcrossings -> Gross–Vitells **`p_global <= 0.7452`** (`<= 745191/1000000`, `no_global_5sigma_excess = true`).
- **Strict Scope Separation (`TESTABLE_E4` vs. `TESTABLE_E35_OFFKERNEL_BG_FIT` vs. `HOLD`):**
  - **Background-Free (`TESTABLE_E4`, `etier=4`, `kernel_replayable=true`, `b >= 0`, ZERO fit assumption):** `[2000, 3000] GeV` has **`n_obs = 0` events** -> `P(N = 0 | s >= 3) <= 49788/1000000 < 0.05` (95% CL) and `M = 2.1 TeV, g_{B-L} = 0.50 (s >= 6)` -> **`P(N = 0 | s >= 6) <= 2479/1000000 < 0.0025`** (99.75% CL); `[1800, 2000] GeV` has **`n_obs = 2` events** -> `P(N <= 2 | s >= 7) <= 29637/1000000 < 0.05`.
  - **Off-Kernel Drell-Yan Continuum-Fitted (`TESTABLE_E35_OFFKERNEL_BG_FIT`, `etier=5`, `kernel_replayable=false`, conservative `floor(lam_tot * 100)/100`, `g_{B-L} = 0.20, L = 16.3 fb^-1`):** `500 GeV` (`n_obs = 1,450`, `b_est = 1,479.5`, `s = 293.4`, `lambda_sb = 177292/100`) -> **`CL_s <= 1.07e-13` (EXCLUDED)**; `1000 GeV` (`n_obs = 89`, `b_est = 79.7`, `s = 39.1`, `lambda_sb = 11883/100`) -> **`CL_s <= 0.019406 < 0.05` (EXCLUDED)**; `1500 GeV` (`n_obs = 18`, `b_est = 16.943`, `s = 6.846`, `lambda_sb = 2378/100`) -> `CL_s = 0.228799` (**NOT excluded at `g = 0.20`**, honestly reported).
  - **`u1_lmu_ltau` Policy:** Strictly **`HOLD`** (`0` valence-quark charges in `UvZPrimeLeptoquark/Cert.lean`).

---

## 4. Campaign `C3b` — Decoupled `G1-Human` HEPData `ins2904423` Harness (`etier=5`)

- **Module:** `campaigns/c3b_hepdata_pyhf.py`
- **Gate Status:** `GATED (G1-Human)` — zero automated `hepdata.net` requests, zero Cloudflare Turnstile bypass. Fail-closed `verify_g1_human_staged_workspace` enforces human-downloaded HistFactory JSON + 64-hex SHA-256 pin + `ATTRIBUTION.json` + `G0-SPDX` check + exact Cowan et al. (2011) eqs. (16)/(62)/(66) one-sided Poisson profile-likelihood `CL_s` evaluation for `5 TeV` `scalar_lq_s3` / `vector_lq_u1` while keeping `u1_lmu_ltau` strictly on **HOLD** (unit- and mutation-tested).
