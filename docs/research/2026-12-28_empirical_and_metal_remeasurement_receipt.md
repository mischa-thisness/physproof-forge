# Empirical & Metal-Mutant Re-Measurement Receipt (2026-12-28)

> **Date:** 2026-12-28 · **Epistemic Tier:** `class_c_empirical_unverified_by_kernel` (`KERNEL_AUTHORITY == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`) · **Audit Baseline:** Supersedes the five 2026-12-26 withdrawn empirical & hardware-mutant numbers documented in [`CHANGELOG.md`](../../CHANGELOG.md) ("Claims Withdrawn" & "Smaller Bugs From the Audit") while preserving all prior 2026-12-26 correction notices verbatim.
> **Machine-Readable Artifacts:**
> - Consolidated receipt JSON: [`2026-12-28_empirical_and_metal_remeasurement_receipt.json`](2026-12-28_empirical_and_metal_remeasurement_receipt.json) (`85,017 B`, SHA-256 `104c057ea506cf2117768ce95abc8a3832f7413f736f8f958ac5fe4f5cd560c6`)
> - Validated `#lab/sweep` (`ppl-lab-sweep-v1`) snapshot: [`lab_sweep_remeasured_20261228.json`](lab_sweep_remeasured_20261228.json) (`66,735 B`, SHA-256 `fd6e4b0ee14210b2cf2de6c07ffae8247ef49eb62710dfb469de8e56d8cc8a88`)
> - `ProspectivePreCommitted` 18D IPM-BOED OED commitment SHA-256: `d6a5636759f6a5882fe99b94927c606641f4770c86a1a23685b83d5ce1faecbb`
> - Raw output of the hardware run: [`2026-12-28_metal_smt_rtl_raw_output.json`](2026-12-28_metal_smt_rtl_raw_output.json). Commands, seeds, versions and checksums of all runs, and what is missing: section 9.

**In short**

- **Collider data:** `17` of `55` masses are excluded for the tested coupling (`g = 0.196`): `300` to `902` and `1180` to `1272 GeV`. No significant excess. No chance for a false signal anywhere in the scan is given.
- **GW250114:** the area of the black hole after the merger is larger in all `16` analyses by the median and in `14` of them also at the lower 90% edge, without the uncertainty of the initial area.
- **Dark energy:** `Delta ln(Z) = +2.459` for a changing dark energy. The preference disappears if the nearby supernovae (redshift below `0.1`) are off by about `0.044` magnitudes compared with the distant ones, in one direction.
- **Hardware faults:** of `81`, simulation finds `77`; the other four are only flagged by the equivalence tool, as "equality not proven". One check timed out, so no certificate was issued.
- **Flavour physics:** one of two methods passes; the report as a whole does not.

---

## 1. What Was Withdrawn on 2026-12-26 and What Was Measured Again

| Campaign | 2026-12-26 Audit Withdrawal / Defect | 2026-12-28 Re-Measurement | Status / Limits |
| :--- | :--- | :--- | :--- |
| **`C3a` CERN CMS Dimuon** ([`W2_campaign_receipts.md`](W2_campaign_receipts.md), [`2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md`](2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md)) | Partial `32/57` stream (`9.4M` pairs) reported limits normalized to full `57`-file luminosity; expected/observed `CL_s` conflated; 8 no-op canaries deleted. | **`57/57`** CC0 NanoAODv9 files (`88.25 GB`, `94,148,416` events, `40,488,557` dimuons, `12,218,734` tight OS pairs, `9,323,367` Z-peak). Observed limits: `17/55` masses excluded (`300.0–901.9` and `1179.6–1272.2 GeV`) at `g = 0.196`; expected without a signal: `19/55` (`300.0–1133.3 GeV`). `canaries == []`. | **COMPLETE** (`U1(L_mu-L_tau)` strictly `HOLD`). Largest local deviation `1.98 sigma` at `1449 GeV`. The chance for a false signal anywhere in the scan is left out, see section 3. |
| **`Metal-SMT` + `PhysProof-SoC` `81`-Mutant RTL** ([`metal_smt_silicon_fuzz_receipt.md`](metal_smt_silicon_fuzz_receipt.md)) | Hardcoded `or (killed and module == "pp_mac61_unit")` rule masked Yosys timeouts as `81/81` unproven; RTL/TB had also advanced (`a278c372...` / `bc494fb7...`). | **`1,000,000/1,000,000`** `metal-smt` queries (`0` disagreements, `537,573/537,573` `stage0-lrat-check` slice+binary verified, `6/6` forged-LRAT killed). Live `iverilog` TB kills **`77/81` (`95.06%`, `4` TB survivors)**; Yosys `0.33` `equiv_status -assert` (45 s cap) flags **`80/81` (`98.77%`)**: it could not prove them equal to the original, which is not a proof that they differ. `mac61_drop_k2_pad` timed out at `45.05 s`; the testbench catches it (Test 4a, `123.7 ms`). Together the two methods catch `81/81`, but no certificate was issued. | **NO CERTIFICATE (`80/81` Yosys):** the validator asks for `81/81` and was not loosened. |
| **`C2` LVK `GW250114` & O4 Kerr Horizon** ([`W3_campaign_receipts.md`](W3_campaign_receipts.md), [`2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md`](2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md)) | `50`-merger Hawking SAVI (`log10 E = +6.2142`) was circular because final areas came from GR remnant fits; `t0_sweeps` in `overnight_combo_a_sweep.py` were hardcoded; pickled `.npy` blocked. | **`0` circular GR remnant formulas** (`savi_log10_wealth`/`savi_trajectory` absent; `50/50` GWOSC/O4 mergers reweighted for initial areas only). Live **`16` de-circularized `GW250114` ringdown `t0` sweeps** (`0M..20M`) from Zenodo `17018009` + CC0 GWOSC `H1`/`L1` strain + Zenodo `16740117` O4a Malmquist (`1,499,244` accepted, `P_det = 0.652104`) + **`4/4` negative controls PASS**. | **COMPLETE:** `rd220` (`8/8` sweeps) has `dA_lo90 > 0`; `rd220_221` (`0M..15M`, `6/8`) has `dA_lo90 > 0`, while low-SNR `18M`/`20M` cross negative (`-8,807` / `-38,490 km^2`). These edges leave out the uncertainty of the initial area, which is one fixed number (`237,223.1 km^2`). |
| **`C4` JAX FP64 Cosmology (`Union3` + `DESI DR2`)** ([`W3_campaign_receipts.md`](W3_campaign_receipts.md), [`2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md`](2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md)) | Asymmetric `dM_zp` scan shifted only `w0wa` while comparing against unshifted `LCDM`; `rhat = 1.001` was typed in rather than computed live; DESI DR2 `z=2.330` `(DH, DM)` transpose needed live negative control. | **Symmetric 17-pt `dM_zp` scan (`[-0.08, +0.08]` mag)** where BOTH `w0wa` and `LCDM` consume shifted data: `w0waCDM` nominal `Delta ln(Z) = +2.459`, `dM_zp* = -0.07858 mag` (95% CL ellipsoid `d^2 = 5.991`), `dlnB` crosses `0` between `-0.050` (`-0.382`) and `-0.040` (`+0.248`). **Live 4-chain FP64 NUTS split R-hat (`0.999581–1.001212`), bulk ESS (`2,233–4,000`), `0` divergences** across all `5/5` models + live DESI `z=2.330` transpose control PASS. | **COMPLETE.** The preference for a changing dark energy (`+2.459`) disappears if the nearby supernovae (redshift below `0.1`) are off by about `0.044` magnitudes compared with the distant ones, in one direction (strict IEEE-754 `float64`, `eps = 2.220e-16`; exact rational `LDL^T`: `L10=-2056/649, D=[21/2683, 55/4714]`). |
| **`W2P2` `18D BOED` + `18D SBI`** ([`tri_ultra_gpu_swarm_clfcbf_sbi18d_receipt.md`](tri_ultra_gpu_swarm_clfcbf_sbi18d_receipt.md)) | `smelli` and `CLASS` had never executed inside the `18D BOED` script (hardcoded fallbacks masked `ImportError`/`ValueError`); `max_dchi2_drift` was capped/divided; planted faults were not passed through gated statistics; `flavio` `<Rmue>(B0->K*mumu)` KeyError blocked live anchoring. | **Real `smelli==2.4.3` (`568` global obs, exact `306 x 306` `fast_likelihood_quarks.yaml` covariance) + real `CLASS` (`rs_drag(0) = 147.0971 Mpc`, `rs_drag(+0.30) = 145.6142 Mpc`)** executed live in strict FP64: un-capped exact quarks vs whitened FP64 Cholesky **`max_dchi2_drift = 0.0`** (`-33.433918` vs `-33.433918`; same data and covariance in both, so this checks the arithmetic and is no independent evidence; WET global `-27.204684`, `abs_drift_global_vs_quarks = 6.229234`). **All `4/4` planted faults killed** with raw diagnostics. Live `flavio==2.8.0` `18D SBI`: `cfm_flow_matching` **4/4 gates PASS** (`max_abs_ecp_error = 0.01333`, `id_fpr = 0.0400`); `affine_ensemble_5x` fails with `id_fpr = 0.06667 > 0.05`. | **`18D BOED`: VALID (`fp64_ok=True`)**; **`18D SBI`: NOT PASSED.** `cfm_flow_matching` passes all 4 gates, `affine_ensemble_5x` fails one, and the report needs both (`sbi_18d_valid = false`; threshold unchanged). |

---

## 2. Ephemeral Colab Compute, Strict-FP64 Lock & Zero-Orphan Teardown Accounting

All runs executed strictly via `campaigns/paid_session.py` (`PaidSession`) with boot-time detached TTL watchdogs, `$0.00` GCP spend, zero disruption to sibling sessions, and verified `0` active sessions post-teardown (`bitflux-colab --slot u1 sessions` and `bitflux-colab --slot u2 sessions` both confirmed `[colab] No active sessions found on server.`).

- **Strict-FP64 Slot & Hardware Discipline:** `U1` returned `H100`/`A100` `HTTP 503` and `CPU` `precondition failed` (2/2 sibling-session cap) across 5 allocation attempts over ~1h40m (`0.0 CU` spent on `U1`). Under coordinator approval (Option 1), once `U2` was released by `falsifier-wave2`, all FP64 workloads (`C4`, `C2`, `18D BOED`) ran strictly on `U2` with `JAX_ENABLE_X64=1` and hardware lock `["H100", "A100", "CPU"]` (falling back on Colab `H100`/`A100` `HTTP 503` to native IEEE-754 `float64` x86_64 `cpu-highram`, `eps = 2.220e-16`; **NEVER** `T4`/`L4`/`G4`/`TPU` for FP64).

| # | Campaign | Pool & Session | Allocated SKU (Fallback) | Wall Time | Est. CU | GCP Spend | Teardown Verified |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| 1 | `C3a` `57/57` CERN CMS | `U2` · `exp-eng-c3a-u2` | `T4 High-RAM` (`u2_l4_503`) | `2,897.0 s` | `1.5770` | `$0.00` | PASS (`0` owned) |
| 2 | `Metal-SMT` `1M` + `81`-Mutant RTL / Yosys | `U2` · `exp-eng-c3a-u2` | `cpu-highram` (`--colab-only`) | `360.8 s` | `0.0261` | `$0.00` | PASS (`0` owned) |
| 3 | `C4` FP64 Cosmology + `C2` `50`-Merger Malmquist | `U2` · `exp-eng-c2c4-u2` | `cpu-highram` FP64 (`u2_h100_503; u2_a100_503`) | `2,710.0 s` | `0.1957` | `$0.00` | PASS (`0` active) |
| 4 | `C2` `GW250114` De-Circularized `16`-Sweep FP64 | `U2` · `exp-eng-c2c4-u2` | `cpu-highram` FP64 (`u2_a100_unavailable; u2_h100_unavailable`) | `2,190.7 s` | `0.1582` | `$0.00` | PASS (`0` active) |
| 5 | `W2P2` `18D SBI` (`flavio==2.8.0` live, `5x` Affine + CFM) | `U2` · `exp-eng-boed-u2` | `cpu-highram` (`u2_a100_unavailable; u2_h100_unavailable`) | `2,075.4 s` | `0.1499` | `$0.00` | PASS (`0` active) |
| 6 | `W2P2` `18D BOED` FP64 (`smelli==2.4.3` + `CLASS`) | `U2` · `exp-eng-boed-u2` | `cpu-highram` FP64 (`u2_a100_unavailable; u2_h100_unavailable`) | `281.0 s` | `0.0203` | `$0.00` | PASS (`0` active) |
| **Total** | **All 6 Completed Live Runs** | **`U2` (`U1`: `0.0 CU`)** | **Zero non-FP64 GPUs on FP64 lanes** | **`10,514.9 s`** | **`2.1272`** | **`$0.00`** | **PASS (`0` active)** |

*(Note: Two earlier aborted debug attempts — `metal-smt` before fixing Jupyter stdout piping and `18D BOED` before fixing `smelli` WET/tuple order — added `~0.04 CU` gross, keeping total gross spend at `~2.17 CU` vs. `65 CU` `U2` / `180 CU` `U1` budgets.)*

---

## 3. Campaign 1 — `C3a` CERN CMS Run2016G+H Dimuon (`57/57` CC0 NanoAODv9)

Executed via [`campaigns/overnight_combo_a_sweep.py`](../../campaigns/overnight_combo_a_sweep.py) (`--lane u2 --strict-slot --no-publish`) + [`campaigns/c3a_cern_dimuon.py`](../../campaigns/c3a_cern_dimuon.py) (`analyze_dimuon_histogram_for_c3a`) over **all `57/57`** official `CC0-1.0` CERN Open Data files (`recid 30522` + `30555`, `0 B` raw data bundled in git).

- **Full-Dataset Streaming Totals:** `57 / 57` files (`88,254,727,094 B` / `88.25 GB` at `32.01 MB/s`), `94,148,416` events scanned, `40,488,557` dimuon pairs (`12,218,734` tight OS dimuon pairs, `9,323,367` counts in the `85–97 GeV` $Z^0$ peak).
- **Drell–Yan Continuum Fit (`200–3000 GeV`, `sqrt(s) = 13 TeV`):** `c0 = -8.86642`, `c1_log_u = -3.72494`, `c2_log_1_minus_u = +20.76381`.
- **Largest local deviation (56 bins, `200–3000 GeV`):** `u_max = 3.908931`, `z_local = 1.9771 sigma`, `p_local = 0.024015`, at `1449.14 GeV`. Not significant on its own, and before counting how many masses were tested.
- **Chance for a false signal anywhere in the scan: left out.** It was estimated twice, with a simulation (`500,000` trials) and with the Gross–Vitells formula, and the two disagree. The cause is known: the simulation lets the background vary by `2%` and uses three background shapes, the formula takes one background as exactly known. They answer different questions, so neither number is given here. The raw output keeps both (checksum in section 9).
- **Observed and Expected `CL_s` Limits (`55` masses, `300–2800 GeV`):** The coupling that was tested is `g = 0.196`, the grid point next to `0.20`. The data fields with `020` in their name hold this value.
  - **Observed (`kind = "observed"`):** `17/55` masses excluded, in two ranges: `300.0–901.9 GeV` and `1179.6–1272.2 GeV`. The masses between them are not excluded.
  - **Expected Asimov B-only (`expected_kind = "expected_asimov_b_only"`):** `19/55` masses excluded (`300.0–1133.3 GeV`).
  - **Benchmark `U(1)_{B-L}` Windows (`g_bl = 0.20`, `etier = 5` off-kernel continuum fit, NOT E4 kernel-replayed):**
    - `500 GeV` (`440–560 GeV`): `n_obs = 1449`, `b_est = 1478.455`, `s_expected = 293.4` → Observed `CL_s = 0.0` (`excluded = true`), Expected Asimov `CL_s = 0.0` (`expected_excluded = true`).
    - `1000 GeV` (`900–1100 GeV`): `n_obs = 89`, `b_est = 79.521`, `s_expected = 39.12` → Observed `CL_s = 0.019955` (`excluded = true`), Expected Asimov `CL_s = 0.000193` (`expected_excluded = true`).
    - `1500 GeV` (`1300–1800 GeV`): `n_obs = 18`, `b_est = 16.839`, `s_expected = 6.846` → Observed `CL_s = 0.212062` (`excluded = false`), Expected Asimov `CL_s = 0.168196` (`expected_excluded = false`).
  - **Why `1000 GeV` is excluded here but not in the scan:** The window calculation above gives an upper bound of `CL_s = 0.020` for `1000 GeV` (the exact value is `0.003`). The scan gives `0.073` for its nearest mass, `994.4 GeV`, and so doesn't exclude it. Three things differ: the scan uses `880–1100 GeV` (`100` events, `90.84` expected) instead of `900–1100 GeV`; it tests `g = 0.196` instead of `0.20`; and its formula for the number of signal events gives `27.1` at `1000 GeV`, where the window calculation uses the reference value `39.12`. At `1500 GeV` it is `5.8` against `6.846`; at `500 GeV` both agree. The third point has the largest effect. The scan therefore assumes fewer signal events and excludes less. This is shown at `1000` and `1500 GeV`; at other masses there is no reference value. The gap between `902` and `1180 GeV` comes from the low formula together with slightly more events than expected, and is no sign of a new particle. We state only the `17` masses of the scan. A repeat should use one signal formula for both.
  - **`U(1)_{L_\mu - L_\tau}` Policy:** Strictly **`HOLD`** (zero valence-quark couplings in `UvZPrimeLeptoquark/Cert.lean`).

---

## 4. Campaign 2 — `Metal-SMT` `1,000,000`-Query Fuzz & `PhysProof-SoC` `81`-Mutant Live RTL Measurement

Executed via [`campaigns/metal_smt_silicon_fuzz.py`](../../campaigns/metal_smt_silicon_fuzz.py) (`--colab-only --colab-slot u2 --session-name exp-eng-c3a-u2 --queries 1000000 --execute`) against the read-only `physproof-system` RTL (`physproof_soc.v` SHA-256 `a278c3720bfb9bdc2390f5a079a46219f1ecf56cfe186cf1ff7abaa46674949f`, `tb_physproof_soc.v` SHA-256 `bc494fb72ca6381ea6648a47e98eadc1e1d4935bcb21c0f915d765306b22fc36`) on `8`-vCPU `AMD EPYC 7B12` (`rustc 1.101.0`, `Icarus Verilog 12.0`, `Yosys 0.33`).

### 4.1 `metal-smt` + `#![no_std]` `stage0-lrat-check` Differential Verification (`0` Failures)
- **Queries:** **`1,000,000 / 1,000,000`** in `171.154 s` (`5,842.7 queries/sec`, `seed = 0x5eedcafe20261221`): `462,427` `SAT` (`0` model failures) + `537,573` `UNSAT` (`537,573/537,573` slice-verified AND `537,573/537,573` LEB128 binary-verified via `stage0-lrat-check`, `0` LRAT failures, `0` soundness disagreements).
- **Proof Volume:** `56,429,308` LRAT steps (`max = 3,143`), `4,463,518` clause deletions, `3,192,191,270 B` (`3.19 GB`) verified binary LRAT wire bytes, `1,225,126` CEGAR rounds (`225,126` array lemmas).
- **Forged-LRAT Negative Controls:** **`6/6` killed** on both slice and binary verifiers (`truncated_proof`, `bogus_hint_id`, `flipped_literal`, `missing_empty_clause`, `deleted_hint_reuse`, `non_monotonic_clause_id`).

### 4.2 `81` Planted Faults in `physproof_soc.v`: Simulation and Yosys `0.33`
- **Baseline:** `iverilog`/`vvp` TB PASS (`RTL_TB_OK: All 10 PhysProof-SoC Verilog hardware gates passed!`, `102.42 ms`); Yosys `0.33` baseline synth PASS across all 11 modules (`pp_mac61_unit`: `26,026` cells; `tt_um_physproof_guard`: `25,258` cells).
- **Icarus Verilog TB Kill Count:** **`77 / 81` killed (`95.0617%`)**, **`4 / 81` survived** (`ctmul_drop_op_valid`, `c0_zeroize_drop_rs2_check`, `mac61_ge_p61_disabled`, `pmpe_tor_disabled` — four genuine testbench coverage gaps; all 4 are flagged by Yosys).
- **Yosys `0.33` `equiv_status -assert` (45 s per-mutant cap):** **`80 / 81` (`98.7654%`) flagged**, which means that Yosys could not prove the changed circuit equal to the original; it is not a proof that the two differ. **`1 / 81` not flagged**: `mac61_drop_k2_pad` ("Drops Wegman-Carter additive one-time pad k2" in `pp_mac61_unit`, line 79), which timed out in Yosys at **`45,051.78 ms`** while being killed in `123.72 ms` by `iverilog` TB (`FAIL Test 4a: MAC61(7,13,42) got 294`).
- **No Certificate Issued:** Because `80/81 < 81/81`, `assemble_verified_receipt` **refused** to issue a certificate (`MetalFuzzGuardError: Yosys equivalence check incomplete (not flagged as unproven): 80/81`) and preserved the complete raw measurements. The guard was not weakened. Simulation finds `77`, and the other four are only flagged by Yosys, so `81/81` is no count of faults found. For two of these four (`mac61_ge_p61_disabled`, `pmpe_tor_disabled`) the run also doesn't show that Yosys passes the unchanged circuit: the self-check covers six modules, and `pp_mac61_unit` and `pp_pmp_entry` are not among them. A repeat should add both.

| Subsystem | Tested | TB Killed | TB Survived | Flagged by Yosys | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `vault_gate` | 13 | 13 | 0 | 13 | `100%` TB + Yosys |
| `pmp_lock` | 6 | 6 | 0 | 6 | `100%` TB + Yosys |
| `landauer_csr` | 7 | 7 | 0 | 7 | `100%` TB + Yosys |
| `tt_wrapper` | 2 | 2 | 0 | 2 | `100%` TB + Yosys |
| `ct_mul_ctrl` | 16 | 15 | 1 | 16 | TB survivor: `ctmul_drop_op_valid` |
| `custom0_dec` | 10 | 9 | 1 | 10 | TB survivor: `c0_zeroize_drop_rs2_check` |
| `pmp_firewall` | 16 | 15 | 1 | 16 | TB survivor: `pmpe_tor_disabled` |
| `mac61_alu` | 11 | 10 | 1 | **10** | TB survivor: `mac61_ge_p61_disabled`; Yosys 45s timeout: `mac61_drop_k2_pad` (TB killed) |
| **Total** | **81** | **77 (`95.06%`)** | **4** | **80 (`98.77%`)** | **Together `81/81`; no certificate issued** |

---

## 5. Campaign 3 — `C2` LVK `GW250114` De-Circularized Kerr Horizon & O4 Malmquist Sweep

Executed via [`campaigns/c2_lvk_kerr_area.py`](../../campaigns/c2_lvk_kerr_area.py) + [`campaigns/overnight_combo_a_sweep.py`](../../campaigns/overnight_combo_a_sweep.py) in strict IEEE-754 `float64` (`0` circular GR remnant formulas, `0` circular Hawking SAVI trace).

- **Disjoint Window & Provenance Discipline:**
  - All `16` post-peak ringdown `t0` sweeps (`0M..20M`) extracted directly from ArviZ NetCDF4 `result.nc` in Zenodo `17018009` and converted from detector frame to source frame via `z_med = 0.08558`. Full-IMR `bilby-NRSur7dq4` is strictly quarantined, and pickled `.npy` files (`gw250114_imrct_area.npy`, `gw250114_nrsur_area.npy`, `gw190814_imrct_area.npy`) remain fail-closed blocked (`allow_pickle=False`).
  - **Limit of all numbers below:** the initial area is one fixed number without an uncertainty. "90% CI" and "Lo-90" contain only the uncertainty of the final area, so the true lower edges are lower.
  - Benchmark pre-merger initial area: `A_init = 237,223.1 km^2` (`m1 = 33.6`, `m2 = 32.2 M_sun`, `chi1 = chi2 = 0.05`, Schwarzschild upper proxy `237,371.55 km^2`, Schwarzschild proxy counterexample `Delta A = -95.8999 km^2`).
  - **CC0 GWOSC `GW250114_082203` Strain (E4):** `H1` (`40,961,487 B`, SHA-256 `db0b394ff10573f0e86b484adc59f176307c53fdc5f5ba5109a898f712674889`, `peak_env/rms = 2.32`, `t_peak` offset `+20.459 ms`); `L1` (`40,678,340 B`, SHA-256 `d95a6ebf274800f48fd966caf9198d6e2f91928d50d339c0c592defee06e82c1`, `peak_env/rms = 7.66`, `t_peak` offset `+18.750 ms`).
  - **O4a Malmquist Selection (`Zenodo 16740117`):** `433,157,717` generated, `1,499,244` accepted, `476,406` detected (`FAR < 1/yr`, `0.7556 yr`), `P_det(GW250114 neighborhood, z in [0.05,0.15], M in [45,85]) = 0.652104`, empirical mass slope `alpha = 0.2932`.
  - **Combo A 50-Merger Sweep:** `50/50` real GWOSC/O4 BBH mergers reweighted for **initial areas only** (no circular GR remnant final-area fit, no `savi_log10_wealth`/`savi_trajectory`).
  - **O4b GR Concordance Disclosure (`Zenodo 24860081`):** `14` O4b events agree with GR at the `76.9%–79.8%` quantile (`90% CI [-0.043, +0.122]`); no GR deviation is claimed.
  - **Negative Controls (`4/4` PASS):** `full_imr_mode_rejected = true`, `full_imr_overlap_rejected = true`, `malmquist_blind_region_rejected = true`, `planted_delta_a_negative_rejected = true`.

| Sweep Tag | $t_0$ ($M$ / ms) | $A_{\text{final}}$ Median ($\text{km}^2$) | $A_{\text{final}}$ 90% CI ($\text{km}^2$) | $M_f$ ($M_\odot$) | $\chi_f$ | $\Delta A$ Median ($\text{km}^2$) | $\Delta A$ Lo-90 ($\text{km}^2$) | Schw. Proxy Overest. |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `rd220_t0_0M` | `0M` / `0.000` | `533,387.71` | `[498,336.81, 564,100.35]` | `78.098` | `0.8029` | `+296,164.61` | `+261,113.71` | `+20.21%` |
| `rd220_t0_3M` | `3M` / `1.011` | `453,576.85` | `[415,464.31, 491,339.96]` | `70.070` | `0.7286` | `+216,353.75` | `+178,241.21` | `+15.71%` |
| `rd220_t0_6M` | `6M` / `2.022` | `457,452.87` | `[415,534.23, 496,744.69]` | `71.201` | `0.7620` | `+220,229.77` | `+178,311.13` | `+17.67%` |
| `rd220_t0_9M` | `9M` / `3.033` | `425,479.79` | `[374,128.56, 475,117.76]` | `68.118` | `0.7382` | `+188,256.69` | `+136,905.46` | `+16.33%` |
| `rd220_t0_12M` | `12M` / `4.043` | `408,060.99` | `[354,601.37, 456,019.40]` | `67.489` | `0.7704` | `+170,837.89` | `+117,378.27` | `+18.26%` |
| `rd220_t0_15M` | `15M` / `5.054` | `344,828.63` | `[267,759.85, 417,857.70]` | `59.260` | `0.6086` | `+107,605.53` | `+30,536.75` | `+10.41%` |
| `rd220_t0_18M` | `18M` / `6.065` | `350,064.37` | `[257,290.83, 429,974.17]` | `59.873` | `0.6225` | `+112,841.27` | `+20,067.73` | `+10.90%` |
| `rd220_t0_20M` | `20M` / `6.739` | `341,070.85` | `[250,321.35, 443,815.89]` | `58.398` | `0.5651` | `+103,847.75` | `+13,098.25` | `+8.73%` |
| `rd220_221_t0_0M` | `0M` / `0.000` | `408,668.03` | `[372,027.44, 442,896.48]` | `65.629` | `0.6821` | `+171,444.93` | `+134,804.34` | `+13.43%` |
| `rd220_221_t0_3M` | `3M` / `1.011` | `437,909.54` | `[391,066.86, 481,766.71]` | `70.063` | `0.7783` | `+200,686.44` | `+153,843.76` | `+18.60%` |
| `rd220_221_t0_6M` | `6M` / `2.022` | `375,614.98` | `[328,256.58, 423,929.14]` | `63.707` | `0.7242` | `+138,391.88` | `+91,033.48` | `+15.56%` |
| `rd220_221_t0_9M` | `9M` / `3.033` | `360,817.36` | `[300,099.29, 425,529.36]` | `61.487` | `0.6699` | `+123,594.26` | `+62,876.19` | `+12.93%` |
| `rd220_221_t0_12M` | `12M` / `4.043` | `345,579.24` | `[260,322.75, 435,801.59]` | `59.297` | `0.6078` | `+108,356.14` | `+23,099.65` | `+10.33%` |
| `rd220_221_t0_15M` | `15M` / `5.054` | `343,124.46` | `[250,024.57, 519,145.05]` | `59.230` | `0.6063` | `+105,901.36` | `+12,801.47` | `+10.76%` |
| `rd220_221_t0_18M` | `18M` / `6.065` | `318,433.77` | `[228,416.33, 456,493.77]` | `56.162` | `0.5377` | `+81,210.67` | **`-8,806.77`** | `+7.88%` |
| `rd220_221_t0_20M` | `20M` / `6.739` | `277,503.44` | `[198,733.29, 468,962.14]` | `51.622` | `0.4260` | `+40,280.34` | **`-38,489.81`** | `+5.00%` |

*(In the two-tone `220+221` ringdown model, late low-SNR start times `t0 = 18M` and `20M` yield positive medians `+81.2k` / `+40.3k km^2` whose lower 90% credible edges extend below the pre-merger benchmark `-8.8k` / `-38.5k km^2`, whereas `0M..15M` and all `8/8` fundamental `220` sweeps stay positive at the lower 90% edge. All of this without the uncertainty of the initial area.)*

---

## 6. Campaign 4 — `C4` JAX Strict-FP64 Cosmology (`Union3` 22x22 + `DESI DR2`)

Executed via [`campaigns/overnight_combo_a_sweep.py`](../../campaigns/overnight_combo_a_sweep.py) (`JAX 0.11.1`, `JAX_ENABLE_X64=1`, `dtype=float64`, `eps = 2.220e-16`, MIT `Union3 v1.0.1` 22x22 FITS covariance + `DESI DR2` BAO).

- **Negative Controls (Live):** `desi_dr2_z233_transpose_rejected = true` (swapping `z = 2.330` `(DM, DH)` trips the FRW guard live), `dm_zp_scan_symmetric_both_models_shifted = true`.
- **5-Model Strict-FP64 BlackJAX NSS + Live 4-Chain BlackJAX FP64 NUTS Convergence (`0` Typed-In Diagnostics):**

| Model | $\Delta \ln Z$ vs. $\Lambda$CDM | $d_G$ | Live 4-Chain Split $\hat{R}$ | NSS Kish ESS | Live NUTS Bulk ESS | NUTS Divergences | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `LCDM (Reference)` | `0.000` | `2.992` | `1.000597` | `4,503` | `4,000` | `0` | `REFERENCE` |
| `wCDM (Constant w)` | `-2.807` | `4.057` | `0.999774` | `5,063` | `4,000` | `0` | `DISFAVORED` |
| `w0waCDM · Union3 (FP64)` | **`+2.459`** | `4.885` | `1.001212` | `5,573` | `2,233` | `0` | `FAVORED` |
| `oLCDM (Curvature Om_k)` | `-1.298` | `3.986` | `0.999581` | `5,112` | `4,000` | `0` | `DISFAVORED` |
| `NeffLCDM (CLASS dN_eff)` | `+0.004` | `3.982` | `1.000854` | `5,081` | `3,851` | `0` | `INCONCLUSIVE` |

- **Symmetric 17-Point `Delta M_zp` Scan (`[-0.08, +0.08]` mag, BOTH `w0wa` AND `LCDM` Shifted):**
  - Nominal center: `w0_0 = -0.67708`, `wa_0 = -1.035`, linear slopes `dw0/ddM = +3.868`, `dwa/ddM = -11.312`, covariance `[[0.007827, -0.024796], [-0.024796, 0.090219]]`.
  - Exact rational `LDL^T` witness: `L10 = -2056/649`, `D = [21/2683, 55/4714]`.
  - 95% CL Mahalanobis ellipsoid break-even (`d^2(LCDM) = 5.991`): **`dM_zp* = -0.07858 mag`** (`d^2 = 5.8662` at `-0.080 mag` vs. `13.5209` at `0.000 mag` and `25.3070` at `+0.080 mag`).
  - Symmetric Bayes factor `Delta ln B(dM_zp)` crosses `0` between `dM_zp = -0.050 mag` (`-0.382`) and `-0.040 mag` (`+0.248`) — at **`~ -0.044 mag`**, so the preference for `w0waCDM` disappears if the nearby supernovae (redshift below `0.1`, the only ones shifted) are off by about `0.044` magnitudes compared with the distant ones. This holds in one direction only. A shift of all supernovae changes nothing, because the fit takes out the common brightness — reaching `-1.570` at `-0.080 mag`, `+2.222` at `0.000 mag`, and `+8.165` at `+0.080 mag`.

---

## 7. Campaign 5 — `W2P2` `18D BOED` (`smelli` + `CLASS`) & `18D SBI` (`flavio` Live)

Executed via [`wave2/sbi_flow_boed_18d.py`](../../wave2/sbi_flow_boed_18d.py) on `U2` (`exp-eng-boed-u2`, strict IEEE-754 `float64`, `probe_dtype = "float64"`, `probe_eps = 1.110223e-15`).

### 7.1 Live `smelli==2.4.3` + `CLASS` Cross-Check & Two-Sampler `18D` BOED (`validate_fp64_two_sampler_and_boed = PASS`)
- **Real `smelli==2.4.3` Global Audit (`568` global observables, exact `306 x 306` `fast_likelihood_quarks.yaml` covariance):**
  - Exact `smelli` quarks `Delta chi^2(C9_bsmumu = -0.65)`: **`-33.433918`**
  - Independent strict-FP64 whitened Cholesky `Delta chi^2`: **`-33.433918`**
  - Un-capped, un-divided numerical drift: **`max_dchi2_drift = 0.0`** (agreement to 6 decimals; `<= 2.0` gate PASS). Both calculations use the same data and the same covariance, so this checks the arithmetic. It is no independent evidence
  - Full WET global `Delta chi^2(C9_bsmumu = -0.65)`: `-27.204684` (`abs_drift_global_vs_quarks = 6.229234`, transparently showing the LFUV/non-quark pull from the remaining `262` observables when shifting `C9_bsmumu` alone)
- **Real `CLASS` (`classy`) Sound Horizon Audit:** `r_d(dN_eff = 0.0) = 147.0971 Mpc`, `r_d(dN_eff = +0.30) = 145.6142 Mpc`.
- **FP32 Covariance Collapse Benchmark:** `fp64_inv_residual = 1.930975e-13`, `fp32_inv_residual = 1.091834e-4` (**`565,431,236.9x`** FP32 degradation).
- **Two-Sampler `18D` Cross-Check (`4 x 3,000` BlackJAX FP64 NUTS vs. `131,072` Student-$t_6$ IS):** `divergences = 0`, `max_split_rhat = 0.999912`, `max_ks = 0.019117`, `is_kish_ess = 84,584.89`, `delta_lnz_is_vs_laplace_nats = 0.01061`, posterior means `c9_mu = -0.46305`, `a0_cc = -0.43261`, `delta_neff = +0.13821`.
- **All `4/4` Planted Faults Passed Through Gated Statistics (`mutants_killed = 4/4`):**
  1. `fp32_cov_collapse`: `true` (`fp32_cov_collapse_factor = 565,431,236.9`)
  2. `permuted_18d_cov`: `true` (`permuted_18d_cov_max_ks = 0.428617`)
  3. `zeroed_charm_nuisance`: `true` (`zeroed_charm_nuisance_max_ks = 0.632350`)
  4. `shifted_chain_rhat`: `true` (`shifted_chain_max_split_rhat = 1.105707`)
- **Prospective 2027–2028 Differentiable FP64 IPM-BOED Rankings (`ProspectivePreCommitted`, commitment SHA-256 `d6a5636759f6a5882fe99b94927c606641f4770c86a1a23685b83d5ce1faecbb`):**
  1. `belle2_5ab_q5_rkstar`: `EIG = 4.43978 nats` (`d(EIG)/d(log prec) = 1.11058`)
  2. `lhc_run3_dimuon_highpt`: `EIG = 2.05346 nats` (`d(EIG)/d(log prec) = 0.50766`)
  3. `simons_obs_neff_cmb`: `EIG = 1.00842 nats` (`d(EIG)/d(log prec) = 0.43998`)
  4. `desi_dr3_bao_full`: `EIG = 0.72733 nats` (`d(EIG)/d(log prec) = 0.38636`)

### 7.2 `18D SBI` Calibration With `flavio==2.8.0`: Not Passed as a Whole (`100,000` Draws, `6` of `28` Observables From `flavio`)
One of the two methods passes its four gates, the other fails one. The report needs both, so its result is **not passed** (`sbi_18d_valid = false`).

Fixed `<Rmue>(B0->K*mumu)` -> `<Rmue>(B0->K*ll)` so real `flavio==2.8.0` anchored all 6 $b \to s \ell\ell$ observables (`flavio_live_anchored = true`, `flavio_anchored_obs = 6`, `total_elapsed_s = 2075.385 s`).

| Estimator | Train Time | SBC `c2st` / Med KS $p$ | TARP Max $|$ECP Err$|$ | Exact-LL Recall (`150`) | OOD Rej. Rate | ID False-Rej. Rate ($\le 0.05$ Gate) | 4-Gate Verdict |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`cfm_flow_matching`** | `187.2 s` | `0.50065` / `0.49305` | **`0.01333`** | `1.000` | `1.000` | **`0.04000`** (`6/150`) | **PASS (4/4)** |
| **`affine_ensemble_5x`** | `1,681.9 s` | `0.49694` / `0.65909` | `0.03000` | `1.000` | `1.000` | **`0.06667`** (`10/150`) | **FAIL ID-FPR (`> 0.05`)** |

*(`cfm_flow_matching` passes all 4 SBI calibration & misspecification gates, whereas `affine_ensemble_5x` exhibits a `6.67%` in-distribution false rejection rate on the 150-trial `chi^2_99` gate vs. the `5.0%` validator ceiling. The threshold was not changed.)*

---

## 8. Guard, Privacy & Scope Verification

- **Scope:** Strictly `physproof-forge` owned empirical/metal campaign modules, their unit tests, and zero-PII receipts under `docs/research/`. Zero modifications to `guards/guard_mutation.py`, `TRUST.md`, `guards/model_policy.py`, `pyproject.toml`, or any off-limits repository.
- **Zero-PII & Zero-Dependency:** Verified `0` PII/local-path/secret findings (`privacy_scan.py`), `G0-SPDX` `dependencies = []`, `KERNEL_AUTHORITY == 0`, and `0` live pushes/deploys.

---

## 9. Data Needed to Repeat the Runs

All commands run from the root of this repository on 2026-12-28 UTC. `<...>` stands for a local file. The commands need a paid Colab account.

| Run | Command | Seeds |
| :--- | :--- | :--- |
| 1 `C3a` | `python3 campaigns/overnight_combo_a_sweep.py --lane u2 --session-name exp-eng-c3a-u2 --strict-slot --no-publish --max-hours 2.0 --run-id remeasure-20261228 --out-json <file>` | Counts and limits use no random numbers. The simulation of false signals had **no fixed seed** and can't be repeated exactly; its result is left out |
| 2 `Metal-SMT` + RTL | `python3 -m campaigns.metal_smt_silicon_fuzz --colab-only --colab-slot u2 --session-name exp-eng-c3a-u2 --system-repo <physproof-system> --queries 1000000 --no-stream --execute --out-json <file>` | `0x5EEDCAFE20261221` |
| 3 `C4` + `C2` (50 mergers) | `python3 campaigns/overnight_combo_a_sweep.py --lane u1 --slot u2 --session-name exp-eng-c2c4-u2 --strict-slot --no-publish --max-hours 2.5 --run-id remeasure-20261228 --out-json <file>` | `C2`: `20261221`. `C4`, model `m = 1..5`: nested sampling `100 + m`, NUTS from `700 + 30 m`; shift scan, point `i = 1..17`: `300 + i` and `400 + i` |
| 4 `C2` `GW250114` | the scripts from `build_c2_cpu_staging_script()` and `build_c2_gpu_fp64_script()` in `campaigns/c2_lvk_kerr_area.py`, run one after the other | `20261214` and `20261214 + r` for ringdown file `r` |
| 5 `18D SBI` | the script from `build_u3_sbi_flow_training_script()` in `wave2/sbi_flow_boed_18d.py` | `20261220` (simulator and draws), `1000 + m` (ensemble member `m`), `2026` (flow), `77` and `99` (tests) |
| 6 `18D BOED` | the script from `build_u1_fp64_two_sampler_boed_script()` in the same module | `20261220`, `202699` (warm-up), `202600 + c` (chain `c`) |

**Versions set or recorded:** `Icarus Verilog 12.0`, `Yosys 0.33`, `rustc 1.101.0`; `JAX 0.11.1`, `blackjax 1.7.1`, `anesthetic 2.16.0`, `candl-like 2.2.0`; `flavio 2.8.0`, `wilson 2.5.2`, `smelli 2.4.3`.

**Input data:**

| Source | Identifier | Checksum (SHA-256) |
| :--- | :--- | :--- |
| CMS dimuon data (CC0) | CERN Open Data records `30522` and `30555`, `57` files, `88,254,727,094 B` | **missing**, the run recorded only the number of files and bytes |
| `GW250114` strain (CC0) | GWOSC `GW250114_082203-v1` | both files in section 5; together `0d5b4d04cbba860ec368cc18f907a921d47ba4599b2f61d5f2dad011319ea4c6` |
| O4a selection data (CC BY 4.0) | Zenodo `16740117`, `1,442,289,200 B` | `c82709bb7cac8c8bdfaa887c471e13fd0095006ca61f24880d5d2d564995e081` |
| Ringdown results for `GW250114` (MIT) | Zenodo `17018009`, `1,671,496,586 B` | `18d740c816285451532892466d05de603568dc38169f18057bddf78d01eced36` |
| Hardware design and testbench | `physproof-system`, `physproof_soc.v` and `tb_physproof_soc.v` | section 4 |
| `Union3 v1.0.1` (MIT) | Zenodo `15825522` | **missing** |
| `DESI DR2` BAO distances (13 values) | written in `campaigns/overnight_combo_a_sweep.py` | not needed |

**Raw outputs:**

| File of the run | Checksum (SHA-256) and size | Where |
| :--- | :--- | :--- |
| `u2_metal_smt_receipt.refused.json` | `82b0dce2aa7fe48f5553c7bef3f2cab009b79ae7e6a658a1d69107195b03b43b` (`62,669 B`) | complete: [`2026-12-28_metal_smt_rtl_raw_output.json`](2026-12-28_metal_smt_rtl_raw_output.json) |
| `u2_c3a_sweep_final.json` | `69787bf554f1bc4de389e6378bb8957251ad4ba5189b5052da88ae51bdfa9411` (`34,524 B`) | in the `#lab/sweep` snapshot, without the estimate of false signals |
| `u2_c3a_cert_57_57.json` | `c7bf7ce16e26e524da8403969cf12fd3f435c7f2e29958cfb60d7e1c384d3b12` (`11,875 B`) | in the receipt JSON, without the estimate of false signals |
| `u1_c2c4_sweep_final.json` | `3b680aa10774e49b4ce993535b1b1f828b2d1f1d93781bcb41bd525fc2ac52e2` (`20,554 B`) | in the `#lab/sweep` snapshot |
| `u1_c2_gw250114_witness.json` | `7fd59e98a8b289e0adbc0f9e8970981c54369ae8b60877c42a0df756757238c0` (`35,213 B`) | complete in the receipt JSON |
| `u1_c2_attribution.json` | `97bdfd9f63a38a55041c7c40a03b5b93270488eba60ece06ca02d0cccd629b22` (`2,501 B`) | its checksums are in the table above |
| `u1_fp64_boed_18d.json` | `3e6cac64664c7676b3533efb2229c3ed99af38e16f1c431cc81e6f2beeda8057` (`2,280 B`) | complete in the receipt JSON |
| `u1_sbi_18d.json` | `98ec7a6a27bffcccc9c65cd4dff961d7e972f6e4fc53e55f96ef6cbcee595ff0` (`1,943 B`) | complete in the receipt JSON |

**Missing, and not filled in afterwards:**

- The versions of NumPy, SciPy, PyTorch, CUDA, `classy`, `h5py` and Python on the Colab machines; the scripts install the newest ones.
- The posterior samples of `C4` and `C2` and the trained networks of the `18D SBI`. Only the summaries were saved.
- The small driver that started runs 4 to 6. It is not in this repository; it calls the functions named above in this order and downloads the output.
- The outputs of the failed attempts before runs 2, 3 and 6.
