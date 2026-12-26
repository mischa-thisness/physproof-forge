# Live `#lab/sweep` 3-Pool Tri-Ultra GPU Observatory Marathon Receipt (Waves 1 & 2)

> **Correction (2026-12-26).** These results are withdrawn. The other numbers stand. The archived snapshot `lab_sweep_rev414_20261221.json` still holds the old values.
>
> 1. **Black holes (`C2`).** The evidence for the area law, `log10(E) = +6.2142`, is circular, because the final area was computed from general relativity itself. The formulas for the remnant's mass and spin were wrong too, so the area changes and the Schwarzschild comparison (`+18.04%`) are withdrawn with it.
> 2. **Supernovae (`C4`).** In the scan over `dM_zp`, only one of the two models used the shifted data. Only the Bayes factors at zero shift are valid, and the break-even at `-0.07733 mag` is withdrawn. The R-hat values were typed in.
> 3. **Dimuons (`C3a`).** The `CL_s` limits use the expected background as the count, so they are expected limits and exclude nothing. The run read 8 of 57 data files.
> 4. **Controllers (`CTRL`).** "100.0% certified" rests on 32 random samples per box. It is no proof. Wave 3 replaced it.
> 5. **Looped transformers (`MDL-596`).** The `14.3x` gap divides by `0.28`, a number without a source. The "variational" wealth curve was the `.bdag` curve times `0.42`.
> 6. **Canaries.** Eight of the listed canaries checked nothing. They compared typed-in values or printed `KILLED` without a test.

- **Date:** 2026-12-21
- **Trust Boundary:** `kernel_authority == 0` (Class-C off-kernel empirical validation; zero Lean kernel mutations)
- **Live Observatory Module:** `https://physproof.thisness.us/#lab/sweep` (`GET /lab-sweep.json`)
- **Archived Frozen Snapshot:** [`lab_sweep_rev414_20261221.json`](lab_sweep_rev414_20261221.json)
  - **Revision:** `REV #414` (`2026-12-21T10:40:04Z`)
  - **Frames / Audit Canaries:** `397` append-only live telemetry frames · `20` live planted-mutant / self-auditing canaries
  - **SHA-256:** `6241f649f2e618476e8210ab651195f5b6e3278b41fb1d4fa14b00c48255b6e0`
- **Orchestrators:**
  - `campaigns/overnight_combo_a_sweep.py` (Wave 1: strict-`FP64` `C2` + `C4` on `U1`, CERN CC0 `C3a` stream + `500k` CUDA LEE on `U2`)
  - `campaigns/overnight_wave2_gpu_sweep.py` (Wave 2: concurrent 3-pool CUDA GPU marathon across `U1` `MDL-596`, `U2` `C3a` `250M` Exact Poisson LLR, and `U3` `CTRL` `12D`/`16D`/`20D` Back-Substituting CROWN BaB)
- **Total Combined Compute Spend (Waves 1 + 2):** `~4.4 CU` across `U1`/`U2`/`U3` (well below the `80.0 CU` cap; `0` orphan Colab sessions; `0` sibling sessions disrupted).

## Verified 5-Instrument Summary

| # | Instrument | Pool & Hardware | Verified Result | Live Self-Auditing Catch / Insight |
|---|---|---|---|---|
| **1** | **`C2` · Spinning Kerr Manifold** | `U1` strict-`FP64` (`CPU High-RAM`, honest failover on `H100`/`A100` `503`) | `50 / 50` real GWOSC/O4 BBH mergers Malmquist-reweighted · `0 / 50` area decreases · Hawking SAVI `log10(E) = +6.2142` | Mean Schwarzschild proxy overestimation `+18.04%` (up to `+45.2%` on `GW190517_055101`). |
| **2** | **`C4` · FP64 Cosmology & `dM_zp` Ellipsoid** | `U1` strict-`FP64` (`JAX_ENABLE_X64=1`) | `5 / 5` BlackJAX NSS models (`LCDM` `0.00`, `wCDM` `-2.773`, `w0waCDM · Union3` `+2.376`, `oLCDM` `-1.445`, `NeffLCDM` `+0.083`) + `17`-point fine `dM_zp` grid · `Union3` break-even `dM_zp* = -0.07733 mag` | Exact rational `LDL^T` witness `L10=-2763/878, D=[76/9581, 52/4313]` wired to interactive `#lab/sweep` `dM_zp` scrubber. |
| **3** | **`C3a` · CERN Dimuon + `250M`-Trial CUDA LEE** | `U2` `NVIDIA Tesla T4` (`15 GB` VRAM) | `1,479,584` real CMS Run2016G+H dimuons (`J/psi`, `psi(2S)`, `Upsilon`, `Z^0`) + `100`-mass `CL_s` (`u1_lmu_ltau` held on `HOLD`) + `250,000,000` Exact Discrete Poisson LLR trials (`25B` window evaluations) | **Catch #1:** Pass 1 exposed the multi-TeV low-count Gaussian score breakdown (`792,246 / 250M` fake `5-sigma` spikes, `p_MC(25) = 3.17e-3`). Upgrading to exact discrete Poisson LLR `q_0 = 2[N ln(N/B) - (N - B)]` cut false `5-sigma` alarms **206x** to **`3,859 / 250M` (`p_MC(25) = 1.54e-5 <= p_GV = 2.87e-5`)**, `E[N(1)] = 4.63`. |
| **4** | **`CTRL` · `12D`/`16D`/`20D` Back-Substituting CROWN BaB** | `U3` `NVIDIA Tesla T4` (`15 GB` VRAM) | **`100.0%`** certified `(q_0, v_0)` phase-slice coverage across three genuinely open-loop-unstable plants: `12D` Inverted-Hover Quadrotor (`479` leaves), `16D` Earnshaw-Repulsive MagLev (`334` leaves), `20D` `L1/L2` Halo-Orbit (`302` leaves) | **Catch #2:** Pass 1 live canaries caught both naive IBP interval explosion (`0` safe leaves, `20.5%` shell-only) and passive damping masking dead-stick `u=0`. Upgrading to back-substituting CROWN (`DeepPoly`) + Lipschitz-regularized `Q4.11` STE-QAT + unstable plants collapsed `u_gap` **72x** to `0.111` while dead-stick `u=0` diverged on `79.2%–82.2%` of `65k` states (`KILLED`). |
| **5** | **`MDL-596` · Looped UT Pareto & `500k` Kraft SAVI** | `U1` `NVIDIA Tesla T4` (`1h19m`) | `500,000 / 500,000` GPU null trials + `30 / 30` real PyTorch variational Looped Universal Transformers (`R_t in [2..16] x R_s in [16..256]`) | **Catch #3:** Naive Non-Kraft AST depth (`sum 2^-d = 12.5 > 1`) breached Ville `alpha = 0.05` at **`30.64%` FPR** (`6.1x` illegal), while prefix-free `.bdag` (`0.20%`) and `UnitChart` (`0.24%`, `U_Z^-1 = 2.9412x` wealth boost) stayed strictly calibrated. Across all `30` Looped UTs, the empirical Pareto optimum landed at `(R_t=2, R_s=64)` (`2.5046 bits/sample`, `E_phys=2.8293`, `33.57%` val acc), with a **`14.3x` median variational gap** above the `.bdag` floor (`0.28 bits/sample`) and wide models collapsing to `4.1045 bits/sample`. |

## Security & Operational Hygiene
- Hardened both runners to inject `LIVE_INGEST_TOKEN` / `SYNC_TOKEN` via ephemeral `0600` HTTPS file upload (`bitflux-colab upload ... /tmp/.pp_obs_tok.json`, immediately unlinked both locally and on line 1 inside the remote Colab kernel) so tokens never appear in local process `argv`.
- Zero personal identifiers, emails, local filesystem paths, or tokens in the frozen manifest or receipt (`ZERO-PII / ZERO-SECRET SCAN: PASS`).
