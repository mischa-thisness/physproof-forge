# Wave 3 Empirical Campaign Execution Receipts (`C4 + B4`, `C2`)

> **Charter:** Executive Council Decision Record `CNL-20261214-15F6` (`APPROVE_WITH_GATES`, 7/7)  
> **Compute Discipline & Honest FP64 Fallback Disclosure:** 100% Colab-first (`0%` daytime local workstation GPU load), `0` GPUs during WAN downloads, dedicated isolated expedition VMs (`exp-c4-fp64-121849-a1`, `exp-c2-fp64-132203-a1`) with boot-time detached in-VM TTL self-kill watchdogs + sibling-safe orphan-proof caller `finally:` teardown (`0` disruption to active sibling sessions; `0` orphan endpoints). During Wave 3 execution, Google Colab `A100` (`11.77 CU/hr`) and `H100` (`14.50 CU/hr`) assignment endpoints returned `HTTP 503 Service Unavailable`; strictly upholding the `T4/L4/G4/TPU v6e` FP64 ban and `0%` local GPU rule, both campaigns executed strict-FP64 (`JAX_ENABLE_X64=1`, `assert dtype == jnp.float64`) on Colab `cpu-highram` (`0.26 CU/hr`, `fp64_hardware = "x86_64_native_ieee754_float64"`, `gpu_fallback_reason = "colab_a100_h100_http_503_service_unavailable"`).  
> **Actual Wave 3 Colab CU Spend:** **`0.1593 CU`** total (`0.1078 CU` for `C4` + `0.0515 CU` for `C2`, vs. `7.50 CU` combined Wave 3 allocation and `40.0 CU` Waves 0–3 program ceiling; live reserve `5,012.72 CU >= 3,500.00 CU` floor).  
> **SPDX Firewall (`G0-SPDX`):** `0 B` of raw experimental archives, non-CC0 datasets, `spdx=null` files, or PII committed to `PhysProof`, `physproof-forge`, or public R2. All verified checksums and SPDX tiers are pinned in [`../attributions/C4_ATTRIBUTION.json`](../attributions/C4_ATTRIBUTION.json) and [`../attributions/C2_ATTRIBUTION.json`](../attributions/C2_ATTRIBUTION.json).

---

## 1. Campaign `C4 + B4` — FP64 JAX Cosmology ($w_0 w_a$CDM vs. $\Lambda$CDM, DESI DR2, ACT DR6, SNe Ia & Efstathiou $\Delta M_{\text{zp}}$ Ablation; `etier=5`)

- **Module:** `campaigns/c4_jax_cosmology.py` · **Session:** `exp-c4-fp64-121849-a1` (`cpu-highram` native IEEE-754 `float64`, Stage 1 `277.29 s` / `0.0200 CU` + Stage 2 `1214.75 s` / `0.0877 CU` = **`0.1078 CU`** total, cleanly torn down)
- **Pinned Permissive Stack (`G0-SPDX` PASS; `candl` PyPI collision & `GPLv3` `cosmopower-jax` hard-blocked):** `jax==0.11.1` (`float64`), `blackjax==1.7.1`, `anesthetic==2.16.0`, `candl-like==2.2.0` + `candl_data==2.0.0` (MIT), `classy==3.4.5.0`, `numpy==2.4.6`, `scipy==1.16.3`. All `spdx=null` SNe/BAO tables (`Pantheon+`, `DES-SN5YR v1.2`, `DES-Dovekie`, `bao_data`) were strictly confined to ephemeral `/tmp` and wiped on exit (`0 B` in repos/R2).
- **Numerical Cross-Validation & Exact Galerkin Compression:**
  - **`CLASS v3.4.5` vs. FP64 JAX FLRW:** $\Lambda$CDM BAO max relative error **`5.0e-7`**, $\theta_s$ relative error **`2.01e-5`**; CPL `(-0.752, -0.86)` BAO **`4.0e-4`**, $\theta_s$ **`7.66e-4`**.
  - **MIT `candl-like==2.2.0` `ACT_DR6_TTTEEE` (`135`-bin `ACT_DR6_CMB_only_v0`) FP64 throughput:** **`2,622.9 eval/s`** (`97.6 ms` per 256-point `vmap` batch), nominal `(A_act=1.0, P_act=1.0)` $\chi^2 = 177.56354$ (`CLASS v3.4.5` `P-ACT-LB2` $\chi^2 = 162.4763$).
  - **Typed DESI DR2 13-Point BAO Loader (`lya_raw_file_order = ["DH_over_rs", "DM_over_rs"]`):** Live file order at $z_{\text{eff}} = 2.330$ detected, aligned, and `13×13` covariance permuted (`max_abs_diff_vs_g6_tex = 0.000974`, `cov_min_eig = 0.005790 > 0`, `planted_z233_transpose_mutant_rejected = true`).
  - **Exact 64-Node Natural `CubicSpline` Woodbury-Galerkin SNe Compression:** Verified fail-closed against full exact matrix products: `Union3 v1.0.1` (`22` FITS nodes, direct exact `0.0`), `DES-SN5YR v1.2` (`1,829` SNe, `|dChi2| = 1.08e-6`), `DES-Dovekie` (`1,820` SNe, `8.19e-6`), `Pantheon+` (`1,590` SNe, `2.20e-5`).
- **`24` Strict-FP64 `BlackJAX 1.7.1` Nested Slice Sampling + `anesthetic` $d_G$ & `±1`-Decade Prior-Reversal Results:**

| Dataset Combination (`CMB + DESI DR2 + ...`) | $w_0$ | $w_a$ | $\rho_{w_0 w_a}$ | $\Delta\chi^2_{\text{MAP}}$ | Exact Rational `LDL^T` $d^2(\Lambda\text{CDM})$ | $\Delta\ln B$ `{narrow, nom, wide}` | $d_G$ (nom) | Prior-Reversal Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **`Union3 v1.0.1`** (MIT, `22` nodes) | `-0.6595 ± 0.0934` | `-1.1108 ± 0.3261` | `-0.9310` | `-14.93` | `164357431891/12359121200` (`13.2985`) | `{+4.00, +2.58, +0.09}` | `4.80` | `PRIOR_ROBUST` *(borderline wide `+0.09`)* |
| **`Pantheon+`** (`1,590` SNe, `/tmp`) | `-0.8422 ± 0.0548` | `-0.5840 ± 0.2191` | `-0.8770` | `-8.36` | `348857329/41668680` (`8.3722`) | **`{+0.26, -2.03, -4.25}`** | `4.92` | **`PRIOR_SENSITIVE_HOLD`** |
| **`DES-Dovekie`** (`1,820` SNe, recalib `/tmp`) | `-0.8045 ± 0.0589` | `-0.7243 ± 0.2461` | `-0.9048` | `-11.79` | `21029088289/1904026700` (`11.0445`) | **`{+1.99, -0.37, -2.38}`** | `5.70` | **`PRIOR_SENSITIVE_HOLD`** |
| **`DESY5 v1.2`** (`1,829` SNe, `0.000 mag`, `/tmp`) | `-0.7535 ± 0.0572` | `-0.8445 ± 0.2369` | `-0.9004` | `-19.16` | `2654367103/138706160` (`19.1366`) | `{+4.94, +3.46, +0.94}` | `4.97` | `PRIOR_ROBUST` *(before $\Delta M_{\text{zp}}$)* |

- **Direct `DESY5 v1.2` Efstathiou Low-$z$ (`z < 0.1`) Photometric Zero-Point Ablation (`BlackJAX` NSS + Exact Rational Ellipsoid):**

| Applied $\Delta M_{\text{zp}}$ (`z < 0.1`) | $w_0$ | $w_a$ | $\Delta\chi^2_{\text{MAP}}$ | Exact Rational $d^2(\Lambda\text{CDM})$ | Nominal $\Delta\ln B$ | $\Lambda$CDM Inside $2\sigma$ (2 dof)? |
| ---: | ---: | ---: | ---: | :--- | ---: | :---: |
| **`-0.040 mag`** | `-0.9026` | `-0.4250` | `-3.56` | `2738921863/793106850` (`3.4534`) | **`-4.43`** | **YES (`< 5.99`)** |
| **`-0.036 mag`** *(Efstathiou prose SE)* | `-0.8871` | `-0.4648` | `-4.37` | `12373129497/2768379500` (`4.4694`) | **`-4.11`** | **YES (`< 5.99`)** |
| `0.000 mag` *(unshifted v1.2)* | `-0.7535` | `-0.8445` | `-19.16` | `2654367103/138706160` (`19.1366`) | `+3.46` | No |
| `+0.036 mag` | `-0.6041` | `-1.2985` | `-47.56` | `108224164323/2262234550` (`47.8395`) | `+18.05` | No |
| `+0.040 mag` | `-0.5933` | `-1.3304` | `-51.57` | `55955522679/1195965200` (`46.7869`) | `+20.11` | No |

  - **Exact Rational `LDL^T` Ellipsoid Model (`C = [[33/10000, -61/5000], [-61/5000, 561/10000]]`, `L10 = -122/33`, `D = [33/10000, 3629/330000]`):** Critical crossing shift **`Delta M_zp^* = -0.02688 mag` (`within_efstathiou_systematic_band = true`)**.
- **Pre-Committed DESI DR3 Holdout Manifest (`ProspectivePreCommitted`):** `manifest_sha256 = "d76be090477878eebb772d8b494d9ea60938fe48db8879971c31326fd217a8d1"` (locking typed BAO keys, `±1`-decade prior sweeps, and `±0.04 mag` marginalization prior to DESI DR3 release).

---

## 2. Campaign `C2` — LVK `GW250114` Spinning Kerr Horizon Area Law & O4a Malmquist Calibration (`etier=4` strain / `etier=5` PE)

- **Module:** `campaigns/c2_lvk_kerr_area.py` · **Session:** `exp-c2-fp64-132203-a1` (`cpu-highram` native IEEE-754 `float64`, Stage 1 `708.92 s` / `0.0512 CU` + Stage 2 `4.45 s` / `0.0003 CU` = **`0.0515 CU`** total, cleanly torn down)
- **Verified Primary Archives (`docs/attributions/C2_ATTRIBUTION.json`, `0 B` raw data in repos/R2):**
  1. **`CC0-1.0` GWOSC `GW250114_082203` Raw Strain (`etier=4`, `81,639,827 B`, combined SHA-256 `0d5b4d04cbba860e…`):**
     - `H1` (`40,961,487 B`, SHA-256 `db0b394ff10573f0…`, `4096 Hz`, 4096 s frame): `t_peak_gps = 1420878141.220459` (`+20.459 ms` vs. catalog GPS `1420878141.2`), bandpass `[30, 450] Hz` peak env/RMS `2.32`.
     - `L1` (`40,678,340 B`, SHA-256 `d95a6ebf274800f4…`, `4096 Hz`, 4096 s frame): `t_peak_gps = 1420878141.218750` (`+18.750 ms`), peak env/RMS `7.66`; H1–L1 arrival delay **`+1.709 ms`** (`< 10.0 ms` light-travel bound).
     - Strict disjoint time separation from H1 peak to `Zenodo 17018009` ringdown `t_0 = 0M` (`1420878141.235932`): **`+15.473 ms`** (`+15.5 .. +22.2 ms` across `0M..20M`).
  2. **`MIT` `Zenodo 17018009` (`TGR_companion_S250114ax_results.tar.gz`, `1,671,496,586 B`, MD5 verified, SHA-256 `18d740c816285451…`):**
     - `73` ArviZ NetCDF4 post-peak ringdown `result.nc` files (`posterior/m`, `posterior/chi`), `16` extracted across `(2,2,0)` and `(2,2,0)+(2,2,1)` at `t_0 ∈ {0M, 3M, 6M, 9M, 12M, 15M, 18M, 20M}` (`4,000–8,000` draws each).
     - **Unconditional Detector-to-Source Frame Conversion (`assert_consistent_source_frame`, mutation-tested):** All `ringdown` package `posterior/m` draws are unconditionally converted from detector frame to source frame via $M_f^{\text{src}} = M_f^{\text{det}} / (1 + z_{\text{med}})$ with $z_{\text{med}} = 0.08558$ (eliminating a retired `> 65 M_sun` heuristic that would otherwise create an artificial jump when late-$t_0$ detector masses dip below `65 M_sun`).
     - **Official LVK `macros/nr_fits.tex` NR-Fit Stability Regimes:** `(2,2,0)` stable for $t_0 \in [11M, 40M]$; `(2,2,0)+(2,2,1)` stable for $t_0 \in [6M, 34M]$; 3-mode stable for $t_0 \in [3M, 22M]$.
     - **Honest Quarantine & Zero-Unpickle Security:** Full-IMR `bilby-NRSur7dq4` (`n = 20,000`) is strictly quarantined (`DisjointInspiralRingdownGate`, used solely for cosmological redshift $z_{\text{med}} = 0.08558$); pickled NumPy object arrays (`gw250114_imrct_area.npy`, `gw250114_nrsur_area.npy`, `gw190814_imrct_area.npy`) are fail-closed blocked (`allow_pickle=False`). Official `imrct_gw250114_summary.json` reports `GR_credible_level = 49.55%` (`dMf = +0.0235`, `dchif = -0.0105`).
  3. **`CC-BY-4.0` `Zenodo 16740117` O4a Search Sensitivity Injections (`1,442,289,200 B`, MD5 verified, SHA-256 `c82709bb7cac8c8b…`, wiped `/tmp`):** `433,157,717` generated, `1,499,244` accepted, `476,406` detected (`FAR < 1/yr`, `0.7556 yr` across `cwb-bbh`/`gstlal`/`mbta`/`pycbc`), empirical `P_det(z ∈ [0.05, 0.15], M_tot ∈ [45, 85] M_sun) = 0.652104`, detection-fraction mass slope `alpha = 0.2932`.
- **Source-Frame Spinning Kerr Horizon Area $t_0$-Sweeps (`A_init_bench(33.6, 0.05; 32.2, 0.05) = 237,223.10 km²`, Schwarzschild upper bound `237,371.55 km²`):**

| Sweep Tag | $t_0$ Offset (ms) | $M_f^{\text{src}}$ ($M_\odot$) | $\chi_f$ | $A_f$ Median ($\text{km}^2$) | $A_f$ 90% CI ($\text{km}^2$) | $\Delta A_{\text{bench}}$ ($\text{km}^2$) | $\Delta A_{\text{lo90}}$ ($\text{km}^2$) | Schw. Proxy Overest. |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `rd220_t0_0M` *(transient)* | `0.000` | `78.098` | `0.8029` | `533,387.71` | `[498,336.81, 564,100.35]` | `+296,164.61` | `+261,113.71` | `20.21%` |
| `rd220_t0_12M` *(≥11M)* | `4.043` | `67.489` | `0.7704` | `408,060.99` | `[354,601.37, 456,019.40]` | `+170,837.89` | `+117,378.27` | `18.26%` |
| `rd220_t0_15M` *(plateau)* | `5.054` | `59.260` | `0.6086` | `344,827.97` | `[267,759.34, 417,856.90]` | `+107,604.87` | `+30,536.24` | `10.41%` |
| `rd220_t0_18M` *(plateau)* | `6.065` | `59.873` | `0.6225` | `350,063.69` | `[257,290.34, 429,973.34]` | `+112,840.60` | `+20,067.24` | `10.90%` |
| `rd220_t0_20M` *(+22.2ms)* | `6.739` | `58.397` | `0.5651` | `341,070.20` | `[250,320.87, 443,815.04]` | `+103,847.10` | `+13,097.77` | `8.73%` |
| `rd220_221_t0_0M` | `0.000` | `65.629` | `0.6821` | `408,668.03` | `[372,027.44, 442,896.48]` | `+171,444.93` | `+134,804.34` | `13.43%` |
| **`rd220_221_t0_6M`** *(≥6M)* | `2.022` | **`63.707`** | **`0.7242`** | **`375,614.98`** | `[328,256.58, 423,929.14]` | **`+138,391.88`** | **`+91,033.48`** | `15.56%` |
| **`rd220_221_t0_9M`** | `3.033` | **`61.487`** | **`0.6699`** | **`360,817.36`** | `[300,099.29, 425,529.36]` | **`+123,594.26`** | **`+62,876.19`** | `12.93%` |
| `rd220_221_t0_12M` | `4.043` | `59.296` | `0.6078` | `345,578.58` | `[260,322.25, 435,800.76]` | `+108,355.48` | `+23,099.15` | `10.33%` |
| `rd220_221_t0_15M` | `5.054` | `59.230` | `0.6063` | `343,123.80` | `[250,024.09, 519,144.05]` | `+105,900.71` | `+12,800.99` | `10.76%` |
| `rd220_221_t0_18M` *(decay)* | `6.065` | `56.162` | `0.5377` | `318,433.17` | `[228,415.89, 456,492.89]` | `+81,210.07` | `-8,807.21` | `7.88%` |
| `rd220_221_t0_20M` *(decay)* | `6.739` | `51.622` | `0.4260` | `277,502.91` | `[198,732.91, 468,961.23]` | `+40,279.81` | `-38,490.19` | `5.00%` |

- **Key Physical Findings, Controls & Mandatory O4b GR Concordance Disclosure:**
  - Single-mode `(2,2,0)` exhibits strong early merger-transient inflation at `0M` (`78.10 M_sun`) and converges onto a stable plateau at `15M–20M` (`59.26 -> 58.40 M_sun`, 90% CI lower bound `>= 250,321 km² > A_init_bench` at every sweep through `20M`).
  - Adding the first overtone `(2,2,1)` cures early inflation and locks onto the remnant mass/area at `6M–9M` (`63.71 -> 61.49 M_sun`, `Af = 375,615 -> 360,817 km²`), while honestly revealing late-time 2-mode SNR degradation at `18M–20M` once the fast-damping overtone decays (`lo90` dips below `A_init_bench`).
  - Neglecting Kerr spin (using the Schwarzschild $M^2$ proxy) overestimates `GW250114` remnant area by **`5.0%–20.2%`** across the sweeps, and fails qualitatively on the formal counterexample `(M1=M2=1, chi1=chi2=0 -> Mf=1.5, chif=1.0)` (`Delta A_Kerr = -95.8999 km² < 0` despite `Mf² = 2.25 > 2.00`).
  - All `4/4` negative controls PASS (`full_imr_overlap_rejected`, `full_imr_mode_rejected`, `planted_delta_a_negative_rejected`, `malmquist_blind_region_rejected`).
  - **Mandatory `Zenodo 24860081` (companion `20918160`) O4b GR Concordance Disclosure:** Chronological O4b pSEOBNR ringdown population test (`14` events) agrees with General Relativity at the **`76.9%–79.8%` quantile** (90% CI `[-0.043, +0.122]`); Campaign `C2` tests spinning Kerr area consistency strictly on disjoint windows without claiming GR deviations.
