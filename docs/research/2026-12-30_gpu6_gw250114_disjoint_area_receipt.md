# GPU-6 Execution Receipt: GW250114 Hawking Area Theorem Without Shortcuts

- **Lane:** `GPU-6` (`campaigns/gw250114_disjoint_area.py`, `tests/test_gw250114_disjoint_area.py`)
- **Date:** `2026-12-30`
- **GPU Spend:** **`0.00 / 500.00 CU`** (zero GPU rented — official LVK public releases contain disjoint time-domain truncated pre-merger and post-merger posterior ensembles; full exact pairwise sweeps run on CPU in `42.8 s`).
- **Epistemic Status & Grade Ceiling:** **Computed, not proved (`E3.5` at best, `class_c_empirical_unverified_by_kernel`, `kernel_authority == 0`).** Both pre-merger (`TDInf` + `NRSur7dq4`) and post-merger (`ringdown`, `pyRing`) posterior samples were produced by off-kernel Bayesian likelihood/waveform samplers conditioned on vacuum GR Kerr black holes, quasicircular inspiral, and damped-sinusoid QNM templates.
- **Zero-Raw-Data & SPDX Firewall (`G0-SPDX`):** `0 B` of raw strain, HDF5, NetCDF4, `.npy`, `.dat`, or `.tar.gz` archives committed to `physproof-forge`, `PhysProof`, or public R2. Zero LVK code copied (clean-room stdlib implementation). Checksums and SPDX tiers are pinned in [`../attributions/GPU6_GW250114_ATTRIBUTION.json`](../attributions/GPU6_GW250114_ATTRIBUTION.json); `allow_pickle=False` enforced fail-closed throughout.

---

## 1. Shortcuts Retired

1. **Retired Fixed-Constant Pre-Merger Area (`237,223.1 km²`, $\sigma_i = 0$):** Wave-3 `C2` subtracted one fixed benchmark number (`237,223.1 km²`) from ringdown posteriors, ignoring the genuine pre-merger uncertainty ($\sigma(A_i^{\text{det}}) \approx 13{,}070\,G^2 M_\odot^2/c^4$, i.e. $\approx 24{,}180\,\text{km}^2$ source-frame at $t_< = -40\,t_M$). This lane replaces that constant with the full pre-merger `TDInf` posterior ensembles (`5,610–8,670` draws each across $16$ truncation times $t_< \in [-250, 0]\,t_M$) from LVK `Zenodo 16877102`, evaluated over the **exact full Cartesian product** ($N_i \times N_f = 3.27\times 10^7$ to $6.54\times 10^7$ pairs, zero random-pairing variance, bit-exact parity verified between pure-stdlib and NumPy backends on `32,700,000` real pairs). A fail-closed guard (`assert_nondegenerate_premerger_posterior`) rejects fixed-constant or near-degenerate initial-area arrays (`rel_std < 1e-4`).
2. **Retired Mixed-Clock Window Comparison:** Wave-3 `C2` compared Hanford peak time against geocenter ringdown timestamps (`~16.92 ms` light-travel offset). This lane enforces `validate_same_clock_disjoint_window` strictly on a single clock (`geocenter`, `H1`, or `L1`, Table 2 of `arXiv:2509.08054`), where the true same-clock gap between $t_< = -40\,t_M$ ($-14.160\text{ ms}$) and $t_> = +10.5\,t_{M_f}$ ($+3.539\text{ ms}$) is **`17.6985 ms`** (and **`16.1819 ms`** for $t_> = +6\,t_{M_f}$).

---

## 2. Verified Public Archives & Pre-Registered Rules

- **`Zenodo 16877102` (`10.5281/zenodo.16877102`, `CC-BY-4.0`, runtime scratch only, `113,795,240 B`, MD5 `58c00488e66bc87d588b642cbdf33e2d`, SHA-256 `385dee99e0c0cd93...`, supplement to `arXiv:2509.08054`):**
  - `data/area_law_inspiral_data.hdf5` (`16` truncated `TDInf` pre-merger ensembles, $t_< \in [-250, 0]\,t_M$) and `data/pre_-40M_with_lnL_cut.dat` (`8,175` full 35-col draws; clean-room Kerr area $8\pi(m_1^2(1+\sqrt{1-\chi_1^2})+m_2^2(1+\sqrt{1-\chi_2^2}))$ matches `area_insp_7` to **`8.98e-16`** max relative difference).
  - `data/ringdown_areas/` (`34` HDF5 files, `220` and `220+221`, $6M\text{–}20M$ incl. `9.5M, 10.5M`, Kerr formula exact to `0.000e+00`), `data/220+221_4-6M@0.5M_samples.hdf5`, independent `pyRing` ensembles (`remnant_area_pyring*.npy`, loaded with `allow_pickle=False`), and composite prior `data/area_change_prior.dat` (**$P_{\text{prior}}(\Delta \mathcal{A} > 0) = 0.647774$** — asymmetric in favor of growth *a priori*, so every posterior probability is paired with the prior-adjusted Bayes factor $\text{BF}_{\text{grow}}$).
- **`Zenodo 17018009` (`10.5281/zenodo.17018009`, `MIT`, runtime scratch only, `1,671,496,586 B`, MD5 `8778398081ef5713e4c762169c9fd65c`, SHA-256 `18d740c816285451...`, supplement to `arXiv:2509.08099`):**
  - Contains `0` time-domain pre-merger ensembles (only pickled frequency-domain `gw250114_imrct_area.npy`, left unopened), plus the complete **31-point `(2,2,0)` `0M..30M`** and **21-point `(2,2,0)+(2,2,1)` `0M..20M`** ArviZ NetCDF4 `result.nc` ringdown sweeps (matching overlapping `Zenodo 16877102` integer start times to all reported digits).
- **Redshift Invariance:** All primary statistics ($P_{\text{grow}}$, $X_{\text{diff}}$, $X_{\text{frac}}$, $R = (\mathcal{A}_f - \mathcal{A}_i)/\mathcal{A}_i$, $\text{BF}_{\text{grow}}$) are computed directly in **detector-frame geometric units** ($G^2 M_\odot^2/c^4$), where $(1+z)^2$ cancels identically (verified across `100,000` MC draws marginalizing $z$ from the quarantined auxiliary `bilby-NRSur7dq4` redshift posterior $z_{\text{med}} = 0.085579$: `exact_sign_identity_verified = true`, `p_grow = 0.99986` identical fixed vs marginalized, and `km²` 90% CI endpoints shift by `< 0.2%`).
- **Pre-Registered "Area Grew" Rule (locked before computing any $\Delta \mathcal{A}$):**
  - `PRE_VALIDITY_TRANSIENT`: $t_> < 10.5\,t_{M_f}$ (`220`), $t_> < 6.0\,t_{M_f}$ (`220+221`), or $t_> < 10.0\,t_{M_f}$ (`pyring_220`).
  - `STRONG_GROWTH`: in validity regime AND $P_{\text{grow}} \ge 0.9973$ AND $X_{\text{diff}} \ge 3.0$ AND `q05(ΔA) > 0` AND $\text{BF}_{\text{grow}} \ge 100$.
  - `CONSISTENT_GROWTH`: in validity regime, not strong, AND $P_{\text{grow}} \ge 0.95$ AND $X_{\text{diff}} \ge 1.645$ AND `q05(ΔA) > 0` AND $\text{BF}_{\text{grow}} \ge 10$.
  - `INCONCLUSIVE_BROAD`: in validity regime and 90% CI straddles zero or fails `CONSISTENT_GROWTH`.
  - `TENSION_DECREASE`: in validity regime AND $P_{\text{grow}} \le 0.05$ AND `q95(ΔA) < 0`.

---

## 3. Primary Headlines & Comparison With `arXiv:2509.08054` and `arXiv:2509.08099`

| Disjoint Pairing ($t_< = -40\,t_M$, $N_i = 8{,}175$) | Same-Clock Gap | Exact Pairs | $X_{\text{diff}}$ (Full) | $X_{\text{fix}}$ (Shortcut) | $X_{\text{frac}}$ | $P_{\text{grow}}$ | $\text{BF}_{\text{grow}}$ | $\Delta\mathcal{A}/\mathcal{A}_i$ Med [90% CI] | $\Delta\mathcal{A}$ Aux km² [90% CI] | CI90 Width Inflation | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **`ringdown (220, 10.5M)`** | `17.70 ms` | `32,700,000` | **`4.313 σ`** | `5.505 σ` | `3.196 σ` | `0.999886` | `4,754` | `+0.706 [+0.395, +1.134]` | `+168,606 [+103,011, +231,473]` | **`1.257×`** | `STRONG_GROWTH` |
| **`ringdown (10.5M) + pyRing (10M rew.)`** | `17.70 ms` | `65,400,000` | **`4.462 σ`** | `5.708 σ` | `3.272 σ` | `0.999921` | `6,886` | `+0.727 [+0.416, +1.160]` | `+173,660 [+108,942, +236,550]` | **`1.267×`** | `STRONG_GROWTH` |
| **`pyRing (220, 10M rew.)` alone** | `17.53 ms` | `16,350,000` | **`4.697 σ`** | `6.095 σ` | `3.377 σ` | `0.999956` | `12,486` | `+0.753 [+0.443, +1.186]` | `+179,050 [+116,384, +241,690]` | **`1.309×`** | `STRONG_GROWTH` |
| **`ringdown (220+221, 6M)`** | `16.18 ms` | `65,400,000` | **`3.633 σ`** | `4.718 σ` | `2.811 σ` | `0.999472` | `1,029` | `+0.577 [+0.293, +0.982]` | `+137,701 [+76,658, +201,239]` | **`1.303×`** | `STRONG_GROWTH` |

- **vs. `arXiv:2509.08054` (LVK Discovery Paper):** Reproduces the published time-domain results directly: `4.46 σ` combined / `4.31 σ` `ringdown` alone at `(-40M, 10.5M)` vs published **`4.4 σ`**; `3.63 σ` for `(2,2,0)+(2,2,1)` at `6M` vs published **`3.6 σ`**; across the 16-point pre-merger sweep (`-250M..0M` against `220 10.5M`), $X_{\text{diff}} \ge 3.59\,\sigma > 3.4\,\sigma$ for every $t_< > -250\,t_M$ (`3.26 σ` at `-250M` with `1.702×` width inflation), rising to `4.95–5.03 σ` for $t_< \ge -10\,t_M$ (matching published `>= 3.4 σ` and `> 5 σ`).
- **vs. `arXiv:2509.08099` (LVK Companion Paper, Sec. `.9`):** `2509.08099` reports **`4.8 σ_IMRCT`** (`3.7 σ_IMRCT` fractional) using a **frequency-domain** IMRCT split of the entire signal without excising the merger and using NR-calibrated remnant fits (`imrct_gw250114_summary.json`: `GR_credible_level = 49.55%`). Our time-domain disjoint values (`4.31–4.46 σ`, fractional `3.20–3.27 σ`) are strictly more conservative because they discard the nonlinear merger cycles (`17.7 ms` gap) and infer $(M_f, \chi_f)$ directly from damped-sinusoid QNMs.
- **Impact of Removing the Fixed `237,223.1 km²` Shortcut:** Omitting pre-merger uncertainty artificially inflated $X_{\text{diff}}$ by **`+28%` to `+30%`** at primary start times (`4.31 -> 5.51 σ` at `10.5M`; `3.63 -> 4.72 σ` at `6M`), shrank 90% CIs by **`1.26×–1.31×`** (up to **`1.70×–1.79×`** at $t_< = -250\,t_M$), and produced **three false-positive `lo90 > 0` crossings** where the true full-uncertainty 90% CI crosses zero (`220` at **`19M`**, and `220+221` at **`14M`** and **`16M`**).

---

## 4. Complete Ringdown Start-Time Sweep ($t_< = -40\,t_M$)

### 4.1 Single-Mode `(2,2,0)` Complete Sweep (`0M..30M`, `Zenodo 17018009` + `9.5M, 10.5M` from `Zenodo 16877102`)

| $t_>$ ($t_{M_f}$) | Gap (ms) | Verdict | $X_{\text{diff}}$ | $X_{\text{fix}}$ | $X_{\text{frac}}$ | $P_{\text{grow}}$ | $\text{BF}_{\text{grow}}$ | $\Delta\mathcal{A}_{\text{lo90}}$ (km²) | Shortcut $\text{lo90}$ (km²) | Width Infl. | CI90 Flip? |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.0` | `14.16` | `PRE_VALIDITY_TRANSIENT` | `9.431` | `14.881` | `4.902` | `1.000000` | `>1.78e7` | `+244,461` | `+261,155` | `1.558×` | No |
| `3.0` | `15.17` | `PRE_VALIDITY_TRANSIENT` | `6.428` | `9.281` | `4.034` | `1.000000` | `>1.78e7` | `+161,664` | `+178,328` | `1.449×` | No |
| `6.0` | `16.18` | `PRE_VALIDITY_TRANSIENT` | `6.393` | `9.017` | `4.040` | `1.000000` | `>1.78e7` | `+163,675` | `+178,330` | `1.384×` | No |
| `9.0` | `17.19` | `PRE_VALIDITY_TRANSIENT` | `4.769` | `6.090` | `3.427` | `0.999971` | `18,702` | `+121,387` | `+134,373` | `1.274×` | No |
| `9.5` | `17.36` | `PRE_VALIDITY_TRANSIENT` | `4.511` | `5.763` | `3.298` | `0.999945` | `9,938` | `+111,454` | `+124,648` | `1.269×` | No |
| `10.0` | `17.53` | `PRE_VALIDITY_TRANSIENT` | `4.419` | `5.635` | `3.252` | `0.999929` | `7,627` | `+108,327` | `+122,372` | `1.301×` | No |
| **`10.5`** | **`17.70`** | **`STRONG_GROWTH`** | **`4.313`** | `5.505` | `3.196` | **`0.999886`** | **`4,754`** | **`+103,011`** | `+115,333` | `1.257×` | No |
| `11.0` | `17.87` | `STRONG_GROWTH` | `4.337` | `5.560` | `3.205` | `0.999897` | `5,266` | `+104,558` | `+118,247` | `1.289×` | No |
| `12.0` | `18.20` | `STRONG_GROWTH` | `4.325` | `5.502` | `3.205` | `0.999908` | `5,911` | `+104,568` | `+117,420` | `1.271×` | No |
| `13.0` | `18.54` | `STRONG_GROWTH` | `3.518` | `4.276` | `2.792` | `0.999436` | `963` | `+78,750` | `+90,423` | `1.216×` | No |
| `14.0` | `18.88` | `STRONG_GROWTH` | `3.118` | `3.661` | `2.571` | `0.998746` | `433` | `+67,295` | `+77,007` | `1.155×` | No |
| `15.0` | `19.21` | `CONSISTENT_GROWTH` | `2.091` | `2.379` | `1.870` | `0.982913` | `31.3` | `+22,114` | `+30,532` | `1.123×` | No |
| `16.0` | `19.55` | `CONSISTENT_GROWTH` | `2.147` | `2.419` | `1.918` | `0.984258` | `34.0` | `+24,626` | `+33,237` | `1.113×` | No |
| `17.0` | `19.89` | `CONSISTENT_GROWTH` | `2.021` | `2.254` | `1.827` | `0.979732` | `26.3` | `+20,099` | `+28,161` | `1.113×` | No |
| `18.0` | `20.23` | `CONSISTENT_GROWTH` | `1.944` | `2.151` | `1.771` | `0.971612` | `18.6` | `+13,811` | `+20,231` | `1.094×` | No |
| **`19.0`** | `20.56` | **`INCONCLUSIVE_BROAD`** | `1.563` | `1.744` | `1.460` | `0.949271` | `10.2` | **`-303`** | `+9,030` | `1.103×` | **YES** |
| `20.0` | `20.90` | `INCONCLUSIVE_BROAD` | `1.645` | `1.780` | `1.538` | `0.959460` | `12.9` | `+4,585` | `+13,139` | `1.078×` | No |
| `21.0` | `21.24` | `INCONCLUSIVE_BROAD` | `1.175` | `1.283` | `1.134` | `0.885435` | `4.2` | `-18,260` | `-8,128` | `1.100×` | No |
| `22.0` | `21.57` | `INCONCLUSIVE_BROAD` | `0.960` | `1.043` | `0.944` | `0.829318` | `2.6` | `-30,284` | `-19,377` | `1.092×` | No |
| `24.0` | `22.25` | `INCONCLUSIVE_BROAD` | `0.507` | `0.554` | `0.528` | `0.660670` | `1.1` | `-58,000` | `-47,045` | `1.087×` | No |
| `26.0` | `22.92` | `INCONCLUSIVE_BROAD` | `0.818` | `0.852` | `0.816` | `0.768171` | `1.8` | `-55,316` | `-47,070` | `1.044×` | No |
| `28.0` | `23.60` | `INCONCLUSIVE_BROAD` | `0.903` | `0.926` | `0.894` | `0.807899` | `2.3` | `-56,053` | `-49,139` | `1.037×` | No |
| `30.0` | `24.27` | `INCONCLUSIVE_BROAD` | `0.186` | `0.193` | `0.206` | `0.504066` | `0.6` | `-124,870` | `-115,925` | `1.039×` | No |

*(Full 31-step integer grid `0M..30M` including `1, 2, 4, 5, 7, 8, 23, 25, 27, 29M` is archived in the full JSON sweep receipt; `20.0M` has exact $X_{\text{diff}} = 1.6448 < 1.645$.)*

### 4.2 Two-Mode `(2,2,0)+(2,2,1)` Complete Sweep (`0M..20M`)

| $t_>$ ($t_{M_f}$) | Gap (ms) | Verdict | $X_{\text{diff}}$ | $X_{\text{fix}}$ | $X_{\text{frac}}$ | $P_{\text{grow}}$ | $\text{BF}_{\text{grow}}$ | $\Delta\mathcal{A}_{\text{lo90}}$ (km²) | Shortcut $\text{lo90}$ (km²) | Width Infl. | CI90 Flip? |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.0` | `14.16` | `PRE_VALIDITY_TRANSIENT` | `5.264` | `7.895` | `3.535` | `0.999986` | `39,337` | `+118,717` | `+134,876` | `1.501×` | No |
| `3.0` | `15.17` | `PRE_VALIDITY_TRANSIENT` | `5.444` | `7.232` | `3.704` | `0.999997` | `197,562` | `+140,026` | `+153,899` | `1.334×` | No |
| `5.0` | `15.84` | `PRE_VALIDITY_TRANSIENT` | `4.271` | `5.500` | `3.167` | `0.999905` | `5,746` | `+102,469` | `+115,714` | `1.272×` | No |
| **`6.0`** | **`16.18`** | **`STRONG_GROWTH`** | **`3.633`** | `4.718` | `2.811` | **`0.999472`** | **`1,029`** | **`+76,658`** | `+91,033` | `1.303×` | No |
| `7.0` | `16.52` | `STRONG_GROWTH` | `3.348` | `4.238` | `2.659` | `0.998870` | `481` | `+68,089` | `+81,617` | `1.270×` | No |
| `8.0` | `16.86` | `CONSISTENT_GROWTH` | `2.939` | `3.794` | `2.395` | `0.997394` | `208` | `+50,761` | `+64,796` | `1.290×` | No |
| `9.0` | `17.19` | `CONSISTENT_GROWTH` | `2.733` | `3.237` | `2.309` | `0.997082` | `186` | `+50,954` | `+62,876` | `1.187×` | No |
| `10.0` | `17.53` | `CONSISTENT_GROWTH` | `2.062` | `2.295` | `1.859` | `0.987411` | `42.7` | `+28,317` | `+37,525` | `1.127×` | No |
| `10.5` | `17.70` | `CONSISTENT_GROWTH` | `2.023` | `2.209` | `1.841` | `0.982386` | `30.3` | `+26,288` | `+34,697` | `1.102×` | No |
| `11.0` | `17.87` | `CONSISTENT_GROWTH` | `1.974` | `2.122` | `1.812` | `0.988108` | `45.2` | `+32,878` | `+41,444` | `1.115×` | No |
| `12.0` | `18.20` | `CONSISTENT_GROWTH` | `1.804` | `1.969` | `1.666` | `0.975313` | `21.5` | `+15,406` | `+23,099` | `1.098×` | No |
| `13.0` | `18.54` | `CONSISTENT_GROWTH` | `1.931` | `2.108` | `1.768` | `0.977141` | `23.2` | `+18,443` | `+25,402` | `1.101×` | No |
| **`14.0`** | `18.88` | **`INCONCLUSIVE_BROAD`** | `1.520` | `1.653` | `1.433` | `0.943198` | `9.0` | **`-2,819`** | `+5,320` | `1.072×` | **YES** |
| `15.0` | `19.21` | `INCONCLUSIVE_BROAD` | `1.397` | `1.461` | `1.340` | `0.961223` | `13.5` | `+5,727` | `+12,817` | `1.040×` | No |
| **`16.0`** | `19.55` | **`INCONCLUSIVE_BROAD`** | `1.302` | `1.366` | `1.255` | `0.943486` | `9.1` | **`-2,736`** | `+4,704` | `1.051×` | **YES** |
| `18.0` | `20.23` | `INCONCLUSIVE_BROAD` | `1.137` | `1.197` | `1.107` | `0.900662` | `4.9` | `-17,492` | `-8,556` | `1.062×` | No |
| `20.0` | `20.90` | `INCONCLUSIVE_BROAD` | `0.647` | `0.672` | `0.654` | `0.741211` | `1.6` | `-48,525` | `-38,491` | `1.056×` | No |

---

## 5. Honest Epistemic Scope & Verification Summary

- **What this shows (at grade `E3.5`):** Under the pre-registered decision rule and the LVK time-domain disjoint posteriors (propagating full pre-merger uncertainty and enforcing same-clock causal gaps), GW250114 shows strong evidence of Kerr horizon area increase across `10.5M–14M` for single-mode `(2,2,0)` (`4.31–3.12 σ`, `4.46 σ` combined with `pyRing`) and `6M–7M` for two-mode `(2,2,0)+(2,2,1)` (`3.63–3.35 σ`), transitioning through `CONSISTENT_GROWTH` (`15M–18M` 1-mode; `8M–13M` 2-mode) into `INCONCLUSIVE_BROAD` once post-merger SNR decays (`>= 19M` 1-mode; `>= 14M` 2-mode). Zero start times in any sweep show evidence of area decrease (`TENSION_DECREASE = 0`).
- **What this does NOT prove:** This is an off-kernel empirical analysis (`E3.5`), not a Lean kernel proof. It assumes vacuum GR Kerr black holes away from the merger, quasicircular `NRSur7dq4` inspiral, stationary Gaussian noise PSDs, and negligible recoil Doppler shift between pre- and post-merger segments; changing the ringdown start time strongly controls significance.
- **O4b GR Concordance Disclosure (`Zenodo 24860081` / `20918160`):** Chronological O4b pSEOBNR ringdown population test (`14` events) agrees with General Relativity at the `76.9%–79.8%` quantile (90% CI `[-0.043, +0.122]`); this analysis claims no deviation from GR.
- **Guards, Tests & Mutants:** `8/8` self-contained negative controls pass; `9/9` zero-dep unit tests pass; `9/9` new single-guard weakening mutants killed in `guards/guard_mutation.py`.
