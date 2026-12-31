# GPU-6 Execution Receipt: GW250114 Hawking Area Theorem Without Shortcuts

- **Lane:** `GPU-6` (`campaigns/gw250114_disjoint_area.py`, `tests/test_gw250114_disjoint_area.py`)
- **Date:** `2026-12-30` (revised with sampling-uncertainty bootstrap, overlap counts, smaller-sample zero-overlap BF scale, explicit mixture weighting, and wording corrections)
- **GPU Spend:** **`0.00 / 500.00 CU`** (zero GPU rented — official LVK public releases contain disjoint time-domain truncated pre-merger and post-merger posterior ensembles; full exact pairwise sweeps plus `B = 2,000` fixed-seed bootstrap across all `127` sweep rows run single-threaded on CPU in `118.5 s`).
- **Epistemic Status & Grade Ceiling:** **Computed, not proved (`E3.5` at best, `class_c_empirical_unverified_by_kernel`, `kernel_authority == 0`).** Both pre-merger (`TDInf` + `NRSur7dq4`) and post-merger (`ringdown`, `pyRing`) posterior samples were produced by off-kernel Bayesian likelihood/waveform samplers conditioned on vacuum GR Kerr black holes, quasicircular inspiral, and damped-sinusoid QNM templates.
- **Zero-Raw-Data & SPDX Firewall (`G0-SPDX`):** `0 B` of raw strain, HDF5, NetCDF4, `.npy`, `.dat`, or `.tar.gz` archives committed to `physproof-forge`, `PhysProof`, or public R2. Zero LVK code copied (clean-room stdlib core). Checksums and SPDX tiers are pinned in [`../attributions/GPU6_GW250114_ATTRIBUTION.json`](../attributions/GPU6_GW250114_ATTRIBUTION.json); `allow_pickle=False` enforced fail-closed throughout.

---

## 1. Shortcuts Retired & Check Scope

1. **Retired Fixed-Constant Pre-Merger Area (`237,223.1 km²`, $\sigma_i = 0$):** Wave-3 `C2` subtracted one fixed benchmark number (`237,223.1 km²`) from ringdown posteriors, ignoring the genuine pre-merger uncertainty ($\sigma(A_i^{\text{det}}) \approx 13{,}070\,G^2 M_\odot^2/c^4$, i.e. $\approx 24{,}180\,\text{km}^2$ source-frame at $t_< = -40\,t_M$). This lane replaces that constant with the full pre-merger `TDInf` posterior ensembles (`5,610–8,670` draws each across $16$ truncation times $t_< \in [-250, 0]\,t_M$) from LVK `Zenodo 16877102`, evaluated over the **exact full Cartesian product** ($N_i \times N_f = 1.635\times 10^7$ to $6.54\times 10^7$ distinct pairs, zero Monte Carlo pairing noise, bit-exact parity verified between pure-stdlib and NumPy backends) and paired with a **fixed-seed nonparametric bootstrap over BOTH posterior lists** (`seed = 20261230`, `B = 2,000`) to quantify finite-sample uncertainty. A fail-closed guard (`assert_nondegenerate_premerger_posterior`) rejects fixed-constant or near-degenerate initial-area arrays (`rel_std < 1e-4`).
2. **Retired Mixed-Clock Window Comparison (and Scope of the Disjointness Check):** Wave-3 `C2` compared Hanford peak time against geocenter ringdown timestamps (`~16.92 ms` light-travel offset). This lane enforces `validate_same_clock_disjoint_window` strictly on a single clock (`geocenter`, `H1`, or `L1`, Table 2 of `arXiv:2509.08054`), where the same-clock gap between $t_< = -40\,t_M$ ($-14.160\text{ ms}$) and $t_> = +10.5\,t_{M_f}$ ($+3.539\text{ ms}$) is **`17.6985 ms`** (and **`16.1819 ms`** for $t_> = +6\,t_{M_f}$). **Scope disclosure:** `validate_same_clock_disjoint_window` checks the time windows **declared in code configuration** (taken from Table 2 of `arXiv:2509.08054` and archive metadata); it does **not** independently inspect timestamps or truncation masks inside the raw LVK data files.

---

## 2. Verified Public Archives & Fixed Decision Rule

- **`Zenodo 16877102` (`10.5281/zenodo.16877102`, `CC-BY-4.0`, runtime-only outside git, `113,795,240 B`, MD5 `58c00488e66bc87d588b642cbdf33e2d`, SHA-256 `385dee99e0c0cd93...`, supplement to `arXiv:2509.08054`):**
  - `data/area_law_inspiral_data.hdf5` (`16` truncated `TDInf` pre-merger ensembles, $t_< \in [-250, 0]\,t_M$) and `data/pre_-40M_with_lnL_cut.dat` (`8,175` full 35-col draws; clean-room Kerr area $8\pi(m_1^2(1+\sqrt{1-\chi_1^2})+m_2^2(1+\sqrt{1-\chi_2^2}))$ matches `area_insp_7` to **`8.98e-16`** max relative difference).
  - `data/ringdown_areas/` (`34` HDF5 files, `220` and `220+221`, $6M\text{–}20M$ incl. `9.5M, 10.5M`, Kerr formula exact to `0.000e+00`), `data/220+221_4-6M@0.5M_samples.hdf5`, independent `pyRing` ensembles (`remnant_area_pyring*.npy`, loaded with `allow_pickle=False`), and composite prior `data/area_change_prior.dat` (**$P_{\text{prior}}(\Delta \mathcal{A} > 0) = 0.647774$** — asymmetric in favor of growth *a priori*, so every posterior probability is paired with the prior-adjusted Bayes factor $\text{BF}_{\text{grow}}$).
- **`Zenodo 17018009` (`10.5281/zenodo.17018009`, `MIT`, runtime-only outside git, `1,671,496,586 B`, MD5 `8778398081ef5713e4c762169c9fd65c`, SHA-256 `18d740c816285451...`, supplement to `arXiv:2509.08099`):**
  - Contains `0` time-domain pre-merger ensembles (only pickled frequency-domain `gw250114_imrct_area.npy`, left unopened), plus the complete **31-point `(2,2,0)` `0M..30M`** and **21-point `(2,2,0)+(2,2,1)` `0M..20M`** ArviZ NetCDF4 `result.nc` ringdown sweeps (matching overlapping `Zenodo 16877102` integer start times to all reported digits, except `9.0M` where `Zenodo 16877102` holds `120,000` draws giving `X_diff = 4.769` vs `4,000` draws in `Zenodo 17018009` giving `4.744`).
- **Redshift Invariance:** All primary statistics ($P_{\text{grow}}$, $X_{\text{diff}}$, $X_{\text{frac}}$, $R = (\mathcal{A}_f - \mathcal{A}_i)/\mathcal{A}_i$, $\text{BF}_{\text{grow}}$) are computed directly in **detector-frame geometric units** ($G^2 M_\odot^2/c^4$), where $(1+z)^2$ cancels identically (verified across `100,000` MC draws marginalizing $z$ from the quarantined auxiliary `bilby-NRSur7dq4` redshift posterior $z_{\text{med}} = 0.085579$: `exact_sign_identity_verified = true`, `p_grow = 0.99986` identical fixed vs marginalized, and `km²` 90% CI endpoints shift by `< 0.2%`).
- **Decision Rule Fixed in Code; Start Times Taken from the Paper (`arXiv:2509.08054` & `arXiv:2509.08099`):**
  - `PRE_VALIDITY_TRANSIENT`: $t_> < 10.5\,t_{M_f}$ (`220`), $t_> < 6.0\,t_{M_f}$ (`220+221`), or $t_> < 10.0\,t_{M_f}$ (`pyring_220`).
  - `STRONG_GROWTH`: in validity regime AND $P_{\text{grow}} \ge 0.9973$ AND $X_{\text{diff}} \ge 3.0$ AND `q05(ΔA) > 0` AND $\text{BF}_{\text{grow}} \ge 100$.
  - `CONSISTENT_GROWTH`: in validity regime, not strong, AND $P_{\text{grow}} \ge 0.95$ AND $X_{\text{diff}} \ge 1.645$ AND `q05(ΔA) > 0` AND $\text{BF}_{\text{grow}} \ge 10$.
  - `INCONCLUSIVE_BROAD`: in validity regime and 90% CI straddles zero or fails `CONSISTENT_GROWTH`.
  - `TENSION_DECREASE`: in validity regime AND $P_{\text{grow}} \le 0.05$ AND `q95(ΔA) < 0`.

---

## 3. Primary Headlines & Comparison With `arXiv:2509.08054` and `arXiv:2509.08099`

> **Definition of "$\sigma$" ($X_{\text{diff}}$, $X_{\text{frac}}$):** Throughout this report, $X_{\text{diff}} = \text{mean}(\Delta \mathcal{A}) / \text{std}(\Delta \mathcal{A})$ and $X_{\text{frac}} = \text{mean}(\Delta \mathcal{A}/\mathcal{A}_i) / \text{std}(\Delta \mathcal{A}/\mathcal{A}_i)$ (Eq. 15 of `arXiv:2509.08054`; Eq. 10 of `arXiv:2509.08099`). This is a **mean-to-standard-deviation ratio, NOT a Gaussian tail-probability equivalent**: because $\Delta \mathcal{A}$ is right-skewed, $P_{\text{grow}} = 0.999886$ corresponds to **`3.685` ($\approx 3.7$) one-sided Gaussian sigma** ($\Phi^{-1}(P_{\text{grow}})$), not `4.31`. Because `arXiv:2509.08054` uses the same `mean/std` definition, comparing $X_{\text{diff}}$ to its published `4.4` and `3.6` values remains apples-to-apples.

> **Combined `ringdown + pyRing` Weighting Disclosure:** `ringdown (10.5M)` contains `4,000` posterior draws and `pyRing (10M reweighted)` contains `2,000` draws (`6,000` distinct post-merger draws; `49,050,000` distinct pairs against `8,175` pre-merger draws). Below we report **both**: (a) the **50/50 equal-pipeline weighted mixture** (weight `0.5` on `ringdown`, `0.5` on `pyRing` — mathematically identical for point estimates to entering the `2,000` `pyRing` draws twice, while keeping `49,050,000` distinct pairs, Kish $n_{\text{eff}} = 5{,}333.3$, and stratified bootstrap resampling `4,000` `ringdown` and `2,000` `pyRing` draws separately without inflating sample size), and (b) the **unweighted `6,000`-draw pool** (`2/3` `ringdown`, `1/3` `pyRing`, no draw duplication).

### 3.1 Point Estimates & Retired-Shortcut Comparison ($t_< = -40\,t_M$, $N_i = 8{,}175$)

| Disjoint Pairing | Gap | Distinct Pairs ($N_f$) | $X_{\text{diff}}$ (`mean/std`) | $X_{\text{fix}}$ (Shortcut) | $X_{\text{frac}}$ | $P_{\text{grow}}$ | $\Phi^{-1}(P_{\text{grow}})$ (1-sided Gauss) | $\text{BF}_{\text{grow}}$ | $\Delta\mathcal{A}/\mathcal{A}_i$ Med [90% CI] | $\Delta\mathcal{A}$ Aux km² [90% CI] | CI90 Width Infl. | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **`ringdown (220, 10.5M)`** | `17.70 ms` | `32,700,000` (`4,000`) | **`4.313`** | `5.505` | `3.196` | `0.999886` | `3.685` | `4,754` | `+0.706 [+0.395, +1.134]` | `+168,606 [+103,011, +231,472]` | **`1.257×`** | `STRONG_GROWTH` |
| **`ringdown + pyRing (50/50 weighted)`** | `17.70 ms` | `49,050,000` (`4k+2k`) | **`4.462`** | `5.708` | `3.272` | `0.999921` | `3.778` | `6,886` | `+0.727 [+0.416, +1.160]` | `+173,660 [+108,942, +236,550]` | **`1.267×`** | `STRONG_GROWTH` |
| **`ringdown + pyRing (unweighted 6k pool)`** | `17.70 ms` | `49,050,000` (`6,000`) | **`4.403`** | `5.622` | `3.243` | `0.999909` | `3.743` | `5,990` | `+0.720 [+0.409, +1.152]` | `+171,972 [+106,809, +234,986]` | **`1.268×`** | `STRONG_GROWTH` |
| **`pyRing (220, 10M rew.)` alone** | `17.53 ms` | `16,350,000` (`2,000`) | **`4.697`** | `6.095` | `3.377` | `0.999956` | `3.924` | `12,486` | `+0.748 [+0.443, +1.183]` | `+178,653 [+116,384, +240,661]` | **`1.309×`** | `STRONG_GROWTH` |
| **`ringdown (220+221, 6M)`** | `16.18 ms` | `65,400,000` (`8,000`) | **`3.633`** | `4.718` | `2.811` | `0.999472` | `3.275` | `1,029` | `+0.577 [+0.293, +0.982]` | `+137,701 [+76,658, +201,239]` | **`1.303×`** | `STRONG_GROWTH` |

### 3.2 Finite-Sample Uncertainty (Fixed-Seed Bootstrap Over BOTH Lists, `seed = 20261230`, `B = 2,000`) & Tail Overlap Counts

Exact Cartesian pairing removes Monte Carlo pairing noise, **not** finite-sample uncertainty from having `8,175` pre-merger draws and `2,000–8,000` ringdown draws. Resampling **both** lists independently with replacement (`B = 2,000`, `seed = 20261230`; stratified `[4,000, 2,000]` for the `50/50`-weighted mixture) and counting the individual draws in the overlap region shows that the violating-pair tail is supported by hundreds of distinct draws (not a handful of outliers):

| Disjoint Pairing | Ringdown Draws `< max(A_i)` | Pre-Merger Draws `> min(A_f)` | Violating Pairs | $X_{\text{diff}}$ 90% [95%] Boot CI | $P_{\text{grow}}$ 90% [95%] Boot CI | $\text{BF}_{\text{grow}}$ 90% [95%] Boot CI | No-Overlap Boot Reps |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |
| **`ringdown (220, 10.5M)`** | **`501 / 4,000`** (`12.5%`) | `196 / 8,175` | `3,740` | `[4.248, 4.380]` (`[4.238, 4.394]`) | `[0.999834, 0.999931]` (`[0.999824, 0.999938]`) | **`[3,269, 7,892]`** (`[3,084, 8,724]`) | `0 / 2,000` |
| **`ringdown + pyRing (50/50 weighted)`** | **`622 / 6,000`** (`501 + 121`) | `196 / 8,175` | `4,452` | `[4.405, 4.519]` (`[4.392, 4.533]`) | `[0.999886, 0.999951]` (`[0.999878, 0.999956]`) | **`[4,770, 11,047]`** (`[4,447, 12,409]`) | `0 / 2,000` |
| **`ringdown + pyRing (unweighted 6k)`** | **`622 / 6,000`** (`501 + 121`) | `196 / 8,175` | `4,452` | `[4.347, 4.460]` (`[4.337, 4.474]`) | `[0.999870, 0.999944]` (`[0.999860, 0.999949]`) | **`[4,171, 9,653]`** (`[3,881, 10,699]`) | `0 / 2,000` |
| **`pyRing (220, 10M rew.)` alone** | **`121 / 2,000`** (`6.1%`) | `71 / 8,175` | `712` | `[4.609, 4.786]` (`[4.592, 4.801]`) | `[0.999933, 0.999977]` (`[0.999926, 0.999981]`) | **`[8,067, 23,837]`** (`[7,346, 28,588]`) | `0 / 2,000` |
| **`ringdown (220+221, 6M)`** | **`3,547 / 8,000`** (`44.3%`) | `630 / 8,175` | `34,543` | `[3.594, 3.676]` (`[3.584, 3.684]`) | `[0.999303, 0.999634]` (`[0.999261, 0.999662]`) | **`[779, 1,485]`** (`[736, 1,610]`) | `0 / 2,000` |

- **vs. `arXiv:2509.08054` (LVK Discovery Paper):** Results are **close to** the published time-domain figures: `4.31` `ringdown` alone / `4.40` unweighted combined / `4.46` `50/50`-weighted combined at `(-40M, 10.5M)` vs published **`4.4`** (same `mean/std` definition); `3.63` for `(2,2,0)+(2,2,1)` at `6M` vs published **`3.6`**; across the 16-point pre-merger sweep (`-250M..0M` against `220 10.5M`), $X_{\text{diff}} \ge 3.59 > 3.4$ for every $t_< > -250\,t_M$ (`3.26` at `-250M` with `1.702×` width inflation), rising to `4.95–5.03` for $t_< \in [-10, -5]\,t_M$ (`4.93` at $0\,t_M$, close to published `>= 3.4` and `> 5`).
- **vs. `arXiv:2509.08099` (LVK Companion Paper, Sec. `.9`):** `2509.08099` reports **`4.8 σ_IMRCT`** (`3.7 σ_IMRCT` fractional) using a **frequency-domain** IMRCT split of the entire signal without excising the merger and using NR-calibrated remnant fits (`imrct_gw250114_summary.json`: `GR_credible_level = 49.55%`). Our time-domain disjoint values (`4.31–4.46`, fractional `3.20–3.27`) are strictly more conservative because they discard the nonlinear merger cycles (`17.7 ms` declared gap) and infer $(M_f, \chi_f)$ directly from damped-sinusoid QNMs.
- **Impact of Removing the Fixed `237,223.1 km²` Shortcut:** Omitting pre-merger uncertainty artificially inflated $X_{\text{diff}}$ by **`+28%` to `+30%`** at primary start times (`4.31 -> 5.51` at `10.5M`; `3.63 -> 4.72` at `6M`), shrank 90% CIs by **`1.26×–1.31×`** (up to **`1.70×–1.79×`** at $t_< = -250\,t_M$), and produced **three false-positive `lo90 > 0` crossings** where the true full-uncertainty 90% CI crosses zero (`220` at **`19M`**, and `220+221` at **`14M`** and **`16M`**).

---

## 4. Complete Ringdown Start-Time Sweep ($t_< = -40\,t_M$)

> **Zero-Overlap & Sparse-Tail BF Policy:** When `0` pairs violate $\mathcal{A}_f > \mathcal{A}_i$, we report **`no overlap in samples (>2,175)`**, using the conservative smaller-sample scale $\min(N_i, N_f) / \text{prior\_odds} = 4{,}000 / 1.839 = 2{,}175$ — never the invalid $N_i \times N_f$ pair-count scale. Similarly, at transient early times (`3.0M, 4.0M, 5.0M, 7.0M, 8.0M` below) where only **`1–11 / 4,000`** ringdown draws lie below $\max(\mathcal{A}_i)$ (`1–34` violating pairs; `0.7%–60.6%` of bootstrap replicates have zero overlap), the finite sample of `4,000` draws cannot reliably resolve a pair-count BF above the smaller-sample scale, so we flag them explicitly as `sparse tail` rather than reporting an inflated pair-count ratio.

### 4.1 Single-Mode `(2,2,0)` Complete Sweep (`0M..30M`, `Zenodo 17018009` + `9.5M, 10.5M` from `Zenodo 16877102` — All `33` Steps)

| $t_>$ ($t_{M_f}$) | Gap (ms) | Verdict | $X_{\text{diff}}$ | $X_{\text{fix}}$ | $X_{\text{frac}}$ | $P_{\text{grow}}$ [90% Boot CI] | $\text{BF}_{\text{grow}}$ [90% Boot CI] | `rd < max(A_i)` | $\Delta\mathcal{A}_{\text{lo90}}$ (km²) | Shortcut $\text{lo90}$ (km²) | Width Infl. | CI90 Flip? |
| ---: | ---: | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `0.0` | `14.16` | `PRE_VALIDITY_TRANSIENT` | `9.431` | `14.881` | `4.902` | `1.000000` `[1.000000, 1.000000]` | `no overlap in samples (>2,175)` | `0 / 4,000` | `+244,461` | `+261,155` | `1.558×` | No |
| `1.0` | `14.50` | `PRE_VALIDITY_TRANSIENT` | `7.663` | `11.511` | `4.432` | `1.000000` `[1.000000, 1.000000]` | `no overlap in samples (>2,175)` | `0 / 4,000` | `+196,393` | `+212,860` | `1.492×` | No |
| `2.0` | `14.83` | `PRE_VALIDITY_TRANSIENT` | `7.048` | `10.408` | `4.240` | `1.000000` `[1.000000, 1.000000]` | `no overlap in samples (>2,175)` | `0 / 4,000` | `+178,670` | `+194,251` | `1.460×` | No |
| `3.0` | `15.17` | `PRE_VALIDITY_TRANSIENT` | `6.428` | `9.281` | `4.034` | `1.000000` `[1.000000, 1.000000]` | `sparse tail (1 pair; 60.6% boot no-overlap)` | `1 / 4,000` | `+161,664` | `+178,328` | `1.449×` | No |
| `4.0` | `15.51` | `PRE_VALIDITY_TRANSIENT` | `6.484` | `9.412` | `4.051` | `1.000000` `[1.000000, 1.000000]` | `sparse tail (1 pair; 60.6% boot no-overlap)` | `1 / 4,000` | `+162,935` | `+179,278` | `1.436×` | No |
| `5.0` | `15.84` | `PRE_VALIDITY_TRANSIENT` | `6.673` | `9.728` | `4.117` | `1.000000` `[1.000000, 1.000000]` | `sparse tail (3 pairs; 41.4% boot no-overlap)` | `1 / 4,000` | `+168,168` | `+184,062` | `1.445×` | No |
| `6.0` | `16.18` | `PRE_VALIDITY_TRANSIENT` | `6.393` | `9.017` | `4.040` | `1.000000` `[1.000000, 1.000000]` | `no overlap in samples (>2,175)` | `0 / 4,000` | `+163,675` | `+178,330` | `1.384×` | No |
| `7.0` | `16.52` | `PRE_VALIDITY_TRANSIENT` | `5.974` | `7.937` | `3.930` | `0.999999` `[0.999998, 1.000000]` | `sparse tail (34 pairs; 0.7% boot no-overlap)` | `11 / 4,000` | `+158,681` | `+171,979` | `1.329×` | No |
| `8.0` | `16.86` | `PRE_VALIDITY_TRANSIENT` | `5.871` | `7.648` | `3.908` | `1.000000` `[0.999999, 1.000000]` | `sparse tail (12 pairs; 7.2% boot no-overlap)` | `7 / 4,000` | `+159,723` | `+173,298` | `1.302×` | No |
| `9.0` | `17.19` | `PRE_VALIDITY_TRANSIENT` | `4.744` | `6.014` | `3.422` | `0.999972` `[0.999956, 0.999986]` | `19,453` `[12,339, 37,996]` | `166 / 4,000` | `+122,633` | `+136,919` | `1.277×` | No |
| `9.5` | `17.36` | `PRE_VALIDITY_TRANSIENT` | `4.511` | `5.763` | `3.298` | `0.999945` `[0.999912, 0.999972]` | `9,938` `[6,208, 19,433]` | `352 / 4,000` | `+111,454` | `+124,648` | `1.269×` | No |
| `10.0` | `17.53` | `PRE_VALIDITY_TRANSIENT` | `4.419` | `5.635` | `3.252` | `0.999929` `[0.999890, 0.999961]` | `7,627` `[4,929, 13,979]` | `410 / 4,000` | `+108,327` | `+122,372` | `1.301×` | No |
| **`10.5`** | **`17.70`** | **`STRONG_GROWTH`** | **`4.313`** | `5.505` | `3.196` | **`0.999886`** `[0.999834, 0.999931]` | **`4,754`** `[3,269, 7,892]` | **`501 / 4,000`** | **`+103,011`** | `+115,333` | `1.257×` | No |
| `11.0` | `17.87` | `STRONG_GROWTH` | `4.337` | `5.560` | `3.205` | `0.999897` `[0.999847, 0.999940]` | `5,266` `[3,551, 9,021]` | `508 / 4,000` | `+104,558` | `+118,247` | `1.289×` | No |
| `12.0` | `18.20` | `STRONG_GROWTH` | `4.325` | `5.502` | `3.205` | `0.999908` `[0.999860, 0.999948]` | `5,911` `[3,882, 10,533]` | `515 / 4,000` | `+104,568` | `+117,420` | `1.271×` | No |
| `13.0` | `18.54` | `STRONG_GROWTH` | `3.518` | `4.276` | `2.792` | `0.999436` `[0.999283, 0.999573]` | `963` `[758, 1,273]` | `1,267 / 4,000` | `+78,750` | `+90,423` | `1.216×` | No |
| `14.0` | `18.88` | `STRONG_GROWTH` | `3.118` | `3.661` | `2.571` | `0.998746` `[0.998461, 0.999017]` | `433` `[353, 553]` | `1,534 / 4,000` | `+67,295` | `+77,007` | `1.155×` | No |
| `15.0` | `19.21` | `CONSISTENT_GROWTH` | `2.091` | `2.379` | `1.870` | `0.982913` `[0.981429, 0.984326]` | `31.3` `[28.7, 34.1]` | `5,721 / 8,000` | `+22,114` | `+30,532` | `1.123×` | No |
| `16.0` | `19.55` | `CONSISTENT_GROWTH` | `2.147` | `2.419` | `1.918` | `0.984258` `[0.982428, 0.986061]` | `34.0` `[30.4, 38.5]` | `2,630 / 4,000` | `+24,626` | `+33,237` | `1.113×` | No |
| `17.0` | `19.89` | `CONSISTENT_GROWTH` | `2.021` | `2.254` | `1.827` | `0.979732` `[0.977542, 0.981890]` | `26.3` `[23.7, 29.5]` | `2,648 / 4,000` | `+20,099` | `+28,161` | `1.113×` | No |
| `18.0` | `20.23` | `CONSISTENT_GROWTH` | `1.944` | `2.151` | `1.771` | `0.971612` `[0.968780, 0.974456]` | `18.6` `[16.9, 20.7]` | `2,631 / 4,000` | `+13,811` | `+20,231` | `1.094×` | No |
| **`19.0`** | `20.56` | **`INCONCLUSIVE_BROAD`** | `1.563` | `1.744` | `1.460` | `0.949271` `[0.945702, 0.952899]` | `10.2` `[9.5, 11.0]` | `3,284 / 4,000` | **`-302`** | `+9,030` | `1.103×` | **YES** |
| `20.0` | `20.90` | `INCONCLUSIVE_BROAD` | `1.645` | `1.780` | `1.538` | `0.959460` `[0.956196, 0.962747]` | `12.9` `[11.9, 14.1]` | `2,716 / 4,000` | `+4,585` | `+13,139` | `1.078×` | No |
| `21.0` | `21.24` | `INCONCLUSIVE_BROAD` | `1.175` | `1.283` | `1.134` | `0.885435` `[0.879431, 0.891304]` | `4.2` `[4.0, 4.5]` | `3,416 / 4,000` | `-18,260` | `-8,128` | `1.100×` | No |
| `22.0` | `21.57` | `INCONCLUSIVE_BROAD` | `0.960` | `1.043` | `0.944` | `0.829318` `[0.821761, 0.836800]` | `2.6` `[2.5, 2.8]` | `3,519 / 4,000` | `-30,284` | `-19,377` | `1.092×` | No |
| `23.0` | `21.91` | `INCONCLUSIVE_BROAD` | `0.652` | `0.711` | `0.663` | `0.718931` `[0.709524, 0.728385]` | `1.4` `[1.3, 1.5]` | `3,714 / 4,000` | `-48,166` | `-37,979` | `1.093×` | No |
| `24.0` | `22.25` | `INCONCLUSIVE_BROAD` | `0.507` | `0.554` | `0.528` | `0.660670` `[0.650456, 0.670632]` | `1.1` `[1.0, 1.1]` | `3,747 / 4,000` | `-58,000` | `-47,045` | `1.087×` | No |
| `25.0` | `22.58` | `INCONCLUSIVE_BROAD` | `0.562` | `0.607` | `0.579` | `0.682809` `[0.672672, 0.692805]` | `1.2` `[1.1, 1.2]` | `3,685 / 4,000` | `-56,677` | `-46,624` | `1.077×` | No |
| `26.0` | `22.92` | `INCONCLUSIVE_BROAD` | `0.818` | `0.852` | `0.816` | `0.768171` `[0.758778, 0.777645]` | `1.8` `[1.7, 1.9]` | `2,979 / 4,000` | `-55,316` | `-47,070` | `1.044×` | No |
| `27.0` | `23.26` | `INCONCLUSIVE_BROAD` | `0.851` | `0.882` | `0.846` | `0.788362` `[0.779038, 0.797616]` | `2.0` `[1.9, 2.1]` | `2,942 / 4,000` | `-56,370` | `-49,423` | `1.037×` | No |
| `28.0` | `23.60` | `INCONCLUSIVE_BROAD` | `0.903` | `0.926` | `0.894` | `0.807899` `[0.798811, 0.816834]` | `2.3` `[2.2, 2.4]` | `2,552 / 4,000` | `-56,053` | `-49,139` | `1.037×` | No |
| `29.0` | `23.93` | `INCONCLUSIVE_BROAD` | `0.100` | `0.105` | `0.122` | `0.441182` `[0.429834, 0.452906]` | `0.4` `[0.4, 0.5]` | `3,453 / 4,000` | `-119,833` | `-110,289` | `1.039×` | No |
| `30.0` | `24.27` | `INCONCLUSIVE_BROAD` | `0.186` | `0.193` | `0.206` | `0.504066` `[0.492548, 0.516107]` | `0.6` `[0.5, 0.6]` | `3,341 / 4,000` | `-124,870` | `-115,925` | `1.039×` | No |

*(All `33` single-mode start times `0M..30M` + `9.5M, 10.5M` are shown above; `20.0M` has exact $X_{\text{diff}} = 1.6448 < 1.645$. The full `127`-row JSON sweep — also covering both `16`-point pre-merger `-250M..0M` sweeps, `Zenodo 16877102` cross-checks, and `pyRing` variants — is deterministically regenerated outside git by `python3 -m campaigns.gw250114_disjoint_area` against the runtime Zenodo archives.)*

### 4.2 Two-Mode `(2,2,0)+(2,2,1)` Complete Sweep (`0M..20M`, `Zenodo 17018009` + `4.5M, 5.5M, 9.5M, 10.5M` from `Zenodo 16877102` — All `25` Steps)

| $t_>$ ($t_{M_f}$) | Gap (ms) | Verdict | $X_{\text{diff}}$ | $X_{\text{fix}}$ | $X_{\text{frac}}$ | $P_{\text{grow}}$ [90% Boot CI] | $\text{BF}_{\text{grow}}$ [90% Boot CI] | `rd < max(A_i)` | $\Delta\mathcal{A}_{\text{lo90}}$ (km²) | Shortcut $\text{lo90}$ (km²) | Width Infl. | CI90 Flip? |
| ---: | ---: | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `0.0` | `14.16` | `PRE_VALIDITY_TRANSIENT` | `5.264` | `7.895` | `3.535` | `0.999986` `[0.999973, 0.999996]` | `39,337` `[20,136, 147,008]` | `182 / 4,000` | `+118,717` | `+134,876` | `1.501×` | No |
| `1.0` | `14.50` | `PRE_VALIDITY_TRANSIENT` | `5.773` | `8.598` | `3.754` | `0.999997` `[0.999994, 0.999999]` | `179,601` `[91,652, 592,686]` | `32 / 4,000` | `+136,334` | `+152,743` | `1.488×` | No |
| `2.0` | `14.83` | `PRE_VALIDITY_TRANSIENT` | `5.465` | `7.604` | `3.674` | `0.999993` `[0.999986, 0.999997]` | `73,778` `[39,684, 216,970]` | `76 / 4,000` | `+133,108` | `+148,176` | `1.386×` | No |
| `3.0` | `15.17` | `PRE_VALIDITY_TRANSIENT` | `5.444` | `7.232` | `3.704` | `0.999997` `[0.999994, 0.999999]` | `197,562` `[94,077, 987,810]` | `41 / 4,000` | `+140,026` | `+153,899` | `1.334×` | No |
| `4.0` | `15.51` | `PRE_VALIDITY_TRANSIENT` | `4.694` | `6.128` | `3.370` | `0.999965` `[0.999939, 0.999985]` | `15,461` `[8,979, 35,139]` | `275 / 4,000` | `+115,155` | `+128,394` | `1.289×` | No |
| `4.5` | `15.68` | `PRE_VALIDITY_TRANSIENT` | `4.506` | `5.840` | `3.283` | `0.999937` `[0.999901, 0.999968]` | `8,622` `[5,468, 16,871]` | `392 / 4,000` | `+109,692` | `+123,468` | `1.283×` | No |
| `5.0` | `15.84` | `PRE_VALIDITY_TRANSIENT` | `4.271` | `5.500` | `3.167` | `0.999905` `[0.999850, 0.999950]` | `5,746` `[3,624, 10,982]` | `607 / 4,000` | `+102,469` | `+115,714` | `1.272×` | No |
| `5.5` | `16.01` | `PRE_VALIDITY_TRANSIENT` | `3.906` | `5.117` | `2.958` | `0.999704` `[0.999574, 0.999814]` | `1,837` `[1,277, 2,925]` | `1,289 / 4,000` | `+85,774` | `+99,932` | `1.302×` | No |
| **`6.0`** | **`16.18`** | **`STRONG_GROWTH`** | **`3.633`** | `4.718` | `2.811` | **`0.999472`** `[0.999303, 0.999634]` | **`1,029`** `[779, 1,485]` | **`3,547 / 8,000`** | **`+76,658`** | `+91,033` | `1.303×` | No |
| `7.0` | `16.52` | `STRONG_GROWTH` | `3.348` | `4.238` | `2.659` | `0.998870` `[0.998452, 0.999242]` | `481` `[351, 717]` | `2,058 / 4,000` | `+68,089` | `+81,617` | `1.270×` | No |
| `8.0` | `16.86` | `CONSISTENT_GROWTH` | `2.939` | `3.794` | `2.395` | `0.997394` `[0.996880, 0.997885]` | `208` `[174, 257]` | `3,043 / 4,000` | `+50,761` | `+64,796` | `1.290×` | No |
| `9.0` | `17.19` | `CONSISTENT_GROWTH` | `2.733` | `3.237` | `2.309` | `0.997082` `[0.996664, 0.997500]` | `186` `[162, 217]` | `4,878 / 8,000` | `+50,954` | `+62,876` | `1.187×` | No |
| `9.5` | `17.36` | `CONSISTENT_GROWTH` | `2.499` | `2.878` | `2.164` | `0.993648` `[0.992617, 0.994641]` | `85.1` `[73.1, 100.9]` | `2,430 / 4,000` | `+41,754` | `+51,484` | `1.147×` | No |
| `10.0` | `17.53` | `CONSISTENT_GROWTH` | `2.062` | `2.295` | `1.859` | `0.987411` `[0.985908, 0.988928]` | `42.7` `[38.0, 48.6]` | `2,663 / 4,000` | `+28,317` | `+37,525` | `1.127×` | No |
| `10.5` | `17.70` | `CONSISTENT_GROWTH` | `2.023` | `2.209` | `1.841` | `0.982386` `[0.980696, 0.983976]` | `30.3` `[27.6, 33.4]` | `4,670 / 8,000` | `+26,288` | `+34,697` | `1.102×` | No |
| `11.0` | `17.87` | `CONSISTENT_GROWTH` | `1.974` | `2.122` | `1.812` | `0.988108` `[0.986838, 0.989263]` | `45.2` `[40.8, 50.1]` | `4,232 / 8,000` | `+32,878` | `+41,444` | `1.115×` | No |
| `12.0` | `18.20` | `CONSISTENT_GROWTH` | `1.804` | `1.969` | `1.666` | `0.975313` `[0.973402, 0.977140]` | `21.5` `[19.9, 23.2]` | `5,351 / 8,000` | `+15,406` | `+23,099` | `1.098×` | No |
| `13.0` | `18.54` | `CONSISTENT_GROWTH` | `1.931` | `2.108` | `1.768` | `0.977141` `[0.974664, 0.979539]` | `23.2` `[20.9, 26.0]` | `2,435 / 4,000` | `+18,443` | `+25,402` | `1.101×` | No |
| **`14.0`** | `18.88` | **`INCONCLUSIVE_BROAD`** | `1.520` | `1.653` | `1.433` | `0.943198` `[0.939275, 0.947120]` | `9.0` `[8.4, 9.7]` | `2,974 / 4,000` | **`-2,819`** | `+5,320` | `1.072×` | **YES** |
| `15.0` | `19.21` | `INCONCLUSIVE_BROAD` | `1.397` | `1.461` | `1.340` | `0.961223` `[0.957958, 0.964484]` | `13.5` `[12.4, 14.8]` | `2,661 / 4,000` | `+5,726` | `+12,817` | `1.040×` | No |
| **`16.0`** | `19.55` | **`INCONCLUSIVE_BROAD`** | `1.302` | `1.366` | `1.255` | `0.943486` `[0.939543, 0.947407]` | `9.1` `[8.5, 9.8]` | `2,798 / 4,000` | **`-2,736`** | `+4,704` | `1.051×` | **YES** |
| `17.0` | `19.89` | `INCONCLUSIVE_BROAD` | `1.200` | `1.267` | `1.163` | `0.911374` `[0.907517, 0.915284]` | `5.6` `[5.3, 5.9]` | `6,018 / 8,000` | `-13,998` | `-4,066` | `1.079×` | No |
| `18.0` | `20.23` | `INCONCLUSIVE_BROAD` | `1.137` | `1.197` | `1.107` | `0.900662` `[0.894934, 0.906428]` | `4.9` `[4.6, 5.3]` | `3,036 / 4,000` | `-17,492` | `-8,556` | `1.062×` | No |
| `19.0` | `20.56` | `INCONCLUSIVE_BROAD` | `0.845` | `0.894` | `0.841` | `0.808395` `[0.800044, 0.816601]` | `2.3` `[2.2, 2.4]` | `3,382 / 4,000` | `-38,728` | `-30,071` | `1.054×` | No |
| `20.0` | `20.90` | `INCONCLUSIVE_BROAD` | `0.647` | `0.672` | `0.654` | `0.741211` `[0.734518, 0.748286]` | `1.6` `[1.5, 1.6]` | `6,821 / 8,000` | `-48,525` | `-38,491` | `1.056×` | No |

---

## 5. Honest Epistemic Scope & Verification Summary

- **What this shows (at grade `E3.5`):** Under the decision rule fixed in code (start times taken from `arXiv:2509.08054` and `arXiv:2509.08099`) and the LVK time-domain disjoint posteriors (propagating full pre-merger uncertainty and enforcing declared same-clock causal gaps), GW250114 shows strong evidence of Kerr horizon area increase across `10.5M–14M` for single-mode `(2,2,0)` (`X_diff = 4.31–3.12` `mean/std`; `4.46` `50/50`-weighted / `4.40` unweighted with `pyRing`; `P_grow = 0.999886` [90% boot CI `0.999834–0.999931`], `3.685` one-sided Gaussian sigma, `BF = 4,754` [90% boot CI `3,269–7,892`], `501/4,000` ringdown draws below `max(A_i)`) and `6M–7M` for two-mode `(2,2,0)+(2,2,1)` (`X_diff = 3.63–3.35`), transitioning through `CONSISTENT_GROWTH` (`15M–18M` 1-mode; `8M–13M` 2-mode) into `INCONCLUSIVE_BROAD` once post-merger SNR decays (`>= 19M` 1-mode; `>= 14M` 2-mode). Zero start times in any sweep show evidence of area decrease (`TENSION_DECREASE = 0`).
- **What this does NOT prove:** This is an off-kernel empirical analysis (`E3.5`), not a Lean kernel proof. It assumes vacuum GR Kerr black holes away from the merger, quasicircular `NRSur7dq4` inspiral, stationary Gaussian noise PSDs, and negligible recoil Doppler shift between pre- and post-merger segments; changing the ringdown start time strongly controls significance. In addition, `validate_same_clock_disjoint_window` checks only the time windows declared in code configuration — it does not independently inspect timestamps or truncation masks inside the raw LVK data files.
- **O4b GR Concordance Disclosure (`Zenodo 24860081` / `20918160`):** Chronological O4b pSEOBNR ringdown population test (`14` events) agrees with General Relativity at the `76.9%–79.8%` quantile (90% CI `[-0.043, +0.122]`); this analysis claims no deviation from GR.
- **Guards, Tests & Mutants:** `11/11` self-contained negative controls pass; `13/13` zero-dep unit tests pass; `13/13` GPU-6 single-guard weakening mutants killed in `guards/guard_mutation.py` (`535/535` total killed across `78` modules on the `881bc2f` merge, `0` survived).
