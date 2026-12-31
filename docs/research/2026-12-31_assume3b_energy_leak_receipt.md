# ASSUME-3b Campaign Receipt — Energy Non-Conservation Leaking into Λ: Four-Sector Budget & Published-Limit Table

- **Lane:** `ASSUME-3b` (`physproof-forge`, branch `gemini/r7-assume-3b`, feeding `ASSUME-6`)
- **Pre-Registration Plan (Commit 1, pushed before running code):** `docs/research/2026-12-31_assume3b_energy_leak_plan.md` at commit `1cd2082b7642dfecb5f72f5bdd276c0d1e076753` (pushed to `origin` and `zima` prior to writing or executing `campaigns/assume3b_energy_leak_table.py`)
- **Epistemic Status:** `computed_not_proved` (`kernel_authority == 0`). Pure Python stdlib (`pyproject.toml` `dependencies = []`), `0.00 CU` (local CPU only, zero rented compute). Complements the formal Lean 4 theorem `variable_lambda_iff_clausius_and_flux` in `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean`.
- **Reproducibility Command:**
  ```bash
  python3 -m campaigns.assume3b_energy_leak_table --json-out docs/research/2026-12-31_assume3b_energy_leak_raw_output.json
  ```
- **Raw Output Artifact:** `docs/research/2026-12-31_assume3b_energy_leak_raw_output.json`
- **Raw Output SHA-256:** `7295440d02527d2c319c15b37a70fd23ae48df2e1293effa1b524ae3d1091b94`

## 1. Question and One-Line Verdict

**Question:** Across ordinary baryonic matter, photons/light, neutrinos, and dark matter, what constant fractional energy-loss rate $\xi_{\text{needed}}(z_{\max})$ produces $100\%$ of $\Lambda_{\text{obs}}$, what signed share $\Delta\Lambda_{\max}/\Lambda_{\text{obs}}$ is permitted by opened published bounds for each explicitly stated mechanism, and how does Candidate B score on the five fixed criteria?

**Candidate B Verdict (1 line):**
> **Fails at question 3** because neither information nor unimodular gravity fixes the leak rate $\xi$ (or coupling $\alpha$), cutoff redshift $z_{\max}$, or initial constant $\Lambda_{-\infty}$; it is the only candidate that relaxes `L19` kinematically, while predictive completion adds a mechanism, white-noise CSL fails on both sign and size ($\le 3.94\%$ at $z_{\text{hadron}}$, wrong sign), post-decoupling causal-set light allows $\le 0.14\%$ endothermic ($0.27\%$ exothermic magnitude), and dark-matter, neutrino, and early-epoch leaks remain open.

## 2. Independent Numerical Verification & Replication

| Check | Result | Threshold |
|---|---|---|
| Independent Integrator A (Composite Simpson, $N = 8000$) vs Integrator B (Composite 4-pt Gauss-Legendre, $M = 2000$ panels, zero shared code) | Max rel diff `2.773e-11` across all sectors, cutoffs & cosmic times | `< 1.0e-6` (fail-closed at `1.0e-5`) |
| Exact closed-form analytic benchmarks (pure matter-only, radiation-only, de Sitter; 5 cases) | `5/5` passed, max rel err `1.201e-11` | `< 1.0e-10` |
| Planted-signal & zero-leak controls (`ξ = 0`, `+ξ_needed`, `-ξ_needed`) | `0.0`, `+1.0`, `-1.0` (exact to `< 1e-12`) | `< 1.0e-12` |
| Planck 2018 cosmic age check (`arXiv:1807.06209` Table 1: `13.797 +/- 0.023 Gyr`) | `13.7949 Gyr` (`0.09 sigma`) | Consistency check |
| `arXiv:1604.04183` Eq. (10) replication (Planck 2015 preset, baryons, $z_{\text{h}} = 7 \times 10^{11}$) | `4.328e-31 s^-1` (numerical & RD approx) vs quoted `4.3e-31 s^-1` | Order-1 replication |
| `arXiv:1604.04183` Eq. (13) replication (Planck 2015 preset, causal-set $n_\gamma$, $z_{\text{dec}} = 1100$) | `6.427e-19 s^-1` (pure MD approx) / `7.006e-19 s^-1` (full $\Lambda$CDM incl. radiation near $z = 1100$) vs quoted `6e-19 s^-1` | Order-1 replication |

*Development catch logged honestly:* During initial execution of the `sm_gstar_steps=True` sensitivity branch, the fail-closed integrator parity guard caught a `1.689e-4` discretization mismatch caused by integrating straight across piecewise step discontinuities in $g_*(T)$. Splitting the quadrature cleanly at the exact threshold redshifts `(2e9, 4e9, 4e11, 1e14)` restored $C^\infty$ smoothness on every segment and reduced the maximum discrepancy across all runs to `2.773e-11`.

## 3. Four-Sector Required Leak Rate $\xi_{\text{needed}}$ & Cutoff Sensitivity

Baseline cosmology: Planck 2018 `TT,TE,EE+lowE+lensing` (`arXiv:1807.06209`, Table 1 & Table 2: $H_0 = 67.36\,\text{km s}^{-1}\text{Mpc}^{-1}$, $\Omega_b h^2 = 0.02237$, $\Omega_c h^2 = 0.1200$, $\Omega_m = 0.3153$, $\Omega_\Lambda = 0.6847$, $N_{\text{eff}} = 3.046$) and Fixsen 2009 (`arXiv:0911.1955`: $T_0 = 2.72548\,\text{K}$), yielding $\Omega_{b,0} = 0.04930$, $\Omega_{c,0} = 0.26447$, $\Omega_{\gamma,0} = 5.450 \times 10^{-5}$, $\Omega_{\nu,\text{rel},0} = 3.770 \times 10^{-5}$, $\Omega_{r,0} = 9.220 \times 10^{-5}$, and $\Lambda_{\text{obs}} = 1.089 \times 10^{-52}\,\text{m}^{-2}$.

| Sector | Scaling $\rho_i(z)$ | $z_{\text{rec}} = 1100$ ($\text{s}^{-1}$) | $z_{\text{BBN}} = 10^9$ ($\text{s}^{-1}$) | $z_{\text{hadron}} = 7 \times 10^{11}$ ($\text{s}^{-1}$) | $z_{\text{EW}} = 4 \times 10^{14}$ ($\text{s}^{-1}$) | Span ($z_{\text{rec}} / z_{\text{EW}}$) |
|---|---|---:|---:|---:|---:|---:|
| **(1) Ordinary baryons** | $\Omega_{b,0}(1+z)^3$ | `7.621e-22` | `2.911e-28` | `4.159e-31` | `7.278e-34` | `1.05e12 x` |
| **(2) Photons / light** | $\Omega_{\gamma,0}(1+z)^4$ | `1.060e-21` | `5.267e-34` | `1.075e-39` | `3.292e-45` | `3.22e23 x` |
| *(2b) Photons (causal-set $n_\gamma$)* | $\Omega_{\gamma,0}(1+z)^3$ | `6.894e-19` | `2.633e-25` | `3.762e-28` | `6.584e-31` | `1.05e12 x` |
| **(3) Neutrinos** | $\Omega_{\nu,\text{rel},0}(1+z)^4$ | `1.533e-21` | `7.614e-34` | `1.554e-39` | `4.758e-45` | `3.22e23 x` |
| **(4) Dark matter** | $\Omega_{c,0}(1+z)^3$ | `1.421e-22` | `5.427e-29` | `7.753e-32` | `1.357e-34` | `1.05e12 x` |

**Key Sensitivity Findings (`forge-campaign.md` Rule 4):**
- **Cutoff dependence dominates everything:** $\xi_{\text{needed}}$ scales as $z_{\max}^{-1}$ in radiation domination for matter sectors (baryons, dark matter, causal-set $n_\gamma$) and as $z_{\max}^{-2}$ for radiation energy density (photons, neutrinos), moving by **12 to 23 orders of magnitude** across physically motivated cutoffs.
- **Early freezeout:** For $z_{\max} = 10^9$ ($7 \times 10^{11}$), the fraction of $\Delta\Lambda$ generated *after* recombination ($z < 1100$) is only `3.82e-7` (`5.46e-10`) for baryons/dark matter and `4.97e-13` (`1.01e-18`) for photons/neutrinos. Thus early constant-rate leaks freeze into an effectively constant $\Lambda$ well before recombination.
- **Standard-Model $g_*(T)$ steps:** Including entropy-conserving $g_*(T)$ steps ($10.75 \to 50 \to 106.75$) changes $\xi_{\text{needed}}(z_{\text{hadron}})$ by an order-1 factor for baryons/DM (`4.159e-31 -> 3.374e-31 s^-1`, `-18.9%`) and raises photon/neutrino $\xi_{\text{needed}}(z_{\text{hadron}})$ by $\sim 7.9\times$ (`1.075e-39 -> 8.531e-39 s^-1`) because $T_\gamma(z)$ was lower before $e^+e^-$ and QCD entropy release.
- **Other background variations (sub-2%):** Switching to Planck 2018 + BAO (`arXiv:1807.06209` Table 2) shifts $\xi_{\text{needed}}$ by `+1.1%` to `+2.1%`; using exact $z_* = 1089.92$ instead of `1100` shifts $z_{\text{rec}}$ values by `+1.3%` to `+2.2%`; including the Planck-2018 $0.06\,\text{eV}$ massive neutrino shifts neutrino $\xi_{\text{needed}}(z_{\text{rec}})$ by `-0.92%` and by `< 1e-7` at $z_{\max} \ge 10^9$.
- **CSL nucleon mass & systematic uncertainty:** Using atomic mass unit $u$ instead of proton mass $m_p$ shifts the coherent white-CSL share from `3.94%` to `4.00%`; moving to the $+1\sigma_{\text{sys}}$ Majorana edge (`0.509 s^-1 m^-2`) shifts it to `4.06%`.

## 4. Mechanism-Specific Published Limits & Allowed Share of $\Lambda_{\text{obs}}$

> **Anti-Conflation Warning:** Every row below is marked `model_independent = False`. A limit on one specific mechanism (e.g. white-noise CSL X-rays, discrete $\Delta B = -1$ nucleon decay, or causal-set photon diffusion) does **not** exclude other mechanisms in the same sector.

| Sector | Bound ID & Stated Mechanism | Opened Source(s) | Energy Flow & $\Delta\Lambda$ Sign | Published Bound ($\xi_{\text{lim}}$ or direct share) | Ref. Cutoff | $\xi_{\text{needed}}$ at Ref. Cutoff | Signed Share $\Delta\Lambda_{\max}/\Lambda_{\text{obs}}$ | Mechanism Verdict |
|---|---|---|---|---|---|---|---:|---|
| **Baryons** | `baryons_csl_white_coherent`: White-noise m-p CSL (coherent $^{76}$Ge nuclear X-rays) | `arXiv:2202.01343`, `arXiv:quant-ph/0605072`, `arXiv:1604.04183` | **GAIN** (**WRONG SIGN**, $\Delta\Lambda < 0$) | `1.639e-32 s^-1` (`λ/r_C^2 < 0.494 s^-1 m^-2`, 95% CL; `1.688e-32` at $+1\sigma_{\text{sys}}$) | $z_{\text{hadron}}$ | `4.159e-31 s^-1` | **`-3.94%`** (`-4.06%` $+1\sigma_{\text{sys}}$) | Excluded (wrong sign & `< 4.1%` mag); evaded by colored-noise CSL |
| **Baryons** | `baryons_csl_white_electrons`: White-noise m-p CSL (30 quasi-free Ge electrons only) | `arXiv:2202.01343`, `arXiv:quant-ph/0605072`, `arXiv:1604.04183` | **GAIN** (**WRONG SIGN**, $\Delta\Lambda < 0$) | `5.772e-31 s^-1` (`λ/r_C^2 < 17.4 s^-1 m^-2`, 95% CL) | $z_{\text{hadron}}$ | `4.159e-31 s^-1` | **`-138.8%`** | Excluded (wrong sign; shows nuclear coherence drives the `3.9%` cap) |
| **Baryons** | `baryons_snoplus_invisible_nucleon`: Discrete $\Delta B = -1$ invisible nucleon disappearance in $^{16}$O | `arXiv:1812.05552` | LOSS (right sign) | `1.268e-37 s^-1` ($\tau_{n\to\text{inv}} > 2.5 \times 10^{29}\,\text{y}$, 90% cred.) | $z_{\text{hadron}}$ | `4.159e-31 s^-1` | **`+3.05e-5%`** | Excluded strictly for $\Delta B = -1$ disappearance (not smooth energy loss) |
| **Baryons** | `baryons_unimodular_late_step`: Late-time unimodular matter-to-$\Lambda$ step ($a^* > 0.4$) | `arXiv:2211.07424`, `arXiv:1807.06209` | LOSS (right sign) | Direct $\Delta\rho_\Lambda h^2/\rho_{\text{crit}} < 0.0090$ (95% CL) | $a^* > 0.4$ | — | **`+2.90%`** | Excluded for late-time ($z \lesssim 1.5$) jumps; leaves early $z \gg 1100$ open |
| **Photons** | `photons_causal_set_endothermic`: Causal-set photon drift ($k_2 < 0$, $J \propto n_\gamma \propto (1+z)^3$) | `arXiv:0810.5591`, `arXiv:1604.04183`, `arXiv:0911.1955` | LOSS (right sign) | `9.838e-22 s^-1` ($k_2 > -10^{-43}\,\text{W}$, 50 ppm CMB) | $z_{\text{rec}}$ | `6.894e-19 s^-1` | **`+0.143%`** | Excluded for post-decoupling $n_\gamma$ scaling (note: `> 100%` if extended to $z_{\text{BBN}}$) |
| **Photons** | `photons_causal_set_exothermic_mag`: Causal-set photon diffusion ($3k_1 + k_2 > 0$, $J \propto n_\gamma$) | `arXiv:0810.5591`, `arXiv:1604.04183`, `arXiv:0911.1955` | **GAIN** (**WRONG SIGN**, $\Delta\Lambda < 0$) | `1.869e-21 s^-1` ($3k_1 + k_2 < 1.9 \times 10^{-43}\,\text{W}$) | $z_{\text{rec}}$ | `6.894e-19 s^-1` | **`-0.271%`** | Excluded (wrong sign & `< 0.3%` mag; matches `arXiv:1604.04183`) |
| **Photons** | `photons_firas_post_rec_rms`: Post-recombination non-blackbody fractional loss ($\rho_\gamma \propto (1+z)^4$) | `arXiv:astro-ph/9605054`, `arXiv:1807.06209` | LOSS (right sign) | `1.149e-22 s^-1` (50 ppm RMS over $t_0 - t_{\text{rec}}$) | $z_{\text{rec}}$ | `1.060e-21 s^-1` | **`+10.8%`** (`2.2e11 x` at $z_{\text{BBN}}$) | Partial cap (`10.8%`) from $z_{\text{rec}}$; **OPEN** if started at $z_{\text{BBN}}$ or $z_{\text{hadron}}$ |
| **Photons** | `photons_firas_y_distortion`: Non-thermal loss in Compton-$y$ era ($z \in [z_*, 5.3 \times 10^4]$) | `arXiv:astro-ph/9605054`, `arXiv:1304.6120`, `arXiv:1807.06209` | LOSS (right sign) | `5.126e-18 s^-1` ($|y| < 1.5 \times 10^{-5}$, 95% CL) | $z_{\text{rec}}$ | `1.060e-21 s^-1` | **`+4.83e3 x`** (`9.7e15 x` at $z_{\text{BBN}}$) | **OPEN** (far weaker than $\xi_{\text{needed}}$ at all cutoffs) |
| **Photons** | `photons_firas_mu_distortion`: Non-thermal loss in $\mu$-era ($z \in [5.3 \times 10^4, 2 \times 10^6]$) | `arXiv:astro-ph/9605054`, `arXiv:1304.6120` | LOSS (right sign) | `7.731e-15 s^-1` ($|\mu| < 9 \times 10^{-5}$, 95% CL) | $z_{\text{BBN}}$ | `5.267e-34 s^-1` | **`+1.47e19 x`** | **OPEN** (thermalization erases $z > 2 \times 10^6$ distortions) |
| **Neutrinos** | `neutrinos_planck_neff_disappearance`: Comoving energy loss $z_{\text{BBN}} \to z_*$ via Planck+BAO $N_{\text{eff}}$ | `arXiv:1807.06209` | LOSS (right sign) | `1.082e-14 s^-1` ($N_{\text{eff}} = 2.99^{+0.34}_{-0.33}$ 95% CL vs 3.046) | $z_{\text{rec}}$ | `1.533e-21 s^-1` | **`+7.06e6 x`** (`1.4e19 x` at $z_{\text{BBN}}$) | **OPEN** (permits $100\%$ of $\Lambda_{\text{obs}}$ by $> 6$ orders of magnitude) |
| **Neutrinos** | `neutrinos_invisible_decay_cmb`: Invisible decay $\nu_H \to \nu_l + \phi$ (CMB anisotropic stress, $50\,\text{meV}$) | `arXiv:2011.01502`, `arXiv:2112.13862`, `arXiv:2203.09075` | LOSS (to DR, not $\Lambda$) | `2.50e-6 s^-1` ($\tau_0 \ge 4 \times 10^5\,\text{s}$; weakened up to $10^5\times$ for $m_{\nu l} > 0$) | $z_{\text{rec}}$ | `1.533e-21 s^-1` | **`+1.63e15 x`** | **OPEN** (and transfers to dark radiation, not $\Lambda$) |
| **Dark Matter** | `dm_dcdm_eftofboss_lifetime`: Constant-rate DM decay proxy (DCDM $\to$ DR, Planck+Pantheon+EFTofBOSS) | `arXiv:2203.07440` | LOSS (right sign proxy) | `1.270e-19 s^-1` ($\tau / f_{\text{dcdm}} > 249.6\,\text{Gyr}$, 95% CL) | $z_{\text{rec}}$ | `1.421e-22 s^-1` | **`+893.6 x`** (`2.3e9 x` at $z_{\text{BBN}}$; `1.6e12 x` at $z_{\text{hadron}}$) | **OPEN** (permits $100\%$ of $\Lambda_{\text{obs}}$ at all cutoffs $z_{\max} \ge 1100$) |
| **Dark Matter** | `dm_ivs0_constant_rate`: Direct constant-rate DM–vacuum exchange $Q = \Gamma \rho_c$ (IVS0, Planck+BAO) | `arXiv:2104.04505` | **GAIN** ($\Gamma < 0$ prior; $O(H_0)$ $\Gamma > 0$ drives $\rho_\Lambda < 0$ in past) | `1.877e-19 s^-1` ($|\Gamma / H_0| < 0.086$, 95% CL) | $z_{\text{rec}}$ | `1.421e-22 s^-1` | **`-1321 x`** (magnitude) | $O(H_0)$ $\Gamma > 0$ unphysical without cutoff; tiny $\xi_{\text{needed}} \ll H_0$ with $\rho_\Lambda(z_{\max}) = 0$ stays **OPEN** |
| **Dark Matter** | `dm_ide_hubble_vacuum`: Hubble-proportional IDE $Q = \xi \mathcal{H} \rho_x$ (DM $\to$ DE, P18+BAO+SN) | `arXiv:2404.02110`, `arXiv:1908.04281` | LOSS (right sign) | `6.952e-19 s^-1` present-day equiv. ($\xi > -0.123$ at 95% CL; `1908.04281`: $-0.22^{+0.21}_{-0.05}$ 68% CL) | $z_{\text{rec}}$ | `1.421e-22 s^-1` | **`+4893 x`** (present-rate ratio) | **OPEN** (late-time DM $\to$ DE exchange remains viable at $O(10\%)$ coupling) |
| **Dark Matter** | `dm_unimodular_late_step`: Late-time unimodular matter-to-$\Lambda$ step ($a^* > 0.4$) | `arXiv:2211.07424`, `arXiv:1807.06209` | LOSS (right sign) | Direct $\Delta\rho_\Lambda h^2/\rho_{\text{crit}} < 0.0090$ (95% CL) | $a^* > 0.4$ | — | **`+2.90%`** | Excluded for late-time ($z \lesssim 1.5$) jumps; early $z_{\max} \ge 1100$ remains **OPEN** |

*Non-constant-$\xi$ baryon reference (`arXiv:1711.05183`):* Perez & Sudarsky propose curvature-modulated Planckian spin friction ($\dot\rho \propto \alpha R^2 T / m_p^2$), which is strongly redshift-dependent rather than constant $\xi$. It activates at the electroweak transition ($T_{\text{EW}} \approx 100\,\text{GeV}$), giving $\Lambda \approx 4\alpha \Lambda_{\text{obs}}$ (requiring $\Lambda_0 = 0$ and free coupling $\alpha > 0$) while suppressing present-day local effects by $\mathbf{R}_{\text{lead}} / \mathbf{R}_{\text{EW}} \sim 10^{-24}$ ($\dot\rho \approx -\alpha (\rho/\rho_{\text{water}})^2 \times 10^{-70}\,\text{g cm}^{-3}\text{s}^{-1}$).

## 5. Five-Question Verdict on Candidate B

Independent verification of Claude's 31 December note (confirmed on the primary Q3 failure, baryon rate `4.16e-31 s^-1`, white-CSL wrong sign & `3.94%` cap, and causal-set light `0.14%` endothermic / `0.27%` exothermic cap; sharpened with full Planck 2018 integrals, neutrino & dark-matter bounds, and the Q1 kinematic-vs-predictive distinction):

| Question | Answer | Assessment |
|---|---|---|
| **1. Follows?** | **No (for predictive completion); unique kinematic relaxation** | Replacing `L19` ($\nabla\cdot T = 0$) with unimodular/trace-free gravity (`variable_lambda_iff_clausius_and_flux`) *removes* `L19` rather than adding a force, but by itself yields an undetermined $\Lambda(t)$. Making a physical prediction adds $>1$ non-information assumptions: integrability $dJ = 0$, a dynamical leak mechanism (collapse noise, diffusion, friction force, or IDE coupling), a cutoff $z_{\max}$, and $\Lambda_{-\infty} = 0$. |
| **2. Differs?** | **Yes (formally)** | `VariableLambdaSolutions != NonlinearGRSolutions` whenever $J \neq 0$. Caveat: constant-$\xi$ leaks starting at $z_{\max} \ge 10^9$ freeze to constant $\Lambda$ before recombination (`< 4e-7` post-recombination change), mimicking constant-$\Lambda$ GR at late times. |
| **3. Has a number?** | **No (PRIMARY FAILURE)** | Neither information nor unimodular gravity fixes $\xi$, $z_{\max}$, or $\Lambda_{-\infty}$. Varying $z_{\max} \in [1100, 4 \times 10^{14}]$ shifts $\xi_{\text{needed}}$ by `1.05e12 x` (baryons/DM) and `3.22e23 x` (photons/neutrinos); `arXiv:1711.05183` still carries a free dimensionless coupling $\alpha$ and assumes $\Lambda_0 = 0$. |
| **4. Can fail?** | **Mechanism-dependent Yes** | Radiative, spectral-distortion, and late-time expansion mechanisms are directly tested (`arXiv:2202.01343`, `arXiv:astro-ph/9605054`, `arXiv:2211.07424`, `arXiv:2104.04505`, `arXiv:2404.02110`). Early-freezeout dark or electroweak-curvature leaks lie many orders of magnitude below current experiments. |
| **5. Has not failed?** | **Split by mechanism** | White-noise m-p CSL (`arXiv:2202.01343`) fails on both sign and size (`-3.94%`); post-decoupling causal-set light (`arXiv:0810.5591`) allows `<= 0.143%` endothermic (`0.271%` mag); late-time unimodular jumps (`arXiv:2211.07424`) allow `<= 2.90%`. Constant-rate dark-matter leaks, neutrino leaks, early-epoch photon leaks, colored-noise collapse, and `arXiv:1711.05183` remain unexcluded. |

## 6. Fail-Closed Guards & Add-Only Planted Faults (`guards/guard_mutation.py`)

Eight new add-only `GuardMutant` entries were appended to `guards/guard_mutation.py` (zero existing lines modified):
1. `assume3b_h0_positivity_guard_disabled`
2. `assume3b_cutoff_redshift_guard_disabled`
3. `assume3b_integrator_parity_guard_disabled`
4. `assume3b_citation_provenance_guard_disabled`
5. `assume3b_model_independence_guard_disabled`
6. `assume3b_sign_conflation_gain_guard_disabled`
7. `assume3b_sign_conflation_loss_guard_disabled`
8. `assume3b_free_constant_verdict_guard_disabled`

## 7. What Was Not Run & What This Receipt Does Not Show

- **Not proved by a formal kernel:** All numerical rates, integrals, and ratios carry `kernel_authority == 0` (`computed_not_proved`). Only the underlying differential equivalence `variable_lambda_iff_clausius_and_flux` is kernel-checked in `PhysProof`.
- **No model-independent exclusion:** Every bound in Section 4 applies strictly to its stated physical mechanism and epoch.
- **No custom Boltzmann MCMC re-fit:** Cosmological bounds on late-time unimodular diffusion and dark-sector exchange are taken directly from opened published MCMC analyses (`arXiv:2211.07424`, `arXiv:2104.04505`, `arXiv:2203.07440`, `arXiv:2404.02110`, `arXiv:1908.04281`) rather than re-running full CMB perturbation chains.

## 8. Mandatory Verification Gate Tails

*(Recorded directly from gate execution on the worktree.)*
- **Gate 1 (`python3 tools/run_tests.py --workers 4` + focused suite):**
  - Own lane test file (`python3 -m unittest tests.test_assume3b_energy_leak_table -v`): `Ran 12 tests in 9.080s — OK`
  - Full suite (`python3 tools/run_tests.py --workers 4`): `1408 tests in 127 files, 2 files failed ['test_conjecture_falsifier_wave2.py', 'test_conjecture_falsifier.py']` — **zero functional failures**; both unrelated pre-existing failures were transient wall-clock breaches of `conjecture_falsifier.py`'s `500.0 ms` `kernel.wasm` 1T timer (`514.76 ms` and `651.13 ms`) caused by concurrent host CPU load (`load average ~16–24` from sibling Round 7 Lean builds). Note that `test_conjecture_falsifier_wave2.py` passed (`15/15`) in the first `run_tests.py` pass and `test_falsifier_sim_hook.py` passed (`4/4`) in the `--workers 4` pass; no test or timeout limit was altered.
- **Gate 2 (`python3 -m guards.guard_mutation --repo . --workers 4`):**
  - `GUARD MUTATION SUMMARY: 547/547 killed (survived=0, errors=0, elapsed=394106 ms)` (all `539` existing + `8` new ASSUME-3b mutants killed).
- **Gate 3 (`python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`):**
  - `G0-SPDX AUDIT PASSED (pyproject=OK(deps=[]), source=264py).`
