# ASSUME-3b Pre-Registration Plan — Energy Non-Conservation Leaking into Λ: Four-Sector Budget & Published-Limit Table

- **Lane:** `ASSUME-3b` (`physproof-forge`, branch `gemini/r7-assume-3b`, feeding `ASSUME-6`)
- **Date Pre-Registered:** `2026-12-31` (committed and pushed before writing or running `campaigns/assume3b_energy_leak_table.py`)
- **Epistemic Boundary:** `kernel_authority == 0` (`computed_not_proved`). All cosmological integrals, unit conversions, and bound ratios are pure-stdlib Python computations outside the formal Lean 4 / `nanoda_lib` TCB. They complement the formal theorem `variable_lambda_iff_clausius_and_flux` in `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` (and Lane `ASSUME-3a`) without claiming kernel proof of any empirical parameter.

## 1. Question and Decision Criteria

**Central Question:** For Candidate B (replacing exact local stress-energy conservation `L19` with unimodular/trace-free gravity plus an integrable energy-nonconservation current leaking into $\Lambda$), what constant fractional energy-loss rate $\xi_{i,\text{needed}}(z_{\max})$ in each of the four cosmological sectors — **(1) ordinary baryonic matter**, **(2) photons / light**, **(3) neutrinos**, and **(4) dark matter** — produces $100\%$ of $\Lambda_{\text{obs}}$, what fraction $\Delta\Lambda_{\max}/\Lambda_{\text{obs}}$ (with exact sign) is permitted by opened published bounds for each explicitly stated mechanism, and what is Candidate B's verdict under the five fixed criteria?

**Pre-Registered Sector Outcomes (per stated mechanism, never claimed model-independent):**
- **Excluded on sign:** A mechanism produces energy gain in matter/radiation ($\xi_{\text{signed}} < 0$, e.g. white-noise CSL spontaneous heating), driving $\Delta\Lambda < 0$ opposite to $\Lambda_{\text{obs}} > 0$.
- **Excluded on amplitude (mechanism-specific):** A right-sign ($\xi_{\text{signed}} > 0$) stated mechanism has $\Delta\Lambda_{\max} / \Lambda_{\text{obs}} < 0.10$ ($< 10\%$ of $\Lambda_{\text{obs}}$) at its stated cutoff redshift $z_{\max}$.
- **Tightly constrained / partial:** $0.10 \le \Delta\Lambda_{\max} / \Lambda_{\text{obs}} < 1.0$.
- **Open (not excluded):** $\Delta\Lambda_{\max} / \Lambda_{\text{obs}} \ge 1.0$ (the stated bound permits $100\%$ of $\Lambda_{\text{obs}}$ at the stated $z_{\max}$).

**Pre-Registered Five-Question Verdict Criteria (fixed from Round 7 plan):**
1. **Follows:** Does the predictive effect follow from map links plus at most **one** added information-theoretic assumption (listing every addition: relaxing `L19`, integrability $dJ = 0$, specific microphysical leak mechanism, start epoch $z_{\max}$, and initial condition $\Lambda_{-\infty} = 0$)? If specifying a predictive mechanism requires $> 1$ added assumption or a non-information dynamical force/noise law, note the split between kinematic relaxation (removing `L19`) and predictive completion ($> 1$ added assumptions).
2. **Differs:** Does $\Lambda(t) \neq \text{const}$ strictly differ from constant-$\Lambda$ GR (formally and observationally)?
3. **Has a number:** Is $\xi$ (or $\Lambda$) fixed without a free constant or free cutoff $z_{\max}$? **Quantitative fail threshold:** if $\xi_{i,\text{needed}}(z_{\max})$ varies by more than $1$ order of magnitude across physically motivated cutoffs ($z_{\text{rec}}$, $z_{\text{BBN}}$, $z_{\text{h}}$) and no opened mechanism fixes the dimensionless coupling without a free parameter, Candidate B **fails at Question 3**.
4. **Can fail:** Do existing or funded experiments/surveys reach the required rate? (Distinguish mechanisms tested by lab/CMB/late-time surveys from early-freezeout mechanisms far below current sensitivity.)
5. **Has not failed:** Check mechanism-by-mechanism across all four sectors without conflating a single-mechanism exclusion with a model-independent exclusion.

## 2. Exact Mathematical Definitions & Sign Convention

In a spatially flat FLRW universe $ds^2 = -c^2 dt^2 + a(t)^2 d\vec{x}^2$ under unimodular / trace-free gravity (`arXiv:1604.04183` Eq. (7); matching `variable_lambda_iff_clausius_and_flux`), the effective cosmological constant evolves as
$$\Lambda^{\text{eff}}(t) = \Lambda_{-\infty} + \frac{8\pi G}{c^4} \int_{t_{\text{start}}}^{t} J, \qquad J_\mu \equiv \nabla^\nu T_{\nu\mu}.$$

For a single sector $i$ obeying the modified continuity equation
$$\dot{\rho}_i + 3 H \left(\rho_i + \frac{P_i}{c^2}\right) = -\xi_i \rho_i,$$
we fix the sign convention uniformly across all sectors:
- **$\xi_i > 0$ (`energy_flow = "loss"`):** Sector $i$ **loses** energy ($J_t = +\xi_i \rho_i > 0$), so $\Lambda^{\text{eff}}$ **increases** ($\Delta\Lambda_i > 0$, $\Delta\rho_{\Lambda,i} > 0$).
- **$\xi_i < 0$ (`energy_flow = "gain"`):** Sector $i$ **gains** energy / heats up ($J_t = \xi_i \rho_i < 0$), so $\Lambda^{\text{eff}}$ **decreases** ($\Delta\Lambda_i < 0$, $\Delta\rho_{\Lambda,i} < 0$).

For constant $\xi_i$ acting from start redshift $z_{\max}$ to $z = 0$ (assuming $\Delta\rho_i / \rho_i \ll 1$ backreaction, verified explicitly in every sector):
$$\Delta \rho_{\Lambda,i} = \int_{0}^{z_{\max}} \xi_i \rho_i(z) \left|\frac{dt}{dz}\right| dz = \frac{\xi_i \rho_{\text{crit},0}}{H_0} I_i(z_{\max}), \qquad I_i(z_{\max}) \equiv \int_{0}^{z_{\max}} \frac{\Omega_i(z)}{(1+z) E(z)}\,dz,$$
where $\left|\frac{dt}{dz}\right| = \frac{1}{(1+z) H(z)}$, $H(z) = H_0 E(z)$, and
$$E(z) = \sqrt{\Omega_{r}(z) + (\Omega_{b,0} + \Omega_{c,0})(1+z)^3 + \Omega_{\nu,\text{eff}}(z) + \Omega_\Lambda}$$
in the baseline flat $\Lambda$CDM background (specifically, with baseline constant late-time $g_*$, $E(z) = \sqrt{\Omega_{r,0}(1+z)^4 + \Omega_{m,0}(1+z)^3 + \Omega_\Lambda}$ with $\Omega_{\gamma,0}$ and $\Omega_{\nu,\text{rel},0}$ separated cleanly, plus sensitivity runs for the Planck-2018 $0.06\,\text{eV}$ massive neutrino transition and piecewise Standard-Model $g_*(T)$).

The constant fractional loss rate needed to produce $100\%$ of $\Lambda_{\text{obs}}$ ($\Delta\rho_{\Lambda,i} = \Omega_\Lambda \rho_{\text{crit},0}$) is:
$$\xi_{i,\text{needed}}(z_{\max}) = \frac{\Omega_\Lambda H_0}{I_i(z_{\max})}.$$

**Special Scaling Case (Causal-Set Photon Diffusion, `arXiv:0810.5591` & `arXiv:1604.04183` Eq. (12)–(13)):**
Because massless phase-space diffusion enters proportionally to photon **number density** $n_\gamma(z) = n_{\gamma,0}(1+z)^3$ rather than energy density $\rho_\gamma(z) = \rho_{\gamma,0}(1+z)^4$, we compute BOTH:
1. The canonical constant-fractional-energy-loss integral $I_\gamma(z_{\max})$ using $\Omega_{\gamma,0}(1+z)^4$, AND
2. The causal-set number-density integral $I_{\gamma,n}(z_{\max}) \equiv \int_0^{z_{\max}} \frac{\Omega_{\gamma,0}(1+z)^3}{(1+z) E(z)}\,dz$, matching `arXiv:1604.04183` Eq. (12)–(13) with $\xi_{\text{CS}} = -(3k_1 + k_2) / \langle E_\gamma \rangle_0$ (written in our loss-positive sign convention so endothermic $k_2 < 0 \implies \xi > 0$).

## 3. Fixed Cosmological Inputs & Physical Constants (Opened Primary Sources)

All inputs are taken strictly from opened primary papers:

| Quantity | Baseline Value | Opened Primary Source |
|---|---|---|
| $H_0$ | $67.36 \pm 0.54\,\text{km s}^{-1}\text{Mpc}^{-1}$ ($h = 0.6736$) | Planck 2018 VI (`arXiv:1807.06209`, Table 1 & Table 2, `TT,TE,EE+lowE+lensing`) |
| $\Omega_b h^2$ | $0.02237 \pm 0.00015$ | `arXiv:1807.06209`, Table 1 & Table 2 |
| $\Omega_c h^2$ | $0.1200 \pm 0.0012$ | `arXiv:1807.06209`, Table 1 & Table 2 |
| $\Omega_m$ | $0.3153 \pm 0.0073$ (incl. $1 \times 0.06\,\text{eV}$ $\nu$) | `arXiv:1807.06209`, Table 1 & Table 2 |
| $\Omega_\Lambda$ | $0.6847 \pm 0.0073$ | `arXiv:1807.06209`, Table 2 |
| $N_{\text{eff}}$ (SM) | $3.046$ (measured $2.99^{+0.34}_{-0.33}$, 95% CL +BAO) | `arXiv:1807.06209`, Abstract & Table 4 |
| $z_*$ (recombination) | $1089.92 \pm 0.25$ (nominal cutoff $1100$ also run) | `arXiv:1807.06209`, Table 2 |
| Age $t_0$ | $13.797 \pm 0.023\,\text{Gyr}$ | `arXiv:1807.06209`, Table 1 & Table 2 |
| $T_0$ (CMB) | $2.72548 \pm 0.00057\,\text{K}$ | Fixsen 2009 (`arXiv:0911.1955`, Abstract) |

Exact SI / CODATA 2018 constants: $c = 299\,792\,458\,\text{m s}^{-1}$, $\hbar = 1.054\,571\,817 \times 10^{-34}\,\text{J s}$, $k_B = 1.380\,649 \times 10^{-23}\,\text{J K}^{-1}$, $G = 6.674\,30 \times 10^{-11}\,\text{m}^3\text{kg}^{-1}\text{s}^{-2}$, $m_N = 1.672\,621\,923\,69 \times 10^{-27}\,\text{kg}$ (proton rest mass; sensitivity against atomic mass unit $u = 1.660\,539\,066\,60 \times 10^{-27}\,\text{kg}$ also logged), $1\,\text{Mpc} = 3.085\,677\,581\,491\,367\,3 \times 10^{22}\,\text{m}$, $1\,\text{Julian yr} = 31\,557\,600\,\text{s}$.

From $T_0$ and $H_0$, we derive $\rho_{\text{crit},0} = \frac{3 H_0^2}{8\pi G}$, $\rho_{\gamma,0} = \frac{\pi^2 (k_B T_0)^4}{15 \hbar^3 c^5}$, $\Omega_{\gamma,0} = \rho_{\gamma,0} / \rho_{\text{crit},0}$, $\Omega_{\nu,\text{rel},0} = N_{\text{eff}} \frac{7}{8} (4/11)^{4/3} \Omega_{\gamma,0}$, and $\Omega_{r,0} = \Omega_{\gamma,0} + \Omega_{\nu,\text{rel},0}$.

**Replication Cross-Check (`arXiv:1604.04183`):** We additionally run the exact Planck-2015 parameter tuple recorded in the comments of `arXiv:1604.04183` ($H_0 = 67.8\,\text{km s}^{-1}\text{Mpc}^{-1}$, $\Omega_b = 0.048$, $\Omega_m = 0.31$, $\Omega_\Lambda = 0.69$, $\Omega_\gamma = 5.4 \times 10^{-5}$, $\Omega_r = 9.2 \times 10^{-5}$) to verify direct reproduction of `arXiv:1604.04183` Eq. (10) ($\approx 4.3 \times 10^{-31}\,\text{s}^{-1}$) and Eq. (13) ($\approx 6 \times 10^{-19}\,\text{s}^{-1}$).

## 4. Pre-Registered Cutoffs & Free-Choice Sensitivity Matrix

1. **Start-redshift cutoffs $z_{\max}$:**
   - `z_rec = 1100.0` (recombination / photon decoupling, matching `arXiv:1604.04183` Eq. (13); exact Planck `z_* = 1089.92` checked as a sensitivity variant)
   - `z_bbn = 1.0e9` (Big Bang nucleosynthesis, post-neutrino decoupling)
   - `z_hadron = 7.0e11` (QCD hadronization, $T_{\text{QCD}} \approx 2 \times 10^{12}\,\text{K}$, matching `arXiv:1604.04183` Eq. (10))
   - `z_ew = 4.0e14` (electroweak transition scale $T_{\text{EW}} \approx 100\,\text{GeV}$ from `arXiv:1711.05183`, illustrating extreme early-cutoff sensitivity)
2. **Background $g_*(T)$ sensitivity:**
   - `const_gstar`: constant late-time $\Omega_{r,0}$ (exact convention of `arXiv:1604.04183` footnote 4)
   - `sm_gstar_steps`: Standard-Model relativistic degrees-of-freedom enhancement above $e^+e^-$ annihilation ($z > 2 \times 10^9$: $g_* = 10.75, g_{*S} = 10.75$) and $\mu^\pm/\pi$ / QCD crossover ($z > 4 \times 10^{11}$: $g_* = 50.0, g_{*S} = 50.0$; $z > 10^{14}$: $g_* = 106.75, g_{*S} = 106.75$), scaling $\Omega_r(z)$ by $(g_*(z)/g_{*,0})(g_{*S,0}/g_{*S}(z))^{4/3}$ with $g_{*,0} = 3.3626$ and $g_{*S,0} = 3.9091$.
3. **Neutrino mass-transition sensitivity:** pure relativistic 3-species $\Omega_{\nu,\text{rel},0}(1+z)^4$ vs Planck-2018 2-massless + 1-massive ($0.06\,\text{eV}$) exact thermal interpolation $\sqrt{m_\nu^2 + (3.1514 k_B T_\nu(z))^2}$.
4. **Cosmological dataset sensitivity:** Planck 2018 `TT,TE,EE+lowE+lensing` (baseline) vs `TT,TE,EE+lowE+lensing+BAO` ($H_0 = 67.66$, $\Omega_b h^2 = 0.02242$, $\Omega_c h^2 = 0.11933$, $\Omega_\Lambda = 0.6889$).
5. **Quadrature grid sensitivity:** $N \in \{1000, 4000, 8000, 16000\}$ intervals in $u = \ln(1+z)$.

## 5. Pre-Registered Four-Sector Mechanism Table (Strictly Opened Sources)

Every experimental/observational bound is tagged with `model_independent = False` and its exact physical mechanism:

1. **Ordinary Baryonic Matter:**
   - `baryons_csl_white_coherent`: White-noise mass-proportional CSL coherent nuclear X-ray bound from Majorana Demonstrator (`arXiv:2202.01343`: $\lambda/r_C^2 < (4.94 \pm 0.15) \times 10^{-1}\,\text{s}^{-1}\text{m}^{-2}$, 95% CL; central $0.494$ and conservative upper systematic $0.509\,\text{s}^{-1}\text{m}^{-2}$), converted via Adler (`arXiv:quant-ph/0605072` Eq. (12); confirmed in `arXiv:1204.4325` and `arXiv:1601.03672`): $\xi_{\text{CSL}} = -\frac{3\hbar^2}{4 m_N^2 c^2}(\lambda/r_C^2) < 0$ (**energy gain / wrong sign**). Explicitly does not apply to colored-noise CSL with cutoff $\Omega \ll 10^{19}\,\text{Hz}$.
   - `baryons_csl_white_electrons`: White-noise mass-proportional CSL quasi-free electron-only bound from Majorana Demonstrator (`arXiv:2202.01343`: $\lambda/r_C^2 < (17.4 \pm 0.5)\,\text{s}^{-1}\text{m}^{-2}$, 95% CL) — **energy gain / wrong sign**.
   - `baryons_snoplus_invisible_nucleon`: Discrete $\Delta B = -1$ invisible nucleon disappearance from SNO+ (`arXiv:1812.05552`: $\tau(n\to\text{inv}) > 2.5 \times 10^{29}\,\text{y}$, $\tau(p\to\text{inv}) > 3.6 \times 10^{29}\,\text{y}$, 90% credibility) — **energy loss / right sign**, applies strictly to discrete baryon-number-violating nucleon disappearance, not continuous energy non-conservation.
   - `baryons_unimodular_late_step`: Late-time unimodular matter-to-$\Lambda$ step transition at $a^* > 0.4$ (`arXiv:2211.07424` Table 1, Planck+lensing+BAO+Pantheon+CC: $\Delta\rho_\Lambda h^2/\rho_{\text{crit}} = 0.0010 \pm 0.0040$, 68% CL).
   - Non-constant-$z$ note: Electroweak spin-curvature Planckian friction (`arXiv:1711.05183`, $\Lambda \approx 4\alpha\Lambda_{\text{obs}}$, $\dot\rho \propto R^2 T$, local ratio $\mathbf{R}_{\text{lead}}/\mathbf{R}_{\text{EW}} \sim 10^{-24}$) is tracked separately because its effective $\xi(z)$ is strongly time-dependent and has a free coupling $\alpha$.

2. **Photons / Light:**
   - `photons_causal_set_endothermic`: Causal-set massless phase-space drift/diffusion from CMB blackbody spectrum (`arXiv:0810.5591` $k_1 < 3 \times 10^{-44}\,\text{W}$, $-1\times 10^{-43} < k_2 < 1\times 10^{-43}\,\text{W}$ and `arXiv:1604.04183` Eq. (12)–(13)), scaling as $n_\gamma \propto (1+z)^3$ from $z_{\text{dec}} = 1100$: endothermic (right-sign) upper limit $\xi_{\text{CS,loss}} = -k_{2,\min} / \langle E_\gamma \rangle_0 \approx 1.0 \times 10^{-21}\,\text{s}^{-1}$ (and exothermic magnitude $(3k_{1,\max} + k_{2,\max}) / \langle E_\gamma \rangle_0 \approx 1.9 \times 10^{-21}\,\text{s}^{-1}$).
   - `photons_firas_y_distortion`: Constant fractional non-thermal photon energy loss during the Compton-$y$ era ($z \in [1089.92, 5.3 \times 10^4]$) from COBE/FIRAS (`arXiv:astro-ph/9605054` $|y| < 1.5 \times 10^{-5}$, 95% CL) and Chluba (`arXiv:1304.6120`, $|y| = \frac{1}{4}|\Delta\rho_\gamma/\rho_\gamma|_y$).
   - `photons_firas_mu_distortion`: Constant fractional non-thermal photon energy loss during the $\mu$-era ($z \in [5.3 \times 10^4, 2.0 \times 10^6]$) from COBE/FIRAS (`arXiv:astro-ph/9605054` $|\mu| < 9 \times 10^{-5}$, 95% CL) and Chluba (`arXiv:1304.6120`, $|\mu| \approx 1.401 |\Delta\rho_\gamma/\rho_\gamma|_\mu$).
   - `photons_firas_post_rec_rms`: Post-recombination non-blackbody fractional photon loss ($z \in [0, 1089.92]$) from COBE/FIRAS 50 ppm RMS blackbody limit (`arXiv:astro-ph/9605054`).

3. **Neutrinos:**
   - `neutrinos_planck_neff_disappearance`: Comoving neutrino radiation-budget disappearance between neutrino decoupling ($z \sim 10^9$) and recombination ($z_* = 1089.92$) bounded by Planck 2018 + BAO $N_{\text{eff}} = 2.99^{+0.34}_{-0.33}$ (95% CL, `arXiv:1807.06209` Table 4 vs SM $3.046$), limiting fractional loss $f_{\text{loss}} < (3.046 - 2.66)/3.046 \approx 0.1267$ over $\Delta t(z_*)$.
   - `neutrinos_invisible_decay_cmb`: Cosmological invisible neutrino decay $\nu_H \to \nu_l + \phi$ (`arXiv:2011.01502`, `arXiv:2112.13862`, `arXiv:2203.09075`), plus astrophysical limits cited in `arXiv:2203.09075` (SN1987A $\tau_0 \gtrsim 1\text{--}10\,\text{s}$, IceCube $\tau_0/m_\nu \gtrsim 2.4 \times 10^3\,\text{s/eV}$). Explicitly labeled as dark-radiation decay channel (not $\Lambda$ transfer), and recorded for magnitude comparison.

4. **Dark Matter (Open Entry — Interacting DE / Vacuum Exchange):**
   - `dm_dcdm_eftofboss_lifetime`: Constant-rate DM decay proxy (DCDM $\to$ DR, `arXiv:2203.07440`, Planck + Pantheon + EFTofBOSS + Ext-BAO: $\tau / f_{\text{dcdm}} > 249.6\,\text{Gyr}$ at 95% CL for $f_{\text{dcdm}} \to 1 \implies \Gamma < 1.27 \times 10^{-19}\,\text{s}^{-1}$).
   - `dm_ivs0_constant_rate`: Direct constant-rate DM–vacuum exchange $Q = \Gamma \rho_c$ (`arXiv:2104.04505` IVS0, Planck 2018 + BAO: $\Gamma/H_0 = -0.034^{+0.034}_{-0.052}$ at 95% CL for $\Gamma < 0$, i.e. $|\Gamma/H_0| < 0.086$; notes $\Gamma > 0$ of order $H_0$ drives $\rho_\Lambda < 0$ in the past without an early cutoff, whereas tiny $\xi_{\text{dm,needed}} \ll H_0$ keeps $\rho_\Lambda \ge 0$).
   - `dm_ide_hubble_vacuum`: Hubble-proportional coupled-vacuum / IDE $Q = \xi \mathcal{H} \rho_x$ (`arXiv:2404.02110` Table 2 P18+BAO+SN quintessence $w_0 > -1$: $\xi = -0.063^{+0.048}_{-0.026}$, 95% CL $\xi > -0.123$ for DM $\to$ DE; `arXiv:1908.04281` Table 1 Planck+BAO: $\xi = -0.22^{+0.21}_{-0.05}$ 68% CL).
   - `dm_unimodular_late_step`: Late-time unimodular diffusion (`arXiv:2211.07424` Table 1, $a^* > 0.4$: $\Delta\rho_\Lambda h^2/\rho_{\text{crit}} = 0.0010 \pm 0.0040$ 68% CL).

## 6. Independent Verification & Fail-Closed Guard Plan

- **Dual Independent Numerical Integrators:**
  - *Integrator A:* Composite Simpson's rule over $u = \ln(1+z) \in [0, \ln(1+z_{\max})]$ with $N = 8000$ even subintervals.
  - *Integrator B (zero shared quadrature code):* Composite 4-point Gauss-Legendre quadrature over $M = 2000$ subintervals in $u = \ln(1+z)$.
  - *Analytic Closed-Form Controls:* Exact matter-only ($\Omega_r = \Omega_\Lambda = 0$) and radiation-only ($\Omega_m = \Omega_\Lambda = 0$) analytic formulas verified against both integrators to relative error $< 10^{-10}$, plus planted-signal / zero-leak control tests (`ξ = 0 -> ΔΛ = 0`, `ξ = ξ_needed -> ΔΛ / Λ_obs = 1.0`, `ξ = -ξ_needed -> ΔΛ / Λ_obs = -1.0`).
  - *Parity Requirement:* Relative discrepancy between Integrator A and Integrator B MUST be $< 10^{-6}$ on every sector and cutoff (fail-closed guard fires if $> 10^{-5}$).
- **Fail-Closed Guards (each with positive + negative unit tests and an add-only `GuardMutant` in `guards/guard_mutation.py`):**
  1. Reject counting energy-gain / heating mechanisms (`energy_flow == "gain"` or $\xi_{\text{signed}} < 0$) as positive $\Delta\Lambda$ share (`sign_conflation`).
  2. Reject marking any mechanism-specific experimental/observational bound as `model_independent = True` (`model_independence_conflation`).
  3. Reject any bound entry missing an opened `arXiv:` identifier or non-empty mechanism description (`citation_provenance`).
  4. Reject numerical integrator disagreement exceeding relative error $10^{-5}$ (`integrator_parity`).
  5. Reject non-positive/non-finite cosmological parameters or cutoffs (`physical_parameters`).
  6. Reject a Candidate B `"passes"` verdict when `xi_needed` varies by $> 10\times$ across pre-registered cutoffs (`free_constant_verdict`).
- **Verification Gates:** `python3 tools/run_tests.py`, `python3 -m guards.guard_mutation --repo . --workers 4`, and `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`.
