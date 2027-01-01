# ASSUME-6 Pre-Registration Plan — Extra-Assumptions Master Table, Independent Recomputations, and Five-Question Criteria

- **Lane:** `ASSUME-6` (`physproof-forge`, branch `gemini/r7-assume-6`)
- **Date Pre-Registered:** `2026-12-31` (committed and pushed to `origin` and `zima` prior to writing or executing `campaigns/extra_assumptions.py`)
- **Epistemic Boundary:** `kernel_authority == 0` (`computed_not_proved`). Every derived quantity, unit conversion, sensitivity check, and master-table verdict in `campaigns/extra_assumptions.py` is a pure Python standard-library computation (`pyproject.toml` `dependencies = []`, `0.00 CU`, local CPU only) outside the formal Lean 4 and `nanoda_lib` trusted computing base. Formal kernel statements live strictly in `PhysProof` and are cited by exact Lean declaration name.
- **Stage Scope:** Stage 1 locks the canonical criteria, core five candidates (`A`–`E`), three closest parameter-free scout candidates (`F1`–`F3`), five dead-or-out-of-reach one-line rows (`D1`–`D5`), and twelve one-line scout drops (`S01`–`S12`), incorporating `ASSUME-2a`, `ASSUME-2b`, `ASSUME-3b`, `SCOUT-1`, and `SCOUT-2`. Subsequent updates from Wave 2–3 lanes (`ASSUME-5` sharpening `alpha > 3/5`, and `ASSUME-7` formalizing the weak-field `alpha_R = 1/3` limit of `higherCurvature_iff_modified_einstein`) will refresh Candidates `D`, `E`, and `C` in Stage 2 under these exact locked rules. (Edited on 1 January 2027: one further task was taken out of this sentence because it is not part of the table. Nothing else in this plan was changed.)

## 1. Central Question and Locked Five-Question Criteria

**Central Question:** Given that the unmodified map chain yields the exact same solution set as classical general relativity with a constant cosmological term (`PhysProof.ChainObservationalEquivalence.nonlinear_chain_solutions_eq_gr_solutions`), does any candidate extra assumption about information — across core candidates `A`–`E`, up to three scout candidates `F1`–`F3`, and five dead-or-out-of-reach reference rows `D1`–`D5` — pass all five fixed criteria?

Every candidate in the master table is graded against the **identical five questions**, fixed before running any code:

| ID | Question | Pass Criterion (`True`) | Fail Criterion (`False`) |
|---|---|---|---|
| **Q1** | **Follows** | The modified equation or observable follows from map links plus **at most one** added assumption about information (not an added force). Every added step along the way is listed explicitly. | Requires `> 1` added assumption (`len(extra_assumptions) > 1`) or adds a dynamical force / multi-step effective field theory ansatz beyond a single information postulate. |
| **Q2** | **Differs** | Contradicts standard quantum mechanics or classical general relativity with constant $\Lambda$ on at least one physical observable (not merely an interpretation or a rescaling of $G$). | Reproduces GR with constant $\Lambda$ (including via an unobservable constant rescaling of $G$) and unitary QM on all observables. |
| **Q3** | **Has a number** | The magnitude of the deviation follows with zero unfixed free constants (`has_free_constant == False`), or with a constant fixed independently by another measurement. | Leaves an unfixed free coupling, exponent, length scale, start-redshift cutoff, or two-sided model-dependent window (`has_free_constant == True`). |
| **Q4** | **Can fail** | An existing or funded experiment reaches the predicted magnitude (ratio of predicted signal to sensitivity $\ge 1$, or existing bound already overlaps the benchmark). | Required sensitivity lies beyond all existing and funded experiments (e.g., $\ge 10^4\times$ beyond demonstrated cryogenic torsion-balance $Q$, unreachable $\Delta E \sim 10^{10}\,\text{eV}$ coherent superpositions, or $\sim 10^{-77}$ area ratios). |
| **Q5** | **Has not failed** | No opened published measurement excludes the candidate (or its stated rigid benchmark) with an explicit numeric measured bound. | An opened published measurement excludes the candidate or rigid benchmark with an explicit numeric bound (`exclusion_status == "excluded"` requires a finite numeric measured bound and unit). |

**Locked Verdict Grammar:**
- `"passes"` if and only if `q1 and q2 and q3 and q4 and q5` and `len(extra_assumptions) <= 1` and `not has_free_constant`.
- Otherwise strictly `"fails at question N because ..."` where `N` is an integer in `{1, 2, 3, 4, 5}` with `q_N == False` (choosing the earliest failing question, while recording any further failing questions and caveats in full). Prior authors are credited neutrally whenever a proposal was published earlier.

## 2. Locked Physical Constants (SI / CODATA 2018 & Opened Cosmology Inputs)

| Symbol | Quantity | Value | Opened Source |
|---|---|---|---|
| $c$ | Speed of light | $299\,792\,458\,\text{m s}^{-1}$ (exact) | SI / CODATA 2018; `GeontropicInterferometry.speedOfLightSI` |
| $\hbar$ | Reduced Planck constant | $1.054\,571\,817 \times 10^{-34}\,\text{J s}$ | SI / CODATA 2018 |
| $G$ | Newtonian gravitational constant | $6.674\,30 \times 10^{-11}\,\text{m}^3\text{kg}^{-1}\text{s}^{-2}$ | CODATA 2018 |
| $k_B$ | Boltzmann constant | $1.380\,649 \times 10^{-23}\,\text{J K}^{-1}$ (exact) | SI / CODATA 2018 |
| $e$ | Elementary charge (`J/eV`) | $1.602\,176\,634 \times 10^{-19}\,\text{J eV}^{-1}$ (exact) | SI / CODATA 2018 |
| $m_p$ | Proton mass | $1.672\,621\,923\,69 \times 10^{-27}\,\text{kg}$ | CODATA 2018 |
| $u$ | Unified atomic mass unit | $1.660\,539\,066\,60 \times 10^{-27}\,\text{kg}$ | CODATA 2018 |
| $GM_\odot$ | Nominal solar mass parameter | $1.327\,124\,4 \times 10^{20}\,\text{m}^3\text{s}^{-2}$ | IAU 2015 Resolution B3 |
| $1\,\text{Mpc}$ | Megaparsec in metres | $3.085\,677\,581\,491\,367\,3 \times 10^{22}\,\text{m}$ | IAU 2012 |
| $H_0$ | Hubble constant | $67.36\,\text{km s}^{-1}\text{Mpc}^{-1}$ | Planck 2018 VI (`arXiv:1807.06209`, Tables 1–2) |
| $\Omega_\Lambda$ | Dark-energy density parameter | $0.6847$ | Planck 2018 VI (`arXiv:1807.06209`, Table 2) |
| $GM_\oplus$, $R_\oplus$ | Earth gravitational parameter & mean radius | $3.986\,004\,418 \times 10^{14}\,\text{m}^3\text{s}^{-2}$, $6.371 \times 10^6\,\text{m}$ | WGS-84 / IERS nominal |

Derived Planck scales computed cleanly from `(hbar, G, c)`:
- Unreduced Planck length $\ell_P = \sqrt{\hbar G / c^3}$
- Reduced (GQuEST) Planck length $l_p = \sqrt{8\pi\hbar G / c^3}$ (sensitivity check against GQuEST's printed `8.1e-35 m` used in `GeontropicInterferometry.lean`)
- Planck time $t_P = \sqrt{\hbar G / c^5}$
- Planck mass $m_P = \sqrt{\hbar c / G}$

## 3. Pre-Registered Candidate Roster, Quantities to Compute, Dual Independent Formulas, and Opened Sources

### 3.1 Core Five Candidates (`A`–`E`)

#### Candidate A — Horizon entropy variance equals mean (Verlinde–Zurek / GQuEST)
- **Information assumption:** For a horizon or causal-diamond reduced state $\rho$, modular variance equals mean entropy: $\operatorname{Var}_\rho(-\log\rho) = \langle -\log\rho \rangle = S$.
- **Lean modules & verified theorem names:**
  - `PhysProof/Physics/QuantumGravity/EntropyFluctuationBound.lean` (lane `ASSUME-2a`, commit `abd1877c1`): `modularVariance_le_of_uniformEntropyGap`, `nearUniform_fluctuation_asymptotics`, `spikyUniformState_gap_and_fluctuationRatio_tendsto_one`, `entropy_fluctuation_concrete_witnesses`.
  - `PhysProof/Validation/QuantumGravity/GeontropicInterferometry.lean` (on `main`): `pixellonVariance`, `pixellonDisplacementPSD`, `pixellonStrainPSD`, `pixellonDisplacementPSD_eq_variance_mul_lightTime`, `reduced_vs_unreduced_planck_length_square_ratio`, `alpha_one_strain_psd_band`, `gquest_eq3_5m_displacement_psd_in_published_interval`, `quest_2025_nominal_peak_ratio_band`.
- **Physical quantities to compute & independent second-formula cross-check:**
  - Formula 1 (direct `arXiv:2404.07524` Eq. (3)): $\bar{S}_L^\phi(\alpha, L) = \alpha l_p L^2 / (8\pi^2 c)$, peak displacement ASD $\sqrt{\bar{S}_L^\phi}$ at $L = 5\,\text{m}$ (GQuEST) and $L = 1.83\,\text{m}$ (QUEST), and scale-invariant peak strain ASD $\sqrt{\alpha l_p / (8\pi^2 c)}$ at $\alpha = 1$.
  - Formula 2 (independent factorized Eq. (2) $\times$ light-crossing time): $\langle \delta L^2 \rangle = \alpha l_p L / (4\pi)$, $t_L = L / (2\pi c)$, $\bar{S}_{L,\text{alt}}^\phi = \langle \delta L^2 \rangle \cdot t_L$.
  - QUEST 2025 ratio: $(3 \times 10^{-20}\,\text{m}/\sqrt{\text{Hz}})^2 / \bar{S}_L^\phi(1, 1.83\,\text{m})$ and its amplitude square root (checking against `GeontropicInterferometry.lean`'s band `(75000, 82000)` and `~280x`).
  - Reduced-vs-unreduced squared ratio $(l_p / \ell_P)^2 = 8\pi$.
  - Sensitivity check: exact CODATA $l_p = \sqrt{8\pi\hbar G/c^3}$ vs GQuEST printed `8.1e-35 m`.
- **Thresholds:** Parity `< 1e-10`; Q1 fails if `> 1` extra physical assumption beyond $\operatorname{Var}(-\log\rho)=S$ is needed to reach Eq. (3); Q3 fails if $\alpha$ is a free parameter; Q5 fails for the rigid $\alpha = 1$ benchmark if published rough $3\sigma$ bounds fall below $\alpha = 1$.
- **Opened primary sources:** `arXiv:2404.07524` (`10.1103/PhysRevX.15.011034`, Secs. II.A–C, IV.G, Table I, Eqs. (1)–(4), (19), pp. 2–3, 7, 10); `arXiv:2209.07543` (`10.1103/PhysRevD.107.024002`, Secs. II, IV.C–D, Fig. 6, Eqs. (21), (47), (58)–(65), pp. 4, 10–13); `arXiv:1902.08207` (Sec. 3 Postulates 1–2, Eqs. (16)–(29)); `arXiv:1911.02018` (Secs. III.C, IV.A–D, Eqs. (57)–(87)); `arXiv:2410.09175` (`10.1103/61j9-cjkk`, pp. 1, 3–5, Fig. 2); `arXiv:1703.08503` (`10.1088/1361-6382/aa7bd3`, pp. 4–5, Figs. 2–3); `arXiv:2312.06757` (`10.1103/PhysRevD.109.084005`, Eqs. (26)–(27), p. 6); `arXiv:1807.07357` (Sec. 3.1); `arXiv:1811.05382` (Sec. 1); `arXiv:2605.16710` (Sec. I).

#### Candidate B — Energy non-conservation leaking into $\Lambda$ (unimodular / trace-free gravity)
- **Information / map assumption:** Relax exact local stress-energy conservation (`L19`: $\nabla^\nu T_{\nu\mu} = 0$) in favor of an integrable non-conservation flux $dJ = 0$ leaking into $\Lambda(t)$ (`variable_lambda_iff_clausius_and_flux`).
- **Lean modules & verified theorem names:**
  - `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` (on `main`): `variable_lambda_iff_clausius_and_flux`, `variable_lambda_recovery_at_zero`, `variable_lambda_separates_from_gr`, `variable_lambda_separates_from_all_gr`.
  - `PhysProof/Physics/Gravity/VariableLambdaEnergyLeak.lean` (lane `ASSUME-3a`, Phase 1 draft pending proof & landing): `flrw_variable_lambda_integral_and_bounds`, `flrw_variable_lambda_witnesses_and_controls`.
- **Physical quantities to compute & independent second-formula cross-check:**
  - White-noise mass-proportional CSL baryon heating rate $\xi_{\text{CSL}}$:
    - Formula 1 (direct SI): $\xi_{\text{CSL}} = \frac{3\hbar^2}{4 m_p^2 c^2} (\lambda / r_C^2)$ (signed negative for $\Delta\Lambda$ because matter gains kinetic energy).
    - Formula 2 (reduced proton Compton wavelength $\bar{\lambda}_p = \hbar/(m_p c)$): $\xi_{\text{CSL,alt}} = \frac{3}{4} \bar{\lambda}_p^2 (\lambda / r_C^2)$.
  - Evaluate for Majorana Demonstrator 95% CL ($\lambda/r_C^2 < 0.494\,\text{s}^{-1}\text{m}^{-2}$, $+1\sigma_{\text{sys}}$ $0.509$, `arXiv:2202.01343` pp. 4–5) and XENONnT SR0 ($\lambda/r_C^2 < 3.0 \times 10^{-3}\,\text{s}^{-1}\text{m}^{-2}$ at 90% CL and $< 3.7 \times 10^{-3}\,\text{s}^{-1}\text{m}^{-2}$ at 95% CL, `arXiv:2506.05507` pp. 4–5).
  - Compute signed share $-\xi_{\text{CSL}} / |\xi_b|$ against both `arXiv:1604.04183` Eq. (12) ($|\xi_b| = 4.3 \times 10^{-31}\,\text{s}^{-1}$) and `ASSUME-3b`'s independent Planck 2018 four-sector integral (`4.15876e-31 s^-1` at $z_{\text{hadron}} = 7 \times 10^{11}$, raw output SHA-256 `7295440d02527d2c319c15b37a70fd23ae48df2e1293effa1b524ae3d1091b94`).
  - Sensitivity check: proton mass $m_p$ vs atomic mass unit $u$, and Majorana central `0.494` vs $+1\sigma_{\text{sys}}$ `0.509`.
  - Record full four-sector `ASSUME-3b` required rates and opened cosmological/CMB bounds (COBE/FIRAS, causal-set photons, Planck + DESI DR1/DR2 + SNe Ia IDE, DCDM, late-time unimodular step).
- **Thresholds:** Parity `< 1e-10`; Q3 fails if leak rate $\xi$ (or coupling $\alpha$), start redshift $z_{\max}$, or initial $\Lambda_{-\infty}$ remains unfixed (`ASSUME-3b` span `> 1e12x` across cutoffs).
- **Opened primary sources:** `arXiv:1604.04183` (`10.1103/PhysRevLett.118.021102`, Eqs. (7), (10)–(15), pp. 2–3); `arXiv:1711.05183` (`10.1103/PhysRevLett.122.221302`, Eqs. (8), (13)–(15), pp. 3–4); `arXiv:2202.01343` (`10.1103/PhysRevLett.129.080401`, pp. 4–5); `arXiv:2506.05507` (`10.1103/2jm3-4976`, pp. 4–5, Fig. 2, Eq. (S1)); `arXiv:2501.08971` (`10.1103/PhysRevA.111.L020203`, pp. 2, 4); `arXiv:astro-ph/9605054` (`10.1086/178173`, Table 2, pp. 24–27); `arXiv:0810.5591`; `arXiv:2404.15232` (`10.1103/PhysRevLett.133.251003`, Table I, pp. 2, 5); `arXiv:2503.23225` (`10.1103/qqc6-76z4`, Table II, pp. 4–5); `arXiv:2510.11363` (`10.1360/s11433-026-3113-3`, Tables II–III, pp. 2–8); `arXiv:2005.06052` (`10.1103/PhysRevD.102.023508`, Table I, Eq. (59), p. 9); `arXiv:2211.07424`; `arXiv:2203.07440`; `arXiv:2104.04505`; `arXiv:2404.02110`; `arXiv:1807.06209`.

#### Candidate C — Curvature-dependent horizon entropy ($f(R) = R + (a_2/2) R^2$, Yukawa $\alpha_R = 1/3$)
- **Information assumption:** Horizon entropy density receives a curvature-dependent term linear in scalar curvature $R$, corresponding to $f(R) = R + (a_2/2) R^2$ (`higherCurvature_iff_modified_einstein`).
- **Lean module & verified theorem names:**
  - `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` (on `main`): `higherCurvature_clausius_on_horizons_iff_null_equation`, `higherCurvature_iff_modified_einstein`, `higherCurvature_recovery_at_zero`, `higherCurvature_separates_from_gr`. (Weak-field $\alpha_R = 1/3$ derivation scheduled for Wave 3 lane `ASSUME-7`.)
- **Physical quantities to compute & independent second-formula cross-check:**
  - Linearized metric $f(R) = R + (a_2/2) R^2$ gives point-mass Yukawa strength $\alpha_R = 1/3$ and range $\lambda_R = \sqrt{3|a_2|}$ (`arXiv:1104.0819` Eqs. (30)–(31), (105), (153)).
  - Formula 1 (direct SI): $|a_2| = \lambda_R^2 / 3$, $a = |a_2|/2$, scalaron mass $m_0 = \hbar / (\lambda_R c)$ (in kg and in meV via $m_0 c^2 / e$).
  - Formula 2 (independent $\hbar c / e$ conversion): $(\hbar c)_{\text{eV}\cdot\text{m}} = \hbar c / e$, $m_{0,\text{alt}} = (\hbar c)_{\text{eV}\cdot\text{m}} / \lambda_R$, $|a_2|_{\text{alt}} = ((\hbar c)_{\text{eV}\cdot\text{m}} / m_{0,\text{alt}})^2 / 3$.
  - Evaluate specifically at $|\alpha| = 1/3$ (95% CL) for Eöt-Wash 2020 ($\lambda_R < 54.0\,\mu\text{m}$, bracketed by $50.0\,\mu\text{m}$ and $56.0\,\mu\text{m}$, `arXiv:2002.11761` Fig. 5 bottom / `fig5b1.pdf`) and HUST-2020 ($\lambda_R < 57.5\,\mu\text{m}$, `arXiv:2002.11761` Fig. 5 bottom; `arXiv:2605.18212` Figs. 3 & 8).
  - Sensitivity check: show the misread shift if $|\alpha| = 1$ ($\lambda < 38.6\,\mu\text{m}$) were mistakenly applied instead of $|\alpha| = 1/3$.
- **Thresholds:** Parity `< 1e-10`; Q3 fails because information theory does not fix $a_2$ (or $\lambda_R$).
- **Opened primary sources:** `arXiv:2002.11761` (`10.1103/PhysRevLett.124.101101`, Fig. 5 bottom, p. 4); `arXiv:1104.0819` (`10.1103/PhysRevD.83.104022`, Eqs. (30)–(31), (105), (153), Tables I–II, Sec. VIII.C, pp. 5, 10, 15); `arXiv:2605.18212` (Figs. 3 & 8, pp. 9, 13–14); `arXiv:1004.2014` (`10.1103/PhysRevD.81.104003`, Secs. VI.A–B, pp. 9–10).

#### Candidate D — Classical metric / postquantum gravity (Oppenheim diffusion–decoherence tradeoff)
- **Information assumption:** The spacetime metric carries classical information only (no quantum entanglement mediated across classical gravitational sectors), enforcing a positive-semidefinite decoherence–diffusion tradeoff matrix $D_1 D_0^{-1} D_1^\dagger \le 2 D_2$.
- **Lean module & verified theorem names:**
  - `PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean` (on `main`): `oppenheim_matrix_schur_tradeoff`, `oppenheim_no_backreaction_if_zero_decoherence`, `oppenheim_scalar_tradeoff`, `oppenheim_tradeoff_sharp_witness`, `non_cp_negative_control_violates_tradeoff`. (Continuous-noise lift and two-mass bound scheduled for Wave 2 lane `ASSUME-4a`; full 46-experiment recomputation of `arXiv:2403.08912` scheduled for Wave 2 lane `ASSUME-4b`.)
- **Physical quantities to compute & independent second-formula cross-check:**
  - Key benchmark `FOM_D2` rows from Janse et al. (`arXiv:2403.08912` Eq. (3) p. 1, Table I p. 6):
    - Formula 1: $\text{FOM}_{D_2} = (\sqrt{S_a})^2 N$.
    - Formula 2 (independent force-noise form): $\text{FOM}_{D_2,\text{alt}} = (\sqrt{S_F} / m)^2 N$.
    - Check tightest direct Earth single-resonator floor (`Gisler '22` $\text{Si}_3\text{N}_4$ nanowire: $m = 9.30 \times 10^{-15}\,\text{kg}$, $N = 2.79 \times 10^{11}$, $\sqrt{S_F} = 9.60 \times 10^{-21}\,\text{N}/\sqrt{\text{Hz}}$, $\sqrt{S_a} = 1.03 \times 10^{-6}\,\text{m}\,\text{s}^{-2}/\sqrt{\text{Hz}}$), differential space (`Armano '18` LISA Pathfinder), differential atom interferometry (`Asenbaum '17` Rb), and Cavendish baseline (`10^14 m^2 s^-3`), noting the relative-motion and $\Phi_b$ caveats explicitly.
  - Record 172 kDa Na nanoparticle interferometry mass conversion (`172 kDa * u` in kg, `~286x` above $10^{-24}\,\text{kg}$ fullerenes, $\mu = 15.45$, $\tau_m = 2.84 \times 10^{15}\,\text{s}$, `arXiv:2507.21211` Fig. 2 p. 3 & Methods p. 6).
- **Thresholds:** Parity between Formula 1 and Formula 2 within printed 3-sig-fig table rounding (`< 1%` across Table I rows where $\sqrt{S_a} \approx \sqrt{S_F}/m$ is rounded to 3 digits, and `< 1e-10` when using exact unrounded $\sqrt{S_a} = \sqrt{S_F}/m$); Q3 fails because the general classical-gravity tradeoff produces a model-dependent window (`9`–`11` decades open under direct Earth bounds) plus discrete-jump escapes (`GPSL`, `arXiv:2502.04996`) rather than a single fixed number.
- **Opened primary sources:** `arXiv:1811.03116`; `arXiv:2203.01982` (`10.1038/s41467-023-43348-2`, Eq. (44), p. 12); `arXiv:2403.08912` (`10.1103/PhysRevResearch.6.033076`, Eqs. (1)–(6), Fig. 1, Table I, pp. 1–6); `arXiv:2507.21211` (Fig. 2, p. 3, Methods p. 6); `arXiv:2501.13030` (Eqs. (143), (148)–(150), Table I, pp. 17–20); `arXiv:2309.09105` (`10.1103/PhysRevLett.134.061501`, Eq. (8), pp. 3, 5); `arXiv:2502.04996` (`10.1088/1361-6382/ae1540`, Eqs. (1), (12), (28), pp. 2, 5, 8).

#### Candidate E — Single-sprinkling 4D causal-set nonlocal wave-equation smearing
- **Information / discrete-order assumption:** One fixed Poisson sprinkling at Planck density rules the scalar wave equation via the smeared Benincasa–Dowker operator $\Box_\rho$ at intermediate nonlocality length $l_k = \ell_P \varepsilon^{-1/4}$.
- **Lean module & verified theorem names:**
  - `PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalSingleSetConcentration.lean` (on `main`): `smearedSprinkledOperator4`, `variance_smearedSprinkledOperator4_le`, `smearedSprinkledOperator4_power_L2_tendsto`, `smearedSprinkledOperator4_power_tendsto_in_prob`, `smearedSprinkledOperator4_threeQuarters_L2_tendsto`, `unsmeared_sprinkledOperator_const_one_prob_dev_eq_one` (proved for $\alpha \in (2/3, 1)$; sharpening to the conjectured $\alpha > 3/5$ threshold and matching lower bound scheduled for Wave 2 lane `ASSUME-5`).
- **Physical quantities to compute & independent second-formula cross-check:**
  - Single-point cosmological curvature smearing floor $l_k \ge \ell_P^{2/5} R_H^{3/5}$ (at $\alpha = 3/5$ with Hubble radius $R_H = c / H_0$):
    - Formula 1 (direct power): $l_k = \ell_P^{0.4} R_H^{0.6}$.
    - Formula 2 (independent log-exponential form): $l_{k,\text{alt}} = \exp(0.4 \ln \ell_P + 0.6 \ln R_H)$.
  - Sensitivity matrix:
    - $\alpha = 2/3$ (Lean-proved boundary in `DeSitterFourDimensionalSingleSetConcentration.lean`): $l_k(\alpha=2/3) = \ell_P^{1/3} R_H^{2/3}$.
    - de Sitter asymptotic radius $R_{\text{dS}} = R_H / \sqrt{\Omega_\Lambda}$ vs Hubble radius $R_H = c / H_0$.
    - Reduced Planck length $l_p = \sqrt{8\pi}\ell_P$ vs unreduced $\ell_P$.
  - Analytic-operator collider comparison length $l_{k,\text{LHC}} = \hbar c / M$ at $M = 2.5\,\text{TeV}$ and $3.0\,\text{TeV}$ (`arXiv:1407.3331`), tagged explicitly with `non_analytic_transfer_valid = False` because retarded causal-set $\Box_\rho$ is non-analytic with a $k^2 \le 0$ continuum cut (`arXiv:1512.08485`, `arXiv:1611.07959` Eq. (2), `arXiv:1605.03973` Eq. (4)).
- **Thresholds:** Parity `< 1e-10`; Q3 fails because $l_k$ is a free intermediate scale (`arXiv:1611.07959` Sec. I p. 2) and single-point concentration sets only a curvature-dependent floor (`~58 m` for $R_H$), while ensemble averages yield nothing measurable (Q4). No `"excluded"` claim is made for non-analytic $\Box_\rho$ because analytic optomechanical/LHC bounds do not transfer directly and `arXiv:1605.03973`'s $^{20}_{11}\text{Na}$ test is unmeasured.
- **Opened primary sources:** `arXiv:1512.02083` (`10.1103/PhysRevLett.116.161303`, Eqs. (1)–(5), pp. 2, 4); `arXiv:1512.08485` (`10.1142/9789813226609_0531`, p. 5 fn. e); `arXiv:1611.07959` (`10.1103/PhysRevD.95.026012`, Sec. I Eq. (2) p. 2, Sec. IV.A pp. 9–10); `arXiv:1605.03973` (`10.1103/PhysRevD.94.061902`, Eqs. (1)–(5), (12), pp. 2–4); `arXiv:1407.3331` (`10.1016/j.nuclphysb.2015.06.023`, Eqs. (3.31), (4.56)–(4.58), Fig. 2, pp. 10, 14–17); `arXiv:2108.10524` (`10.1140/epjc/s10052-021-09577-9`, Fig. 1, p. 3).

### 3.2 Three Further Scout Candidates (`F1`–`F3`, from `SCOUT-1`, Same Five Questions)

1. **`F1` — Pairwise local classical-channel (LOCC) gravity** (`Kafri–Taylor–Milburn 2014`, `arXiv:1401.0946` Eqs. (14)–(16); `Altamirano et al. 2018`, `arXiv:1612.07735` Eqs. (1)–(7), Fig. 1, p. 3):
   - Quantity: $\Gamma_{\text{KTM}}^{\min} = C \frac{G M_\oplus m_{\text{Rb}}}{\hbar R_\oplus^3} \Delta x^2$ for $^{87}\text{Rb}$ ($m_{\text{Rb}} = 86.9091805\,u$), $C = 0.47$, $\Delta x = 0.54\,\text{m}$ (and $0.082\,\text{m}$).
   - Independent Formula 2: $\Gamma_{\text{KTM,alt}}^{\min} = C \frac{g_\oplus}{R_\oplus} \frac{m_{\text{Rb}} \Delta x^2}{\hbar}$ with $g_\oplus = GM_\oplus / R_\oplus^2$.
   - Pre-registered criterion: Q5 fails if published $^{87}\text{Rb}$ atom-fountain visibilities exceed the parameter-free LOCC ceiling (`2.5` to `10^18x` even at $C = 0.1$, `arXiv:1612.07735` p. 3).

2. **`F2` — Relational optimal-clock fundamental energy decoherence** (`Gambini–Porto–Pullin 2004/2007`, `arXiv:hep-th/0406260` Eqs. (1)–(2); `arXiv:gr-qc/0603090` Eqs. (14), (18), Secs. III–IV, p. 5):
   - Quantity: Required coherent energy splitting $\Delta E$ for $\omega^2 t_P^{4/3} T^{2/3} = 1$ over $T = 10^4\,\text{s}$.
   - Formula 1: $\Delta E = \hbar t_P^{-2/3} T^{-1/3} / e$.
   - Independent Formula 2: $\Delta E_{\text{alt}} = E_P \exp(-\frac{1}{3} \ln(T / t_P))$ with $E_P = \sqrt{\hbar c^5 / G} / e$.
   - Pre-registered criterion: Q4 fails if $\Delta E \gtrsim 10^{9}\,\text{eV}$ (far above existing or funded laboratory coherent energy superpositions; also note borderline non-covariant single-clock status on Q1).

3. **`F3` — Two-oscillator classical-gravity separability heating floor** (`Angeli et al. 2026`, `arXiv:2501.13030v3` Eqs. (143), (148)–(150), Table I, pp. 17–20; `Braccini et al. 2026`, `arXiv:2611.38148v1` Secs. IV–V, pp. 1–2):
   - Quantity: Parameter-free minimum phonon heating rate $\Gamma_G = \frac{\pi G \rho}{12 \beta^3 \Omega}$ and required quality factor $Q_{\text{req}} = \frac{k_B T}{r \hbar \Gamma_G}$ for osmium ($\rho = 2.26 \times 10^4\,\text{kg m}^{-3}$), $\Omega/(2\pi) = 10^{-4}\,\text{Hz}$, $\beta = 1$, $T = 10\,\text{mK}$, thermal-subtraction fraction $r = 0.01$.
   - Formula 1 (angular frequency $\Omega = 2\pi f$): $\Gamma_G = \pi G \rho / (12 \beta^3 \Omega)$, $Q_{\text{req}} = k_B T / (r \hbar \Gamma_G)$.
   - Independent Formula 2 (ordinary frequency $f$, $\pi$ cancels): $\Gamma_{G,\text{alt}} = G \rho / (24 \beta^3 f)$, $Q_{\text{req,alt}} = (24 \beta^3 f k_B T) / (r \hbar G \rho)$.
   - Pre-registered criterion: Q4 fails if $Q_{\text{req}} / Q_{\text{demo}} \ge 10^3$ against demonstrated $0.1\,\text{mHz}$ torsion-pendulum $Q_{\text{demo}} \sim 10^6$ (`arXiv:2501.13030v3` p. 19).

### 3.3 Five Dead-or-Out-of-Reach One-Line Reference Rows (`D1`–`D5`)

1. **`D1` — Area with extra power (Barrow entropy $S = (A/A_0)^{1+\Delta/2}$):** `arXiv:2010.00986` (*Phys. Lett. B* 815, 136134 (2021), Abstract) — free exponent $\Delta$ (fails Q3); BBN restricts $\Delta \lesssim 1.4 \times 10^{-4}$.
2. **`D2` — Logarithm of horizon area ($S = A/(4G\hbar) + \gamma_{\log} \ln A$):** `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` (`logAreaFractionalShift`, `logArea_constant_area_eq_gr_rescaled_G`, `logArea_separates_at_fixed_G_and_two_scales`, `logArea_ratio_below_cassini_uncertainty`). Recompute $4\ell_P^2 / A$ for a $1\,M_\odot$ Schwarzschild black hole via Formula 1 ($A = 16\pi (GM_\odot)^2 / c^4$, $\delta_{\log} = 4\ell_P^2 / A$) and independent Formula 2 ($\delta_{\log,\text{alt}} = \frac{1}{4\pi}(m_P / M_\odot)^2$), verifying $\sim 10^{-77}$ (over $72$ orders below Cassini $2.3 \times 10^{-5}$; fails Q3 and Q4).
3. **`D3` — Extra entropy from shear with GR viscosity:** `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` (`nonEquilibrium_einsteinDissipation_eq_gr_rescaled_G`) — solution set is identical to GR with rescaled $G' = G / (1 - 4 G \hbar \zeta)$ (fails Q2).
4. **`D4` — Whole-bit horizons (`H14`):** Bekenstein–Mukhanov area quantization (`arXiv:gr-qc/9505012`, *Phys. Lett. B* 360, 7–12 (1995); `arXiv:2007.13761`, *Phys. Rev. Lett.* 126, 041302 (2021), Abstract) — waits for LISA / future gravitational-wave detectors (fails Q4).
5. **`D5` — Entropy with volume part (de Sitter volume-law entropy displacement):** Verlinde (`arXiv:1611.02269`, *SciPost Phys.* 2, 016 (2017), Abstract) — adds thermal volume-law entanglement, non-thermalized memory displacement, and an elastic dark gravitational force beyond `L10` (fails Q1).

### 3.4 Twelve One-Line Scout Drops (`S01`–`S12`, from `SCOUT-1`)

Dropped immediately in one line each for needing a free constant, `> 1` added assumption, or no deviation from GR + constant $\Lambda$:
`S01` CKN electron $(g-2)_e$ (`arXiv:hep-th/9803132`, `2103.04509`, `1911.05778`, `2107.03530`, `2209.13084`);
`S02` CKN Hubble-horizon running dark energy (`arXiv:2406.09964`, `2504.15332`);
`S03` Future-event-horizon holographic / vacuum-entanglement dark energy (`arXiv:hep-th/0403127`, `hep-th/0701199`, `2610.01430`);
`S04` Principle of Least Decoherence (`arXiv:1706.01856`);
`S05` Informational QCA electrodynamics (`arXiv:1407.6928`, `2402.06009`);
`S06` Holographic spacetime foam $\alpha = 2/3$ (`arXiv:1411.7262`);
`S07` Cosmic Information postulate `CosmIn` (`arXiv:1703.06144`);
`S08` Discrete-tick intrinsic decoherence (`arXiv:gr-qc/0308021`);
`S09` Covariant Shannon-bandlimited inflationary QFT (`arXiv:1612.06445`, `1803.01483`);
`S10` Single-photon Planck-translation dielectric block (`arXiv:1211.3816`, `1304.7271`);
`S11` Thermodynamically consistent nonextensive horizon entropies (`arXiv:2307.01768`);
`S12` Holographic dark information energy from stellar baryons (`arXiv:1204.4680`).

## 4. Pre-Registered Fail-Closed Guards and Planted-Fault Plan

`campaigns/extra_assumptions.py` MUST enforce eight fail-closed validation guards, each covered by positive and negative tests in `tests/test_extra_assumptions.py` and an add-only `GuardMutant` appended to `guards/guard_mutation.py`:

1. **`extra_assumptions_passes_all_five_q_guard_disabled`:** Rejects any candidate claiming `"passes"` when any of `q1..q5` is `False`, or claiming `"fails at question N because ..."` when `q_N` is `True`.
2. **`extra_assumptions_q1_multi_assumption_guard_disabled`:** Rejects any candidate with `len(extra_assumptions) > 1` while `q1` is `True`.
3. **`extra_assumptions_free_constant_q3_guard_disabled`:** Rejects any candidate with `has_free_constant == True` while `q3` is `True` or `verdict == "passes"`.
4. **`extra_assumptions_citation_provenance_guard_disabled`:** Rejects any candidate missing opened primary citations (non-empty list of entries with non-empty `arxiv_or_doi` and `page_or_eq`).
5. **`extra_assumptions_prereg_link_guard_disabled`:** Rejects any master-table payload missing a non-empty pre-registration plan path and pre-registration commit SHA.
6. **`extra_assumptions_epistemic_not_proved_guard_disabled`:** Rejects any master-table payload claiming `epistemic_status != "computed_not_proved"`, `kernel_authority != 0`, or using `"proved"` in a computed verdict string.
7. **`extra_assumptions_excluded_numeric_bound_guard_disabled`:** Rejects any candidate claiming `exclusion_status == "excluded"` without a finite numeric `measured_bound_value` and non-empty `measured_bound_unit`.
8. **`extra_assumptions_dual_formula_parity_guard_disabled`:** Rejects any recomputed numeric entry whose independent Formula 1 vs Formula 2 relative discrepancy exceeds `1e-10`.

## 5. Planned Verification Gates

After implementing `campaigns/extra_assumptions.py`, `tests/test_extra_assumptions.py`, the add-only entries in `guards/guard_mutation.py`, the report `docs/research/2026-12-31_extra_assumptions_report.md`, and the raw JSON `docs/research/2026-12-31_extra_assumptions_raw_output.json`:
1. `python3 tools/run_tests.py`
2. `python3 -m guards.guard_mutation --repo . --workers 4` (`0` survived)
3. `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`
