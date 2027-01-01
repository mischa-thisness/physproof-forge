# Round 7 Lane `ASSUME-4b`: Classical-Quantum Gravity Experimental Window & Noise-Floor Recomputation

- **status:** `PRE_REGISTERED`
- **Lane:** `ASSUME-4b` (Wave 2, Candidate D companion to Lean lane `ASSUME-4a` and master-table lane `ASSUME-6`)
- **Repository / Branch:** `physproof-forge` / `gemini/r7-assume-4b`
- **Pre-Registration Date:** `2027-01-01` (committed and pushed to `origin` and `zima` strictly before writing or running `campaigns/cq_gravity_window.py`)
- **Epistemic Boundary:** `evidence_class: "C"`, `epistemic_status: "computed_not_proved"`, `kernel_authority: 0`, `compute_units_used: 0.0` (pure Python `>= 3.10` standard library only, `pyproject.toml` `dependencies = []`, local CPU only; zero Colab, zero cloud, zero GPU). Every formal kernel proof lives in `PhysProof` (`OppenheimDecoherenceTradeoff.lean`, `ContinuousClassicalQuantumTradeoff.lean`) and is strictly separated from these off-kernel numerical recomputations.

---

## 1. Pre-Registered Question & Decision Thresholds

**Central Question:** When every one of the 46 precision force/acceleration-noise experiments compiled by Janse et al. (`arXiv:2403.08912` / *Phys. Rev. Research* 6, 033076 (2024)) and every classical-quantum (CQ) gravity model version treated in `arXiv:2403.08912` and its underlying framework Oppenheim et al. (`arXiv:2203.01982` / *Nature Communications* 14, 7910 (2023)) are independently recomputed from their stated formulas — alongside nuclear/smearing regularization sweeps, updated matter-wave coherence lower bounds (`Fein '19`, `Pedalino '25` `arXiv:2507.21211`, `Bild '23`), and exact cross-checks against `ASSUME-4a` and `ASSUME-6` — which model versions are excluded, which survive, what is the exact width of the surviving parameter window, and which measured noise floors (and experimental platforms/collaborations) would close it?

### Fixed Decision Criteria (Locked Prior to Computation)

Each model version is classified by comparing its computed upper bound on the model-specific diffusion coupling (`upper_bound`, derived from acceleration/force noise) against its computed lower bound (`lower_bound`, derived from matter-wave coherence), using log-decade gap $\Delta_{\text{dec}} = \log_{10}(\text{upper\_bound} / \text{lower\_bound})$:

| Classification | Quantitative Criterion | Meaning |
|---|---|---|
| `excluded` | `upper_direct < lower_bound` ($\Delta_{\text{dec,direct}} < 0$) using **direct, absolute Earth-based** measurements (`is_differential == False` and `phi_b_earth_valid == True`), and remaining `< 0` across the pre-registered smearing-scale sensitivity baseline (or divergent integral $\int d^3x' D_2 = \infty$). | Model version is excluded under its own stated weak-field assumptions by direct Earth acceleration noise and coherence bounds. |
| `conditionally_excluded_if_differential_valid` | `upper_direct >= lower_bound` ($\Delta_{\text{dec,direct}} \ge 0$), while `upper_all < lower_bound` ($\Delta_{\text{dec,all}} < 0$) once differential / relative-motion / off-Earth measurements (`Asenbaum '17`, `Biedermann '15`, `Armano '18`) are included. | Survives under direct Earth acceleration bounds alone; excluded only if the open applicability questions for differential atom interferometry and/or L1 space measurements are resolved in favor of `FOM_D2` validity. |
| `survives_window_open` | `upper_direct >= lower_bound` AND `upper_all >= lower_bound` ($\Delta_{\text{dec}} \ge 0$ in both subsets). | Surviving diffusion window remains open even if differential measurements are accepted at face value. |
| `model_outside_fom_scope` | Dynamics violate the background-potential $\Phi_b$ dominance, continuous-noise, or non-relativistic single-body `FOM_D2` assumptions (e.g., $\nabla^2\Phi$-localized kernels, Lorentz-covariant 3+1 path integrals, discrete-jump vacuum-stable GPSL, or two-oscillator resonant heating). | Single-body `FOM_D2` bounds do not map 1:1 onto this version without a separate model-specific calculation; reported transparently as out of `FOM_D2` scope rather than falsely excluded. |

### Numerical Parity & Table-Audit Thresholds

1. **Dual-Formula Independent Parity (`forge-campaign.md` Rule 3):** Every headline quantity is computed via two algebraically independent code paths (`Formula A` vs `Formula B`). Maximum allowed relative discrepancy: `1e-10`.
2. **Table I Reproduction Audit:** Every one of the 46 experiments in Table I of `arXiv:2403.08912v1` and published *Phys. Rev. Research* 6, 033076 (2024) is recomputed from `(m, N, sqrt_S_F)` and `(sqrt_S_a, N)` and compared against the printed table columns and molar-mass-derived nuclear counts $N = n_{\text{nuc}} (m / M_{\text{mol}}) N_A$. Any discrepancy `> 2%` (beyond 3-significant-figure table rounding) is explicitly flagged and recorded, including differences between `arXiv:2403.08912v1` and published *Phys. Rev. Research* 6, 033076 (2024) (specifically `Monteiro '20`, whose $N$ changed from $2.27 \times 10^{14}$ in `arXiv:2403.08912v1` to $2.84 \times 10^{13}$ in PRR 6, 033076, moving $\text{FOM}_{D_2}$ from $1.97 \times 10^2$ to $2.46 \times 10^1\,\text{m}^2\text{s}^{-3}$).
3. **Synthetic Positive & Negative Controls (`forge-campaign.md` Rule 3):** Planted synthetic signals (an artificial experiment whose $\text{FOM}_{D_2}$ lies cleanly below both model lower bounds, and a synthetic pure-noise / high-noise Cavendish-class experiment) must trigger exact expected verdicts (`excluded` vs `survives_window_open`) with zero false positives.

---

## 2. Opened Primary Sources (Verified Before Citation)

All formulas, numbers, authors, and DOIs below are taken strictly from primary papers opened directly prior to pre-registration:

| Tag | Citation | Opened Identifier / DOI | Sections / Equations Used |
|---|---|---|---|
| `Janse24` | M. Janse, D. G. Uitenbroek, L. van Everdingen, J. Plugge, B. Hensen, and T. H. Oosterkamp, *Current experimental upper bounds on spacetime diffusion*, Phys. Rev. Research 6, 033076 (2024) | `arXiv:2403.08912v1` / `10.1103/PhysRevResearch.6.033076` | Eqs. (1)–(6), Secs. I–III, Fig. 1, Appendix Table I (all 46 rows, comparing arXiv v1 and published PRR) |
| `Oppenheim23NC` | J. Oppenheim, C. Sparaciari, B. Šoda, and Z. Weller-Davies, *Gravitationally induced decoherence vs space-time diffusion: testing the quantum nature of gravity*, Nat. Commun. 14, 7910 (2023) | `arXiv:2203.01982v1` / `10.1038/s41467-023-43348-2` | Eqs. (23), (30)–(35), (42)–(47), (68)–(75), (101)–(121), (137)–(158), Table 1 (comparing `arXiv:2203.01982v1` vs published Nat. Commun.) |
| `Oppenheim23PRX` | J. Oppenheim, *A postquantum theory of classical gravity?*, Phys. Rev. X 13, 041040 (2023) | `arXiv:1811.03116v3` / `10.1103/PhysRevX.13.041040` | General CQ master equation framework, continuous vs jump realizations |
| `OWD23Cov` | J. Oppenheim and Z. Weller-Davies, *Covariant path integrals for quantum fields back-reacting on classical space-time* (2023) | `arXiv:2302.07283` | Relativistic / Lorentz-covariant & diffeomorphism-invariant path-integral context |
| `Pedalino25` | S. Pedalino, B. E. Ramírez-Galindo, R. Ferstl, K. Hornberger, and M. Arndt, *Probing quantum mechanics using nanoparticle Schrödinger cats* (2025) | `arXiv:2507.21211` | 172 kDa Na clusters ($>7{,}000$ atoms, diameter $\sim 8\,\text{nm}$, $L = 0.983\,\text{m}$, $d = 133\,\text{nm}$, $v \approx 160\,\text{m/s}$, $V = 0.10 \pm 0.01$, $\mu = 15.45$, $\tau_m = 2.84 \times 10^{15}\,\text{s}$) |
| `Angeli25` | O. Angeli, S. Donadi, G. Di Bartolomeo, J. L. Gaona-Reyes, A. Vinante, and A. Bassi, *Probing the Quantum Nature of Gravity through Classical Diffusion* (2025/2026) | `arXiv:2501.13030` | Resonant two-oscillator heating floor $\Gamma_G = \pi G \rho / (12 \beta^3 \Omega)$, Table I (osmium $0.63\,\text{mHz}$, $Q = 2 \times 10^{10}$ at $10\,\text{mK}, r = 0.01$) |
| `Kryhin25` | S. Kryhin and V. Sudhir, *Distinguishable consequence of classical gravity on quantum matter*, Phys. Rev. Lett. 134, 061501 (2025) | `arXiv:2309.09105` / `10.1103/PhysRevLett.134.061501` | Two-mass cross-correlation spectrum & phase signature of stochastic classical gravity |
| `Piccione25` | N. Piccione and A. Bassi, *Hybrid Classical-Quantum Newtonian Gravity with Stable Vacuum*, Class. Quantum Grav. (2025) | `arXiv:2502.04996` / `10.1088/1361-6382/ae1540` | Discrete-jump GPSL Newtonian model avoiding vacuum field noise and long-range continuous back-reaction decoherence |
| `Gisler22` | T. Gisler et al., *Soft-clamped silicon nitride string resonators at millikelvin temperatures*, Phys. Rev. Lett. 129, 104301 (2022) | `arXiv:2112.03730` / `10.1103/PhysRevLett.129.104301` | Direct Earth benchmark: $m_{\text{eff}} = 9.3\,\text{pg}$, $f_0 = 1.41\,\text{MHz}$, $Q = 2.41 \times 10^9$, $T = 46\,\text{mK}$, $\sqrt{S_F} = 9.6\,\text{zN}/\sqrt{\text{Hz}}$ |
| `Fuchs24` | T. M. Fuchs et al., *Measuring gravity with milligram levitated masses*, Sci. Adv. 10, eadk2949 (2024) | `arXiv:2303.03545` / `10.1126/sciadv.adk2949` | Meissner-levitated NdFeB magnet ($m \approx 0.43\,\text{mg}$, $f_0 = 26.7\,\text{Hz}$, $T < 100\,\text{mK}$, SQUID readout) |
| `Timberlake24` | C. Timberlake, E. Simcox, and H. Ulbricht, *Linear cooling of a levitated micromagnetic cylinder by vibration*, Phys. Rev. Research 6, 033345 (2024) | `arXiv:2310.03880` / `10.1103/PhysRevResearch.6.033345` | Levitated NdFeB cylinder ($f_0 = 42.4\,\text{Hz}$, $Q = 1.0 \times 10^7$, non-thermally-limited at $3.4 \times 10^{-16}\,\text{N}/\sqrt{\text{Hz}}$) |
| `Seis22` | Y. Seis et al., *Ground state cooling of an ultracoherent electromechanical system*, Nat. Commun. 13, 1507 (2022) | `arXiv:2107.05552` / `10.1038/s41467-022-29115-9` | Ultracoherent $\text{Si}_3\text{N}_4$ membrane ($m = 15\,\text{ng}$, $f_0 = 1.49\,\text{MHz}$) |
| `Hofer23` | J. Hofer et al., *High-$Q$ magnetic levitation and control of superconducting microspheres at millikelvin temperatures*, Phys. Rev. Lett. 131, 043603 (2023) | `arXiv:2211.06289` / `10.1103/PhysRevLett.131.043603` | Millikelvin superconducting microsphere magnetic levitation ($5.6\,\mu\text{g}$ Pb-Sn sphere) |
| `Bild23` | M. Bild et al., *Schrödinger cat states of a 16-microgram mechanical oscillator*, Science 380, 274 (2023) | `arXiv:2211.00449` / `10.1126/science.adf7553` | $16\,\mu\text{g}$ HBAR acoustic-mode cat state ($\lambda \sim 1\,\text{MHz}$; internal acoustic mode, not rigid center-of-mass translation) |
| `LISA24` | M. Colpi et al. (LISA Consortium), *LISA Definition Study Report* (2024) | `arXiv:2402.07571` | Spaceborne test-mass residual acceleration noise requirement ($\sim 3\,\text{fm s}^{-2}/\sqrt{\text{Hz}}$ in $0.1\,\text{mHz}$–$1\,\text{Hz}$ band) |
| `MAGIS21` | M. Abe et al. (MAGIS-100 Collaboration), *Matter-wave Atomic Gradiometer Interferometric Sensor (MAGIS-100)*, Quantum Sci. Technol. 6, 044003 (2021) | `arXiv:2104.02835` / `10.1088/2058-9565/abf719` | 100 m baseline atom interferometry at Fermilab |
| `OppenheimRusso24` | J. Oppenheim and A. Russo, *Anomalous contribution to galactic rotation curves due to stochastic spacetime* (2024) | `arXiv:2402.19459` | Low-acceleration stochastic-spacetime regime |
| `PhysProofLean` | `PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean` & `PhysProof/Physics/QuantumGravity/ContinuousClassicalQuantumTradeoff.lean` (draft lane `ASSUME-4a`) | Local repository Lean 4 formalizations | Discrete jump $D_1 D_0^{-1} D_1^\dagger \preceq 2 D_2$; continuous generator $\|D_1\|^2 / 4 \le D_2 D_0$ and physical two-mass bound $\Delta a^2 / 8 \le (D_2 / m_2^2)\,\Gamma$ |

*(Plus all 46 experimental papers tabulated in `Janse24` Appendix Table I, cited via their published entries in `Janse24` Refs. [3]–[59].)*

---

## 3. Pre-Registered Formulas & Model Versions to Recompute

### 3.1 Locked Physical Constants (SI / CODATA 2018, Aligned with `ASSUME-6`)

- $c = 299\,792\,458\,\text{m s}^{-1}$, $\hbar = 1.054\,571\,817 \times 10^{-34}\,\text{J s}$, $G = 6.674\,30 \times 10^{-11}\,\text{m}^3\text{kg}^{-1}\text{s}^{-2}$
- $k_B = 1.380\,649 \times 10^{-23}\,\text{J K}^{-1}$, $N_A = 6.022\,140\,76 \times 10^{23}\,\text{mol}^{-1}$
- $m_p = 1.672\,621\,923\,69 \times 10^{-27}\,\text{kg}$, $u = 1.660\,539\,066\,60 \times 10^{-27}\,\text{kg}$
- Derived Planck scales: $l_P = \sqrt{\hbar G / c^3}$, $m_P = \sqrt{\hbar c / G}$

### 3.2 Figure of Merit (`Janse24` Eq. (3))

$$\mathrm{FOM}_{D_2} = \sigma_a^2 N \Delta T = S_a N = \frac{S_F}{m^2} N,$$
with $S_a = \sigma_a^2 \Delta T$, $S_F = m^2 S_a$, and $N = n_{\text{nuc}} (m / M_{\text{mol}}) N_A$.

**Dual independent formulas:**
- **Formula A:** $\mathrm{FOM}_{D_2}^{(A)} = (\sqrt{S_a})^2 N$ (computed from unrounded $\sqrt{S_a} = \sqrt{S_F}/m$, plus separate printed-$\sqrt{S_a}$ audit column).
- **Formula B:** $\mathrm{FOM}_{D_2}^{(B)} = \frac{S_F}{m^2} N = \left(\frac{\sqrt{S_F}}{m}\right)^2 N$.

### 3.3 All Classical-Quantum Model Versions Treated in `Janse24` & `Oppenheim23NC`

1. **`V1a` — Ultra-local continuous, $\Phi$-independent noise everywhere (`Oppenheim23NC` Eq. (45), Eq. (148)):**
   - Diffusion kernel: $D_2(x, y) = D_2 \delta(x - y)$ with constant $D_2 > 0$.
   - Force/acceleration variance $\sigma_a^2 \sim \frac{D_2 G^2}{r_N^4 N \Delta T} \int d^3 x'\, D_2(\Phi_b)$ diverges over $\mathbb{R}^3$.
   - Pre-registered status test: divergent integral excludes constant-everywhere continuous ultra-local diffusion immediately.

2. **`V1b` — Ultra-local continuous, non-relativistic, Earth background $\Phi_b$ dominated (`Oppenheim23NC` Eq. (44) & Eq. (152), Table 1; cited in `Janse24` Sec. I):**
   - Diffusion kernel: $D_2(x, y; \Phi_b) = D_2(\Phi_b) \delta(x - y)$, integrated over Earth background volume $V_b \sim r_E^2 h \sim 10^{15}\,\text{m}^3$.
   - Upper bound:
     $$D_2 \le \frac{\sigma_a^2 N r_N^4 \Delta T}{V_b G^2} = \frac{\mathrm{FOM}_{D_2}\, r_N^4}{V_b G^2}.$$
   - Lower bound (`Oppenheim23NC` Eq. (44) published):
     $$D_2 \ge \frac{N_\lambda M_\lambda^2}{V_\lambda \lambda},$$
     with fullerene baseline $M_\lambda = 10^{-24}\,\text{kg}$, $N_\lambda = 10^3$, $V_\lambda = 10^{-15}\cdot 10^{-15}\cdot 10^{-7} = 10^{-37}\,\text{m}^3$, $\lambda = 10\,\text{s}^{-1}$ (yielding $10^{-9}\,\text{kg}^2\text{s m}^{-3}$; also cross-checked against `arXiv:2203.01982v1` $M_\lambda^2/(V_\lambda \lambda) = 10^{-24}\,\text{kg}^2\text{s m}^{-3}$ with $V_\lambda = 10^{-25}\,\text{m}^3$).

3. **`V2` — Ultra-local discrete (jump) model (`Janse24` Eq. (1) & Eq. (4); `Oppenheim23NC` Eq. (46) & Eq. (154)):**
   - Diffusion kernel: $\langle D_2(x, y; \Phi_b) \rangle = \frac{l_P^3}{m_P} D_2(\Phi_b) m(x) \delta(x - y)$ (noting neutrally that `Oppenheim23NC` Table 1 prints $l_P^2/m_P$ while Eqs. (46), (153), (154) and `Janse24` Eqs. (1), (4) use $l_P^3/m_P$ in units $\text{kg s}$).
   - Upper and lower bounds:
     $$\frac{\mathrm{FOM}_{D_2}\, r_N^4}{m_N G^2} \ge \frac{l_P^3}{m_P} D_2 \ge \frac{M_\lambda}{\lambda}.$$
   - Equivalent $\mathrm{FOM}_{D_2}$ closure threshold:
     $$\mathrm{FOM}_{D_2}^{\text{close, disc}} = \frac{m_N G^2}{r_N^4} \frac{M_\lambda}{\lambda}.$$
   - Compare directly against both Oppenheim's published order-of-magnitude threshold ($10^{-10}\,\text{m}^2\text{s}^{-3}$, corresponding to $10^{-1} \to 10^{-25}\,\text{kg s}$, i.e., $24$ decades from Cavendish `1e14`) and exact SI substitutions for $m_N \in \{m_p, \bar{m}_N, 10^{-25}\,\text{kg}\}$ and $r_N$.

4. **`V3` — Non-local continuous (Diósi–Penrose / spatial-Laplacian kernel, `Janse24` Eq. (2) & Eq. (5); `Oppenheim23NC` Eq. (47), Eqs. (116)–(118), (158)):**
   - Diffusion kernel: $D_2(x, y; \Phi_b) = -l_P^2 D_2(\Phi_b) \nabla^2 \delta(x - y)$ paired with $D_0(x, y; \Phi_b) = D_0(\Phi_b)/|x-y|$.
   - Upper and lower bounds:
     $$\frac{\mathrm{FOM}_{D_2}\, r_N^3}{G^2} \ge l_P^2 D_2 \ge \frac{N_\lambda M_\lambda^2}{R_\lambda \lambda}.$$
   - Equivalent $\mathrm{FOM}_{D_2}$ closure threshold:
     $$\mathrm{FOM}_{D_2}^{\text{close, cont}} = \frac{G^2}{r_N^3} \frac{N_\lambda M_\lambda^2}{R_\lambda \lambda}.$$
   - Compare directly against both Oppenheim's published order-of-magnitude threshold ($10^{-12}\,\text{m}^2\text{s}^{-3}$, corresponding to $10^{-9} \to 10^{-35}\,\text{kg}^2\text{s m}^{-1}$, i.e., $26$ decades from Cavendish `1e14`) and exact SI substitutions (plus `arXiv:2203.01982v1`'s $M_\lambda^2 / (R_\lambda \lambda) = 10^{-40}$ with $R_\lambda = 10^{-9}\,\text{m}$).

5. **`V4a` — Matter-localized $\nabla^2\Phi$-weighted continuous kernel (`Oppenheim23NC` Eqs. (120)–(121)):**
   - Kernel: $D_2(x, y) \propto -\Delta \Phi(x) \delta(x - y) \propto m(x) \delta(x - y)$.
   - Outside the constant-$V_b$ approximation of `V1b`; tracked explicitly as `model_outside_fom_scope` for Eq. (44) while noting its mass-localized scaling parallels `V2`.

6. **`V4b` — Relativistic / Lorentz-covariant 3+1 path-integral CQ gravity (`Oppenheim23PRX`, `OWD23Cov` `arXiv:2302.07283`, `Oppenheim23NC` Sec. "Physical constraints"):**
   - Relativistic constraints and gauge-fixing of the 3+1 covariant action modify low-energy metric diffusion and cannot be excluded directly from non-relativistic Newtonian `FOM_D2` alone. Classified as `model_outside_fom_scope` for single-body `FOM_D2`, with explicit documentation of what relativistic derivation is still open.

7. **`V4c` — Discrete-jump Newtonian GPSL with stable vacuum (`Piccione25` `arXiv:2502.04996`):**
   - Instantaneous collapse jumps avoid continuous vacuum field diffusion and long-range continuous gravitational back-reaction decoherence. Classified as `model_outside_fom_scope` for continuous-noise `FOM_D2`.

8. **`V4d` — Galilei-covariant Markovian two-oscillator resonant subclass (`Angeli25` `arXiv:2501.13030`, aligned with `ASSUME-6` `F3`):**
   - Recompute the parameter-free heating floor $\Gamma_G = \pi G \rho / (12 \beta^3 \Omega) = G \rho / (24 \beta^3 f)$ and required quality factor $Q_{\text{req}} = r k_B T / (\hbar \Gamma_G)$ (and unsubtracted $r = 1$) for osmium ($\rho = 2.26 \times 10^4\,\text{kg m}^{-3}$, $f = 0.1\,\text{mHz}$, $\beta = 1$, $T = 10\,\text{mK}$), confirming exact parity with `ASSUME-6` `F3` and noting its status outside single-body `FOM_D2`.

### 3.4 Thermal Noise Floor & Window-Closure Requirements (`Janse24` Eq. (6))

$$S_F^{\text{th}} = 4 k_B T m \gamma = \frac{4 k_B T m \omega_0}{Q} \implies \mathrm{FOM}_{D_2}^{\text{th}} = \frac{4 N k_B T \omega_0}{m Q} = \frac{8\pi k_B T f_0}{\bar{m}_N Q},$$
where $\bar{m}_N = m / N$ is the mean mass per nucleus of the resonator material. We will compute:
- The thermal-noise $\mathrm{FOM}_{D_2}^{\text{th}}$ and ratio $S_F / S_F^{\text{th}}$ for key platforms (including `Gisler '22`, `Fuchs '24`, `Timberlake '23`, `Westphal '21`),
- The exact required $T f_0 / Q$ and required acceleration noise $\sqrt{S_a}$ at fixed test mass/material to reach $\mathrm{FOM}_{D_2} \le 10^{-10}$ (discrete closure) and $\le 10^{-12}\,\text{m}^2\text{s}^{-3}$ (non-local continuous closure) — both at the original `Gerlich '11` fullerene lower bound and under updated matter-wave coherence bounds (`Fein '19` 25 kDa, `Pedalino '25` 172 kDa Na `arXiv:2507.21211`).

### 3.5 Free-Choice Sensitivity Sweeps (`forge-campaign.md` Rule 4)

We will vary and report sensitivity across:
1. **Nuclear / smearing scale $r_N$:** $\{1.0\,\text{fm}, 1.2\,A^{1/3}\,\text{fm} \text{ (material nuclear radius)}, 10\,\text{fm}, 10^{-12}\,\text{m}, 10^{-10}\,\text{m}, 10^{-7}\,\text{m}\}$.
2. **Nuclear mass convention $m_N$ (in `V2`):** $\{m_p \text{ (1 nucleon)}, \bar{m}_N = m/N \text{ (per-experiment nucleus)}, 10^{-25}\,\text{kg} \text{ (heavy-nucleus order of magnitude)}\}$.
3. **Gravitational constant rounding:** exact CODATA $G^2 = 4.4546 \times 10^{-21}$ vs order-of-magnitude $10^{-20}$.
4. **Coherence lower-bound experiment & wavepacket convention:** `Gerlich '11` (`Oppenheim23NC` vs `2203.01982v1`), `Fein '19` (25 kDa, $\lambda = 133\,\text{Hz}$), `Pedalino '25` (172 kDa Na, $v \approx 160\,\text{m/s}$, $2L = 1.966\,\text{m}$, diameter $8\,\text{nm}$, $d = 133\,\text{nm}$), and `Bild '23` ($16\,\mu\text{g}$, $\lambda \sim 1\,\text{MHz}$, explicitly flagged with the acoustic-mode non-center-of-mass caveat).
5. **Dataset edition:** `arXiv:2403.08912v1` Table I vs published *Phys. Rev. Research* 6, 033076 (2024) Table I (`Monteiro '20` $N$ update).

### 3.6 Cross-Checks Against `ASSUME-4a` (Lean) and `ASSUME-6` (Master Table)

1. **`ASSUME-4a` Normalization Reconciliation:**
   - In `OppenheimDecoherenceTradeoff.lean` (discrete jump Kramers–Moyal) and `Oppenheim23NC` Eq. (23)/(69), $D_2$ carries the convention $\mathbb{E}[J(t) J(t')] = 2 D_2 \delta(t-t')$, giving the generator Schur-complement inequality $\|D_1\|^2 \le 2 D_2^{\text{Opp}} D_0$ (factor $1/2$).
   - In `ASSUME-4a` (`ContinuousClassicalQuantumTradeoff.lean`), the Fokker–Planck diffusion term $+\frac{1}{2} D_2^{\text{4a}} \partial^2 \rho$ makes $D_2^{\text{4a}}$ equal directly to the covariance growth rate $d\sigma_p^2 / dt$ ($D_2^{\text{4a}} = 2 D_2^{\text{Opp}}$), giving the generator inequality $\|D_1\|^2 / 4 \le D_2^{\text{4a}} D_0$ (factor $1/4$).
   - Because physical branch decoherence rate is $\Gamma = \frac{1}{2} (\Delta\ell)^\dagger D_0 (\Delta\ell)$, **both** conventions produce the **exact same normalization-invariant physical constant `1/8`**:
     $$\frac{(m_2 \Delta a)^2}{8} \le \sigma_{\text{cov}, p} \cdot \Gamma, \qquad \frac{\Delta a^2}{8} \le \left(\frac{\sigma_{\text{cov}, p}}{m_2^2}\right) \cdot \Gamma,$$
     which also matches `Oppenheim23NC` Eq. (35) / `2203.01982v1` Eq. (48) ($d\sigma_{\pi_\Phi}^2 / dt \ge |\langle m(x)\rangle|^2 / (8\lambda)$). We will verify this identity algebraically and numerically in `campaigns/cq_gravity_window.py` for concrete two-mass geometries (including `Westphal '21` and `Fuchs '24`).
2. **`ASSUME-6` Alignment:** Recompute and cross-check every Candidate D scalar reported in `ASSUME-6` (`Gisler '22`, `Armano '18`, `Asenbaum '17`, `Cavendish 1798`, `172 kDa Na` mass conversion, and open direct-Earth decade spans `9` and `11`).

---

## 4. Pre-Registered Fail-Closed Guards & Planned `GuardMutant` Entries

`campaigns/cq_gravity_window.py` will implement 8 fail-closed validation guards, each covered by positive and negative tests in `tests/test_cq_gravity_window.py` and an add-only `GuardMutant` appended to `guards/guard_mutation.py`:

1. `cq_window_dual_formula_parity_guard_disabled` — fails closed if any Formula A vs Formula B relative discrepancy exceeds `1e-10` or produces non-finite output.
2. `cq_window_direct_vs_differential_quarantine_guard_disabled` — fails closed if a model is marked unconditionally `excluded` using differential/space-based experiments while direct Earth-based bounds leave `upper_direct >= lower_bound`.
3. `cq_window_window_ordering_guard_disabled` — fails closed if verdict `excluded` is assigned with `upper_bound >= lower_bound` or `survives_window_open` is assigned with `upper_bound < lower_bound`.
4. `cq_window_epistemic_class_c_guard_disabled` — fails closed if the receipt omits or alters `kernel_authority == 0`, `evidence_class == "C"`, or `epistemic_status == "computed_not_proved"`.
5. `cq_window_prereg_link_guard_disabled` — fails closed if the receipt omits a valid pre-registration plan path (`docs/research/r7_assume4b_cq_window.md`) or valid pre-registration commit SHA (`>= 7` hex characters).
6. `cq_window_receipt_sha256_integrity_guard_disabled` — fails closed if `raw_output_sha256` does not match the canonical SHA-256 digest of the raw computed payload.
7. `cq_window_assume4a_constant_guard_disabled` — fails closed if any verified `ASSUME-4a` continuous CQ cross-check violates $\Delta a^2 / 8 \le (D_2 / m_2^2)\,\Gamma$ or breaks the $1/4 \to 1/8$ normalization bridge.
8. `cq_window_positive_physical_inputs_guard_disabled` — fails closed if any experiment row or model input has non-positive mass, nuclei count, force/acceleration noise, smearing radius, or coherence parameters.

---

## 5. Planned Verification Gate (Before Commit 2)

1. `python3 tools/run_tests.py` (and `python3 -m unittest discover -s tests -v` on `test_cq_gravity_window`) — all tests PASS.
2. `python3 -m guards.guard_mutation --repo . --workers 4` — 100% killed, `0` survived (including all 8 new mutants).
3. `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source` — PASS (`dependencies = []`).
4. Run `python3 -m campaigns.cq_gravity_window --json` to verify deterministic JSON receipt + SHA-256 stability across repeated invocations, then record verbatim results in this document (updating status to `COMPLETE`) and in the lane state file.
