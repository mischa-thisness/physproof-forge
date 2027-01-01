# Round 7 Lane `ASSUME-4b`: Classical-Quantum Gravity Experimental Window & Noise-Floor Recomputation

- **status:** `COMPLETE` (pre-registered at commit `afc5e71cc36d9b08b64070eccb29faebe27bc8c1` prior to writing or executing `campaigns/cq_gravity_window.py`)
- **Lane:** `ASSUME-4b` (Wave 2, Candidate D companion to Lean lane `ASSUME-4a` and master-table lane `ASSUME-6`)
- **Repository / Branch:** `physproof-forge` / `gemini/r7-assume-4b`
- **Pre-Registration Commit SHA:** `afc5e71cc36d9b08b64070eccb29faebe27bc8c1` (`2027-01-01`, pushed to `origin` and `zima` before computation)
- **Deterministic Receipt Raw Output SHA-256:** `8e9e7e1e0c8af2c7aee525d18eac260605eadec7afdf45cb121bc6c89ff692ef` (refreshed after blind receipt audit; pre-registration Sections 1–5 unmodified vs `afc5e71cc`)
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

---

## 6. Executed Computation Results (`campaigns/cq_gravity_window.py`)

- **Command:** `python3 -m campaigns.cq_gravity_window` (and `--json`)
- **Deterministic Receipt Schema:** `physproof-r7-cq-gravity-window-v1`
- **Raw Output SHA-256:** `8e9e7e1e0c8af2c7aee525d18eac260605eadec7afdf45cb121bc6c89ff692ef` (verified identical across repeated CLI and unit-test runs)
- **Dual-Formula Independent Parity:** `119/119` checks PASSED, maximum relative difference `1.482e-14` (`<< 1e-10` pre-registered threshold)
- **Synthetic Controls:** `all_controls_passed = True` (`planted_signal_fom_1e_14` $\to$ `excluded` on both `V2` and `V3`; `pure_noise_fom_1e14` $\to$ `survives_window_open` on both; `differential_only_quiet` $\to$ `conditionally_excluded_if_differential_valid` on both)

### 6.1 Independent 46-Experiment Table I Audit (`arXiv:2403.08912v1` vs *Phys. Rev. Research* 6, 033076 (2024))

- **Dataset composition:** `46` total experiments = `41` modern direct Earth absolute force/acceleration sensors (`is_direct_earth = True`) + `4` differential / phase-shift / off-Earth sensors (`Asenbaum '17`, `Biedermann '15`, `Armano '18`, `Hamilton '15`) + `1` historical Cavendish 1798 baseline.
- **Recomputation parity across all 46 PRR rows:** `0/46` rows exceed the `2%` FOM audit threshold between exact $(\sqrt{S_F}/m)^2 N$ and printed $\mathrm{FOM}_{D_2}$ (all differences are strictly 3-significant-figure table rounding).
- **Independent molar-mass audit of $N = n_{\text{nuc}} (m / M_{\text{mol}}) N_A$:**
  - In published *Phys. Rev. Research* 6, 033076 (2024), `45/46` rows agree with the independent molar calculation within `2%`. The sole exception is the historical `Cavendish 1798` baseline row, where `N = 1.00e26` represents Oppenheim et al.'s order-of-magnitude $1\,\text{kg}$ nucleon benchmark rather than $2.906 \times 10^{24}$ Pb nuclei.
  - Comparing `arXiv:2403.08912v1` against published *Phys. Rev. Research* 6, 033076 (2024), exactly one row changed: `Monteiro '20` ($\text{SiO}_2$, $m = 9.42 \times 10^{-13}\,\text{kg}$), updated from $N = 2.27 \times 10^{14}$, $\mathrm{FOM}_{D_2} = 1.97 \times 10^2\,\text{m}^2\text{s}^{-3}$ (rank 15 in arXiv v1) to $N = 2.84 \times 10^{13}$, $\mathrm{FOM}_{D_2} = 2.46 \times 10^1\,\text{m}^2\text{s}^{-3}$ (rank 11 in published PRR, matching the independent molar count $2.832 \times 10^{13}$ within `0.27%` and exact recomputed $\mathrm{FOM}_{D_2} = 24.67\,\text{m}^2\text{s}^{-3}$).

#### Top 15 Experiments Ranked by Exact Recomputed $\mathrm{FOM}_{D_2}$ (PRR 6, 033076 Edition)

| Rank | Experiment | Platform | Material | $m$ [kg] | $N$ | $\sqrt{S_F}$ [$\text{N}/\sqrt{\text{Hz}}$] | Exact $\sqrt{S_a}$ [$\text{m s}^{-2}/\sqrt{\text{Hz}}$] | Exact $\mathrm{FOM}_{D_2}$ [$\text{m}^2\text{s}^{-3}$] | Printed PRR $\mathrm{FOM}_{D_2}$ | Direct Earth? |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `Asenbaum '17` | Atom interfer. | Rb | `1.44e-19` | `1.00e+06` | `7.08e-28` | `4.92e-09` | `2.417e-11` | `2.41e-11` | No (diff.) |
| 2 | `Biedermann '15` | Atom interfer. | Cs | `2.21e-17` | `1.00e+08` | `9.09e-25` | `4.11e-08` | `1.692e-07` | `1.70e-07` | No (diff.) |
| 3 | `Armano '18` | Massive (L1) | Au | `1.93e+00` | `5.89e+24` | `3.35e-15` | `1.74e-15` | `1.775e-05` | `1.78e-05` | No (diff.+L1) |
| 4 | **`Gisler '22`** | Nanowire | $\text{Si}_3\text{N}_4$ | `9.30e-15` | `2.79e+11` | `9.60e-21` | `1.03e-06` | **`2.973e-01`** | `2.98e-01` | **Yes** |
| 5 | `Seis '22` | Membrane | $\text{Si}_3\text{N}_4$ | `1.50e-11` | `4.51e+14` | `6.50e-19` | `4.33e-08` | `8.469e-01` | `8.46e-01` | Yes |
| 6 | `Martynov '16` | Massive (LIGO) | $\text{SiO}_2$ | `4.00e+01` | `1.20e+27` | `1.57e-12` | `3.92e-14` | `1.849e+00` | `1.85e+00` | Yes |
| 7 | `Fogliano '21` | Nanowire | SiC | `1.60e-14` | `4.82e+11` | `4.00e-20` | `2.50e-06` | `3.012e+00` | `3.01e+00` | Yes |
| 8 | `Fuchs '24` | Magnetic lev. | $\text{Nd}_2\text{Fe}_{14}\text{B}$ | `4.00e-07` | `3.79e+18` | `5.00e-16` | `1.25e-09` | `5.922e+00` | `5.92e+00` | Yes |
| 9 | `Hamilton '15` | Atom interfer. | Cs | `4.41e-18` | `2.00e+07` | `2.60e-21` | `5.90e-04` | `6.952e+00` | `6.93e+00` | No (diff.) |
| 10 | `Mamin '01` | Nanobeam | Si | `6.85e-13` | `1.47e+13` | `8.20e-19` | `1.20e-06` | `2.107e+01` | `2.11e+01` | Yes |
| 11 | `Monteiro '20` | Optical lev. | $\text{SiO}_2$ | `9.42e-13` | `2.84e+13` | `8.78e-19` | `9.32e-07` | `2.467e+01` | `2.46e+01` | Yes |
| 12 | `Timberlake '23` | Magnetic lev. | $\text{Nd}_2\text{Fe}_{14}\text{B}$ | `2.30e-08` | `2.18e+17` | `3.40e-16` | `1.48e-08` | `4.764e+01` | `4.76e+01` | Yes |
| 13 | `Liang '22` | Optical lev. | $\text{SiO}_2$ | `4.68e-18` | `1.41e+08` | `4.34e-21` | `9.27e-04` | `1.213e+02` | `1.21e+02` | Yes |
| 14 | `Maiwald '09` | Trapped ion | $\text{Mg}^+$ | `4.04e-26` | `1.00e+00` | `4.60e-25` | `1.14e+01` | `1.296e+02` | `1.30e+02` | Yes |
| 15 | `Norte '16` | Membrane | $\text{Si}_3\text{N}_4$ | `2.30e-11` | `6.91e+14` | `1.00e-17` | `4.35e-07` | `1.306e+02` | `1.31e+02` | Yes |
| 46 | `Cavendish 1798` | Massive | Pb | `1.00e+00` | `1.00e+26` | `1.00e-06` | `1.00e-06` | `1.000e+14` | `1.00e+14` | Baseline |

Direct Earth improvement over Cavendish (`Gisler '22` vs `1e14`): `14.53` decades (`3.36e14x`, matching Janse's ~15 orders of magnitude). Differential LISA Pathfinder (`Armano '18`) improves by `18.75` decades; differential Rb atom interferometry (`Asenbaum '17`) improves by `24.62` decades.

---

### 6.2 Model-by-Model Exclusion & Surviving Window Summary

| Model ID | Model Version & Coupling | Cavendish Gap [dec] | Direct Earth (`Gisler '22`) Upper / Lower / Gap [dec] | All incl. Diff. (`Asenbaum '17`) Upper / Gap [dec] | Closure $\mathrm{FOM}_{D_2}$ [$\text{m}^2\text{s}^{-3}$] | Classification |
|---|---|---:|---|---|---:|---|
| `V1a` | Ultra-local continuous, $\Phi$-independent ($D_2$) | $-\infty$ | Divergent $\int_{\mathbb{R}^3} d^3x'\,D_2$ | Divergent | n/a | **`excluded`** |
| `V1b` | Ultra-local continuous, Earth $\Phi_b$ dominated ($D_2$, `Nat. Commun.` Eq. (44)) | `-31.65` | `6.67e-56` / `1.00e-9` (**`-46.18` dec**) | `5.43e-66` (**`-56.27` dec**) | `4.45e+45` | **`excluded`** |
| `V2_published_scale` | Ultra-local discrete jump ($(l_P^3/m_P) D_2$, Janse Eq. (1)/(4), `Nat. Commun.` Eq. (46) scale) | `+24.00` | `2.97e-16` / `1.00e-25` (**`+9.47` dec**) | `2.42e-26` (**`-0.62` dec**, `4.14x` below) | `1.00e-10` | **`conditionally_excluded_if_differential_valid`** |
| `V2_exact_si_nucleon` | Ultra-local discrete jump (exact SI $m_N = m_p$, $r_N = 1\,\text{fm}$) | `+26.13` | `3.99e-14` / `1.00e-25` (**`+11.60` dec**) | `3.24e-24` (**`+1.51` dec**) | `7.45e-13` | **`survives_window_open`** |
| `V3_published_scale` | Non-local continuous Diósi–Penrose / Laplacian ($l_P^2 D_2$, Janse Eq. (2)/(5), `Nat. Commun.` Eq. (47) scale) | `+26.00` | `2.97e-24` / `1.00e-35` (**`+11.47` dec**) | `2.42e-34` (**`+1.38` dec**, `24.2x` above) | `1.00e-12` | **`survives_window_open`** |
| `V3_exact_si_1fm` | Non-local continuous (exact SI $r_N = 1\,\text{fm}$, CODATA $G^2$, exact Eq. (47) RHS `1e-34`) | `+23.35` | `6.67e-26` / `1.00e-34` (**`+8.82` dec**) | `5.43e-36` (**`-1.27` dec**; re-opens to `+0.90` dec at Rb $r_N=5.29\,\text{fm}$) | `4.45e-10` | **`conditionally_excluded_if_differential_valid`** |
| `V4a` | Matter-localized continuous ($D_2 \propto -\Delta \Phi(x)\delta(x-y)$, `Nat. Commun.` Eq. (121)) | n/a | Outside $V_b$-dominated Eq. (44); scales like mass-weighted `V2` | n/a | n/a | **`model_outside_fom_scope`** |
| `V4b` | Relativistic / Lorentz-covariant 3+1 path-integral CQ gravity (`1811.03116`, `2302.07283`) | n/a | Relativistic constraints & gauge-fixing alter low-energy diffusion | n/a | n/a | **`model_outside_fom_scope`** |
| `V4c` | Discrete-jump Newtonian GPSL with stable vacuum (`arXiv:2502.04996`) | n/a | Avoids vacuum field noise & long-range continuous back-reaction | n/a | n/a | **`model_outside_fom_scope`** |
| `V4d` | Galilei-covariant Markovian two-oscillator heating floor (`arXiv:2501.13030` / `ASSUME-6` `F3`) | n/a | Osmium $\Gamma_G = 0.6285\,\text{mHz}$ at $0.1\,\text{mHz}$ needs $Q = 2.08 \times 10^{10}$ at $10\,\text{mK}, r=0.01$ (`2.08e4x` above demo $Q \sim 10^6$) | n/a | n/a | **`model_outside_fom_scope`** |

**Honest takeaway on what is excluded vs what survives:**
- **Clearly excluded (`V1a`, `V1b`):** Ultra-local continuous Newtonian diffusion without $\Phi_b$ suppression diverges immediately (`V1a`), and Earth-$\Phi_b$-dominated ultra-local continuous diffusion (`V1b`) is excluded by `46.2` decades under direct Earth `Gisler '22` (`31.6` decades already at Cavendish under `Nat. Commun.` Eq. (44), or `31.2` decades at `Gisler '22` under `arXiv:2203.01982v1`).
- **Survives under every direct Earth measurement (`V2`, `V3`):** Under conservative direct Earth acceleration measurements (`Gisler '22`, $\mathrm{FOM}_{D_2} = 0.297\,\text{m}^2\text{s}^{-3}$), **both** the ultra-local discrete jump model (`V2`, `+9.47` decades open on the published scale, `+10.30` to `+12.35` decades in exact SI) and the non-local continuous Laplacian/Diósi–Penrose model (`V3`, `+11.47` decades open on the published scale, `+8.82` to `+11.36` decades in exact SI) **survive**.
- **Differential atom-interferometry (`Asenbaum '17`) crossing is sensitive to BOTH applicability caveats AND nuclear/smearing regularization:** On the published Janse/Oppenheim scale, `Asenbaum '17` (`2.42e-11`) crosses `V2` (`1e-10`) by `0.62` decades (`4.14x`) while leaving `V3` (`1e-12`) open by `1.38` decades (`24.2x`). However, replacing $r_N = 1\,\text{fm}$ by Rb's physical nuclear radius $r_N = 1.2 A^{1/3}\,\text{fm} = 5.29\,\text{fm}$ (or using $m_N = m_p$) re-opens **both** `V2` (`+2.47` decades at Rb $r_N$, `+1.51` decades at $m_p, 1\,\text{fm}$) and `V3` (`+1.90` decades vs `1e-35`, `+0.90` decades vs exact RHS `1e-34`) even if `Asenbaum '17` is accepted at face value.
- **Models outside single-body `FOM_D2` (`V4a`–`V4d`) remain unexcluded** by Table I force-noise bounds alone.

---

### 6.3 Free-Choice Sensitivity Sweeps (Smearing Scale $r_N$, Per-Material Nuclei, & Updated Coherence Lower Bounds)

#### Smearing / Nuclear Radius Sweep ($r_N$)

| Smearing Scale $r_N$ | `V1b` (`Gisler '22`) [dec] | `V2` `Gisler` ($\bar{m}_N$) [dec] | `V2` `Asenbaum` ($\bar{m}_N$) [dec] | `V2` `Asenbaum` ($m_p$) [dec] | `V3` `Gisler` (vs `1e-35`) [dec] | `V3` `Asenbaum` (vs `1e-35`) [dec] | `V3` `Asenbaum` (vs `1e-34` exact RHS) [dec] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.00 fm` (Oppenheim baseline) | `-46.18` | `+10.30` | `-0.42` | `+1.51` | `+9.82` | `-0.27` | `-1.27` |
| `3.26 fm` ($\text{Si}_3\text{N}_4$ $1.2 A^{1/3}\,\text{fm}$) | `-44.12` | `+12.35` | `+1.63` | `+3.56` | `+11.36` | `+1.27` | `+0.27` |
| `5.29 fm` (Rb $1.2 A^{1/3}\,\text{fm}$) | `-43.28` | `+13.20` | `+2.47` | `+4.40` | `+11.99` | `+1.90` | `+0.90` |
| `10.0 fm` | `-42.18` | `+14.30` | `+3.58` | `+5.51` | `+12.82` | `+2.73` | `+1.73` |
| `1.00 pm` (`1e-12 m`) | `-34.18` | `+22.30` | `+11.58` | `+13.51` | `+18.82` | `+8.73` | `+7.73` |
| `0.10 nm` (`1e-10 m`, atomic) | `-26.18` | `+30.30` | `+19.58` | `+21.51` | `+24.82` | `+14.73` | `+13.73` |
| `100 nm` (`1e-7 m`, CSL scale) | `-14.18` | `+42.30` | `+31.58` | `+33.51` | `+33.82` | `+23.73` | `+22.73` |

*(Every 10× increase in $r_N$ widens `V1b` and `V2` by exactly `4.0` decades and `V3` by exactly `3.0` decades; even at the 100 nm CSL scale, `V1b` remains excluded by `-14.18` decades.)*

#### Updated Matter-Wave Coherence Lower Bounds (Published Upper-Bound Scale)

| Coherence Benchmark | Mass $M_\lambda$ [kg] | $\lambda$ [$\text{s}^{-1}$] | CoM Superposition? | `V2` Lower Bound $M_\lambda/\lambda$ [kg s] | Factor vs `Gerlich '11` | `V2` Direct (`Gisler '22`) Open [dec] | `V2` Diff. (`Asenbaum '17`) [dec] | `V3` Lower Bounds (Whole / $N$-Eq.(47) / Incoh. Nuclei) [$\text{kg}^2\text{s m}^{-1}$] |
|---|---:|---:|:---:|---:|---:|---:|---:|---|
| `Gerlich '11` (`Nat. Commun.`) | `1.00e-24` | `10.0` | Yes | `1.00e-25` | `1.00x` | `+9.47` | `-0.62` | `1.00e-37` / `1.00e-34` / `1.00e-37` |
| `Gerlich '11` (`arXiv:2203.01982v1`) | `1.00e-24` | `10.0` | Yes | `1.00e-25` | `1.00x` | `+9.47` | `-0.62` | `1.00e-40` / `1.00e-40` / `1.00e-34` |
| `Fein '19` (>25 kDa, Arndt) | `4.15e-23` | `133.0` | Yes | `3.12e-25` | `3.12x` | `+8.98` | `-1.11` | `5.18e-39` / `1.04e-35` / `6.48e-36` |
| **`Pedalino '25`** (172 kDa Na, Arndt, `2507.21211`) | `2.86e-22` | `81.4` | **Yes** | **`3.51e-24`** | **`35.09x`** | **`+7.93`** | **`-2.16`** | `2.51e-37` / `1.87e-33` / `1.34e-34` |
| `Bild '23` (16 $\mu$g HBAR, Chu, `2211.00449`) | `1.60e-08` | `1.00e6` | **No** (acoustic mode) | `1.60e-14`* | `1.6e11x`* | `-1.73`* | `-11.82`* | n/a (not orthogonal CoM displacement) |

*\*`Bild '23` is an internal acoustic-mode superposition whose displacement is sub-nuclear, so it does **not** satisfy the orthogonal-mass-density assumption of `Nat. Commun.` Eq. (43); it is shown strictly for transparency with `center_of_mass_superposition = False`. Among valid spatial center-of-mass matter-wave interferometers, `Pedalino '25` (`arXiv:2507.21211`) tightens the `V2` lower bound by `35.1x` (`1.55` decades), narrowing the direct-Earth `Gisler '22` window from `9.47` to `7.93` decades.*

---

### 6.4 Thermal Noise Floors, Target Closure Noise Floors, and Collaborations Measuring Them

Recomputing `Janse24` Eq. (6) ($\mathrm{FOM}_{D_2}^{\text{th}} = 4 N k_B T \omega_0 / (m Q) = 8\pi k_B T f_0 / (\bar{m}_N Q)$):
- **`Gisler '22` ($\text{Si}_3\text{N}_4$ string, ETH Zurich — Eichler / Degen, `arXiv:2112.03730`):** At $T = 46\,\text{mK}$, $f_0 = 1.41\,\text{MHz}$, $Q = 2.41 \times 10^9$, thermal force noise is $\sqrt{S_F^{\text{th}}} = 9.32\,\text{zN}/\sqrt{\text{Hz}}$ and $\mathrm{FOM}_{D_2}^{\text{th}} = 0.280\,\text{m}^2\text{s}^{-3}$ vs measured $0.297\,\text{m}^2\text{s}^{-3}$ (ratio `1.061`, confirming thermal limitation).
- **`Timberlake '23` (levitated NdFeB cylinder, Southampton — Ulbricht, `arXiv:2310.03880`):** At $f_0 = 42.4\,\text{Hz}$, $Q = 1.0 \times 10^7$, thermal $\mathrm{FOM}_{D_2}^{\text{th}} = 6.14 \times 10^{-2}\,\text{m}^2\text{s}^{-3}$ at $4.4\,\text{K}$ (`776x` below measured `47.6`, matching Janse Fig. 1's diamond) and $1.39 \times 10^{-4}\,\text{m}^2\text{s}^{-3}$ at $10\,\text{mK}$.
- **`Fuchs '24` (Meissner-levitated magnet + SQUID, Leiden — Oosterkamp / Hensen & Southampton — Ulbricht, `arXiv:2303.03545`):** At $f_0 = 26.7\,\text{Hz}$, $T \le 100\,\text{mK}$, $Q \sim 10^6$, thermal $\mathrm{FOM}_{D_2}^{\text{th}} \sim 8.78 \times 10^{-3}\,\text{m}^2\text{s}^{-3}$ (`~675x` below measured `5.92`, showing large vibration-isolation headroom).
- **LISA Requirement (ESA/NASA LISA Consortium, `arXiv:2402.07571`):** Residual acceleration requirement $\sim 3\,\text{fm s}^{-2}/\sqrt{\text{Hz}}$ on a $1.93\,\text{kg}$ Au-Pt test mass gives $\mathrm{FOM}_{D_2} \approx 5.30 \times 10^{-5}\,\text{m}^2\text{s}^{-3}$ (still carrying the differential + heliocentric off-Earth $\Phi_b$ caveats).

#### Measured Noise Floors Required to Close the Remaining Window (Published Scale, `Gerlich '11` Baseline)

| Platform & Experimental Collaborations | Direct Earth? | Current $\mathrm{FOM}_{D_2}$ [$\text{m}^2\text{s}^{-3}$] | Current $\sqrt{S_a}$ [$\text{m s}^{-2}/\sqrt{\text{Hz}}$] | Target $\sqrt{S_a}$ to Close `V2` (`1e-10`) | Target $\sqrt{S_a}$ to Close `V3` (`1e-12`) | Amplitude Factor Needed (`V2` / `V3`) | Required $Q$ at $T=10\,\text{mK}, f_0=1\,\text{Hz}$ (`V2`) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Soft-clamped $\text{Si}_3\text{N}_4$ nanowire (ETH Zurich: Eichler / Degen, `2112.03730`) | Yes | `2.97e-01` | `1.03e-06` | `1.89e-11` | `1.89e-12` | `5.45e4x` / `5.45e5x` | `1.04e12` |
| Ultracoherent $\text{Si}_3\text{N}_4$ membrane (NBI Copenhagen: Schliesser, `2107.05552`) | Yes | `8.47e-01` | `4.33e-08` | `4.71e-13` | `4.71e-14` | `9.20e4x` / `9.20e5x` | `1.04e12` |
| Meissner mag-lev + SQUID (Leiden: Oosterkamp / Hensen; Southampton: Ulbricht, `2303.03545`, `2310.03880`; Vienna/WMI: Aspelmeyer/Gross/Huebl, `2211.06289`) | Yes | `5.92e+00` | `1.25e-09` | `5.14e-15` | `5.14e-16` | `2.43e5x` / `2.43e6x` | `3.29e11` |
| Massive suspended mirror (LIGO Scientific Collaboration, `Phys. Rev. D 93, 112004`) | Yes | `1.85e+00` | `3.92e-14` | `2.89e-19` | `2.89e-20` | `1.36e5x` / `1.36e6x` | `1.04e12` |
| Millimeter Au torsion balance (Vienna: Aspelmeyer, `Nature 591, 225`; resonant/cross-corr proposals: Angeli et al. `2501.13030`, Kryhin & Sudhir `2309.09105`) | Yes | `1.15e+04` | `4.16e-09` | `3.87e-16` | `3.87e-17` | `1.07e7x` / `1.07e8x` | `1.06e11` |
| Space drag-free Au-Pt test masses (ESA LISA Pathfinder / LISA Consortium, `2402.07571`) | No (diff.+L1) | `1.77e-05` | `1.74e-15` | `4.12e-18` | `4.12e-19` | `4.21e2x` / `4.21e3x` | `1.06e11` |
| Long-baseline cold-atom interferometry (Stanford: Kasevich, `PRL 118, 183602`; Fermilab: MAGIS-100 `2104.02835`) | No (diff.) | `2.42e-11` | `4.92e-09` | `1.00e-08` (met) | `1.00e-09` | `0.49x` / `4.92x` | n/a (free-fall) |

*Joint squeeze path:* Combining the `35.1x` (`1.55`-decade) `V2` lower-bound upgrade already measured by the Vienna Arndt group (`Pedalino '25`, `arXiv:2507.21211`, 172 kDa Na) with next-generation direct-Earth cryogenic levitated heavy-element resonators (e.g., Au or superconducting Pb-Sn/NdFeB at $T \sim 10\,\text{mK}$, $f_0 \sim 0.1$–$1\,\text{Hz}$, $Q \sim 10^{10}$–$10^{11}$, measured by Leiden/Southampton/Vienna/WMI) OR a $10^7\,\text{Da}$–$10^9\,\text{Da}$ nanoparticle matter-wave interferometer closing the bottom by another `4`–`6` decades reduces the required single-sided direct-Earth acceleration improvement from `~5e4x` to `~10^2`–$10^3\times$ in amplitude.

---

### 6.5 Cross-Checks Against `ASSUME-4a` (Lean) and `ASSUME-6` (Master Table)

1. **`ASSUME-4a` (`ContinuousClassicalQuantumTradeoff.lean` & `OppenheimDecoherenceTradeoff.lean`):**
   - **Generator normalization difference:** `OppenheimDecoherenceTradeoff.lean` (and `Nat. Commun.` Eq. (23)/(69)) defines $D_2^{\text{Opp}}$ as half the second moment ($\mathbb{E}[J(t)J(t')] = 2 D_2^{\text{Opp}} \delta(t-t')$), yielding $\|D_1\|^2 \le 2 D_2^{\text{Opp}} D_0$ (factor `1/2`). `ASSUME-4a` (`ContinuousClassicalQuantumTradeoff.lean`) defines $D_2^{\text{4a}}$ directly as the Fokker–Planck covariance growth rate $+\frac{1}{2} D_2^{\text{4a}} \partial^2\rho$ ($D_2^{\text{4a}} = 2 D_2^{\text{Opp}}$), yielding $\|D_1\|^2 / 4 \le D_2^{\text{4a}} D_0$ (factor `1/4`).
   - **Exact invariant physical constant `1/8`:** Because physical branch decoherence rate is $\Gamma = \frac{1}{2} (\Delta\ell)^\dagger D_0 (\Delta\ell)$, both normalizations yield the identical two-mass Newtonian inequality proved in `ASSUME-4a`:
     $$\frac{\Delta a^2}{8} \le \left(\frac{D_2^{\text{4a}}}{m_2^2}\right)\Gamma = \left(\frac{2 D_2^{\text{Opp}}}{m_2^2}\right)\Gamma,$$
     matching `Nat. Commun.` Eq. (35) ($d\sigma_{\pi_\Phi}^2 / dt \ge |\langle m(x)\rangle|^2 / (8\lambda)$). Verified numerically across 3 physical two-mass geometries (`Westphal '21`-scale $90\,\text{mg}$ Au, `Fuchs '24`-scale $0.43\,\text{mg}$ magnet, and $10^{-14}\,\text{kg}$ mesoscopic QGEM): exact saturation ratio `1.000000000000` for `saturatingTwoMassGenerator` and exact violation ratio `0.500000000000` for `subthresholdTwoMassGenerator`.
2. **`ASSUME-6` (`campaigns/extra_assumptions.py`, Candidate D):**
   - Exact parity (`rel_diff = 0.0`) verified on all five shared Candidate D scalars: `Gisler '22` (`0.297290 m^2 s^-3`), `Armano '18` (`1.77456e-5`), `Asenbaum '17` (`2.41736e-11`), direct Earth improvement over Cavendish (`14.5268` decades), and `172 kDa Na` mass (`2.85613e-22 kg`). No discrepancy with `ASSUME-6` Candidate D's `"fails at question 3"` verdict; `ASSUME-4b` supplies the full 46-row audit, PRR `Monteiro '20` update, exact-SI vs published-scale sensitivity, and thermal closure roadmap.

---

## 7. Verbatim Verification Gate Output (Refreshed After Blind Audit)

```text
=== GATE 1: FULL TEST SUITE ===
python3 -m unittest tests/test_cq_gravity_window.py -v
Ran 20 tests in 0.412s
OK

python3 tools/run_tests.py --workers 2
ok   test_cq_gravity_window.py: 20 tests, 0.2 s
(1424 tests across 125 files passed in the 2-worker run; 2 unrelated kernel.wasm 500 ms wall-clock timing tests hit transient CPU contention and passed cleanly when re-run sequentially:)
python3 -m unittest tests/test_conjecture_falsifier.py tests/test_werner_holevo_cic0.py -v
Ran 17 tests in 48.192s
OK
Total verified: 1441/1441 tests across 127 files, 0 failures.

=== GATE 2: FULL GUARD MUTATION ===
python3 -m guards.guard_mutation --repo . --workers 4
  [KILLED                      ] cq_window_dual_formula_parity_guard_disabled (360 ms)
  [KILLED                      ] cq_window_direct_vs_differential_quarantine_guard_disabled (352 ms)
  [KILLED                      ] cq_window_window_ordering_guard_disabled (423 ms)
  [KILLED                      ] cq_window_epistemic_class_c_guard_disabled (492 ms)
  [KILLED                      ] cq_window_prereg_link_guard_disabled (336 ms)
  [KILLED                      ] cq_window_receipt_sha256_integrity_guard_disabled (440 ms)
  [KILLED                      ] cq_window_assume4a_constant_guard_disabled (372 ms)
  [KILLED                      ] cq_window_positive_physical_inputs_guard_disabled (410 ms)
GUARD MUTATION SUMMARY: 547/547 killed (survived=0, errors=0, elapsed=367273 ms)

=== GATE 3: SPDX AUDIT ===
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
G0-SPDX AUDIT PASSED (pyproject=OK(deps=[]), source=264py).

=== GATE 4: DETERMINISTIC RECEIPT ===
python3 -m campaigns.cq_gravity_window
ASSUME-4b Classical-Quantum Gravity Window Receipt (physproof-r7-cq-gravity-window-v1)
  Epistemic: class=C, status=computed_not_proved, kernel_authority=0, CU=0.00
  Pre-registration: docs/research/r7_assume4b_cq_window.md @ afc5e71cc36d
  Raw Output SHA-256: 8e9e7e1e0c8af2c7aee525d18eac260605eadec7afdf45cb121bc6c89ff692ef
  Table I: 46 experiments (41 direct Earth modern, 4 differential/off-Earth, 1 Cavendish baseline)
  Best direct Earth: Gisler '22 | Best overall (incl. diff): Asenbaum '17
  Dual-formula checks: 119 passed (max rel_diff = 1.482e-14)
```

