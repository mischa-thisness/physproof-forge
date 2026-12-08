# Wave 2 physproof-forge: Theory-Discovery & Multi-Experiment Falsification Engine

**As of:** 2026-12-08 · **Evidence Grade:** A · **Confidence:** 92% · **Tier:** Deep · **Mode:** Hybrid · **Compute:** Subscription-Only · **Session:** DR-20261208-D203 · **Council Charter:** [CNL-20261208-2E61](../council/CNL-20261208-2E61_wave2_physproof_forge_charter.md)

## Top-Line Summary

Wave 2 of `physproof-forge` is feasible on solo compute (local RTX 5090 Laptop 24.4 GB + 8-way batched Colab High-RAM at ≤ 12 CU/day + Antigravity subscription) only when scoped to grammar-bounded SMEFT/WET Wilson-coefficient and tree-level UV template search, permissive multi-experiment correlated likelihoods, and a strict 3-class Lean 4.36 verification boundary rather than Mathematica-free 1-loop UV compilation or floating-point rubber-stamping. Before activating autonomous runs, two mandatory prerequisites must land: replacing the stale 2020 Muon g-2 baseline in [`MuonGMinus2Test.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean) (whose 5.1–5.2σ tension vanished in the 2025 WP25 update) and enforcing a Two-Repo SPDX Firewall that keeps CC-BY-4.0, GPL-3.0, and custom-arXiv-clause assets strictly outside CC0-1.0 `PhysProof`.

## Evidence Grade & Methodology

| Dimension | Audited Value |
|---|---|
| **Evidence Grade** | **A** (overall confidence **92%**) |
| **Freshness Cutoff** | `2026-12-08` (primary 2024–2026 literature, live repo/PyPI/API probes, local Lean/Python inspection) |
| **Claims Audited** | **54 claims** across 4 specialist scout tracks + Disconfirmation Skeptic: **38 verified**, **8 corroborated**, **8 contested-and-resolved**, **0 refuted**, **0 unverified** |
| **Citation Hygiene** | **0 circular citation-laundering flags**; 6 major Phase 3 primary-source upgrades (`Matchmakereft` `init_mm.py`, WP25 `arXiv:2505.21476`, DESI DR1 `CC-BY-4.0`, HEPData `terms.html`, `LLM-SRBench` exact `31.5%`, `DiscoverPhysics` `≤ 50%`) |
| **Source Base** | **76 deduplicated base track sources** (**98.7%** primary/academic/local/internal: 32 `primary`, 26 `academic`, 14 `local_code`, 3 `prior_record`, 1 `secondary` `search_snippet` with core claims upgraded in Phase 3) expanded to **156 unique verified URLs** in the Appendix |
| **Compute Policy** | **100% Antigravity Subscription-Only** (\$0 external research or LLM API spend) |

---

## Key Findings

### 1. The Lagrangian-to-Numbers Compiler & Certified Lean 4.36 Bridge

#### 1.1 Permissive Python EFT Spine vs. the Missing 1-Loop UV-to-SMEFT Middle

A Mathematica-free, MIT/Apache-2.0 Python EFT toolchain exists as of December 2026 for operator-basis generation, UV renormalizable RGEs, and SMEFT/WET phenomenology, **but it does not perform automated 1-loop UV-Lagrangian-to-SMEFT matching** (contested-and-resolved across `wilson` stack vs. `Matchmakereft` inspection). Every mature 1-loop UV-to-SMEFT matcher violates either the permissive-license requirement or the Mathematica-free requirement:

| Tool | Verified Version & Activity | License (SPDX) | Runtime / Dependency Constraint | Wave 2 Role |
|---|---|---|---|---|
| [AutoEFT](https://gitlab.com/auto_eft/autoeft) ([PyPI](https://pypi.org/pypi/autoeft/json)) | v1.0.1 (2024-05-02; CPC 2024 [arXiv:2309.15783](https://arxiv.org/abs/2309.15783)) | MIT | Pure Python; pins `pydantic~=1.9` (Pydantic v1) | **Core Stage 1** grammar generator in isolated subprocess venv |
| [BasisGen](https://github.com/jccriado/basisgen) | v1.0.4 (2026-12-04) | MIT | Zero external PyPI dependencies | **Core Stage 1** group-theoretic EFT operator enumerator |
| [PyR@TE 3](https://github.com/LSartore/pyrate) | v3.0.1 (2024-05-02) | Apache-2.0 | Pure Python 3; 1–3 loop gauge/Yukawa RGEs | **Core Stage 1–2** renormalizable UV RGE generator |
| [wilson](https://github.com/wilson-eft/wilson) | v2.5.2 (2026-12-01) | MIT | Absorbed deprecated standalone [wcxf-python](https://github.com/wcxf/wcxf-python) v1.6.2 | **Core Stage 2** WCxf SMEFT/WET running & matching |
| [flavio](https://github.com/flav-io/flavio) | v2.8.0 (2026-12-07) | MIT | CPU Python/NumPy/SciPy; flavour, EWPO, Higgs | **Core Stage 2** observable engine (CPU-bound) |
| [smelli](https://github.com/smelli/smelli) | v2.4.3 (2026-12-07) | MIT | Built on `flavio`/`wilson` | **Core Stage 2** global SMEFT likelihood engine |
| [GAMBIT](https://github.com/GambitBSM/gambit) + GUM ([arXiv:2107.00030](https://arxiv.org/abs/2107.00030)) | v2.7.1 (2026-12-08) | BSD-3-Clause (+ Apache-2.0 contrib) | Heavy C++ build; `gum/gum.py` maps symbolic models; do not confuse with unrelated AGPL-3.0 PyPI genomics package `gambit` | **Optional Off-Kernel** global-fit cross-check backend |
| [Matchmakereft](https://gitlab.com/m4103/matchmaker-eft) ([PyPI](https://pypi.org/project/matchmakereft/)) | v1.1.4 (2026-07-13; active 2026-11-11; [arXiv:2112.10787](https://arxiv.org/abs/2112.10787)) | GPL-3.0-or-later ([`setup.py`](https://gitlab.com/m4103/matchmaker-eft/-/blob/stable/setup.py)) | Invokes `qgraf`, `form`, `FeynRules`, and `WolframScript` ([`init_mm.py`](https://gitlab.com/m4103/matchmaker-eft/-/blob/stable/matchmakereft/libs/init_mm.py)) | **Quarantined External Oracle** (WCxf JSON only if Wolfram licensed) |
| [Matchete](https://gitlab.com/matchete/matchete) | v0.6.1 (2026-10-16; active 2026-12-08) | GPL-3.0 | Proprietary Mathematica kernel; 2026 UFO export ([arXiv:2609.28619](https://arxiv.org/abs/2609.28619)) & 4D→3D `Matchotter` ([arXiv:2604.21972](https://arxiv.org/abs/2604.21972)) | **Quarantined External Oracle** (out-of-process only) |
| [FeynRules](https://github.com/FeynRules/FeynRules) | fr-2.3.49 (2026-06-17) | GPL-3.0 | Proprietary Mathematica kernel | **Quarantined External Oracle** |
| [RGBeta](https://github.com/aethomsen/RGBeta) / [DsixTools](https://github.com/DsixTools/DsixTools) | v1.2 (2024-08-13) / v2.1 (2026-06-29) | MIT / `spdx=null` (no `LICENSE`) | Proprietary Mathematica kernel; `DsixTools` lacks legal grant | **Exclude** (`DsixTools` blocked; `RGBeta` superseded by `PyR@TE 3`) |
| [CLASS](https://github.com/lesgourg/class_public) (`classy`) | v3.4.5 / 3.4.5.0 (2026-12-05) | LGPL-3.0-or-later | Standard LGPL-3.0 C/Cython solver | **Off-Kernel Subprocess** Boltzmann solver (preferred over CAMB) |
| [CAMB](https://github.com/cmbant/CAMB) / [Cobaya](https://github.com/CobayaSampler/cobaya) | v2.0.5 (2026-11-27) / v3.6.2 (2026-03-27) | `LicenseRef-LGPLv3-arxiv` (+ `LicenseRef-GFDL-1.3-or-later` on Cobaya) | Non-OSI clause mandates arXiv submission before/with journal submission + bug reporting | **Quarantined Opt-In Subprocess** only; never bundle |

**Engineering decision:** Wave 2's core MIT engine searches **SMEFT/WET Wilson-coefficient space** and **algebraic tree-level UV integrating-out templates** (`AutoEFT`/`BasisGen`/SymPy → `wilson` → `flavio`/`smelli`). General 1-loop UV-to-SMEFT matching stays an optional out-of-process adapter emitting WCxf JSON only when an operator supplies a licensed Wolfram Engine.

#### 1.2 Lean 4.36 Ecosystem Parity & The Strict 3-Class Kernel Boundary

Local `PhysProof` ([`TRUST.md`](https://github.com/mischa-thisness/PhysProof/blob/main/TRUST.md), Lean `v4.36.0`, CC0-1.0, 1,663 project + 94 vendored modules, `maxHeartbeats = 500000` in [`lakefile.toml`](https://github.com/mischa-thisness/PhysProof/blob/main/lakefile.toml), 0 forbidden escape hatches, `native_decide ≤ 24` confined to 6 `GapCorrectness*` files) shares exact `v4.36.0` toolchain parity with three active external Lean 4 physics/numeric projects:

- **[Physlib](https://github.com/leanprover-community/physlib)** (formerly HepLean/PhysLean; Apache-2.0, 941 stars, Lean `v4.36.0`): formalizes `StandardModel/AnomalyCancellation`, `BeyondTheStandardModel/{GeorgiGlashow,PatiSalam,RHN,Spin10,TwoHDM}`, `QFT/AnomalyCancellation`, `LatticeQFT`, and `Cosmology/FLRW`. Recent 2026 work proved Lean 4 can discover real physics literature bugs—identifying a 2006 2HDM stability error ([arXiv:2603.08139](https://arxiv.org/abs/2603.08139)) and demonstrating SU(5) ITP-API model scanning ([arXiv:2603.28406](https://arxiv.org/abs/2603.28406), [arXiv:2610.14059](https://arxiv.org/abs/2610.14059)).
- **[LeanCert](https://github.com/alerad/leancert)** (Apache-2.0, 53 stars, Lean `v4.36.0`), **[FloatLib](https://github.com/lean-dojo/FloatLib)** (MIT, 102 stars, Lean `v4.36.0`), and **[girving/interval](https://github.com/girving/interval)** (Apache-2.0, 29 stars, Lean `v4.35.0`): provide certified bounds on `exp`/`sin`/`cos`, IEEE-754/posit refinement, and conservative 64+64 software intervals avoiding untrusted Lean `Float`. Direct audit of [`soundness-guard.yml`](https://github.com/alerad/leancert/blob/main/.github/workflows/soundness-guard.yml) confirmed `LeanCert` strictly bans user axioms and all non-allowlisted `sorry`s, with one CI-allowlisted `sorry` stub in `LeanCert/CertifiedBounds/Li2.lean` (statement-identity-checked against `Li2Verified`).

**Anti-bloat and anti-theater rule:** Checking untrusted C++/Python floats (`wilson`, `CLASS`, `pyhf`) inside `Measurement.interval` degenerates into arithmetic-replay certification theater (proving only an inequality on an unverified float, not derivation from a Lagrangian), while wholesale vendoring of `physlib` + `leancert` threatens PhysProof's `0-sorry-def` hygiene and `≤ 12 CU/day` Colab High-RAM budget. Moreover, [`guards/rsi_guard.py`](../../guards/rsi_guard.py) enforces `IMMUTABLE_PREFIXES = ('PhysProof/Validation/', 'PhysProof/Util/', '.github/')` and transitive `statement_and_defs_sha256` pinning. Autonomous Wave 2 outputs must therefore emit exclusively under `PhysProof/Targets/TheoryCerts/<TheoryId>/` following a strict 3-class boundary:

| Class | Trust & Dependency Tier | What Gets Certified | Existing Local Precedent |
|---|---|---|---|
| **Class A (Zero-Mathlib Kernel)** | `import Init` only; `decide` / `norm_num` / `linarith`; **0 new `native_decide`** | Gauge & gravitational anomaly cancellation over `Z`/`Q`; rational Cholesky/SOS tree-level positivity & perturbative unitarity cones (cf. 2026 SMEFT curved positivity cones [arXiv:2611.26692](https://arxiv.org/abs/2611.26692), 2HDM stability [arXiv:2603.08139](https://arxiv.org/abs/2603.08139)); bit-exact `Q_SCALE = 2^20` `Int.ediv` shard enclosures; `EmpiricalDischarge.withinBandQ` / `Measurement.falsifies`; E4 `DyadicLBInt` supermartingales | [`MicroKernel.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/RawData/MicroKernel.lean) (1,312L); [`q411_crown.py`](../../control/q411_crown.py) + [`emit_lean_shards.py`](../../control/emit_lean_shards.py); [`EmpiricalDischarge.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/EmpiricalDischarge.lean) |
| **Class B (Thin Isolated Mathlib)** | Per-target `assert_pure_kernel`; **no wholesale vendoring** (cherry-pick audited 0-sorry slices only after CU benchmark) | Closed-form perturbative & transcendental (`log`/`exp`/`zeta`) analytic bounds and low-dimensional Taylor/Picard RGE tubes | [`QCDTwoLoopRunning.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/QCDTwoLoopRunning.lean) (1,454L); `QEDThreeLoopClosedForm.lean` (634L) |
| **Class C (Strictly Off-Kernel Oracle)** | Untrusted MIT `physproof-forge` runtime + signed PPLE v1 provenance receipt (explicitly labeled non-kernel) | Stiff Einstein-Boltzmann hierarchies (`CLASS`), 2499-parameter 2-loop matching (`Matchmakereft`/`Matchete`), non-perturbative hadronic form factors (`flavio`/`smelli`), LHC HistFactory/MC (`pyhf`), global MCMC/NS fits (`GAMBIT`) | [`PPLE_V1_SPEC.md`](https://github.com/mischa-thisness/physproof-live/blob/main/docs/PPLE_V1_SPEC.md) + [`verify_cert.py`](../../control/verify_cert.py) |

---

### 2. Occam's Razor (Anti-Epicycle) Scoring & Statistical Firewalls

#### 2.1 Permissive Nested Sampling & MDL Stack (and License Landmines)

Primary license inspection exposed three hard incompatibilities in widely used model-selection libraries and identified five clean permissive replacements:

- **Permissive Solo Stack (Adopt):**
  - **[BlackJAX](https://github.com/blackjax-devs/blackjax/blob/main/blackjax/ns/nss.py) v1.7.1** (Apache-2.0, 2026-10-02): ships native GPU-vectorized Nested Slice Sampling (`blackjax.ns.nss`, implementing Yallup, Kroupa & Handley 2026 [arXiv:2601.23252](https://arxiv.org/abs/2601.23252)) with covariance-shaped hit-and-run and slice-within-Gibbs (`build_swig_kernel`) kernels.
  - **[jaxns](https://github.com/Joshuaalbert/jaxns) v3.0.0** (Apache-2.0, 2026-09-30): alternative native JAX nested sampler.
  - **[nautilus-sampler](https://github.com/johannesulf/nautilus/releases/tag/v1.0.6) v1.0.6** (MIT, 2025-12-29; Lange 2023 MNRAS [DOI 10.1093/mnras/stad2441](https://doi.org/10.1093/mnras/stad2441), 310 cites): neural-proposal Importance Nested Sampling reusing **100% of likelihood evaluations** with periodic wrapping and fixed vectorization+parallelization (`#69`).
  - **[dynesty](https://github.com/joshspeagle/dynesty/releases/tag/v3.2.0) v3.2.0** (MIT, released 2026-11-10): fixes substantial evidence-uncertainty misestimation present in Speagle (2020) ([arXiv:1904.02180](https://arxiv.org/abs/1904.02180)) for dynamic nested sampling.
  - **[anesthetic](https://github.com/handley-lab/anesthetic/blob/master/anesthetic/samples.py) v2.16.0** (MIT, 2026-08-31): computes Bayesian Model Dimensionality (`d_G()`, twice the posterior variance of Shannon information per Handley & Lemos [arXiv:1903.06682](https://arxiv.org/abs/1903.06682)), KL divergence (`D_KL()`), and nested-sampling `logZ()` uncertainty propagation.
- **Legally Blocked / Quarantined (Do Not Vendor):**
  - **[PolyChordLite](https://github.com/PolyChord/PolyChordLite/blob/master/LICENCE):** proprietary non-commercial license ("solely for academic, research and other similar non-commercial uses"); PyPI `pypolychord` 1.15.1 stagnant since 2019.
  - **[UltraNest](https://github.com/JohannesBuchner/UltraNest/blob/master/LICENSE) v4.6.3:** copyleft `GPL-3.0-only` (2026-10-13; see also Buchner 2023 [DOI 10.1214/23-ss144](https://doi.org/10.1214/23-ss144) and Ashton et al. 2022 [DOI 10.1038/s43586-022-00121-x](https://doi.org/10.1038/s43586-022-00121-x)).
  - **[DeaglanBartlett/ESR](https://github.com/DeaglanBartlett/ESR):** root `LICENSE` is absent (GitHub `license=null`, HTTP 404), although `setup.py` line 9 declares `license='MIT licence'`. **Resolution:** clean-room re-implement the published IEEE TEVC Minimum Description Length (MDL) objective ([DOI 10.1109/tevc.2023.3280250](https://doi.org/10.1109/tevc.2023.3280250), 139 cites) in MIT `physproof-forge` rather than vendoring `ESR` source.

#### 2.2 Multi-Diagnostic Anti-Epicycle Scoring

No single scalar metric provides an objective, prior-free, grammar-free Occam's razor. Four primary counter-results dictate Wave 2's scoring design:

1. **Prior-Volume Reversals:** The *Bayes Factor Reversal Paradox* ([arXiv:2511.22152](https://arxiv.org/abs/2511.22152); peer-reviewed companion [DOI 10.1214/26-bjps657](https://doi.org/10.1214/26-bjps657)) proves that even at realistic finite sample sizes for any 0.05-significant two-sided result, modest prior-variance shifts flip Bayes factors from favoring BSM to favoring the Standard Model. **Mitigation:** mandatory `±1 decade` prior-scale sensitivity sweeps on `log B_10`, paired with profile-likelihood `Δχ²` and `anesthetic` effective constraint dimension `d_G`.
2. **Mode Collapse & GPU Host-Callback Bottlenecks:** *Mode Collapse in Nested Sampling* ([arXiv:2606.22929](https://arxiv.org/abs/2606.22929), 2026-06-22 preprint) models live-point mode die-out via a neutral Moran process and derives a minimum live-point rule. Moreover, `blackjax.ns.nss` GPU acceleration only applies to fully JAX/XLA-native likelihoods (`candl`, `jax-cosmo`, JAX `pyhf`, neural surrogates); wrapping CPU-bound legacy codes (`wilson`/`flavio`/`CLASS`) via host callbacks collapses GPU throughput. **Mitigation:** route native JAX likelihoods to `blackjax.ns.nss` with `arXiv:2606.22929` live-point floors, and route CPU likelihoods to MIT `nautilus-sampler` v1.0.6 / `dynesty` v3.2.0.
3. **Grammar-Relativity of MDL:** True Kolmogorov complexity is formally proven uncomputable inside [`KolmogorovUncomputable.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Foundations/AlgorithmicInfo/KolmogorovUncomputable.lean) (1,113L). Practical MDL scores are explicitly reported as **grammar-relative** bit lengths under a fixed, version-pinned `AutoEFT`/`BasisGen` operator alphabet—never as universal complexity.

#### 2.3 Look-Elsewhere Control, Anytime-Valid E-Processes & `CausalStatus` Hardening

- **Look-Elsewhere Effect (LEE):** Avoid brute-force Monte Carlo toys where smooth Wilks regularity holds by combining Euler-characteristic excursion-set bounds (Vitells & Gross [arXiv:1105.4355](https://arxiv.org/abs/1105.4355)) with unified Bayesian/frequentist trials-factor equivalence (Bayer & Seljak [arXiv:2007.13821](https://arxiv.org/abs/2007.13821)), and fall back to exact Kraft-inequality theory-search weights `w_j = 2^(-L_j)` on boundary-constrained EFT cones.
- **Anytime-Valid E-Values & Real-World Limits:** Modern e-value theory (Ramdas & Wang 2025 [DOI 10.1561/3600000002](https://doi.org/10.1561/3600000002), 253 cites; Grünwald, de Heide & Koolen 2024 [arXiv:1906.07801](https://arxiv.org/abs/1906.07801); Larsson, Ramdas & Ruf 2025 [DOI 10.1214/24-aos2487](https://doi.org/10.1214/24-aos2487), 90 cites) yields Growth-Rate Optimal (GRO) / Reverse Information Projection (RIPr) e-variables safe under optional stopping and continuation. Late-2026 non-peer-reviewed preprints extend e-processes to adaptive simulators ([arXiv:2611.37583](https://arxiv.org/abs/2611.37583), 2026-11-27), copula conditional independence ([arXiv:2612.10837](https://arxiv.org/abs/2612.10837), 2026-12-07), and best-arm hypothesis elimination ([arXiv:2611.31898](https://arxiv.org/abs/2611.31898), 2026-11-24). However, RIPr computation is generally intractable for high-nuisance composite physics nulls outside exponential families ([arXiv:2409.11134](https://arxiv.org/abs/2409.11134)), universal-inference fallbacks sacrifice finite-sample power ([arXiv:2409.05654](https://arxiv.org/abs/2409.05654)), and multiplicative e-processes lose Type-I error validity across overlapping datasets (shared Planck/ACT/SPT sky, shared DESI BAO/Full-Shape galaxy catalogs, shared LHC PDF/JES/luminosity systematics).
- **Hardening `MicroKernel.lean` & `CausalStatus`:** [`RawDataDischarge.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/RawData/RawDataDischarge.lean) already enforces the 3-state inductive firewall `CausalStatus` (`RetrospectiveCanonical | PostHocSandboxInvalid | ProspectivePreCommitted`, L31–35; `causal_firewall_enforced`, L107) and [`MicroKernel.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/RawData/MicroKernel.lean) provides pure-Init `DyadicLBInt` with monotone `mulLB_le`, `normalize64_le`, and discrete Ville bounds (`expectedStopped_le`), but `RawDataDischarge.lean:L64` currently hardcodes `ChshBet` (Bell-specific). Because `rsi_guard.py` quarantines `PhysProof/Validation/`, **humans must author one audited PR** adding a generalized `MultiExpEProcess` + `ComplexityLedger` (folding verified non-overlapping experimental blocks via `mulLB` + exact `-L_bits` Kraft exponent shifts) and updating `rsi_guard.py` pins. Autonomous forge outputs emit strictly under `PhysProof/Targets/TheoryCerts/`, and **only genuinely unseen future data releases** with pre-unblinding SHA-256 commitments may enter `ProspectivePreCommitted` E4 status; any candidate discovered over existing public archives remains strictly `RetrospectiveCanonical` or `PostHocSandboxInvalid`.

---

### 3. Multi-Experiment Public Data Gauntlet & Two-Repo SPDX Firewall

#### 3.1 Urgent Prerequisite: Correlated Multi-D Likelihoods & The Stale WP20 Muon g-2 Trap

[`Omnibus.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/Omnibus.lean) imports 100 modules covering 262 `validationRegistry` scalar tests, 157 refutation/band datums, and 1 raw dataset (Hensen 2015), with near-zero Wave 2 multi-bin coverage (0 JWST high-z/TRGB catalogs, 0 DESI BAO/Full-Shape covariances, 0 LHC `pyhf` JSON workspaces, 0 PMNS `Δχ²` grids or IceCube/DUNE/JUNO releases, 0 GWTC-4.0 hierarchical likelihoods, 0 CMB bandpower covariances, 0 EDM/clock/fifth-force contours). Crucially, [`Measurement.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/Measurement.lean) uses strictly 1D `(value : Rat, uncertainty : Rat)` intervals with linear worst-case uncertainty addition and zero covariance matrix:

- `Omnibus.lean:L166-168` splits `HubblePlanckTest` and `HubbleShoesTest` into separate 1D intervals, blind to the `(H0, Ω_m, r_d)` CMB+BAO degeneracy plane and `S8` coupling, while electroweak `m_W` tests omit `(m_t, α_s, Δα_had, S/T)` correlations.
- **Critical Stale-Systematic Catch:** [`MuonGMinus2Test.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean) (L20–48, L132) hardcodes the superseded 2020 WP20 dispersive Standard Model value (`muon_amu_sm = 116591810 / 10^11`) and proves a 5.1–5.2σ tension. The 2025 Muon g-2 Theory Initiative White Paper Update ([arXiv:2505.21476](https://arxiv.org/abs/2505.21476) / [DOI 10.1016/j.physrep.2025.08.002](https://doi.org/10.1016/j.physrep.2025.08.002), 433 cites) shifted the consolidated lattice-QCD LO HVP prediction to **`a_μ^SM = 116 592 033(62) × 10⁻¹¹`**, yielding **`a_μ^exp - a_μ^SM = 38(63) × 10⁻¹¹`** ("no tension between the SM and experiment at the current level of precision"). **Wave 2 must not run against `Omnibus.lean` until `MuonGMinus2Test.lean` is updated to WP25 + the final Fermilab Run 1–6 result ([Zenodo 19188733](https://zenodo.org/records/19188733), 2025-09-01)**, or the discovery loop will fit BSM epicycles to a resolved hadronic systematic.

#### 3.2 Seven-Domain Experimental API, Likelihood & SPDX Compatibility Matrix

| Domain | Verified API / Archive & Cadence | Permissive Likelihood Engine | Verified Data / Code License | CC0 `PhysProof` vs. MIT `physproof-forge` Ruling |
|---|---|---|---|---|
| **1. JWST (High-z, TRGB/H0)** | Live [MAST API v0](https://mast.stsci.edu/api/v0/invoke) (`/v0.1/invoke` returns 404); HLSPs [JADES](https://archive.stsci.edu/hlsp/jades) (2026-10-12), [CEERS](https://archive.stsci.edu/hlsp/ceers) (2023-08-30), [UNCOVER](https://jwst-uncover.github.io/) | [astroquery](https://pypi.org/pypi/astroquery/json) v0.4.12 (BSD-3-Clause, 2026-11-30); `jwst` v3.0.0 | [STScI Policy](https://archive.stsci.edu/data_use.html): NASA/MAST science data are **CC0** public domain | **Both repos safe** (distance-ladder SH0ES/CCHP still lack unified machine-readable joint likelihood) |
| **2. DESI DR1/DR2 BAO & Full-Shape** | [DESI DR1 Docs](https://data.desi.lbl.gov/doc/releases/dr1/) (>18M spectra; `/dr2/` 404); DR1/DR2 BAO vectors in [`bao_data`](https://github.com/CobayaSampler/bao_data) v2.6; DR1 Full-Shape ([arXiv:2411.12021](https://arxiv.org/abs/2411.12021), HOD priors [arXiv:2504.10407](https://arxiv.org/abs/2504.10407)) | [cosmodesi/desilike](https://github.com/cosmodesi/desilike) (BSD-3-Clause, active 2026-12-08); avoid stale [MontePython](https://github.com/brinckmann/montepython_public) (2024-06) | DESI DR1 data: **CC-BY-4.0** (verified verbatim); `bao_data`: **`spdx=null`**; [Cobaya](https://github.com/CobayaSampler/cobaya): LGPL+GFDL+arXiv clause | **Runtime-fetch CC-BY-4.0 in MIT `physproof-forge`** via `desilike` + `ATTRIBUTION.json`; block `bao_data` vendoring; never put CC-BY-4.0 in CC0 `PhysProof` |
| **3. LHC / CERN & PDG 2026** | [PDG 2026 API](https://pdg.lbl.gov/2026/api/index.html) ([`/summaries/S008`](https://pdgapi.lbl.gov/summaries/S008) HTTP 200 + SQLite DBs); [CERN Open Data](https://opendata.cern.ch/api/records?q=Higgs&type=Dataset&size=3) (82,444 records); HEPData ([`terms.html`](https://github.com/HEPData/hepdata/blob/master/hepdata/modules/theme/templates/hepdata_theme/pages/terms.html), raw REST HTTP 403 WAF) | [pyhf](https://github.com/scikit-hep/pyhf) v0.8.0 (Apache-2.0, 2026-11-15); [spey](https://pypi.org/pypi/spey/json) v0.2.7 (MIT, 2026-07-28); `pdg` v2026.0 (Modified BSD) | CERN Open Data LHC datasets: **CC0-1.0**; HEPData: **CC0 unless specified otherwise** per record | **Both repos safe for CC0-verified records**; enforce per-record SPDX gate on HEPData; profile pyhf nuisances on solo compute |
| **4. Neutrinos** | [NuFIT 6.0](http://www.nu-fit.org/?q=node/294) ([arXiv:2410.05380](https://arxiv.org/abs/2410.05380), plain HTTP only, HTTPS self-signed error); [IceCube Releases](https://icecube.wisc.edu/science/data-releases/) (`IceTracks-DR2`, 14 yr); KATRIN 404 & DUNE NXDOMAIN | Marginalized 1D/2D `Δχ²` grids (NuFIT); IceCube point-source tools | NuFIT 6.0: **no SPDX** (citation request only); IceTracks-DR2 SPDX open gap | **Block verbatim NuFIT vendoring in CC0 `PhysProof`**; runtime-reference only in `physproof-forge` pending SPDX verification (Gap G4) |
| **5. LIGO / GWOSC v2 & GWTC-4.0** | Live [GWOSC API v2](https://gwosc.org/api/v2/event-versions?page_size=3) ([`/catalogs`](https://gwosc.org/api/v2/catalogs), O4 `GW250207_115645-v1`); Zenodo GWTC-4.0 candidates ([17602502](https://zenodo.org/records/17602502)), PE ([17602505](https://zenodo.org/records/17602505), 2026-05-22), glitches ([16857060](https://zenodo.org/records/16857060)) | [bilby](https://github.com/bilby-dev/bilby) v2.8.3 (MIT, 2026-11-30); avoid stale `gwpy/gwosc` v0.6.1 (2023) | GWTC-4.0 candidates/PE/sensitivity: **CC-BY-4.0**; glitch release: **CC0-1.0** | **Glitch CC0 safe for both**; GWTC-4.0 CC-BY-4.0 runtime-fetch only in MIT `physproof-forge` |
| **6. CMB (ACT / SPT / Planck)** | [candl_data](https://github.com/Lbalkenhol/candl_data) v1.0.0 (ACT DR6 CMB-only/Lensing, ACT DR4, SPT-3G 2018); ACT DR6 MF/Lensing; Planck PR4 | [candl](https://github.com/Lbalkenhol/candl) v2.2.0 (MIT, JAX-native); [act_dr6_mflike](https://github.com/ACTCollaboration/act_dr6_mflike) (BSD-3-Clause); [act_dr6_lenslike](https://github.com/ACTCollaboration/act_dr6_lenslike) (BSD-2-Clause) | `candl`+`candl_data`: **MIT**; Planck PR4 [hillipop](https://github.com/planck-npipe/hillipop) v4.3 & [lollipop](https://github.com/planck-npipe/lollipop) v4.1.2: **GPL-3.0**; [`spt_candl_data`](https://github.com/SouthPoleTelescope/spt_candl_data) & `planck_native_data`: **`spdx=null`** | **MIT `candl` + `candl_data` is the GPU CMB spine**; quarantine GPL-3.0 `hillipop`/`lollipop` out-of-process; block `spdx=null` repos |
| **7. Tabletop / EDM / Clocks / 5th-Force** | [NIST SRD Policy](https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications) & [CODATA `allascii.txt`](https://physics.nist.gov/cuu/Constants/Table/allascii.txt); Zenodo [JILA HfF+ eEDM](https://zenodo.org/records/7837398), [Fermilab g-2](https://zenodo.org/records/19188733), [PTB Clock](https://zenodo.org/records/6901524); [Eöt-Wash](https://www.npl.washington.edu/eotwash/) | Custom rational/Gaussian likelihood wrappers (no unified API) | **NIST SRD (`allascii.txt`) is statutorily copyrighted under 15 U.S.C. § 290e**; Zenodo tabletop datasets: **CC-BY-4.0** (Al+/Hg+ Science paper CC0) | **Never vendor CODATA `allascii.txt`** into CC0 `PhysProof` (extract individual uncopyrightable physical values + DOIs only); runtime-fetch CC-BY-4.0 Zenodo archives in `physproof-forge` |

#### 3.3 The Two-Repo SPDX Firewall

[`PhysProof/NOTICE.md`](https://github.com/mischa-thisness/PhysProof/blob/main/NOTICE.md) (L43–48) and Executive Council Decision [`CNL-20261207-D2AB`](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261207-D2AB_track3_e4_raw_data_verification.md) enforce a **Permanent Zero-4TU / Zero-InC-NC Boundary** alongside CC0-1.0 ([`LICENSE`](https://github.com/mischa-thisness/PhysProof/blob/main/LICENSE)) with third-party MIT/Apache-2.0 Lean dependencies strictly isolated under `ThirdParty/` or `vendor/` (e.g. `vendor/lean-quantuminfo` MIT, `vendor/elliptic-pde` Apache-2.0). Wave 2 enforces four hard boundaries:

1. **CC0-1.0 `PhysProof`:** Accepts only (a) individual published scalar measurements with DOIs (uncopyrightable facts) and (b) explicitly `CC0-1.0` or `17 U.S.C. § 105` non-SRD raw datasets (MAST/JWST CC0, CERN Open Data CC0-1.0, GWTC-4.0 glitch CC0, non-SRD NIST Bell data).
2. **MIT `physproof-forge` Default Gauntlet:** Bundles only MIT/BSD/Apache-2.0 likelihood engines (`candl` + `candl_data`, `act_dr6_mflike`/`lenslike`, `desilike`, `pyhf`, `spey`, `bilby`, `pdg`, `astroquery`) and fetches `CC-BY-4.0` external archives (DESI DR1/DR2, GWTC-4.0, JILA HfF+, Fermilab Muon g-2, PTB clocks) at runtime into local SHA-256-pinned caches with auto-generated `ATTRIBUTION.json` (never committed to git).
3. **Out-of-Process Opt-In Adapter:** Isolates `GPL-3.0` (`hillipop`, `lollipop`, `UltraNest`, `Matchmakereft`, `Matchete`) and `LicenseRef-LGPLv3-arxiv` (`CAMB`, `Cobaya`) behind optional subprocess/container boundaries.
4. **Hard Redistribution Block:** Bars all `spdx=null` repositories (`CobayaSampler/bao_data`, `planck_native_data`, `SouthPoleTelescope/spt_candl_data`, `DsixTools`, `DeaglanBartlett/ESR`, `NuFIT 6.0` grids) from vendoring until upstream license clarification or clean-room/published-table extraction.

---

### 4. Autonomous Theory-Space Search, "Killer Experiments" (BOED) & Wave 2 Solo-Stack Blueprint

#### 4.1 Grammar-Bounded Search & Reflective Evolution on Subscription Compute

Frontier 2025–2026 benchmarks refute claims of unbounded autonomous law invention: **[LLM-SRBench](https://arxiv.org/abs/2504.10415)** (239 disguised/synthetic problems, 152 cites) shows the best LLM discovery system achieves **31.5% symbolic accuracy**, while **[DiscoverPhysics](https://arxiv.org/abs/2605.26087)** (22 counterfactual worlds, 24 cites) shows the strongest agents pass **at most half of worlds** and consistently fail to uncover latent physical structure.

Wave 2 converts this ceiling into a design rule: **never ask an LLM to hallucinate arbitrary Lagrangians.** Instead, bound generation to a finite gauge- and Lorentz-invariant grammar:

1. **Finite Algebraic Grammar:** Enumerate dimension-6/8 SMEFT operators and anomaly-free chiral charge assignments via [AutoEFT](https://gitlab.com/auto_eft/autoeft) v1.0.1 (isolated Pydantic-v1 venv), [BasisGen](https://github.com/jccriado/basisgen) v1.0.4, and Diophantine anomaly-cancellation solvers (Allanach, Gripaios & Tooby-Smith [arXiv:2006.03588](https://arxiv.org/abs/2006.03588)).
2. **Constrained Symbolic Refinement:** Pair [PySR](https://github.com/astroautomata/PySR) v2.7.3 (Apache-2.0, 2026-11-23), [PhySO](https://github.com/WassimTenachi/PhySO) v1.1.11 (MIT, 2025-08-09, dimensional constraints), and a clean-room MIT MDL scorer (avoiding stagnant [AI-Feynman](https://pypi.org/pypi/aifeynman/json) v2.0.7 from 2020) strictly on clean symbolic sub-relations rather than raw noisy correlated datasets.
3. **Subscription-Only Island Evolution:** Adopt the MAP-Elites / island reflective negative-fitness mutation loop from [AlphaEvolve](https://arxiv.org/abs/2506.13131) (1,867 cites), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) v0.4.1 (Apache-2.0), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) v0.0.8 (Apache-2.0), [LLM-SR](https://github.com/deep-symbolic-mathematics/LLM-SR) (MIT, ICLR 2025 Oral), and [AI-Newton](https://arxiv.org/abs/2504.01538), **implemented natively via Antigravity `run_workflow parallel()` at \$0 API spend** (stripping out `OpenEvolve`/`ShinkaEvolve`'s paid OpenAI/Anthropic SDK defaults).

#### 4.2 Differentiable Screening (SBI) & Upgraded 3-Tier IPM-BOED

- **Verified RTX 5090 (24.4 GB Blackwell SM 12.0) Inference Stack:** Adopt **[sbi](https://github.com/sbi-dev/sbi) v0.28.0** (Apache-2.0, 2026-12-05; JOSS 2025 [DOI 10.21105/joss.07754](https://doi.org/10.21105/joss.07754), 109 cites), **[blackjax](https://github.com/blackjax-devs/blackjax) v1.7.1** (Apache-2.0), **[flowMC](https://pypi.org/pypi/flowMC/json) v0.6.5** (MIT), **[jax-cosmo](https://github.com/DifferentiableUniverseInitiative/jax_cosmo)** (MIT, pushed 2025-06-27), **[BoTorch](https://github.com/meta-pytorch/botorch) v0.18.1** (MIT), and **[Pyro](https://github.com/pyro-ppl/pyro) v1.9.2** (Apache-2.0). **Reject** stale **[swyft](https://github.com/undark-lab/swyft) v0.4.5** (stagnant since 2024-03-30, pins `pytorch-lightning<=1.9.5`, Apache-2.0 vs. MIT metadata mismatch) and **[MadJax](https://github.com/madjax-hep/madjax) v0.0.1** (2020, pins `jax~=0.1`, `spdx=null`).
- **SBI Misspecification Gate:** Neural SBI produces severely overconfident, biased posteriors whenever real data falls outside simulator support ([arXiv:2508.15593](https://arxiv.org/abs/2508.15593), [arXiv:2301.13368](https://arxiv.org/abs/2301.13368); cf. MA-SBI [arXiv:2606.16923](https://arxiv.org/abs/2606.16923)). Wave 2 restricts `sbi` v0.28.0 strictly to a **fast amortized pre-screener / importance proposal** whose survivors must pass exact likelihood evaluation.
- **Upgraded 3-Tier "Killer Experiment" BOED Ladder:** While modern BOED (Rainforth et al. 2024 [DOI 10.1214/23-sts915](https://doi.org/10.1214/23-sts915), 418 cites; Amortized BOED [DOI 10.52202/079017-3475](https://doi.org/10.52202/079017-3475); Variational NF BOED [DOI 10.1016/j.cma.2024.117457](https://doi.org/10.1016/j.cma.2024.117457)) replaces nested Monte Carlo with variational Expected Information Gain (where multi-theory EIG equals weighted Jensen-Shannon Divergence), 2026 *Beyond Expected Information Gain* ([arXiv:2604.21849](https://arxiv.org/abs/2604.21849), 2026-04-23 preprint) proves KL-based EIG remains vulnerable to support mismatch, tail underestimation, and surrogate artifacts even under variational bounds. Wave 2 upgrades BOED to:
  - **Tier 0 (Fast Pre-Screen):** JAX autodiff Fisher-information and Mahalanobis separation matrices.
  - **Tier 1 (Robust Acquisition):** **Integral Probability Metric BOED (IPM-BOED: Wasserstein / MMD / Energy Distance)** ([arXiv:2604.21849](https://arxiv.org/abs/2604.21849)) optimized via `BoTorch`/`Pyro` on RTX 5090, replacing raw KL-EIG.
  - **Tier 2 (Zero-Trust Formal Separation Certificate):** Lean 4.36 disjoint-interval proof at optimal design `ξ*` proving rival theories `M_1` and `M_2` cannot both satisfy `Measurement.consistentWith` under the proposed experimental precision—making final killer-experiment claims immune to surrogate artifacts.

#### 4.3 Concrete 4-Stage Solo-Compute Architecture & Governance Envelope

Ratified Executive Council Decision [`CNL-20261208-15A8`](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261208-15A8_physproof_rsi_charter.md) (grounded in [`DR-20261208-35C9`](https://github.com/mischa-thisness/PhysProof/blob/main/docs/research/DR-20261208-35C9_physproof_rsi_methodologies.md)) locks hard solo-compute rails: **local RTX 5090 24.4 GB + desktop x86_64 CPU 24C/64GB (`0 CU`)** filters >95% of candidates before **8-way batched Colab High-RAM (`≤ 12 CU/day` soft, `15 CU/day` hard, `60 CU/week`, `1.5 CU/ep` abort, `60 min` kill-switch, `3,500 CU` reserve, \$0 autonomous GCP)**; `AXLE v0.4.0` and `Colab G4 96GB` are **banned**; L8 online meta-self-modification is **100% frozen** (null gain 95% CI `[-0.004, +0.050]`); and GitHub PRs are capped at `≤ 1` bundled `rsi/auto/*` PR/repo/day (`≤ 5` deltas, zero direct pushes to `main`).

```mermaid
flowchart LR
    S1["Stage 1: Local CPU (0 CU)\nAutoEFT + BasisGen + Diophantine\nGrammar & Anomaly Filter"]
    S2["Stage 2: RTX 5090 24GB (0 CU)\nRuntime CC-BY/CC0 Gauntlet\nBlackJAX/nautilus/candl/desilike/pyhf\n+ Multi-Diagnostic Occam + IPM-BOED"]
    S3["Stage 3: Antigravity Subscription ($0 API)\nrun_workflow parallel() Island Evolution\nLean 4.36 Cert & Disjointness Synthesis"]
    S4["Stage 4: Colab High-RAM (<=12 CU/day)\nTauCeti .olean Cache + RootGates\nPhysProof/Targets/TheoryCerts/ (CC0-1.0)\n+ nanoda_lib <=25 MiB Wasm Gate"]
    S5["Stage 5: Air-Gapped GitHub Attestation\nengine-attest Ed25519 (33.31 us p50)\nphysproof-live PPLE v1 Split Binary\n#engine (<=48 KiB gz) & #lab"]

    S1 -->|"Algebraically valid SMEFT / tree-UV"| S2
    S2 -->|">95% pruned locally; top survivors + xi*"| S3
    S3 -->|"rsi_guard.py Gate-0 SHA-256 check"| S4
    S4 -->|"<=1 bundled PR/repo/day"| S5
```

Telemetry preserves strict 3-repo zero-trust isolation ([`PPLE_V1_SPEC.md`](https://github.com/mischa-thisness/physproof-live/blob/main/docs/PPLE_V1_SPEC.md)): untrusted MIT `physproof-forge` runs all search/likelihood/BOED locally; CC0-1.0 `PhysProof` accepts only clean Lean 4.36 certificates passing `nanoda_lib` 0.4.33 (`≤ 25 MiB` / `256 MB` / `5s` 1T Wasm gate); and MIT `physproof-live` serves split PPLE v1 artifacts (`engine.bin` + lazy `engine-nodes-<epoch>.bin`, `-70.7%` initial load, `+0 B` / `<20 ms` cold boot) signed exclusively inside air-gapped GitHub Environment `engine-attest` (no signing key ever touches Colab VMs).

#### 4.4 Hard Architectural Demarcation & Rollout Sequence

Grounded in local computability walls ([`KolmogorovUncomputable.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Foundations/AlgorithmicInfo/KolmogorovUncomputable.lean), [`BisimUndecidable.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Foundations/Cognition/BisimUndecidable.lean), [`SpectralGapUndecidability.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Targets/SpectralGapUndecidability.lean), [`RenormalizationGroup.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Physics/QFT/Constructive/RenormalizationGroup.lean)), Wave 2 enforces this hard boundary:

| Defensible Wave 2 Engineering (Build) | Overclaimed "Automated Physics Discovery" (Reject) |
|---|---|
| Lean 4.36 zero-Mathlib kernel proofs for algebraic/structural invariants (anomaly cancellation, rational Cholesky/SOS positivity/unitarity cones, closed-form perturbative bounds, `CausalStatus` E4 ledgers) | Rubber-stamping untrusted C++/Python floats (`CLASS`, `wilson`, `pyhf`) inside `Measurement.interval` as Lagrangian proofs |
| Grammar-bounded SMEFT Wilson-coefficient & tree-level UV template search via `AutoEFT`/`BasisGen` + `wilson`/`flavio`/`smelli` | "100% Mathematica-free MIT 1-loop UV-to-SMEFT compilation" or unbounded LLM invention of novel physical laws |
| Multi-diagnostic Occam firewall (prior-scale sweeps on `log B_10`, `anesthetic` `d_G`, profile `Δχ²`, grammar-relative MDL) + non-overlapping E4 blocks | Single prior-free/grammar-free Occam metric, or retroactive supermartingales across overlapping public catalogs |
| Two-Repo SPDX Firewall (`CC-BY-4.0` runtime cache in MIT `physproof-forge`; strictly CC0/uncopyrightable facts in `PhysProof`) | Automated ingestion of `CC-BY-4.0`, `NIST SRD`, `GPL-3.0`, or `spdx=null` datasets into CC0-1.0 `PhysProof` |
| Fisher pre-screening + IPM-BOED (`Wasserstein`/`MMD`) + Lean 4.36 disjoint-interval separation at `ξ*` | Uncalibrated neural SBI posteriors or raw KL-EIG nested Monte Carlo under BSM model misspecification |

**Ordered Wave 2 Execution Plan:**
1. **Prerequisite PR 1 (Human-Authored, `PhysProof`):** Patch [`MuonGMinus2Test.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean) to WP25 ([arXiv:2505.21476](https://arxiv.org/abs/2505.21476)) + Fermilab final result ([Zenodo 19188733](https://zenodo.org/records/19188733)); generalize `RawDataDischarge.lean` beyond `ChshBet` with `MultiExpEProcess` and update `rsi_guard.py` pins.
2. **Pre-Flight Benchmarks (15–30 min):** Execute Gaps `G1` (RTX 5090 SM 12.0 `blackjax.ns.nss` vs. `nautilus`/`dynesty` v3.2.0 on 20D `candl` + mock SMEFT) and `G2` (Colab High-RAM live CU/hr + incremental `.olean` timing before deciding on any `physlib`/`leancert` cherry-picks).
3. **SPDX & Data Gauntlet Core (`physproof-forge`):** Implement `ATTRIBUTION.json` SHA-256 runtime fetcher + per-record SPDX gate for `candl`+`candl_data`, `desilike` (DESI DR1/DR2), `pyhf`/`spey`+CERN Open Data+PDG 2026, `bilby`+GWOSC v2/GWTC-4.0, and MAST v0/JADES.
4. **Stage 1–2 Local Engine:** Wire `AutoEFT` (isolated Pydantic-v1 venv) + `BasisGen` + `wilson`/`flavio`/`smelli` + clean-room MIT MDL + prior-sensitivity `anesthetic` diagnostics + IPM-BOED.
5. **Stage 3–4 Zero-Trust Loop:** Enable Antigravity `run_workflow parallel()` candidate Lean synthesis targeting `PhysProof/Targets/TheoryCerts/<TheoryId>/` gated by `rsi_guard.py` and 8-way batched Colab High-RAM builds (`≤ 12 CU/day`).
6. **Stage 5 Observatory Telemetry:** Emit split PPLE v1 provenance bundles attested in `engine-attest` for `physproof-live` `#engine` and `#lab`.

---

## Counter-Evidence & Contradictions

All **8 cross-track contradictions** identified by the Disconfirmation Skeptic and Phase 3 Epistemic Claim Auditor were resolved against primary sources with **0 circular citation-laundering flags**:

| ID | Severity | Conflict | Primary-Source Resolution |
|---|---|---|---|
| **CF1** | High | Track 1 claimed a 100% Mathematica-free MIT Python EFT compiler spine vs. Skeptic finding zero automated 1-loop UV-to-SMEFT matching | Auditor verified [`matchmakereft/libs/init_mm.py`](https://gitlab.com/m4103/matchmaker-eft/-/blob/stable/matchmakereft/libs/init_mm.py) invokes `qgraf`, `form`, `FeynRules`, and `WolframScript` (GPLv3). Scope core MIT spine strictly to SMEFT/WET + tree-level UV templates; isolate 1-loop UV matchers out-of-process. |
| **CF2** | Critical | Track 1 proposed composing Lean interval libraries (`LeanCert`/`Physlib`) to certify numerics vs. Skeptic warning of arithmetic-replay theater, ODE wrapping, `sorry` creep, and Colab CU blowup | Auditor confirmed [`soundness-guard.yml`](https://github.com/alerad/leancert/blob/main/.github/workflows/soundness-guard.yml) allowlists `Li2.lean` `sorry` and [`lakefile.toml`](https://github.com/mischa-thisness/PhysProof/blob/main/lakefile.toml) caps `maxHeartbeats = 500000`. Enforce strict Class A/B/C Kernel Boundary; zero wholesale vendoring. |
| **CF3** | High | Track 2 proposed editing `PhysProof/Validation/RawData/MicroKernel.lean` directly vs. `rsi_guard.py` quarantining `PhysProof/Validation/` | Split human vs. autonomous ownership: one human-authored audited PR generalizes `RawDataDischarge.lean` (currently hardcoding `ChshBet`) and refreshes SHA-256 pins; autonomous forge writes only to `PhysProof/Targets/TheoryCerts/`. |
| **CF4** | Medium | Track 2 flagged `DeaglanBartlett/ESR` as `spdx=null` (all rights reserved) vs. Track 4 listing `ESR` as MIT via `setup.py` | Auditor confirmed both: root `LICENSE` is missing (`license=null`) while `setup.py` line 9 states `'MIT licence'`. Clean-room re-implement the IEEE TEVC MDL objective ([DOI 10.1109/tevc.2023.3280250](https://doi.org/10.1109/tevc.2023.3280250)) in MIT code; do not vendor `ESR`. |
| **CF5** | Critical | Track 2 proposed BlackJAX NSS + MDL + multiplicative RIPr e-processes as unified Occam/anytime firewall vs. Bayes Factor Reversal ([arXiv:2511.22152](https://arxiv.org/abs/2511.22152)), Mode Collapse ([arXiv:2606.22929](https://arxiv.org/abs/2606.22929)), `KolmogorovUncomputable.lean`, RIPr intractability ([arXiv:2409.11134](https://arxiv.org/abs/2409.11134)), and correlated-catalog Type-I breakdown | Adopt multi-diagnostic reporting (prior-scale sweeps, `d_G`, profile `Δχ²`, grammar-relative MDL); use BlackJAX NSS only on native JAX likelihoods with live-point floors (`nautilus`/`dynesty` for CPU); fold `mulLB` e-processes strictly across non-overlapping blocks and require genuinely unseen future data for `ProspectivePreCommitted` E4. |
| **CF6** | Critical | Track 1/3 anchored empirical gating on `Omnibus.lean` 1D bands vs. Skeptic uncovering zero-covariance `Measurement.lean` and stale WP20 Muon g-2 tension | Auditor verified [`MuonGMinus2Test.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean) hardcodes 2020 WP20 (`116591810e-11`) while WP25 ([arXiv:2505.21476](https://arxiv.org/abs/2505.21476)) shows no tension (`38(63)e-11`). Patch `MuonGMinus2Test.lean` immediately; treat 1D `Omnibus` solely as a coarse necessary filter. |
| **CF7** | High | Track 3 hit timeouts/403s on DESI DR1 & HEPData Terms while Skeptic relied on snippets and overstated `PhysProof/vendor/` MIT bans | Auditor directly verified [DESI DR1 `CC-BY-4.0`](https://data.desi.lbl.gov/doc/releases/dr1/), [HEPData default-CC0 `terms.html`](https://github.com/HEPData/hepdata/blob/master/hepdata/modules/theme/templates/hepdata_theme/pages/terms.html), and [`NOTICE.md`](https://github.com/mischa-thisness/PhysProof/blob/main/NOTICE.md) L23 (`vendor/lean-quantuminfo` is MIT). Unanimous Two-Repo SPDX Firewall enforced. |
| **CF8** | High | Track 4 proposed LLM+evolutionary search, `sbi` v0.28.0, and variational JSD/EIG BOED vs. `LLM-SRBench` (`31.5%`), `DiscoverPhysics` (`≤ 50%`), SBI misspecification ([arXiv:2508.15593](https://arxiv.org/abs/2508.15593)), and KL-EIG instability ([arXiv:2604.21849](https://arxiv.org/abs/2604.21849)) | Bound synthesis strictly to `AutoEFT`/`BasisGen` grammars; gate `sbi` as an exact-likelihood-verified proposal; upgrade Tier 1 BOED to IPM-BOED (`Wasserstein`/`MMD`/`Energy Distance`); preserve Tier 2 Lean disjointness proofs at `ξ*`. |

**Explicit Single-Source & Snippet-Only Caveats:**
- Three late-2026 e-process papers ([arXiv:2611.37583](https://arxiv.org/abs/2611.37583), [arXiv:2612.10837](https://arxiv.org/abs/2612.10837), [arXiv:2611.31898](https://arxiv.org/abs/2611.31898)), Nested Sampling Mode Collapse ([arXiv:2606.22929](https://arxiv.org/abs/2606.22929)), and IPM-BOED ([arXiv:2604.21849](https://arxiv.org/abs/2604.21849)) are verified primary 2026 arXiv preprints that have not yet completed journal peer review; validate empirically before hard-wiring into production gates.
- Two minor secondary sub-claims from the Skeptic's `search_snippet` synthesis (`marginalization non-invariance under nuisance parameters` in e-values; `PySR`/`AI-Feynman` real-data noise-overfitting benchmarks; plus `RoPE`/`FMCPE` acronym citations) lacked direct primary DOIs in this run and are explicitly quarantined to Gap `G7` without carrying core architectural decisions.

---

## Unresolved Gaps & Next Checks

| ID | Impact | Open Question & Why Unresolved | Concrete Next Check |
|---|---|---|---|
| **G1** | **High** | Empirical RTX 5090 Laptop (Blackwell SM 12.0, 24.4 GB) wall-clock throughput and VRAM scaling of `blackjax.ns.nss` vs. `nautilus`/`dynesty` v3.2.0 and `sbi` v0.28.0 + `flowMC` v0.6.5 on a 20D–50D coupled SMEFT+cosmology likelihood (native JAX vs. CPU `pure_callback`). No published SM 12.0 benchmark covers this stack. | Run a 15-minute local micro-benchmark in `physproof-forge` on a 20D `candl` ACT DR6 + mock SMEFT likelihood before setting overnight batch concurrency. |
| **G2** | **High** | Live Colab High-RAM CU/hr burn rate and incremental `.olean` build cost of cherry-picking zero-sorry `LeanCert` or `Physlib` slices onto PhysProof's 1,663+94 module graph (capped at 12 CU/day soft / 15 CU/day hard). | Check live Colab compute-unit burn rate and execute one bounded Colab High-RAM dry-run measuring incremental build time for a minimal zero-sorry slice vs. in-house lemmas. |
| **G3** | **Medium** | Automated programmatic download reliability of CC0-verified ATLAS/CMS `pyhf` HistFactory JSON workspaces from HEPData given `hepdata.net` HTTP 403 WAF responses to raw HTTP clients. | Test official `hepdata_lib` or browser-assisted download on 3 flagship ATLAS/CMS `pyhf` records and inspect per-record license metadata fields before building the LHC connector. |
| **G4** | **Medium** | Exact SPDX licenses and machine-readable endpoints for IceCube `IceTracks-DR2`, PDG 2026 SQLite redistribution terms (beyond Modified BSD Python wrapper), KATRIN `<0.45 eV`, JUNO/DUNE open releases, MICROSCOPE WEP, Eöt-Wash contours, and potential NuFIT 6.1 updates (KATRIN 404, DUNE NXDOMAIN, arXiv 429). | Run one targeted verification sweep of Harvard Dataverse (`IceTracks-DR2`), the downloaded PDG 2026 SQLite copyright notice, and Zenodo/INSPIRE DOIs before enabling neutrino/tabletop ingestion. |
| **G5** | **Medium** | 2024–2026 domain-specific physics BOED (IPM/EIG/JSD) benchmarks across SMEFT, neutrinos, dark matter, GW, and cosmology, plus DESI DR1/DR2 & LSST cryptographic blinding DOIs (arXiv HTTP 429 rate-limit and stdout truncation). | Execute one rate-limited (3.5s spaced) OpenAlex/INSPIRE query for physics IPM-BOED benchmarks and DESI blinding DOIs during Wave 2 Phase 1 design. |
| **G6** | **Low** | Current SARAH version/license/maintenance status (`sarah.hepforge.org` gated by unbypassed Anubis PoW challenge) and Matchete v0.6.1 exact WCxf export routine names & 2-loop roadmap (GitLab releases HTTP 403). | Defer unless a licensed Wolfram Engine external subprocess oracle is explicitly added in Wave 2 Phase 2. |
| **G7** | **Low** | Exact primary DOIs for e-value nuisance-parameter marginalization non-invariance (Bortolato & Ventura 2024) and real-data noisy-physics `PySR` v2.7.3 benchmarks (originated in Skeptic `search_snippet`). | Verify both DOIs if Wave 2 deploys composite-null e-value marginalization or applies `PySR` directly to noisy empirical observables. |

---

## Source Provenance Appendix

Deduplicated provenance registry covering all **76 base track sources** plus **80 individual primary/academic records** unwrapped from compound track entries or directly verified during the Phase 3 Epistemic Claim Audit (total: **156 unique verified URLs**).

| # | Source | Tier | Fetch Lane | Date |
|---:|---|---|---|---|
| 1 | [PhysProof/Validation/Measurement.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/Measurement.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 2 | [PhysProof/Validation/Omnibus.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/Omnibus.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 3 | [PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/MuonGMinus2Test.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 4 | [PhysProof TRUST.md, NOTICE.md, LICENSE, README.md, lakefile.toml](https://github.com/mischa-thisness/PhysProof/blob/main/TRUST.md) | `local_code` | `repo_read` | 2026-12-08 |
| 5 | [PhysProof Computability Walls & Track 3 CausalStatus Blueprint](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Foundations/AlgorithmicInfo/KolmogorovUncomputable.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 6 | [The Bayes Factor Reversal Paradox (arXiv:2511.22152v1)](https://arxiv.org/abs/2511.22152) | `academic` | `academic_api` | 2025-11-27 |
| 7 | [Mode Collapse in Nested Sampling (arXiv:2606.22929v1)](https://arxiv.org/abs/2606.22929) | `academic` | `academic_api` | 2026-06-22 |
| 8 | [E-Values for Exponential Families (arXiv:2409.11134v2) & Neyman-Pearson Lemma for E-Value (arXiv:2409.05654v10)](https://arxiv.org/abs/2409.11134) | `academic` | `academic_api` | 2024-09-17 |
| 9 | [DESI 2024 V Full-Shape (arXiv:2411.12021v5) & HOD-Informed Priors (arXiv:2504.10407v1)](https://arxiv.org/abs/2411.12021) | `academic` | `academic_api` | 2024-11-18 |
| 10 | [NuFit-6.0: Updated global analysis of three-flavor neutrino oscillations (arXiv:2410.05380v2)](https://arxiv.org/abs/2410.05380) | `academic` | `academic_api` | 2024-10-07 |
| 11 | [The anomalous magnetic moment of the muon in the Standard Model: an update (WP25, arXiv:2505.21476)](https://arxiv.org/abs/2505.21476) | `academic` | `academic_api` | 2025-05-01 |
| 12 | [Inductive Domain Transfer In Misspecified SBI (arXiv:2508.15593v3) & Misspecification-Robust SNL (arXiv:2301.13368v2)](https://arxiv.org/abs/2508.15593) | `academic` | `academic_api` | 2025-08-21 |
| 13 | [Beyond Expected Information Gain (arXiv:2604.21849v1) & Robust A-Optimal Experimental Design (arXiv:2305.03855v1)](https://arxiv.org/abs/2604.21849) | `academic` | `academic_api` | 2026-04-23 |
| 14 | [Adversarial 2024-2026 Web Search Synthesis (LLM-SRBench, DiscoverPhysics, PySR, Matchmakereft, DESI/HEPData, RoPE/FMCPE, E-Value Nuisance)](https://arxiv.org/) | `secondary` | `search_snippet` | 2026-12-08 |
| 15 | [Executive Council Decision CNL-20261208-15A8: PhysProof RSI Charter, Gate-0 Hardening & Core #10 (#engine) Spec](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261208-15A8_physproof_rsi_charter.md) | `prior_record` | `prior_record_review` | 2026-12-07 |
| 16 | [Deep Research Dossier DR-20261208-35C9: RSI Methodologies Across the PhysProof 8-Layer Stack](https://github.com/mischa-thisness/PhysProof/blob/main/docs/research/DR-20261208-35C9_physproof_rsi_methodologies.md) | `prior_record` | `prior_record_review` | 2026-12-07 |
| 17 | [physproof-forge: guards/rsi_guard.py, pyproject.toml, README.md](../../guards/rsi_guard.py) | `local_code` | `repo_read` | 2026-12-08 |
| 18 | [physproof-live: docs/PPLE_V1_SPEC.md & .github/workflows/engine-attest.yml](https://github.com/mischa-thisness/physproof-live/blob/main/docs/PPLE_V1_SPEC.md) | `local_code` | `repo_read` | 2026-12-08 |
| 19 | [Local Workstation GPU Telemetry (nvidia-smi)](../../README.md) | `local_code` | `primary_read` | 2026-12-08 |
| 20 | [AutoEFT: Automated Operator Construction for Effective Field Theories (Harlander & Schaaf, CPC 2024 / PyPI v1.0.1)](https://arxiv.org/abs/2309.15783) | `academic` | `academic_api` | 2024-04-18 |
| 21 | [BasisGen (jccriado/basisgen & PyPI v1.0.4)](https://github.com/jccriado/basisgen) | `primary` | `primary_read` | 2026-12-04 |
| 22 | [Anomaly Cancellation with an Extra Gauge Boson (Allanach, Gripaios, Tooby-Smith, PRL 2020) & 2025-2026 Chiral Anomaly Catalogs](https://arxiv.org/abs/2006.03588) | `academic` | `academic_api` | 2020-06-05 |
| 23 | [PySR v2.7.3 & SymbolicRegression.jl v2.7.2 (Cranmer, Apache-2.0)](https://github.com/astroautomata/PySR) | `primary` | `primary_read` | 2026-11-23 |
| 24 | [PhySO (Phi-SO): Physical Symbolic Optimization v1.1.11 (Tenachi et al., MIT)](https://github.com/WassimTenachi/PhySO) | `primary` | `primary_read` | 2025-08-09 |
| 25 | [Exhaustive Symbolic Regression (ESR v0.2.1, Bartlett, Desmond, Ferreira; Desmond 2025)](https://github.com/DeaglanBartlett/ESR) | `academic` | `academic_api` | 2026-09-23 |
| 26 | [AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery (Novikov et al., arXiv:2506.13131)](https://arxiv.org/abs/2506.13131) | `academic` | `academic_api` | 2025-06-16 |
| 27 | [OpenEvolve v0.4.1, ShinkaEvolve v0.0.8, CodeEvolve, LLM-SR (ICLR 2025 Oral) & AI-Newton](https://github.com/algorithmicsuperintelligence/openevolve) | `primary` | `primary_read` | 2026-11-13 |
| 28 | [sbi v0.28.0 & 'sbi reloaded' (Boelts et al., JOSS 2025) + 2025-2026 SBI Advances](https://github.com/sbi-dev/sbi) | `primary` | `primary_read` | 2026-12-05 |
| 29 | [swyft v0.4.5 & MadJax v0.0.1 Maintenance/License Audit](https://github.com/undark-lab/swyft) | `primary` | `primary_read` | 2024-03-30 |
| 30 | [BlackJAX v1.7.1, flowMC v0.6.5, jax-cosmo, BoTorch v0.18.1 & Pyro v1.9.2](https://github.com/blackjax-devs/blackjax) | `primary` | `primary_read` | 2026-10-26 |
| 31 | [Modern Bayesian Experimental Design (Rainforth, Foster, Ivanova, Bickford Smith, Statistical Science 2024) & 2024 Amortized/Variational BOED](https://doi.org/10.1214/23-sts915) | `academic` | `academic_api` | 2024-02-01 |
| 32 | [BlackJAX 1.7.1 — blackjax.ns.nss (GPU Nested Slice Sampling)](https://github.com/blackjax-devs/blackjax/blob/main/blackjax/ns/nss.py) | `primary` | `primary_read` | 2026-10-02 |
| 33 | [dynesty v3.2.0 Release Notes & Metadata (MIT)](https://github.com/joshspeagle/dynesty/releases/tag/v3.2.0) | `primary` | `primary_read` | 2026-11-10 |
| 34 | [nautilus-sampler v1.0.6 Release Notes & Metadata (MIT)](https://github.com/johannesulf/nautilus/releases/tag/v1.0.6) | `primary` | `primary_read` | 2025-12-29 |
| 35 | [anesthetic v2.16.0 — Bayesian Model Dimensionality & NS Post-Processing (MIT)](https://github.com/handley-lab/anesthetic/blob/master/anesthetic/samples.py) | `primary` | `primary_read` | 2026-08-31 |
| 36 | [jaxns v3.0.0 PyPI & GitHub Metadata (Apache-2.0)](https://github.com/Joshuaalbert/jaxns) | `primary` | `primary_read` | 2026-09-30 |
| 37 | [PolyChordLite LICENCE (Proprietary Non-Commercial)](https://github.com/PolyChord/PolyChordLite/blob/master/LICENCE) | `primary` | `primary_read` | 2026-02-26 |
| 38 | [UltraNest v4.6.3 PyPI Metadata & GPLv3 LICENSE](https://github.com/JohannesBuchner/UltraNest/blob/master/LICENSE) | `primary` | `primary_read` | 2026-10-13 |
| 39 | [Hypothesis Testing with E-values (Ramdas & Wang, Foundations and Trends in Statistics)](https://doi.org/10.1561/3600000002) | `academic` | `academic_api` | 2025-07-31 |
| 40 | [Safe Testing (Grünwald, de Heide & Koolen, JRSS-B 2024 / arXiv:1906.07801)](https://arxiv.org/abs/1906.07801) | `academic` | `academic_api` | 2024-07-16 |
| 41 | [The numeraire e-variable and reverse information projection (Larsson, Ramdas & Ruf, 2025)](https://doi.org/10.1214/24-aos2487) | `academic` | `academic_api` | 2025-06-01 |
| 42 | [Betting against the simulator: Monte Carlo e-processes under adaptive actions (Bortolato, 2026)](https://arxiv.org/abs/2611.37583) | `academic` | `academic_api` | 2026-11-27 |
| 43 | [Copula E-values for Conditional Independence, with Error Control on the Causal Skeleton (Bortolato & Roma, 2026)](https://arxiv.org/abs/2612.10837) | `academic` | `academic_api` | 2026-12-07 |
| 44 | [NAUTILUS: boosting Bayesian importance nested sampling with deep learning (Lange, 2023)](https://doi.org/10.1093/mnras/stad2441) | `academic` | `academic_api` | 2023-08-16 |
| 45 | [Nested Sampling Methods (Buchner, Statistics Surveys 2023)](https://doi.org/10.1214/23-ss144) | `academic` | `academic_api` | 2023-07-08 |
| 46 | [Nested sampling for physical scientists (Ashton et al., Nature Reviews Methods Primers 2022)](https://doi.org/10.1038/s43586-022-00121-x) | `academic` | `academic_api` | 2022-05-26 |
| 47 | [Quantifying dimensionality: Bayesian cosmological model complexities (Handley & Lemos, 2019)](https://arxiv.org/abs/1903.06682) | `academic` | `academic_api` | 2019-11-23 |
| 48 | [Exhaustive Symbolic Regression (Bartlett, Desmond & Ferreira, IEEE TEVC 2023)](https://doi.org/10.1109/tevc.2023.3280250) | `academic` | `academic_api` | 2023-05-26 |
| 49 | [Estimating the significance of a signal in a multi-dimensional search (Vitells & Gross, 2011)](https://arxiv.org/abs/1105.4355) | `academic` | `academic_api` | 2011-05-22 |
| 50 | [The look-elsewhere effect from a unified Bayesian and frequentist perspective (Bayer & Seljak, 2020)](https://arxiv.org/abs/2007.13821) | `academic` | `academic_api` | 2020-07-27 |
| 51 | [PhysProof/Validation/RawData/MicroKernel.lean (Init-only E4 Supermartingale Micro-Kernel)](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/RawData/MicroKernel.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 52 | [PhysProof/Validation/RawData/RawDataDischarge.lean & BellBridge.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/RawData/RawDataDischarge.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 53 | [PhysProof LICENSE (CC0-1.0)](https://github.com/mischa-thisness/PhysProof/blob/main/LICENSE) | `local_code` | `repo_read` | n/a |
| 54 | [Executive Council Decision CNL-20261207-D2AB (Zero-4TU Legal Hard Stop)](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261207-D2AB_track3_e4_raw_data_verification.md) | `prior_record` | `prior_record_review` | 2026-12-07 |
| 55 | [MAST API v0 & STScI Data Use Policy](https://archive.stsci.edu/data_use.html) | `primary` | `primary_read` | 2026-12-08 |
| 56 | [MAST HLSP JADES / CEERS & PyPI astroquery v0.4.12](https://archive.stsci.edu/hlsp/jades) | `primary` | `primary_read` | 2026-10-12 |
| 57 | [CobayaSampler/cobaya, bao_data & cosmodesi/desilike GitHub/PyPI](https://github.com/CobayaSampler/bao_data) | `primary` | `primary_read` | 2026-03-27 |
| 58 | [DESI Data Release 1 (DR1) Documentation](https://data.desi.lbl.gov/doc/releases/dr1/) | `primary` | `primary_read` | 2025-03-19 |
| 59 | [PDG 2026 REST, Python & SQLite API](https://pdg.lbl.gov/2026/api/index.html) | `primary` | `primary_read` | 2026-06-01 |
| 60 | [pyhf v0.8.0, spey v0.2.7 & CERN Open Data REST API](https://opendata.cern.ch/api/records?q=Higgs&type=Dataset&size=3) | `primary` | `primary_read` | 2026-11-15 |
| 61 | [NuFIT 6.0 & IceCube Data Releases (IceTracks-DR2)](http://www.nu-fit.org/?q=node/294) | `primary` | `primary_read` | 2024-10-07 |
| 62 | [GWOSC API v2, Zenodo GWTC-4.0 Releases & bilby v2.8.3](https://gwosc.org/api/v2/event-versions?page_size=3) | `primary` | `primary_read` | 2026-05-22 |
| 63 | [CMB Likelihood Ecosystem (candl, ACT DR6, Planck PR4, SPT-3G)](https://github.com/Lbalkenhol/candl) | `primary` | `primary_read` | 2026-11-17 |
| 64 | [NIST SRD Copyright Policy, CODATA 2022 & Tabletop Zenodo Releases (eEDM, Muon g-2, Optical Clocks)](https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications) | `primary` | `primary_read` | 2025-09-01 |
| 65 | [PhysProof Validation Framework (Measurement, TestablePrediction, Falsifiability, EmpiricalDischarge)](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/EmpiricalDischarge.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 66 | [PhysProof ParticlePhysics Running/Closed-Form & RawData MicroKernel](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/ParticlePhysics/QCDTwoLoopRunning.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 67 | [physproof-forge Control Certificate Bridge & Gate-0 RSI Guard](../../control/q411_crown.py) | `local_code` | `repo_read` | 2026-12-08 |
| 68 | [WCxf / wilson / flavio / smelli Python SMEFT Stack (GitHub & PyPI)](https://github.com/wilson-eft/wilson) | `primary` | `primary_read` | 2026-12-07 |
| 69 | [AutoEFT & PyR@TE 3 (Python EFT Basis & RGE Tools)](https://gitlab.com/auto_eft/autoeft) | `primary` | `primary_read` | 2024-05-02 |
| 70 | [Matchete v0.6.1 & Matchmakereft v1.1.4 Primary Repositories](https://gitlab.com/matchete/matchete) | `primary` | `primary_read` | 2026-10-16 |
| 71 | [FeynRules, RGBeta, and DsixTools Primary GitHub Repositories](https://github.com/FeynRules/FeynRules) | `primary` | `primary_read` | 2026-06-29 |
| 72 | [GAMBIT v2.7.1 & GUM Primary Repository](https://github.com/GambitBSM/gambit) | `primary` | `primary_read` | 2026-12-08 |
| 73 | [CLASS, CAMB, and Cobaya Primary Repositories & Licenses](https://github.com/lesgourg/class_public) | `primary` | `primary_read` | 2026-12-05 |
| 74 | [Physlib (formerly HepLean / PhysLean) v4.36.0 Primary Repository](https://github.com/leanprover-community/physlib) | `primary` | `primary_read` | 2026-12-08 |
| 75 | [Lean 4 Verified Interval & Floating-Point Libraries (LeanCert, FloatLib, Interval)](https://github.com/alerad/leancert) | `primary` | `primary_read` | 2026-12-04 |
| 76 | [2026 arXiv Papers on Lean Physics Formalization, Matchete Extensions & SMEFT Positivity Cones](https://arxiv.org/abs/2603.08139) | `academic` | `academic_api` | 2026-11-19 |
| 77 | [Muon g-2 2025 White Paper Update (Physics Reports DOI)](https://doi.org/10.1016/j.physrep.2025.08.002) | `academic` | `academic_api` | 2025 |
| 78 | [Matchmakereft stable init_mm.py (QGRAF/FORM/FeynRules/WolframScript)](https://gitlab.com/m4103/matchmaker-eft/-/blob/stable/matchmakereft/libs/init_mm.py) | `primary` | `primary_read` | 2026-11-11 |
| 79 | [Matchmakereft stable setup.py (GPLv3)](https://gitlab.com/m4103/matchmaker-eft/-/blob/stable/setup.py) | `primary` | `primary_read` | 2026-11-11 |
| 80 | [Matchmakereft Paper (Carmona et al., arXiv:2112.10787)](https://arxiv.org/abs/2112.10787) | `academic` | `academic_api` | 2021 |
| 81 | [HEPData Terms of Use (terms.html, default CC0)](https://github.com/HEPData/hepdata/blob/master/hepdata/modules/theme/templates/hepdata_theme/pages/terms.html) | `primary` | `primary_read` | 2026-12-08 |
| 82 | [LeanCert Soundness Guard CI Workflow (soundness-guard.yml)](https://github.com/alerad/leancert/blob/main/.github/workflows/soundness-guard.yml) | `primary` | `primary_read` | 2026-12-04 |
| 83 | [LLM-SRBench: Evaluating LLM Scientific Equation Discovery (arXiv:2504.10415)](https://arxiv.org/abs/2504.10415) | `academic` | `academic_api` | 2025 |
| 84 | [DiscoverPhysics Benchmark (arXiv:2605.26087)](https://arxiv.org/abs/2605.26087) | `academic` | `academic_api` | 2026 |
| 85 | [Bayes Factor Reversal Paradox Peer-Reviewed Companion (BJPS DOI)](https://doi.org/10.1214/26-bjps657) | `academic` | `academic_api` | 2026-06-01 |
| 86 | [Nested Slice Sampling (Yallup, Kroupa & Handley, arXiv:2601.23252)](https://arxiv.org/abs/2601.23252) | `academic` | `academic_api` | 2026 |
| 87 | [E-process Stopping Rules in Best-Arm Identification (Park et al., arXiv:2611.31898)](https://arxiv.org/abs/2611.31898) | `academic` | `academic_api` | 2026-11-24 |
| 88 | [Neyman-Pearson Lemma for E-Value (arXiv:2409.05654)](https://arxiv.org/abs/2409.05654) | `academic` | `academic_api` | 2024 |
| 89 | [Matchete UFO Export (arXiv:2609.28619)](https://arxiv.org/abs/2609.28619) | `academic` | `academic_api` | 2026-09-23 |
| 90 | [Matchotter 4D-to-3D Finite-T Matching (arXiv:2604.21972)](https://arxiv.org/abs/2604.21972) | `academic` | `academic_api` | 2026-09-11 |
| 91 | [SMEFT Moment Bounds & Curved Positivity Cones (arXiv:2611.26692)](https://arxiv.org/abs/2611.26692) | `academic` | `academic_api` | 2026-11-19 |
| 92 | [SU(5) ITP-API Model Scanning in Lean (arXiv:2603.28406)](https://arxiv.org/abs/2603.28406) | `academic` | `academic_api` | 2026-03-30 |
| 93 | [Physlib Formal Physics Paper (Krippendorf et al., arXiv:2610.14059)](https://arxiv.org/abs/2610.14059) | `academic` | `academic_api` | 2026-10-06 |
| 94 | [PyR@TE 3 (LSartore/pyrate v3.0.1, Apache-2.0)](https://github.com/LSartore/pyrate) | `primary` | `primary_read` | 2024-05-02 |
| 95 | [flavio v2.8.0 (MIT)](https://github.com/flav-io/flavio) | `primary` | `primary_read` | 2026-12-07 |
| 96 | [smelli v2.4.3 (MIT)](https://github.com/smelli/smelli) | `primary` | `primary_read` | 2026-12-07 |
| 97 | [wcxf-python (deprecated; merged into wilson)](https://github.com/wcxf/wcxf-python) | `primary` | `primary_read` | 2026-12-01 |
| 98 | [RGBeta v1.2 (MIT, Mathematica)](https://github.com/aethomsen/RGBeta) | `primary` | `primary_read` | 2024-08-13 |
| 99 | [DsixTools v2.1 (spdx=null, Mathematica)](https://github.com/DsixTools/DsixTools) | `primary` | `primary_read` | 2026-06-29 |
| 100 | [Matchmakereft PyPI v1.1.4 Metadata (GPLv3)](https://pypi.org/project/matchmakereft/) | `primary` | `primary_read` | 2026-07-13 |
| 101 | [Matchmakereft GitLab Repository (m4103/matchmaker-eft)](https://gitlab.com/m4103/matchmaker-eft) | `primary` | `primary_read` | 2026-11-11 |
| 102 | [GAMBIT Universal Model Machine (arXiv:2107.00030)](https://arxiv.org/abs/2107.00030) | `academic` | `academic_api` | 2021 |
| 103 | [CAMB v2.0.5 (LicenseRef-LGPLv3-arxiv)](https://github.com/cmbant/CAMB) | `primary` | `primary_read` | 2026-11-27 |
| 104 | [Cobaya v3.6.2 (LGPL-3.0 + GFDL-1.3 + arXiv clause)](https://github.com/CobayaSampler/cobaya) | `primary` | `primary_read` | 2026-03-27 |
| 105 | [cosmodesi/desilike (BSD-3-Clause)](https://github.com/cosmodesi/desilike) | `primary` | `primary_read` | 2026-12-08 |
| 106 | [brinckmann/montepython_public (MIT, inactive since 2024-06-20)](https://github.com/brinckmann/montepython_public) | `primary` | `primary_read` | 2024-06-20 |
| 107 | [scikit-hep/pyhf v0.8.0 (Apache-2.0)](https://github.com/scikit-hep/pyhf) | `primary` | `primary_read` | 2026-11-15 |
| 108 | [spey v0.2.7 PyPI Metadata (MIT)](https://pypi.org/pypi/spey/json) | `primary` | `primary_read` | 2026-07-28 |
| 109 | [astroquery v0.4.12 PyPI Metadata (BSD-3-Clause)](https://pypi.org/pypi/astroquery/json) | `primary` | `primary_read` | 2026-11-30 |
| 110 | [MAST HLSP CEERS Catalog](https://archive.stsci.edu/hlsp/ceers) | `primary` | `primary_read` | 2023-08-30 |
| 111 | [JWST UNCOVER Catalog](https://jwst-uncover.github.io/) | `primary` | `primary_read` | n/a |
| 112 | [bilby v2.8.3 (MIT)](https://github.com/bilby-dev/bilby) | `primary` | `primary_read` | 2026-11-30 |
| 113 | [GWOSC API v2 Catalogs Endpoint](https://gwosc.org/api/v2/catalogs) | `primary` | `primary_read` | 2026-12-08 |
| 114 | [GWTC-4.0 Candidate Data Release (Zenodo 17602502, CC-BY-4.0)](https://zenodo.org/records/17602502) | `primary` | `primary_read` | 2026-05-22 |
| 115 | [GWTC-4.0 Parameter Estimation Release (Zenodo 17602505, CC-BY-4.0)](https://zenodo.org/records/17602505) | `primary` | `primary_read` | 2026-05-22 |
| 116 | [GWTC-4.0 Glitch Modelling Release (Zenodo 16857060, CC0-1.0)](https://zenodo.org/records/16857060) | `primary` | `primary_read` | 2025-08-20 |
| 117 | [Fermilab Final Muon g-2 Result (Zenodo 19188733, CC-BY-4.0)](https://zenodo.org/records/19188733) | `primary` | `primary_read` | 2025-09-01 |
| 118 | [JILA HfF+ eEDM Release (Zenodo 7837398, CC-BY-4.0)](https://zenodo.org/records/7837398) | `primary` | `primary_read` | 2023-04-17 |
| 119 | [PTB Ar13+/Yb+ Optical Clock Ratio (Zenodo 6901524, CC-BY-4.0)](https://zenodo.org/records/6901524) | `primary` | `primary_read` | n/a |
| 120 | [NIST CODATA 2022 Table (allascii.txt, 15 U.S.C. § 290e SRD)](https://physics.nist.gov/cuu/Constants/Table/allascii.txt) | `primary` | `primary_read` | n/a |
| 121 | [Eöt-Wash Group Torsion-Balance Portal](https://www.npl.washington.edu/eotwash/) | `primary` | `primary_read` | n/a |
| 122 | [ACT DR6 Multi-Frequency Likelihood (act_dr6_mflike, BSD-3-Clause)](https://github.com/ACTCollaboration/act_dr6_mflike) | `primary` | `primary_read` | 2026-11-17 |
| 123 | [ACT DR6 Lensing Likelihood (act_dr6_lenslike, BSD-2-Clause)](https://github.com/ACTCollaboration/act_dr6_lenslike) | `primary` | `primary_read` | 2026-11-17 |
| 124 | [Planck PR4 HiLLiPoP v4.3 (GPL-3.0)](https://github.com/planck-npipe/hillipop) | `primary` | `primary_read` | 2026-04-30 |
| 125 | [Planck PR4 LoLLiPoP v4.1.2 (GPL-3.0)](https://github.com/planck-npipe/lollipop) | `primary` | `primary_read` | 2026-08-07 |
| 126 | [candl_data v1.0.0 (MIT)](https://github.com/Lbalkenhol/candl_data) | `primary` | `primary_read` | 2025-06-03 |
| 127 | [SouthPoleTelescope/spt_candl_data (spdx=null)](https://github.com/SouthPoleTelescope/spt_candl_data) | `primary` | `primary_read` | 2026-09-28 |
| 128 | [FloatLib (lean-dojo/FloatLib, MIT, Lean v4.36.0)](https://github.com/lean-dojo/FloatLib) | `primary` | `primary_read` | 2026-12-04 |
| 129 | [girving/interval (Apache-2.0, Lean v4.35.0)](https://github.com/girving/interval) | `primary` | `primary_read` | 2026-12-04 |
| 130 | [DESI HOD-Informed Priors for Full-Shape (arXiv:2504.10407)](https://arxiv.org/abs/2504.10407) | `academic` | `academic_api` | 2025 |
| 131 | [Misspecification-Robust SNL (arXiv:2301.13368)](https://arxiv.org/abs/2301.13368) | `academic` | `academic_api` | 2023 |
| 132 | [Model-Misspecification-Aware SBI (MA-SBI, arXiv:2606.16923)](https://arxiv.org/abs/2606.16923) | `academic` | `academic_api` | 2026 |
| 133 | [sbi reloaded (Boelts et al., JOSS 2025)](https://doi.org/10.21105/joss.07754) | `academic` | `academic_api` | 2025 |
| 134 | [flowMC v0.6.5 PyPI Metadata (MIT)](https://pypi.org/pypi/flowMC/json) | `primary` | `primary_read` | 2026-10-26 |
| 135 | [jax-cosmo (MIT)](https://github.com/DifferentiableUniverseInitiative/jax_cosmo) | `primary` | `primary_read` | 2025-06-27 |
| 136 | [BoTorch v0.18.1 (MIT)](https://github.com/meta-pytorch/botorch) | `primary` | `primary_read` | 2026-10-26 |
| 137 | [Pyro v1.9.2 (Apache-2.0)](https://github.com/pyro-ppl/pyro) | `primary` | `primary_read` | 2026-10-26 |
| 138 | [SakanaAI/ShinkaEvolve v0.0.8 (Apache-2.0)](https://github.com/SakanaAI/ShinkaEvolve) | `primary` | `primary_read` | 2026-11-13 |
| 139 | [LLM-SR (ICLR 2025 Oral, MIT)](https://github.com/deep-symbolic-mathematics/LLM-SR) | `primary` | `primary_read` | 2025 |
| 140 | [AI-Newton (arXiv:2504.01538)](https://arxiv.org/abs/2504.01538) | `academic` | `academic_api` | 2025 |
| 141 | [Amortized BOED (NeurIPS 2024 DOI)](https://doi.org/10.52202/079017-3475) | `academic` | `academic_api` | 2024 |
| 142 | [Variational Normalizing-Flow BOED (CMAME 2024 DOI)](https://doi.org/10.1016/j.cma.2024.117457) | `academic` | `academic_api` | 2024 |
| 143 | [MAST Live REST API v0 Endpoint](https://mast.stsci.edu/api/v0/invoke) | `primary` | `primary_read` | 2026-12-08 |
| 144 | [IceCube Public Data Releases Portal (IceTracks-DR2)](https://icecube.wisc.edu/science/data-releases/) | `primary` | `primary_read` | 2026-12-08 |
| 145 | [PDG 2026 Live REST API (/summaries/S008)](https://pdgapi.lbl.gov/summaries/S008) | `primary` | `primary_read` | 2026-06-01 |
| 146 | [PhysProof NOTICE.md (Zero-4TU / Zero-InC-NC & vendor/ Policy)](https://github.com/mischa-thisness/PhysProof/blob/main/NOTICE.md) | `local_code` | `repo_read` | 2026-12-08 |
| 147 | [PhysProof lakefile.toml (maxHeartbeats=500000)](https://github.com/mischa-thisness/PhysProof/blob/main/lakefile.toml) | `local_code` | `repo_read` | 2026-12-08 |
| 148 | [PhysProof BisimUndecidable.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Foundations/Cognition/BisimUndecidable.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 149 | [PhysProof SpectralGapUndecidability.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Targets/SpectralGapUndecidability.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 150 | [PhysProof RenormalizationGroup.lean](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Physics/QFT/Constructive/RenormalizationGroup.lean) | `local_code` | `repo_read` | 2026-12-08 |
| 151 | [physproof-forge control/emit_lean_shards.py](../../control/emit_lean_shards.py) | `local_code` | `repo_read` | 2026-12-08 |
| 152 | [physproof-forge control/verify_cert.py](../../control/verify_cert.py) | `local_code` | `repo_read` | 2026-12-08 |
| 153 | [AutoEFT PyPI v1.0.1 Metadata (pydantic~=1.9)](https://pypi.org/pypi/autoeft/json) | `primary` | `primary_read` | 2024-05-02 |
| 154 | [AI-Feynman PyPI v2.0.7 Metadata (stagnant 2020)](https://pypi.org/pypi/aifeynman/json) | `primary` | `primary_read` | 2020-10-25 |
| 155 | [MadJax GitHub Repository (stale 2020, spdx=null)](https://github.com/madjax-hep/madjax) | `primary` | `primary_read` | 2020-02-10 |
| 156 | [dynesty: a dynamic nested sampling package (Speagle 2020, arXiv:1904.02180)](https://arxiv.org/abs/1904.02180) | `academic` | `academic_api` | 2020 |
