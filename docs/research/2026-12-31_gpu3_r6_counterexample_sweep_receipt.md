# GPU-3 Receipt: Round-6 Phase-1 Numerical Counterexample Sweep & Literature-Checked Open-Conjecture Survey (`0.00 / 800.00 CU`)

- **Lane:** `GPU-3` (`physproof-forge`, branch `gemini/r6-gpu-3-final`, base `1bee717`)
- **Date (UTC):** `2026-12-31`
- **Epistemic Status:** `computed, not proved` (`KERNEL_AUTHORITY == 0`). Every `"NO_COUNTEREXAMPLE_FOUND"` line is strictly a search receipt and **never** evidence for a proof. Every `"BROKEN_LEAN_VERIFIED"` catch was independently confirmed in stock Lean `v4.37.0` with `0 sorry`, zero `native_decide`, and standard axioms `{propext, Classical.choice, Quot.sound}` only.
- **Cloud Compute Spend:** **`0.00 / 800.00 CU`** (`0` Colab VMs rented across `U1`/`U2`/`U3`; all `5,500 CU` reserves untouched; full `800.00 CU` lane ceiling released back to the Round-6 pool).
- **Machine-Readable Summary:** [`2026-12-31_gpu3_r6_counterexample_sweep_summary.json`](2026-12-31_gpu3_r6_counterexample_sweep_summary.json)
- **Pre-Registered Pilot Protocol:** [`2026-12-31_gpu3_r6_pilot_prereg.md`](2026-12-31_gpu3_r6_pilot_prereg.md)

---

## 1. Executive Summary

Before Round-6 lanes started Phase-2 proof work, every Phase-1 statement submission across the entire Round-6 swarm was classified by `GPU-3` as either numerically attackable in small/finite dimensions (`ATTACKABLE`) or outside finite numerical refutation (`NOT_NUMERICALLY_ATTACKABLE`, with auxiliary finite-dimensional/algebraic checks where applicable). Every attackable statement was attacked locally on CPU (`0.00 CU`), turning numerical hits into exact rational/algebraic witnesses verified in stock Lean `v4.37.0`.

| Metric | Value |
|---|---:|
| Total Round-6 Phase-1 module entries inspected | **`29`** (`35` Lean files: `23` `PhysProof`, `1` `physproof-forge`, `11` `physproof-system`) |
| Total Phase-1 target theorems inspected | **`649`** (`710` public theorems incl. `61` already-proved in `OPEN-9`) |
| Attacked numerically (`ATTACKABLE`) | **`20`** modules (`441` target theorems) |
| Not numerically attackable (`NOT_NUMERICALLY_ATTACKABLE`) | **`9`** modules (`208` Phase-1 target theorems + `61` already-proved in `OPEN-9`) |
| **Broken — exact counterexample verified in stock Lean `v4.37.0` (`BROKEN_LEAN_VERIFIED`)** | **`2`** (`FORGE-2` at `db300d0`; `CHAIN-12 Part b` at `143580a95` — both fixed & re-cleared) |
| Broken — numerical candidate unverified (`CANDIDATE_UNVERIFIED`) | **`0`** |
| Final `NO_COUNTEREXAMPLE_FOUND` modules *(computed, not proved)* | **`20`** (including revised `FORGE-2` and revised `CHAIN-12 Part b`) |
| Local calibration controls (`PILOT-NEG-1..4` / `PILOT-POS-1..4`) | **`4/4`** planted bugs Lean-verified, **`0/4`** false positives (`1.7633 s`, `0.00 CU`) |
| Phase-2 open conjectures inventoried & literature-checked | **`15`** inventoried -> **`0`** genuinely open finite-dim attackable -> **`STOP (0.00 CU)`** |
| Total Colab GPU compute units spent | **`0.00 / 800.00 CU`** (`0` sessions; full `800.00 CU` ceiling released) |

---

## 2. Local Calibration Battery (`PILOT-NEG-1..4` & `PILOT-POS-1..4`, `0.00 CU`)

Before attacking live Round-6 statements, `campaigns/r6_statement_falsifier.py::run_local_pilot_calibration(num_seeds=2048, seed=20261230, verify_lean=True)` ran all `4` pre-registered planted-bug negative controls and `4` true positive controls in `1.7633 s` total on local CPU (`0.00 CU`):

| Control | Domain | Outcome | Lean `v4.37.0` Verification |
|---|---|---|---|
| `PILOT-NEG-1` | `chain1_ball_table` | `BROKEN_LEAN_VERIFIED` (`t = (-14/16, 15/16, -15/16)`, Bell eig `-28/64`) | `GPU3.Chain1.product_positive_not_implies_two_qubit_psd` (`529.88 ms`, `{Classical.choice, Quot.sound, propext}`, `0 sorry`) |
| `PILOT-NEG-2` | `chain2_gleason_frame` | `BROKEN_LEAN_VERIFIED` (`d = 2`, `c1 = 0, c3 = 1/2`, residual `198084096/603351125`) | `GPU3.Chain2.gleason_dim2_nonquadratic_frame` (`698.52 ms`, `{Classical.choice, Quot.sound, propext}`, `0 sorry`) |
| `PILOT-NEG-3` | `chain6_desitter_bd4d` | `BROKEN_LEAN_VERIFIED` (planted `+6 H^2` vs exact `-6 H^2`, `c2 = -0.166664`) | `GPU3.Chain6.desitter4_curvature_coeff_refuted` (`112.69 ms`, `[]` pure CIC_0, `0 sorry`) |
| `PILOT-NEG-4` | `forge2_cartpole_zoh` | `BROKEN_LEAN_VERIFIED` (passive `u = 0` exact `Q20` 1-step escape `V_0 = 0.09503 -> V_1 = 0.16307 > 0.10240`) | `GPU3.Forge2.cartpole_zoh_exact_escape` (`174.76 ms`, `{Classical.choice, Quot.sound, propext}`, `0 sorry`) |
| `PILOT-POS-1..4` | All 4 valid statements | `0 / 4` false positives (`NO_COUNTEREXAMPLE_FOUND` — *computed, not proved*) | `0` breaches across all 4 families |

---

## 3. Two Live Phase-1 Statements Refuted & Confirmed in Stock Lean `v4.37.0`

### Catch 1 — `FORGE-2`: `CartPoleClosedLoop.cartpoleNet_rounding_and_clamp` (`db300d0` -> fixed `ca042a4`)
- **File:** `forge/cic0/lean/CartPoleClosedLoop.lean` (`physproof-forge`)
- **Defect caught:** The generic `Lifted.OrdRing` theorem `cartpoleNet_rounding_and_clamp` omitted the nontriviality hypothesis `hNontriv : ¬ R.le R.toCSemi.one R.toCSemi.zero` (needed so `clamp(0) = 0` cannot collapse to `4` under a degenerate preorder).
- **Exact counterexample witness:** `trivialLeOrdRing` (`car = Rat`, `le _ _ = True`, `relu _ = 0`), `s = (0, 0, 0, 0)`, `x = (0, 0, 0, 0)` satisfies `SensorQuantized` and yields `toPhys (cartpoleNet 0) = 0 != 4` on the RHS.
- **Lean `v4.37.0` confirmation:** `CartPoleClosedLoop.GPU3.Forge2Attack.cartpoleNet_rounding_and_clamp_false_as_stated` accepted in `239.76 ms`, `0 sorry`, axioms `[Classical.choice, Quot.sound, propext]`, `source_sha256: ce842afd9e17...`.
- **Companion numerical check over `Rat`:** `500,000` ellipsoid seeds × `3` disturbances (`max_decay_margin = -33.468`, `max_rounding_err = 2.043e-5`) and `100,000 × 20`-step exact `Q20` rollouts (`max_margin = -5836.25`, `0` numerical breaches over `Rat`).
- **Resolution:** `forge-2` added `hNontriv` at `ca042a4`; re-checked and cleared (`NO_COUNTEREXAMPLE_FOUND` — *computed, not proved*).

### Catch 2 — `CHAIN-12 Part b`: `FlatFourDimDiamondActionLimit.causalSetAction4d_singleton_and_chain_witness` (`143580a95` -> fixed `3de2c199d`)
- **File:** `PhysProof/Foundations/Pregeometry/FlatFourDimDiamondActionLimit.lean` (`PhysProof`)
- **Defect caught:** Conjunct 3 falsely claimed `causalSetAction4d {(0, 0), (1, 0)} = 0`. In 2D Benincasa–Dowker action, `bdCoefficient 2 0 / bdElementCoefficient 2 = -2`, making a 2-chain have action `1 * 2 + (-2) * 1 = 0`. In 4D, however, `bdElementCoefficient 4 = 4 / sqrt(6)` and `bdCoefficient 4 0 = -4 / sqrt(6)` (ratio `-1`, not `-2`). On the 2-chain `S = {(0, 0), (1, 0)}` (`|S| = 2`, `N_0 = 1`, `N_1 = N_2 = N_3 = 0`):
  $$\text{causalSetAction4d}(S) = 2 \cdot \frac{4}{\sqrt{6}} + \left(-\frac{4}{\sqrt{6}}\right) \cdot 1 = \frac{4}{\sqrt{6}} = \text{bdElementCoefficient } 4 \neq 0.$$
- **Lean `v4.37.0` confirmation:** Independently refuted directly against live `FlatFourDimDiamondActionLimit.causalSetAction4d` in Lean `v4.37.0` (`GPU3Chain12Refutation.refute_causalSetAction4d_singleton_and_chain_witness`, `0 sorry`, axioms `[Classical.choice, Quot.sound, propext]`, `source_sha256: 200b5fd5e4cc...`), plus pure-`Init` rational factor proof `GPU3.Chain12.bd4_two_chain_factor_ne_zero` (`campaigns/r6_statement_falsifier.py::emit_chain12_two_chain_ratio_lean`). Caught before Phase-2 proofs even after an earlier manual statement check had passed.
- **Resolution:** `chain-12` amended the 2-chain target to `= bdElementCoefficient 4` (and added the 3-chain `= 10 * bdElementCoefficient 4`) at `3de2c199d`; diff-verified and re-cleared (`NO_COUNTEREXAMPLE_FOUND` — *computed, not proved*).

---

## 4. Complete Round-6 Phase-1 Statement Attack Register (`29` Modules / `649` Phase-1 Targets)

Every `NO_COUNTEREXAMPLE_FOUND` entry below is explicitly **computed, not proved — never evidence for a proof**.

| # | Lane | File (`Repo`) | Commit(s) | Targets | Class | Initial -> Final Verdict | Key Numerical / Auxiliary Check |
|---:|---|---|---|---:|---|---|---|
| 1 | `chain-1a` | `RuleSBall.lean` (`PhysProof`) | `2bb87fbf3` | 17 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | 3-ball/orbitope zero-face diameter `1.4142`, finite-dim convex geometry |
| 2 | `chain-1b` | `ManyQubitsFromLevelTheory.lean` (`PhysProof`) | `93a5c7b57` | 17 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `reflectY` transpose identity (`max err 0.0`), multi-qubit Pauli tables |
| 3 | `chain-1c` | `ArbitraryLevelDensityMatrices.lean` (`PhysProof`) | `e62356cac` | 17 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Zero-face isometry check (`max err 1.59e-15`), arbitrary-level PSD cones |
| 4 | `chain-2` | `InfiniteGleasonTheorem.lean` (`PhysProof`) | `2765207e3` | 9 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `d = 3, 4` basis invariance (`max err 6.66e-16`), `d = 2` contrast |
| 5 | `chain-3` | `FreeScalarWedgeNoDensityMatrix.lean` (`PhysProof`) | `20ab48601` | 31 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Infinite-dim Type III₁ wedge; aux finite-dim Part-1 check (`max err 4.47e-15`) |
| 6 | `chain-4` | `BoundedRegionRelativeEntropy.lean` (`PhysProof`) | `1de5e1ad5` | 33 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Continuum 4D QFT net; aux Blaschke/monotonicity check (`max err 3.04e-15`) |
| 7 | `chain-6` | `DeSitterFourDimensionalCurvatureLimit.lean` (`PhysProof`) | `eade141c5` | 9 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Exact dS4 volume (`rel err 1.20e-14`), BD4D quadrature up to `rho = 1e7` |
| 8 | `forge-2` | `CartPoleClosedLoop.lean` (`physproof-forge`) | `db300d0` -> `ca042a4` | 6 | `ATTACKABLE` | **`BROKEN_LEAN_VERIFIED`** -> `NO_COUNTEREXAMPLE_FOUND` | Caught missing `hNontriv` in Lean `v4.37.0`; `500k` seeds + `100k x 20` `Q20` rollouts |
| 9 | `open-1` | `CartPoleStage3.lean` + `CartPoleCore64.lean` (`physproof-system`) | `d664280` | 19 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Symbolic RV64IM/Core64 refinement (`2` files); aux checks `0` breaches |
| 10 | `open-2` (A) | `VerilogBridge.lean` + `VerilogRoundRobinNoTimer.lean` (`physproof-system`) | `e0f4272` | 12 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Symbolic Verilog-2005 semantics (`2` files) |
| 11 | `open-2` (B) | `CartPoleVerilog.lean` (`physproof-system`) | `e3aa802` | 13 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Symbolic parsed Verilog lift; constants `101132`/`101051`/`297..22275` cross-checked |
| 12 | `chain-10` | `Extremal5DMicrostateEntropy.lean` (`PhysProof`) | `a5cddcd7b` | 22 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `2,000` microstate trials (`err <= 2.22e-15`), exact counts `[8, 40, 160]` & `48` |
| 13 | `chain-8` | `CanonicalKQuasiLayerLinkSum.lean` (`PhysProof`) | `777e6a667` | 29 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Exact `n = 0..4` canonical 3-quasi-layer vs all labeled posets (`[1, 1, 3, 19, 171]` vs `[1, 1, 3, 19, 219]`), `k = 2` neg control |
| 14 | `open-3` | `{RoundRobin,CoreRoundRobin,VerilogRoundRobin}Uart.lean` (`physproof-system`) | `3b3a816` | 28 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Symbolic RV64IM/Core64/Verilog UART secrecy (`3` files) |
| 15 | `chain-9` | `OperatorAlgebraAreaOperator.lean` (`PhysProof`) | `2f969e817` | 26 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `500` two-sector + `300` asymmetric code trials (`rel err <= 2.49e-12`) |
| 16 | `open-4` | `Stage3ClintTlb.lean` + `{Isolation,RoundRobin}Tlb.lean` (`physproof-system`) | `e4655bd` | 38 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Symbolic RV64IM/Sv39 TLB refinement & non-interference (`3` files) |
| 17 | `chain-11` | `ChainObservationalEquivalence.lean` (`PhysProof`) | `3fe52d156` -> `90a32a3b6` | 36 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Deg-5 4D curved metric jets (`div(Ein) 1.09e-16`, `div(qFR) 2.15e-15`), exact `Fraction` H1/H2/H5 & Cassini-bound shift `1.06e-74` |
| 18 | `chain-12` (a) | `FieldCoupledClassicalityGravity.lean` (`PhysProof`) | `143580a95` | 18 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `500` copies-floor + `200` Clausius null + `30` broadcast configs (`err <= 1.07e-11`) |
| 19 | `chain-12` (b) | `FlatFourDimDiamondActionLimit.lean` (`PhysProof`) | `143580a95` -> `3de2c199d` | 19 | `ATTACKABLE` | **`BROKEN_LEAN_VERIFIED`** -> `NO_COUNTEREXAMPLE_FOUND` | Caught false 4D 2-chain `= 0` in Lean `v4.37.0`; `14/14` exact series + `1M`-pair & `30k` MC |
| 20 | `chain-7` | `ThreeLayerIndepPolyLowerBound4D.lean` (`PhysProof`) | `f5cf3a27b` | 37 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Exhaustive `512` `3x3` x `20,012` angles (`diff <= 9.95e-14`), `65,536` `4x4`, `c_6(pi) = 46,080` |
| 21 | `chain-5` (1) | `ChiralCurrentHalfLine.lean` (`PhysProof`) | `5c0ef1835` | 20 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Fourier/SL(2,R)/KMS `+i eps`/Araki `-2 pi i d/ds`/QNEC quadrature (`err <= 8.82e-6`) |
| 22 | `chain-5` (2) | `ChiralIntervalRelativeEntropy.lean` (`PhysProof`) | `5c0ef1835` | 17 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Cayley (`1e-13`), Gaussian `pi/2` (`3.78e-12`), interval Araki (`1.51e-8`) |
| 23 | `chain-15` | `InteriorSchwarzschildStar.lean` (`PhysProof`) | `961d8b003` | 30 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Deg-2 4D Taylor jets (`Ein <= 3.33e-16`, `K_ij 5.55e-17`), TOV `4.12e-11`, Tolman IV `2.82e-14` |
| 24 | `chain-6-single` | `DeSitterFourDimensionalSingleSetConcentration.lean` (`PhysProof`) | `4fd88d65d` | 25 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Exact `bd4SmearWeight` (`<= 16`), Poisson id `3.61e-16`, 4D dS MC `Var/bound <= 9.2e-12`, oversmeared `E_1 = -1.5880` |
| 25 | `chain-14` | `SmoothAndNonConvexSurfaceFactor.lean` (`PhysProof`) | `d9bb3112d` -> `dc018b644` | 38 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | 3D MC Crofton on shell/annulus/spool (`rel err <= 2.3%`), `84` disjoint `infiniteAreaBalls`, v2 `Ico` diff checked |
| 26 | `chain-12b` | `ConformalCausalAndSprinklingFaithfulness.lean` (`PhysProof`) | `33896ae35` | 21 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | Deg-2 4D jet `R = 6 e^{-2 x_0}` (`2.08e-17`), `40k` 4D Poisson MC (`err <= 0.77%`), `5` neg controls |
| 27 | `chain-16` | `CausalSetGrainTension.lean` (`PhysProof`) | `e35aedf16` -> `75cbb0fd8` | 28 | `ATTACKABLE` | `NO_COUNTEREXAMPLE_FOUND` | `barton_grain_tension_bounds` / `homsak_veroni_grain_tension_bounds`, `k1`/`k2` LHAASO lags, `200k` MC persistence, `500` Model-2 deriv & Gram PSD, v2 diff checked |
| 28 | `chain-13` | `HalfSidedModularTranslation.lean` (`PhysProof`) | `db5f0bf4b` | 25 | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Infinite-dim vN / modular translation; aux `500` affine Borchers (`4.36e-16`), `5,000` `omega_+ >= 0`, `2x2` witness |
| 29 | `open-9` | `FermionPCTAndMasslessReconstruction.lean` (`PhysProof`) | `5f5138e52` | 9 *(+61 proved)* | `NOT_NUMERICALLY_ATTACKABLE` | `NOT_ATTACKABLE` | Infinite-dim Wightman/OS QFT; aux `41` graded PCT sign pairs, `100` CAR+PCT vectors, `G_0/G_1 <= 1.662 < 2e` |

**Scope complementarity note:** Numerical counterexample search catches finite-dimensional, algebraic, coefficient, and model-boundary bugs (`FORGE-2` degenerate `OrdRing`, `CHAIN-12` 4D 2-chain BD ratio). Infinite-dimensional functional-analysis defects (e.g., `CHAIN-14`'s `Ioo` missing-sheet interface for non-`NullInsensitive` entropies) and predicate-vacuity bugs (e.g., `CHAIN-16`'s singleton `Measurement.consistentWith` on positive uncertainty) lie outside finite-dimensional numerical search and were caught by the blind Phase-1 statement critics (`critic-1`, `critic-2`).

---

## 5. Phase-2 Literature-Checked Open Conjectures Survey (`STOP` at `0.00 CU`)

Per the pre-registered Phase-2 gate, all `15` named open conjectures / frontier items in `PhysProof` (base `eb20b9bcb`, excluding the `5` known counterexamples already proved in `ForgeFalsifier` Wave 2 and the `2` `Lean4Lean` `Ordered`-environment disproofs in `UniqueTyping.lean`) were checked against the corpus and published literature **before** spending any Colab GPU compute units:

- **11** are asymptotic, infinite-dimensional, or Millennium-class problems where no finite-dimensional numerical witness can refute the statement (Riemann Hypothesis, Berry–Keating, Montgomery Pair Correlation, Connes Trace Formula, 4D Yang–Mills Mass Gap, P vs NP / NP vs coNP, Bailey–Crandall Hypothesis A, 2D Gapped Area Law `UniformAreaLaw`, Causal-Set Hauptvermutung, BD Action Continuum Limit, Infinite-Volume KMS Uniqueness).
- **1** is symbolic type-theory metatheory (`Lean4Lean` `Declared`-environment typing conjectures; merely-`Ordered` variants are already refuted in `UniqueTyping.lean`).
- **2** are opaque placeholders without formal numeric inequalities to attack (`BoussoBoundHolds`, whose higher-dimensional N-bound counterexamples for $D > 4$ are already noted in `PhysProof/docs/ATLAS.md`; and the four 4D Spinfoam EPRL/Regge/partition-function/$\Lambda$ placeholders).
- **1** (`FourStoredBits.lean` $4 \to 1$ single-qubit QRAC) already has a Lean-proved upper bound (`<= 743/1000`); the gap to `~0.7414` is a 6-DOF constant optimization value, not a refutable inequality.

**Verdict:** `0` genuinely open, finite-dimensional, numerically falsifiable conjectures remain -> pre-registered **`STOP` (`0.00 CU`)**. The full `800.00 CU` ceiling is released untouched back to the Round-6 pool.

---

## 6. Honest Limits & Reproducibility

- **No proof authority (`KERNEL_AUTHORITY == 0`):** Every `NO_COUNTEREXAMPLE_FOUND` verdict is strictly a receipt line (`computed, not proved`) and never constitutes evidence that a theorem is true.
- **No Colab GPU execution needed:** All `29` Phase-1 reviews and the `4/4` calibration battery completed cleanly in seconds on local CPU (`0.00 CU`), and the pre-registered Phase-2 literature gate triggered `STOP` at `0.00 CU`. The `R6GpuQueue` V3.1 integration (`campaigns/r6_statement_falsifier.py::execute_r6_pilot_u1`) is covered by hermetic `FakeColab` lifecycle tests and `10` fail-closed guard mutants.
- **Reproduction commands:**
  ```bash
  python -m unittest tests/test_r6_statement_falsifier.py -v
  python -m campaigns.r6_statement_falsifier --calibrate-local --num-seeds 2048 --seed 20261230
  python -m guards.guard_mutation --repo . --workers 4
  python -m guards.spdx_audit --repo . --check-pyproject --check-source
  ```
