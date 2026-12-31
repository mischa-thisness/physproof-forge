# FORGE-3 Receipt: 40 Graded Unseen Post-Dec-1 `PhysProof` Goals & Hash-Locked Practice/Test Split (`2026-12-30`)

> **Date:** `2026-12-30` · **Schema:** `physproof-forge3-benchmark40/v1` · **Kernel Authority:** `0` (`KERNEL_AUTHORITY == 0`, Zone-1 off-kernel benchmark & Gate-0 anti-leakage guard) · **Source Corpus:** `mischa-thisness/PhysProof` commit `724be9e45420b96b355e26889b26f1f7dc8df1ee` (`leanprover/lean4:v4.37.0`) · **Compute:** `0.00 CU` Colab, `$0.00` GCP (local stock Lean `v4.37.0` stub typechecking only)

## 1. Summary

The five existing closed-loop control cases and prior small synthetic target banks are insufficient to measure engine progress across real mathematical physics. **FORGE-3** extracts **40 lemmas from `PhysProof` whose proofs were written one by one, not by a generator script, between `2026-12-01` and `2026-12-30`** (most of them by AI sessions of this project), strips every proof body cleanly to `:= by sorry`, partitions the 40 goals deterministically into **20 `practice` / 20 `held_out_test`** via `SHA-256(f"{SPLIT_SALT}:{goal_id}")` (stratified `5/5` per difficulty tier), and locks the split and manifest behind fail-closed Gate-0 guards (`guards/benchmark40_guard.py`, `forge/benchmark40.py`).

- **Zero overlap** with all `24` `BENCHMARK_TARGETS` (`forge/prover_swarm.py`), `8` `WAVE2_FRONTIER_TARGETS` (`campaigns/physproof_bench_arena.py`), `8` FORGE-1 unseen head-to-head targets (`r6-forge1-h2h-unseen-v1`), and `5` canonical closed-loop control targets.
- **Whole-file separation:** all `40` goals come from **`40` distinct `.lean` files** across **`19` mathematical-physics areas** (`0` `ThirdParty/`, `0` `Validation/`, `0` auto-generated neural-control/theory-cert shards, `0` `OAI.*` vendored imports).
- **Zero proof leakage:** `proof_stripped = true` on `40/40`, zero proof tactics or hint keys, zero self-module imports (`source_module ∉ imports`), and `context_lines` strictly limited to enclosing `namespace` / `open` directives.
- **Stock Lean `v4.37.0` stub verification:** **`40/40` rendered stubs PASS** with `rc = 0`, zero errors, and the sole expected ``declaration uses `sorry` `` warning (median check wall time `1,976.8 ms`, max `12,643.0 ms`).
- **Closed test half:** the `20` `held_out_test` goals remain strictly closed — their goal IDs, theorem names, and statements are omitted from this receipt and blocked from `SimLedger`, training sets, rule-mining caches, and prompt-tuning caches by `HeldOutSplitLeakageError`.

## 2. Frozen Digests & Hash-Locked Split

| Artifact / Field | Frozen Value |
| :--- | :--- |
| `schema` | `physproof-forge3-benchmark40/v1` |
| `source_corpus_commit_sha` | `724be9e45420b96b355e26889b26f1f7dc8df1ee` |
| `split_salt` | `physproof-forge3-benchmark40-split/v1` |
| `split_method` | Stratified `5/5` per difficulty tier ordered by `(SHA-256(f"{SPLIT_SALT}:{goal_id}"), goal_id)` |
| `MANIFEST_SHA256` | `217995625affc18635f81d5501c26c412cb444fb8ef17db404f53e8839c28571` |
| `PRACTICE_SPLIT_SHA256` | `18e021f367c740d7f2c8edcfd6d6f019ae118ed45ca54356912e962c49a83a60` |
| `HELD_OUT_SPLIT_SHA256` | `376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7` |
| Commit Date Window | `2026-12-05` .. `2026-12-30` (strictly within `[2026-12-01, 2026-12-30]`) |
| Axiom Tiers | `2` `zero_axiom` (verified empty `#print axioms`) + `38` `standard` (`≤ {propext, Classical.choice, Quot.sound}`) |

## 3. Graded Difficulty Distribution

| Difficulty Tier | Total | Practice | Held-Out Test | Original Proof Lines (All) | Original Proof Lines (Practice) | Original Proof Lines (Held-Out) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`easy`** | `10` | `5` | `5` | `3–7` (median `4.5`) | `3–7` | `3–7` |
| **`medium`** | `10` | `5` | `5` | `11–20` (median `12.5`) | `11–20` | `11–16` |
| **`hard`** | `10` | `5` | `5` | `24–44` (median `27.5`) | `26–40` | `24–44` |
| **`frontier`** | `10` | `5` | `5` | `58–386` (median `148.5`) | `58–240` | `72–386` |
| **Total** | **`40`** | **`20`** | **`20`** | **`3–386`** | **`3–240`** | **`3–386`** |

## 4. Public Practice Split (`20` Goals; Held-Out `20` Kept Closed)

| Goal ID | Difficulty | Axiom Tier | Area | Source File (`PhysProof`) | Theorem Name | Orig. Proof Lines | Commit Date | Commit Prefix |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| `f3_e01_su2_character_conj` | `easy` | `standard` | `Algebra/LieGroup` | `PhysProof/Algebra/LieGroup/SU2CharacterSphere.lean` | `su2Character_conj` | `3` | `2026-12-27` | `22f03f626` |
| `f3_e05_entanglement_first_law` | `easy` | `standard` | `Foundations/InformationThermodynamics` | `PhysProof/Foundations/InformationThermodynamics/EntanglementFirstLaw.lean` | `first_law_of_entanglement` | `7` | `2026-12-27` | `68ea2dd4d` |
| `f3_e06_bd4d_gamma_three_halves` | `easy` | `standard` | `Foundations/Pregeometry` | `PhysProof/Foundations/Pregeometry/BenincasaDowkerFourDimensionalCoefficients.lean` | `gamma_three_halves` | `3` | `2026-12-27` | `224390cb9` |
| `f3_e07_matrix_center_idempotent_orth` | `easy` | `standard` | `Foundations/QuantumDarwinism` | `PhysProof/Foundations/QuantumDarwinism/MatrixCenterProjections.lean` | `central_idempotent_orthogonal` | `5` | `2026-12-28` | `e2cc20e9c` |
| `f3_e10_circular_ensemble_pair_corr` | `easy` | `standard` | `Targets/RandomMatrix` | `PhysProof/Targets/CircularEnsemblePairCorrelation.lean` | `pairCorrelationLimit_mem_Ioc` | `5` | `2026-12-27` | `c338bc6bb` |
| `f3_m01_su2_cg_matrix_conj` | `medium` | `standard` | `Algebra/LieGroup` | `PhysProof/Algebra/LieGroup/SU2Recoupling.lean` | `cgMatrix_conj` | `13` | `2026-12-26` | `bd2f165a0` |
| `f3_m03_simplex_envelope_int_mul_le` | `medium` | `zero_axiom` | `Foundations/NeuralControl` | `PhysProof/Foundations/NeuralControl/SimplexEnvelope0.lean` | `int_le_of_mul_ofNat_le` | `20` | `2026-12-23` | `9893803ad` |
| `f3_m04_cdt2d_fixed_fugacity_limit` | `medium` | `standard` | `Foundations/Pregeometry` | `PhysProof/Foundations/Pregeometry/CDTTwoDimensionalContinuum.lean` | `tendsto_fixedFugacity_pow_floor` | `11` | `2026-12-27` | `3785cf3fb` |
| `f3_m05_cq_tv_dist_le_one` | `medium` | `standard` | `Foundations/QuantumCrypto` | `PhysProof/Foundations/QuantumCrypto/CQTraceDistance.lean` | `tvDist_le_one` | `12` | `2026-12-13` | `db6844d5a` |
| `f3_m06_pi_zero_run_iff_fract` | `medium` | `standard` | `NumberTheory/Pi` | `PhysProof/NumberTheory/Pi/DigitDecidability.lean` | `zeroRun_iff_fract_lt` | `11` | `2026-12-27` | `7b7494c27` |
| `f3_h02_cell_probe_pigeonhole0` | `hard` | `zero_axiom` | `Foundations/Complexity` | `PhysProof/Foundations/Complexity/CellProbeCleanRoom0.lean` | `pigeonhole0` | `31` | `2026-12-16` | `0b539b8e1` |
| `f3_h04_nested_memory_bin_entropy` | `hard` | `standard` | `Foundations/ItFromBit` | `PhysProof/Foundations/ItFromBit/NestedMemory.lean` | `half_sq_le_log_two_sub_binEntropy` | `27` | `2026-12-27` | `4c18914ed` |
| `f3_h06_tv_dist_point_uniform` | `hard` | `standard` | `Foundations/QuantumCrypto` | `PhysProof/Foundations/QuantumCrypto/AuthenticatedPAComposition.lean` | `tvDist_pointDist_uniform` | `26` | `2026-12-08` | `836d4b094` |
| `f3_h07_madhava_leibniz_paired_tsum` | `hard` | `standard` | `NumberTheory/Pi` | `PhysProof/NumberTheory/Pi/SahaSinhaSeries.lean` | `madhavaLeibniz_paired_tsum_eq_pi_div_four` | `40` | `2026-12-26` | `b304a146b` |
| `f3_h10_unruh_strip_contour_shift` | `hard` | `standard` | `Physics/QFT` | `PhysProof/Physics/QFT/Axioms/UnruhDeWittDetector.lean` | `horizontal_integral_eq_of_strip_holomorphic` | `28` | `2026-12-30` | `e1ccdc6a5` |
| `f3_f04_conformally_flat_layer_limit` | `frontier` | `standard` | `Foundations/Pregeometry` | `PhysProof/Foundations/Pregeometry/ConformallyFlatLayerConcentration.lean` | `tendsto_layerG_double` | `147` | `2026-12-27` | `d585051b2` |
| `f3_f05_irrational_log_two` | `frontier` | `standard` | `NumberTheory/Pi` | `PhysProof/NumberTheory/Pi/HotSpotPolylog.lean` | `irrational_log_two` | `100` | `2026-12-15` | `85fc93172` |
| `f3_f07_plane_div_eq_zero_littleO` | `frontier` | `standard` | `Physics/Gravity` | `PhysProof/Physics/Gravity/LinearizedAreaIdentity.lean` | `integral_plane_div_eq_zero_of_littleO` | `240` | `2026-12-30` | `8ea8a3599` |
| `f3_f08_araki_commutant_unitary_inv` | `frontier` | `standard` | `Physics/QFT` | `PhysProof/Physics/QFT/FreeField/TwoCoherentWaveRelativeEntropy.lean` | `arakiRelativeEntropy_commutant_unitary_invariant` | `179` | `2026-12-30` | `00ce3aa45` |
| `f3_f10_riemann_zeta_zero_re_pos` | `frontier` | `standard` | `Targets/Zeta` | `PhysProof/Targets/ZetaRealSegment.lean` | `re_pos_of_riemannZeta_eq_zero` | `58` | `2026-12-27` | `c338bc6bb` |

*The `20` `held_out_test` goals (`5 easy`, `5 medium`, `5 hard`, `5 frontier`) are sealed inside `forge/benchmark40_manifest.json` under `HELD_OUT_SPLIT_SHA256 = 376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7`. They are accessible only via `forge.benchmark40.get_held_out_test_goals(sealed_eval_ack=True)` for blind read-only final evaluation and are blocked from `SimLedger` and tuning caches by `HeldOutSplitLeakageError`.*

## 5. Verification & Reproduction Commands

```bash
python3 -m forge.benchmark40 verify
python3 -m forge.benchmark40 summary
python3 -m unittest tests.test_forge3_benchmark40 -v
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```

## 6. Disclosed Limits

- **"Unseen" has a limit:** the 40 goals are new to this engine and overlap none of its earlier targets. Their original proofs are public in `PhysProof`, though, and AI sessions wrote most of them. A model that was trained later, or that can read the repository, may know them. A solve rate on these goals is a fair figure only if the solver has no access to the source files.
- **The closed half is closed by code, not by encryption:** the 20 test goals stand in plain text in the public `forge/benchmark40_manifest.json`.
- **Imports checked in the review:** none of the 40 source modules can be reached through the imports of its goal, directly or through other modules, at `PhysProof` `724be9e45`, and no module in these imports has a theorem of the same name. The guard itself checks only the direct imports.
- **Stub verification vs. solver evaluation:** Lean `v4.37.0` verified that all `40/40` stripped stubs typecheck cleanly against their recorded upstream `PhysProof` + `Mathlib` imports (`:= by sorry`). No prover or engine solve-rate benchmark was run on either split in this lane (`0.00 CU`).
- **Proof-line count as a proxy:** `original_proof_lines` measures tactic-body length in the source `PhysProof` file; actual engine difficulty also depends on premise retrieval across the `PhysProof` / `Mathlib` import cone.
- **Axiom-tier split skew:** Both `zero_axiom` goals (`f3_m03_simplex_envelope_int_mul_le`, `f3_h02_cell_probe_pigeonhole0`) landed in `practice` under the fixed hash salt `physproof-forge3-benchmark40-split/v1`; the salt was fixed before computing the split and was not altered to rebalance axiom tiers.
- **Upstream `PhysProof` environment requirement:** Most goals import compiled `PhysProof.*` modules alongside `Mathlib.*` (matching the real `PhysProof` engine setting); evaluating them requires a `PhysProof` Lean `v4.37.0` `.olean` environment at or compatible with `724be9e45`.
