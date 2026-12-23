# TauCeti / Physlib CC0-1.0 Upstream PR Readiness Receipt (`T1-1..T1-7`, `PhysProof#32`)

- **Date (UTC):** `2026-12-23`
- **Source Snapshot:** `mischa-thisness/PhysProof@e293ba0e1036576d36bcd1452fb12180a1151bef` (clean `origin/main` detached read-only worktree; `0` edits to `PhysProof`)
- **Transpiler:** `physproof-forge/tools/export_tauceti_pr.py` (`schema: physproof-tauceti-pr-bundle/v2`)
- **External PR Gate:** `external_pr_opened: false` (strictly zero pushes or PRs opened against third-party upstream repos until explicit maintainer sign-off)
- **Target Fork:** `mischa-thisness/TauCeti` (parent `TauCetiProject/TauCeti`)
- **Standalone Kernel Verification Environment:** Google Colab `U3` High-RAM CPU (`exp-tauceti-u3`, `compute_pool: U3`, stock `leanprover/lean4:v4.37.0` + stock `leanprover-community/mathlib@v4.37.0`, zero `PhysProof` dependency; slot delta `0.18 CU`, session share `~0.09 CU <= 3.0 CU` cap; cleanly stopped with `0` leaked sessions)

## 1. Clean-Room Scanner Summary (`--scan`)

- **Scanned candidate modules:** `63` across `DEFAULT_SCAN_PREFIXES`
- **Clean-room eligible (`CC0-1.0`, `0` sorry, `0` custom axioms, `0` escape hatches, `0` PII):** `47`
- **Fail-closed rejected by `[SPDX-FIREWALL]`:** `16` (`14` protected `LICENSES/third-party-manifest.json` files + `2` `OAI.*` vendored-import bridges; `0` purity or PII failures)

## 2. All 7/7 Tier-1 Presets — Verification & Readiness Matrix

| Preset | Roadmap | Target Prefix | Files | Total LOC | Max File LOC | Decls | Clean Build (s) | Axioms (`CollectAxioms`) | `isModule` | Upstream Collisions | Stock v4.37.0 Warnings | PR Cap Guidance (`<= 3,000` LOC) | Bundle SHA-256 (16 hex) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| `T1-1-mathlib-gaps` | `OperatorTheory` | `TauCeti.Analysis.InnerProductSpace.PhysProofExport` | `8` | `1,684` | `743` (`<= 750`) | `131` | `10.12s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `22` | Single PR (`1,684 <= 3,000` LOC) | `bf5759c636a14d2a` |
| `T1-2-forward-cone-gluing` | `RelativisticQuantumFieldTheory` | `TauCeti.Analysis.Complex.ForwardTube` | `6` | `2,563` | `735` (`<= 750`) | `273` | `13.10s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `18` | Single PR (`2,563 <= 3,000` LOC) | `c3b1f202683fc2cc` |
| `T1-3-symplectic-noether` | `OneStepMethodsForODEs` | `TauCeti.NumericalAnalysis.Symplectic` | `9` | `3,706` | `569` (`<= 750`) | `407` | `27.35s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `13` | 2 PRs recommended (`3,706 > 3,000` LOC): PR-A Units+Lagrangian+Hamiltonian+Symplectic.Basic/Integrators (`~2,100` LOC), PR-B ShadowHamiltonian+NegativeControls+DiscreteMechanics (`~1,600` LOC) | `c373856f7840073f` |
| `T1-4-quantum-info-lieb-robinson` | `TraceInequalitiesAndQuantumEntropy` | `TauCeti.QuantumInfo.Locality` | `2` | `839` | `711` (`<= 750`) | `70` | `12.00s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `1` | Single PR (`839 <= 3,000` LOC) | `1a21d971f68e345f` |
| `T1-5-quantum-info-core` | `TraceInequalitiesAndQuantumEntropy` | `TauCeti.QuantumInfo.Core` | `14` | `6,115` | `742` (`<= 750`) | `653` | `38.75s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `65` | 2–3 PRs recommended (`6,115 > 3,000` LOC): PR-A Prob+HermitianMat (`2,651` LOC), PR-B Ket+MState+Qubit+TraceDistance (`1,375` LOC), PR-C Channel+DiamondSDP (`2,089` LOC) | `e1a6a0b58f5371e9` |
| `T1-6-jentzsch-spectral` | `OperatorTheory` | `TauCeti.Analysis.Spectral.Jentzsch` | `7` | `3,668` | `735` (`<= 750`) | `303` | `31.44s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `5` | 2 PRs recommended (`3,668 > 3,000` LOC): PR-A HilbertSchmidt+PerronFrobenius+ContinuousKernelCompact (`1,210` LOC), PR-B JentzschSimplicity+ContinuousKernelJentzsch+RealComplexL2Jentzsch (`2,458` LOC) | `9895a2cd35eee8b2` |
| `T1-7-analytic-vector` | `OperatorTheory` | `TauCeti.Analysis.UnboundedOperator` | `10` | `5,430` | `742` (`<= 750`) | `350` | `26.72s` | `[propext, Classical.choice, Quot.sound]` (`0` bad) | `PASS` (`0` non-module) | `0 / 61,891` | `30` | 2 PRs recommended (`5,430 > 3,000` LOC): PR-A Basic+Adjoint+Closure+Spectrum (`1,318` LOC) + AnalyticVectorPart1..2 (`1,248` LOC), PR-B AnalyticVectorPart3..6 (`2,864` LOC) | `0135806a59462239` |
| **TOTAL (`7/7` GREEN)** | — | `7` disjoint prefixes | **`56`** | **`24,005`** | **`743 <= 750`** | **`2,187`** | **`159.48s`** | **`0` custom / `0` `sorryAx` / `0` `ofReduceBool`** | **`56/56` `module`** | **`0`** | **`154`** | `3` single-PR + `4` multi-PR | — |

## 3. Lean `v4.37.0` `module`-Mode Bugs Caught & Fixed During Colab U3 Verification

Live standalone compilation of `T1-5`, `T1-6`, and `T1-7` under strict Lean `v4.37.0` `module` semantics (`public import` + `@[expose] public section`) surfaced three real transpiler edge cases that were immediately fixed in `tools/export_tauceti_pr.py` with regression unit tests in `tests/test_export_tauceti_pr.py`:

1. **Multi-line `variable` directives across topological splits (`T1-5` `HermitianMatPart3`):** `_partition_top_level_blocks` previously split top-level directives line-by-line, dropping indented continuation binders (`[Fintype a] [DecidableEq a] [Fintype b] [DecidableEq b]`) when reopening sections in `Part2..N`. Fixed by grouping top-level directives with their indented continuation lines and excluding single-declaration `open ... in` lines from persistent scope replay.
2. **Global `notation` duplication across split parts (`T1-5` `HermitianMatPart1..4` -> `Qubit` / `MStatePart1`):** Re-emitting global `notation` in `Part2..N` created ambiguous macro interpretations downstream because `Part1` already exports global `notation`. Fixed by limiting reopened split directives to file-local declarations (`open`, `variable`, `universe`, `local notation`).
3. **Private Mathlib imports hidden under Lean `v4.37.0` `module` mode (`T1-6` `HilbertSchmidt`, `T1-5` `MStatePart1`):** `Mathlib.Analysis.InnerProductSpace.StarOrder` privately imports `Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap` (needed for `NonUnitalContinuousFunctionalCalculus ℝ (H →L[ℂ] H) IsSelfAdjoint`), and `MState` uses `Tuple.sort` from `Mathlib.Data.Fin.Tuple.Sort`. Added deterministic explicit `public import` synthesis in `transpile_slice`.

## 4. Pre-Ship Upstream Review Notes (Honest Gaps Before Opening PRs)

1. **Upstream `TauCeti` toolchain bump:** `TauCetiProject/TauCeti` `main` currently pins `leanprover/lean4:v4.38.0-rc2` (while `PhysProof` and this verification run pin stock `leanprover/lean4:v4.37.0`). Re-test each staged PR branch against `TauCeti` `main` after `git checkout -b cc0-export/<slice_id>` in `mischa-thisness/TauCeti`.
2. **`warningAsError = true` deprecation cleanup:** `TauCeti`'s `lakefile.toml` sets `warningAsError = true` and `weak.linter.mathlibStandardSet = true`. Under stock `v4.37.0`, the `56` exported files build with `0` errors and `154` deprecation/style warnings (primarily `push_neg` -> `push Not`, `if_pos`/`if_neg` -> `ite_eq_left`/`ite_eq_right`, `Set.mem_setOf_eq`, and `unusedSectionVars`). Clean those warnings per-PR before opening upstream PRs.
3. **Upstream `3,000`-LOC PR review cap:** `T1-1` (`1,684` LOC), `T1-2` (`2,563` LOC), and `T1-4` (`839` LOC) are single-PR ready immediately; `T1-3`, `T1-5`, `T1-6`, and `T1-7` should be split into 2–3 stacked PRs per the table above.
4. **Namespace polishing:** Emitted files preserve original `namespace PhysProof...` blocks for zero-refactor kernel fidelity; rename to `TauCeti.*` namespaces if requested by upstream `TauCeti` maintainers.

## 5. Full 56-File Staged Manifest (`0` SPDX / `0` Purity / `0` PII / `<= 750` LOC)

### `T1-1-mathlib-gaps` (`TauCeti.Analysis.InnerProductSpace.PhysProofExport.*` · `8` files · `1,684` LOC · bundle sha256 `bf5759c636a14d2ad1b2d694fe56d4346387e06095a6cb7205d021a6c6756718`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/PermanentPosSemidef.lean` | `146` | `0354168c16d9e483` | `PhysProof.Mathlib.PermanentPosSemidef` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/ULiftInnerProduct.lean` | `63` | `698c20baa0caeb9e` | `PhysProof.Mathlib.ULiftInnerProduct` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/MatrixMeasurableSpace.lean` | `37` | `37907c712f890c70` | `PhysProof.Mathlib.MatrixMeasurableSpace` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/LpSeparable.lean` | `76` | `48f21b911a842a8c` | `PhysProof.Mathlib.LpSeparable` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/HilbertTensorProduct.lean` | `95` | `9c2c573a725368d1` | `PhysProof.Mathlib.HilbertTensorProduct` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/IteratedTensorPart1.lean` | `743` | `cd95aabcb723889a` | `PhysProof.Mathlib.IteratedTensor` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/IteratedTensorPart2.lean` | `264` | `8c79ef398e7973c2` | `PhysProof.Mathlib.IteratedTensor` |
| `TauCeti/Analysis/InnerProductSpace/PhysProofExport/SymMapDescent.lean` | `260` | `32cda0322960f606` | `PhysProof.Mathlib.SymMapDescent` |

### `T1-2-forward-cone-gluing` (`TauCeti.Analysis.Complex.ForwardTube.*` · `6` files · `2,563` LOC · bundle sha256 `c3b1f202683fc2cca689c2e82c930f6b0b6c2e31bc4a7b0d6196dced45552020`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/Analysis/Complex/ForwardTube/ForwardConeLaplacePart1.lean` | `720` | `b0e1779babb1c2fb` | `PhysProof.Analysis.ComplexAnalysis.ForwardConeLaplace` |
| `TauCeti/Analysis/Complex/ForwardTube/ForwardConeLaplacePart2.lean` | `344` | `86cfabf81fd6fe0a` | `PhysProof.Analysis.ComplexAnalysis.ForwardConeLaplace` |
| `TauCeti/Analysis/Complex/ForwardTube/RealAxisGluing.lean` | `216` | `46b6d8af5d7abd8f` | `PhysProof.Analysis.ComplexAnalysis.RealAxisGluing` |
| `TauCeti/Analysis/Complex/ForwardTube/RealCenteredBallGluing.lean` | `259` | `49f68a2a43b76663` | `PhysProof.Analysis.ComplexAnalysis.RealCenteredBallGluing` |
| `TauCeti/Analysis/Complex/ForwardTube/AnalyticCollarDecay.lean` | `289` | `56374c240fa34b48` | `PhysProof.Analysis.ComplexAnalysis.AnalyticCollarDecay` |
| `TauCeti/Analysis/Complex/ForwardTube/UniformStripFourierExtension.lean` | `735` | `d24b0efa24e3f96a` | `PhysProof.Analysis.ComplexAnalysis.UniformStripFourierExtension` |

### `T1-3-symplectic-noether` (`TauCeti.NumericalAnalysis.Symplectic.*` · `9` files · `3,706` LOC · bundle sha256 `c373856f7840073f0edde5dc1d8a9a8429371f318fc4c1f3aa5227ba89b56ebe`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/NumericalAnalysis/Symplectic/Foundations/Units.lean` | `372` | `e6ed5954a9b59c0a` | `PhysProof.Foundations.Units` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Lagrangian.lean` | `569` | `2429e089a2c92d39` | `PhysProof.Physics.Classical.Lagrangian` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Hamiltonian.lean` | `517` | `d52e752472ac6bb8` | `PhysProof.Physics.Classical.Hamiltonian` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Symplectic/Basic.lean` | `503` | `dcfbb3a917b7abb1` | `PhysProof.Physics.Classical.Symplectic.Basic` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Symplectic/Integrators.lean` | `314` | `0ad95ebccbc76f79` | `PhysProof.Physics.Classical.Symplectic.Integrators` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Symplectic/ShadowHamiltonian.lean` | `554` | `689412feb5204006` | `PhysProof.Physics.Classical.Symplectic.ShadowHamiltonian` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/Symplectic/NegativeControls.lean` | `288` | `d8f7449cf7071330` | `PhysProof.Physics.Classical.Symplectic.NegativeControls` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/DiscreteMechanics/Variational.lean` | `299` | `6031fb986d27511f` | `PhysProof.Physics.Classical.DiscreteMechanics.Variational` |
| `TauCeti/NumericalAnalysis/Symplectic/Physics/Classical/DiscreteMechanics/DiscreteNoether.lean` | `290` | `c6fd74fcd5de5b40` | `PhysProof.Physics.Classical.DiscreteMechanics.DiscreteNoether` |

### `T1-4-quantum-info-lieb-robinson` (`TauCeti.QuantumInfo.Locality.*` · `2` files · `839` LOC · bundle sha256 `1a21d971f68e345fe73c8d028dabf78f109fbbda57ef62f680a3caf90d5aea14`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/QuantumInfo/Locality/LiebRobinsonPart1.lean` | `711` | `6a1923b762ec50f6` | `PhysProof.QuantumInfo.LiebRobinson` |
| `TauCeti/QuantumInfo/Locality/LiebRobinsonPart2.lean` | `128` | `daaaccafdd95133a` | `PhysProof.QuantumInfo.LiebRobinson` |

### `T1-5-quantum-info-core` (`TauCeti.QuantumInfo.Core.*` · `14` files · `6,115` LOC · bundle sha256 `e1a6a0b58f5371e98634c89275c31c50841e5bb727e515ef5c89a1f072af63c8`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/QuantumInfo/Core/Prob.lean` | `353` | `3b7123dc8eb07d61` | `PhysProof.QuantumInfo.Prob` |
| `TauCeti/QuantumInfo/Core/HermitianMatPart1.lean` | `740` | `0979e71fc69c9d4c` | `PhysProof.QuantumInfo.HermitianMat` |
| `TauCeti/QuantumInfo/Core/HermitianMatPart2.lean` | `708` | `7392d1619533427f` | `PhysProof.QuantumInfo.HermitianMat` |
| `TauCeti/QuantumInfo/Core/HermitianMatPart3.lean` | `738` | `e2381f0432493080` | `PhysProof.QuantumInfo.HermitianMat` |
| `TauCeti/QuantumInfo/Core/HermitianMatPart4.lean` | `112` | `e4c64fc39fddf44c` | `PhysProof.QuantumInfo.HermitianMat` |
| `TauCeti/QuantumInfo/Core/Ket.lean` | `113` | `a126a09f28816d03` | `PhysProof.QuantumInfo.Ket` |
| `TauCeti/QuantumInfo/Core/MStatePart1.lean` | `737` | `a559f19090d48661` | `PhysProof.QuantumInfo.MState` |
| `TauCeti/QuantumInfo/Core/MStatePart2.lean` | `181` | `06a4917b4fb90d07` | `PhysProof.QuantumInfo.MState` |
| `TauCeti/QuantumInfo/Core/Qubit.lean` | `105` | `3e51f5716b42bdaf` | `PhysProof.QuantumInfo.Qubit` |
| `TauCeti/QuantumInfo/Core/TraceDistance.lean` | `239` | `4cba615711dad9bd` | `PhysProof.QuantumInfo.TraceDistance` |
| `TauCeti/QuantumInfo/Core/ChannelPart1.lean` | `736` | `5bc372c337b892a9` | `PhysProof.QuantumInfo.Channel` |
| `TauCeti/QuantumInfo/Core/ChannelPart2.lean` | `405` | `bfa48b32911579c8` | `PhysProof.QuantumInfo.Channel` |
| `TauCeti/QuantumInfo/Core/DiamondSDPPart1.lean` | `742` | `dd632489f1c4941d` | `PhysProof.QuantumInfo.DiamondSDP` |
| `TauCeti/QuantumInfo/Core/DiamondSDPPart2.lean` | `206` | `31fe55d497d8fb9e` | `PhysProof.QuantumInfo.DiamondSDP` |

### `T1-6-jentzsch-spectral` (`TauCeti.Analysis.Spectral.Jentzsch.*` · `7` files · `3,668` LOC · bundle sha256 `9895a2cd35eee8b28bc81d43689ab75e86b4a05cda915a8ced3415a5ac7c09ef`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/Analysis/Spectral/Jentzsch/HilbertSchmidt.lean` | `290` | `45426044d9d9ce84` | `PhysProof.Analysis.HilbertSchmidt` |
| `TauCeti/Analysis/Spectral/Jentzsch/PerronFrobenius.lean` | `303` | `abaeebb6c068734b` | `PhysProof.Analysis.PerronFrobenius` |
| `TauCeti/Analysis/Spectral/Jentzsch/ContinuousKernelCompact.lean` | `617` | `aa94ff91766c7736` | `PhysProof.Analysis.ContinuousKernelCompact` |
| `TauCeti/Analysis/Spectral/Jentzsch/JentzschSimplicityPart1.lean` | `735` | `04b54965eeb4662b` | `PhysProof.Analysis.JentzschSimplicity` |
| `TauCeti/Analysis/Spectral/Jentzsch/JentzschSimplicityPart2.lean` | `476` | `ad43fa9298028e9e` | `PhysProof.Analysis.JentzschSimplicity` |
| `TauCeti/Analysis/Spectral/Jentzsch/ContinuousKernelJentzsch.lean` | `564` | `6df240a40fdd6425` | `PhysProof.Analysis.ContinuousKernelJentzsch` |
| `TauCeti/Analysis/Spectral/Jentzsch/RealComplexL2Jentzsch.lean` | `683` | `57f57be6371da479` | `PhysProof.Analysis.RealComplexL2Jentzsch` |

### `T1-7-analytic-vector` (`TauCeti.Analysis.UnboundedOperator.*` · `10` files · `5,430` LOC · bundle sha256 `0135806a594622395223771f222fa2b42ad6dfa65431735d55a7819e95d57263`)

| Staged Target Path | LOC | SHA-256 (16 hex) | Clean-Room Source Module |
| :--- | ---: | :--- | :--- |
| `TauCeti/Analysis/UnboundedOperator/Basic.lean` | `151` | `2e25f61da1864fad` | `PhysProof.Analysis.UnboundedOperator.Basic` |
| `TauCeti/Analysis/UnboundedOperator/Adjoint.lean` | `327` | `85fe1f83a4490f16` | `PhysProof.Analysis.UnboundedOperator.Adjoint` |
| `TauCeti/Analysis/UnboundedOperator/Closure.lean` | `214` | `d903a095ab3910f3` | `PhysProof.Analysis.UnboundedOperator.Closure` |
| `TauCeti/Analysis/UnboundedOperator/Spectrum.lean` | `626` | `3ad2b65581f1dbd3` | `PhysProof.Analysis.UnboundedOperator.Spectrum` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart1.lean` | `656` | `14a76bf0a502b11b` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart2.lean` | `592` | `ebefb8488305d526` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart3.lean` | `742` | `244c4e5c79270ff6` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart4.lean` | `735` | `397bd64fb267b43b` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart5.lean` | `741` | `32ee4fd1f840ad82` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
| `TauCeti/Analysis/UnboundedOperator/AnalyticVectorPart6.lean` | `646` | `82164300fd083e13` | `PhysProof.Analysis.UnboundedOperator.AnalyticVector` |
