# FORGE-1 Receipt: Per-Attempt Logging, Local Verifier & Manual Promotion of the 4 Open Targets (`2026-12-30`)

> **Date:** `2026-12-30` · **Schemas:** `physproof-engine-attempt/v1`, `physproof-engine-loop/v1`, `physproof-engine-h2h-protocol/v1`, `physproof-engine-h2h-report/v1` · **Autonomous RSI:** `false` (`AUTONOMOUS_RSI_DEFAULT_ENABLED = False`; every episode started by hand) · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for orchestration and token accounting; every solved target checked by stock `leanprover/lean4:v4.37.0`, and every solved `zero_axiom` target checked by Lean and a second independent kernel, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, plus the `#![no_std]` structure/hash/flag checker `noetheron.wasm`) · **Compute:** Local Linux CPU only (`0.00 CU` Colab spend, `$0.00` GCP spend)

**In short**

- **Per-attempt logging (`forge/engine_loop.py`):** every manual attempt appends one fail-closed zero-PII JSONL record (`physproof-engine-attempt/v1`) recording target, prompt text and SHA-256, canonical model, explicit seed, prompt/completion/total tokens, stage and total wall times, all `9` gate verdicts, and exact failure reason.
- **Local verifier & paired-McNemar head-to-head harness (`forge/engine_runner.py`):** pure-stdlib runner checking `zero_axiom` proofs through Lean and a second independent kernel (`nanoda_lib 0.4.33` `kernel.wasm`) plus `noetheron.wasm` (structure/hash/flag checker), and `standard` proofs through `lake lean`, together with a fail-closed head-to-head protocol/comparison harness using paired exact McNemar's test and optional prompt-fairness checks.
- **4 open Wave-3 benchmark targets:** all `4/4` (`p5_symplectic_area_bilinear`, `p15_gram_diag_dom_nat`, `frontier_grid_cauchy_schwarz_2d_nat`, `frontier_causet_diamond_vol_nat`) promoted manually through Lean (`axioms = []`), a second independent kernel (`nanoda_lib 0.4.33` `kernel.wasm`, `proves_target = true`, `changed_builtins = []`), the structure/hash/flag checker `noetheron.wasm` (`rc = 0`, `flags = 0`), and independent blind 3-mode `/lean-audit` (`17` total logged attempts across failed and passing rounds).
- **3 Round-6 lane helper lemmas (`CHAIN-3` and `CHAIN-6`):** all `3/3` compiled under stock Lean `v4.37.0` + `PhysProof` (`STANDARD_AXIOMS` only, `0` `sorryAx`, `12` total logged attempts; recorded with `promoted = false` as un-audited helper drafts outside `PhysProof` `main`).
- **Unseen head-to-head comparison:** deferred to a separate pre-committed protocol commit (fixed and pushed before running either arm) using identical task text across arms, explicit axiom rules in both arms, automated compiler-only repair, and the paired exact McNemar test implemented here.

---

## 1. Per-Attempt Logging & Local Verifier Upgrades

- **`forge/engine_loop.py`:** added `SCHEMA_ENGINE_ATTEMPT = "physproof-engine-attempt/v1"`, `REQUIRED_ATTEMPT_GATE_KEYS` (`9` explicit gates: `model_policy`, `prefilter_statement_pin`, `prefilter_forbidden_tactics`, `prefilter_epistemic_interlock`, `prober`, `source_and_cone`, `stock_lean_v4_37`, `dual_kernel_cic0`, `blind_3mode_audit`), fail-closed `validate_attempt_receipt` / `build_attempt_receipt`, append-only zero-PII `AttemptReceiptLog`, and `summarize_attempt_receipts`, wired into `run_closed_loop_engine_episode`.
- **`forge/engine_runner.py`:** added pure-stdlib `LocalThreeKernelVerifier` (local stock Lean `v4.37.0` + built-in `leanexport` + `guards.ndjson_pin` + `guards.kernel_primitives` + unmodified `nanoda_lib 0.4.33` `kernel.wasm` + `noetheron.wasm` for `zero_axiom`, and `lake lean` via shared slot locks for `standard` targets), `exact_mcnemar_two_sided`, `build_compiler_only_repair_prompt`, and the head-to-head fairness harness (`create_head_to_head_protocol`, `validate_head_to_head_protocol`, `evaluate_head_to_head_comparison`, failing closed on `HeldOutLeakageError`, `protocol_sha256` drift, model mismatch, budget overshoot, forbidden prompt substrings, missing tier rules, or divergent Round-1 base task blocks).
- **Guard Mutation Coverage:** added `12` single-guard weakening mutants (`5` in `forge/engine_loop.py`, `7` in `forge/engine_runner.py`), keeping `dependencies = []`, `KERNEL_AUTHORITY == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`, and `SUB_NEON_OPEN_WEIGHTS_DISABLED == True`.

---

## 2. Four Open Wave-3 Benchmark Targets (`4/4` Promoted, `zero_axiom` Pure `CIC_0`)

All four targets that remained `rc = 1` in Wave 3 (`2026-12-28_physproof_bench_wave3_and_strict_ood_forgesim_receipt.md`) were run manually through `forge/engine_loop.py::run_closed_loop_engine_episode` with `LocalThreeKernelVerifier` (`17` logged attempts total across failed and passing rounds; `20,331` estimated tokens via `utf8/4`, excluding hidden chain-of-thought reasoning tokens; `21.27 s` total verifier wall time; `0` `SimLedger` writes on sealed `X_heldout`). Each promoted proof passed Lean and a second independent kernel (`nanoda_lib 0.4.33`), the structure/hash/flag check (`noetheron.wasm`), and three independent blind reviewers routed around the claimant (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`: `4/4` PASS in all three modes).

| Target (`zero_axiom`) | Split | Logged Attempts | Stock Lean `v4.37.0` | `nanoda_lib 0.4.33` (`kernel.wasm`) | `noetheron.wasm` (Structure/Flags) | `proof_loc_ratio` | `proof_sha256` / `h_sig` Prefix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `p5_symplectic_area_bilinear` | `X_evolve` | `2` | `177.46 ms` (`axioms=[]`) | `42.13 ms` (`79` decls, `proves_target=true`) | `0.850 ms` (`rc=0`, `flags=0`) | `8.00` | `edbdea2e21f20b5f` / `066e2f1d34bade27` |
| `p15_gram_diag_dom_nat` | `X_heldout` | `5` | `214.14 ms` (`axioms=[]`) | `49.49 ms` (`102` decls, `proves_target=true`) | `1.062 ms` (`rc=0`, `flags=0`) | `13.50` | `24a252531320e0fb` / `7dce8ec7cb422fd1` |
| `frontier_grid_cauchy_schwarz_2d_nat` | `X_evolve` | `5` | `242.04 ms` (`axioms=[]`) | `53.37 ms` (`120` decls, `proves_target=true`) | `1.253 ms` (`rc=0`, `flags=0`) | `13.00` | `201fe1ed3cad1327` / `fa9078430668d904` |
| `frontier_causet_diamond_vol_nat` | `X_evolve` | `5` | `255.67 ms` (`axioms=[]`) | `81.36 ms` (`118` decls, `proves_target=true`) | `2.257 ms` (`rc=0`, `flags=0`) | `13.67` | `c30a1dde666c1f76` / `7f7b477ff08f24c0` |

- **Scope disclosure:** all four statements are finite `Nat` algebraic inequalities (`p5`: 2D bilinear area expansion; `p15`: `2×2` diagonally dominant Gram form; `grid`: 2D 4-term Cauchy–Schwarz; `causet`: 4-term Alexandrov diamond product bound), checked in pure `CIC_0` without Mathlib. Full attempt log (`17` entries: `9` were refused by the compiler, `4` compiled and only lacked the blind audit, `4` are the promoted ones; every entry carries `round_idx = 1`, because each was started by hand, but the prompts of the later ones are marked "Repair Round" and contain a short written hint about the last failure; the log does not say who wrote the hints, and their cost is not counted): [`2026-12-30_forge1_open4_attempts.jsonl`](2026-12-30_forge1_open4_attempts.jsonl).

---

## 3. Three Round-6 Lane Helper Lemmas (`CHAIN-3` & `CHAIN-6`, `standard` Tier)

Three helper lemmas importing live `PhysProof` modules needed by active Round-6 lanes were run through `LocalThreeKernelVerifier` (`lake lean` via the shared slot lock on an isolated CoW `PhysProof` Lake environment; `12` logged attempts total including `9` failed attempts; `5,371` estimated tokens via `utf8/4`, excluding hidden reasoning tokens; `54.11 s` total verifier wall time):

| Helper Lemma (`standard`) | Lane & Imported Module | Logged Attempts | Stock Lean `v4.37.0` | Axioms | `proof_loc_ratio` | `candidate_sha256` Prefix |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `r6_chain3_inStateCentralizer_star` | `CHAIN-3` (`ModularTomitaTakesaki`) | `4` | `3,964.91 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `2.00` | `db832ce4277bb593` |
| `r6_chain6_deSitter4_volDensity_eq` | `CHAIN-6` (`DeSitterQFTBridge`) | `1` | `2,558.06 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `1.17` | `99605fa051dc5b63` |
| `r6_chain6_deSitter4Metric_isMetricOn` | `CHAIN-6` (`DeSitterQFTBridge`) | `7` | `4,516.15 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `3.40` | `195b7116d5f43fd2` |

- **Status disclosure:** `promoted = false` in [`2026-12-30_forge1_r6_lanes_attempts.jsonl`](2026-12-30_forge1_r6_lanes_attempts.jsonl) because these helper drafts were not checked against `PhysProof/Validation/RootGates.lean` or routed through blind 3-mode `/lean-audit` (they stay outside `PhysProof` `main` unless adopted and audited by the lane owners).

---

## 4. Artifacts & Reproduction

| Artifact (`docs/research/`) | Bytes | SHA-256 |
| :--- | :---: | :--- |
| [`2026-12-30_forge1_open4_attempts.jsonl`](2026-12-30_forge1_open4_attempts.jsonl) | `119,911` | `66d94aafd55a28cb905c8ae8e642fb9ac452726eca0ebd1caf445a68b07e08c5` |
| [`2026-12-30_forge1_r6_lanes_attempts.jsonl`](2026-12-30_forge1_r6_lanes_attempts.jsonl) | `51,711` | `a1fbff968d96c02402b9fb88cad981cdbc60bf16bda0cbac6a5ec670eb5e68ad` |

To verify unit tests, guard mutations, and zero-dependency SPDX hygiene locally:

```bash
python3 -m unittest tests.test_engine_loop tests.test_engine_runner -v
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```

Model sampling itself is non-deterministic and cannot be replayed bit-for-bit; every emitted candidate proof, prompt, seed, gate verdict, and SHA-256 is recorded verbatim in the JSONL logs above and can be independently re-verified through stock Lean `v4.37.0`, `nanoda_lib 0.4.33`, and `noetheron.wasm`.
