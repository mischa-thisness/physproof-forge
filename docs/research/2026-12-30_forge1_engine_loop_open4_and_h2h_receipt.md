# FORGE-1 Receipt: Manual `forge/engine_loop.py` Runs on the 4 Open Targets, Round-6 Lane Lemmas & Unseen Head-to-Head (`2026-12-30`)

> **Date:** `2026-12-30` · **Schemas:** `physproof-engine-attempt/v1`, `physproof-engine-loop/v1`, `physproof-engine-h2h-protocol/v1`, `physproof-engine-h2h-report/v1` · **Autonomous RSI:** `false` (`AUTONOMOUS_RSI_DEFAULT_ENABLED = False`; every episode started by hand) · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for orchestration, token accounting, and aggregate H2H scores; every solved target checked by stock `leanprover/lean4:v4.37.0`, and every solved `zero_axiom` target additionally checked by unmodified `nanoda_lib 0.4.33` `kernel.wasm` plus the `#![no_std]` structure/hash/flag checker `noetheron.wasm`) · **Compute:** Local Linux CPU only (`0.00 CU` Colab spend, `$0.00` GCP spend)

**In short**

- **Per-attempt logging (`forge/engine_loop.py`, `forge/engine_runner.py`):** every manual attempt now appends one fail-closed zero-PII JSONL record (`physproof-engine-attempt/v1`) containing target, prompt text and SHA-256, canonical model, explicit seed, prompt/completion/total tokens, stage and total wall times, all `9` gate verdicts, and exact failure reason.
- **4 open Wave-3 benchmark targets:** all `4/4` (`p5_symplectic_area_bilinear`, `p15_gram_diag_dom_nat`, `frontier_grid_cauchy_schwarz_2d_nat`, `frontier_causet_diamond_vol_nat`) promoted manually through stock Lean `v4.37.0` (`axioms = []`), `nanoda_lib 0.4.33` `kernel.wasm` (`proves_target = true`, `changed_builtins = []`), `noetheron.wasm` (`rc = 0`, `flags = 0`), and independent blind 3-mode `/lean-audit` (`17` total logged attempts across failed + passing rounds).
- **3 Round-6 lane helper lemmas (`CHAIN-3` and `CHAIN-6`):** all `3/3` compiled under stock Lean `v4.37.0` + `PhysProof` (`STANDARD_AXIOMS` only, `0` `sorryAx`, `12` total logged attempts; recorded as verified helper drafts with `promoted = false` because `standard` tier drafts were not run through `RootGates.lean` or blind 3-mode `/lean-audit`).
- **Pre-registered unseen head-to-head (`engine_loop` vs `single_worker`, `n = 8`, `Gemini Neon (XHigh)`, `40,000`-token cap, `<= 3` rounds/target):**
  - Overall: `engine_loop` solved **`8/8`** (`7/8` Round-1, `10` attempts, `13,304` estimated tokens) vs `single_worker` **`6/8`** (`4/8` Round-1, `16` attempts, `13,354` estimated tokens) — difference `+2/8` solved (two-sided Fisher exact `p = 0.4667`, **not** statistically significant at `α = 0.05` on `n = 8`).
  - **Honest tier split:** all of the gain came on the `4` pure-`CIC_0` (`zero_axiom`) unseen targets (`4/4` Round-1 in `7,002` tokens vs `0/4` Round-1 / `2/4` by Round 3 in `11,464` tokens; cold Round-1 Fisher exact `p = 0.0286`), where `X_evolve`-only anti-`propext` rules prevented the `propext` leaks that hit `single_worker` on `3/4` cold attempts. On the `4` `standard` Mathlib unseen targets, **`single_worker` beat `engine_loop`**: `4/4` Round-1 in `1,890` tokens vs `3/4` Round-1 (`4/4` by Round 3) in `6,302` tokens (`3.33×` token cost for zero solve-rate gain).

---

## 1. Per-Attempt Logging & Local Verifier Upgrades

- **`forge/engine_loop.py`:** added `SCHEMA_ENGINE_ATTEMPT = "physproof-engine-attempt/v1"`, `REQUIRED_ATTEMPT_GATE_KEYS` (`9` explicit gates: `model_policy`, `prefilter_statement_pin`, `prefilter_forbidden_tactics`, `prefilter_epistemic_interlock`, `prober`, `source_and_cone`, `stock_lean_v4_37`, `dual_kernel_cic0`, `blind_3mode_audit`), fail-closed `validate_attempt_receipt` / `build_attempt_receipt`, append-only zero-PII `AttemptReceiptLog`, and `summarize_attempt_receipts`, wired into `run_closed_loop_engine_episode`.
- **`forge/engine_runner.py`:** added pure-stdlib `LocalThreeKernelVerifier` (local stock `Lean v4.37.0` + built-in `leanexport` + `guards.ndjson_pin` + `guards.kernel_primitives` + unmodified `nanoda_lib 0.4.33` `kernel.wasm` + `noetheron.wasm` for `zero_axiom`, and `lake lean` via shared 8-slot lock for `standard` targets) and the pre-registered head-to-head fairness harness (`create_head_to_head_protocol`, `validate_head_to_head_protocol`, `evaluate_head_to_head_comparison`, failing closed on `HeldOutLeakageError`, `protocol_sha256` drift, model mismatch, or token/attempt budget overshoot).
- **Guard Mutation Coverage:** added `9` new single-guard weakening mutants (`5` in `forge/engine_loop.py`, `4` in `forge/engine_runner.py`), keeping `dependencies = []`, `KERNEL_AUTHORITY == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`, and `SUB_NEON_OPEN_WEIGHTS_DISABLED == True`.

---

## 2. Four Open Wave-3 Benchmark Targets (`4/4` Promoted, `zero_axiom` Pure `CIC_0`)

All four targets that remained `rc = 1` in Wave 3 (`2026-12-28_physproof_bench_wave3_and_strict_ood_forgesim_receipt.md`) were run manually through `forge/engine_loop.py::run_closed_loop_engine_episode` with `LocalThreeKernelVerifier` (`17` logged attempts total across failed and passing rounds; `20,331` estimated tokens; `21.27 s` total verifier wall time; `0` `SimLedger` writes on sealed `X_heldout`). Each promoted proof was independently audited by three fresh blind reviewers routed around the claimant (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`: `4/4` PASS in all three modes).

| Target (`zero_axiom`) | Split | Logged Attempts | Stock Lean `v4.37.0` | `nanoda_lib 0.4.33` (`kernel.wasm`) | `noetheron.wasm` (Structure/Flags) | `proof_loc_ratio` | `proof_sha256` / `h_sig` Prefix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `p5_symplectic_area_bilinear` | `X_evolve` | `2` | `177.46 ms` (`axioms=[]`) | `42.13 ms` (`79` decls, `proves_target=true`) | `0.850 ms` (`rc=0`, `flags=0`) | `8.00` | `edbdea2e21f20b5f` / `066e2f1d34bade27` |
| `p15_gram_diag_dom_nat` | `X_heldout` | `5` | `214.14 ms` (`axioms=[]`) | `49.49 ms` (`102` decls, `proves_target=true`) | `1.062 ms` (`rc=0`, `flags=0`) | `13.50` | `24a252531320e0fb` / `7dce8ec7cb422fd1` |
| `frontier_grid_cauchy_schwarz_2d_nat` | `X_evolve` | `5` | `242.04 ms` (`axioms=[]`) | `53.37 ms` (`120` decls, `proves_target=true`) | `1.253 ms` (`rc=0`, `flags=0`) | `13.00` | `201fe1ed3cad1327` / `fa9078430668d904` |
| `frontier_causet_diamond_vol_nat` | `X_evolve` | `5` | `255.67 ms` (`axioms=[]`) | `81.36 ms` (`118` decls, `proves_target=true`) | `2.257 ms` (`rc=0`, `flags=0`) | `13.67` | `c30a1dde666c1f76` / `7f7b477ff08f24c0` |

- **Scope disclosure:** all four statements are finite `Nat` algebraic inequalities (`p5`: 2D bilinear area expansion; `p15`: `2×2` diagonally dominant Gram form; `grid`: 2D 4-term Cauchy–Schwarz; `causet`: 4-term Alexandrov diamond product bound), checked in pure `CIC_0` without Mathlib. Full attempt log (including all `13` failed earlier attempts): [`2026-12-30_forge1_open4_attempts.jsonl`](2026-12-30_forge1_open4_attempts.jsonl).

---

## 3. Three Round-6 Lane Helper Lemmas (`CHAIN-3` & `CHAIN-6`, `standard` Tier)

To exercise `forge/engine_loop.py` on real `PhysProof` Mathlib obligations needed by active Round-6 lanes, three helper lemmas importing live `PhysProof` modules were run through `LocalThreeKernelVerifier` (`lake lean` via the shared 8-slot lock on an isolated CoW `PhysProof` Lake environment; `12` logged attempts total including `9` failed attempts; `5,371` estimated tokens; `54.11 s` total verifier wall time):

| Helper Lemma (`standard`) | Lane & Imported Module | Logged Attempts | Stock Lean `v4.37.0` | Axioms | `proof_loc_ratio` | `candidate_sha256` Prefix |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `r6_chain3_inStateCentralizer_star` | `CHAIN-3` (`ModularTomitaTakesaki`) | `4` | `3,964.91 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `2.00` | `db832ce4277bb593` |
| `r6_chain6_deSitter4_volDensity_eq` | `CHAIN-6` (`DeSitterQFTBridge`) | `1` | `2,558.06 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `1.17` | `99605fa051dc5b63` |
| `r6_chain6_deSitter4Metric_isMetricOn` | `CHAIN-6` (`DeSitterQFTBridge`) | `7` | `4,516.15 ms` (`PASS`) | `[Classical.choice, Quot.sound, propext]` | `3.40` | `195b7116d5f43fd2` |

- **Status disclosure:** `promoted = false` in [`2026-12-30_forge1_r6_lanes_attempts.jsonl`](2026-12-30_forge1_r6_lanes_attempts.jsonl) because these helper drafts were not checked against `PhysProof/Validation/RootGates.lean` or routed through blind 3-mode `/lean-audit` (they stay outside `PhysProof` `main` unless adopted and audited by the lane owners).

---

## 4. Pre-Registered Blind Head-to-Head on `8` Unseen Targets (`engine_loop` vs `single_worker`)

### Protocol (`r6-forge1-h2h-unseen-v1`, Locked Before Running Either Arm)

- **Protocol artifact:** [`2026-12-30_forge1_h2h_protocol.json`](2026-12-30_forge1_h2h_protocol.json) (`protocol_sha256 = 198d3a274a67ea8b2d3b18d8deb31f47cf508f59cad4ee649169e7c8ced8deda`).
- **Targets:** `8` newly written unseen targets (`4` `zero_axiom` pure-`CIC_0`, `4` `standard` Mathlib), with `32` prior benchmark/frontier IDs listed in `excluded_evolve_ids` (`0` overlap enforced fail-closed by `HeldOutLeakageError`).
- **Matched conditions:** identical canonical model `Gemini Neon (XHigh)`, `total_token_budget = 40,000`, `token_budget_per_target = 8,000`, `max_attempts_per_target = 3`, `success_rule = kernel_verified_strict`.
- **Two isolated workers:** Arm B (`single_worker`) received only the pinned statement + tier constraint + compiler diagnostics between rounds. Arm A (`engine_loop`) additionally received `X_evolve`-only `ForgeSIM` rules in Round-1 prompts, billed directly into Arm A's `prompt_tokens`.

### Overall & Tier-Stratified Results

| Slice | Arm | Solved | Cold Round-1 | Attempts | Prompt Tokens | Completion Tokens | Total Est. Tokens | Verifier Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Unseen (`n = 8`)** | **`engine_loop`** | **`8/8` (`100.0%`)** | **`7/8` (`87.5%`)** | `10` | `7,243` | `6,061` | `13,304` | `219.24 s` |
| **All Unseen (`n = 8`)** | **`single_worker`** | `6/8` (`75.0%`) | `4/8` (`50.0%`) | `16` | `1,290` | `12,064` | `13,354` | `35.61 s` |
| `zero_axiom` (`n = 4`) | `engine_loop` | **`4/4`** | **`4/4`** | `4` | `2,886` | `4,116` | **`7,002`** | `26.90 s` |
| `zero_axiom` (`n = 4`) | `single_worker` | `2/4` | `0/4` | `12` | `827` | `10,637` | `11,464` | `15.61 s` |
| `standard` (`n = 4`) | `engine_loop` | `4/4` | `3/4` | `6` | `4,357` | `1,945` | `6,302` | `192.34 s` |
| `standard` (`n = 4`) | `single_worker` | **`4/4`** | **`4/4`** | **`4`** | `463` | `1,427` | **`1,890`** | `19.99 s` |

### Per-Target Paired Outcomes

| Unseen Target | Tier | `engine_loop` | `single_worker` | Notes |
| :--- | :---: | :--- | :--- | :--- |
| `unseen_cic0_weighted_am_gm_nat` | `zero_axiom` | Solved r1 (`1,419` tok) | **Failed** 3/3 (`1,925` tok) | `single_worker` r1 leaked `propext`; r2–r3 `Nat.rec`/`Or.inr` syntax errors |
| `unseen_cic0_cube_sum_bound_nat` | `zero_axiom` | Solved r1 (`1,601` tok) | **Failed** 3/3 (`2,833` tok) | `single_worker` r1 leaked `propext`; r2–r3 `Or.inr` case-split errors |
| `unseen_cic0_lagrange_3d_cross_nat` | `zero_axiom` | Solved r1 (`2,062` tok) | Solved r3 (`3,820` tok) | `single_worker` r1 leaked `propext`; recovered on r3 |
| `unseen_cic0_chebyshev_3term_nat` | `zero_axiom` | Solved r1 (`1,920` tok) | Solved r3 (`2,886` tok) | `single_worker` r1 type mismatch; recovered on r3 |
| `unseen_std_spectral_exp_conv_bound` | `standard` | Solved r1 (`1,127` tok) | Solved r1 (`419` tok) | Tie on solve; `engine_loop` paid `2.69×` tokens for `CIC_0` prompt text |
| `unseen_std_kl_pinsker_log_sum_two` | `standard` | Solved r1 (`1,274` tok) | Solved r1 (`657` tok) | Tie on solve; `engine_loop` paid `1.94×` tokens |
| `unseen_std_hilbert_bergstrom_norm_sq` | `standard` | Solved r1 (`956` tok) | Solved r1 (`225` tok) | Tie on solve; `engine_loop` paid `4.25×` tokens |
| `unseen_std_matrix_frobenius_cauchy_sq` | `standard` | Solved r3 (`2,945` tok) | **Solved r1** (`589` tok) | `single_worker` won outright (`5.00×` fewer tokens, 1 round vs 3) |

### Honest Answer to the Benchmark Question & Explicit Limits

Does `engine_loop` beat one worker with the same budget on unseen targets? **Mixed — yes on pure-`CIC_0` (`zero_axiom`), no on `standard` Mathlib, and not statistically significant overall at `n = 8`:**

1. **Overall statistical power is low (`n = 8`):** two-sided Fisher exact is `p = 0.4667` for overall solve rate (`8/8` vs `6/8`) and `p = 0.2821` for overall cold Round-1 (`7/8` vs `4/8`). On the `zero_axiom` subset alone, cold Round-1 (`4/4` vs `0/4`) reaches two-sided `p = 0.0286` (overall `4/4` vs `2/4`: `p = 0.4286`).
2. **Unconditional `ForgeSIM` injection hurts `standard` Mathlib targets:** injecting `~700` tokens of `CIC_0`-oriented anti-`propext` playbook into every `standard` Mathlib prompt gave `0` solve-rate gain, worse Round-1 solve rate (`3/4` vs `4/4`), and `3.33×` higher estimated token spend (`6,302` vs `1,890`). Tier-conditional prompt routing is clearly needed so `standard` targets do not pay `CIC_0` prompt overhead.
3. **Token accounting limitation:** `deterministic_utf8_div4_estimate` (`ceil(len(utf8)/4)`) accounts strictly for logged prompt text plus emitted Lean candidate code. Hidden chain-of-thought reasoning tokens are not exposed by the agent harness and are **not** included in either arm's `13,304` / `13,354` figure.
4. **Wall-clock confounding:** Arm A ran during higher host CPU contention (`load avg ~41–48` from parallel Lean builds), inflating `unseen_std_matrix_frobenius_cauchy_sq` r3 alone to `100.1 s` vs `5.1 s` in Arm B. Wall times are therefore not comparable across arms.
5. **Promotion & audit scope on H2H targets:** under pre-registered `success_rule = kernel_verified_strict`, passing H2H attempts were not routed through blind 3-mode `/lean-audit` (`promoted = false` in both H2H logs), and `standard` tier attempts did not export `nanoda_lib`/`noetheron.wasm` closures (`dual_kernel_cic0` passes vacuously when `tier == "standard"` and no NDJSON is supplied). Every `zero_axiom` passing H2H proof (`4/4` in `engine_loop`, `2/4` in `single_worker`) passed live stock Lean `v4.37.0` (`axioms = []`), `ndjson_pin`, `kernel_primitives`, `nanoda_lib 0.4.33` `kernel.wasm` (`proves_target = true`, `changed_builtins = []`), and `noetheron.wasm` (`rc = 0`, `flags = 0`).

---

## 5. Artifacts & Exact Reproduction Commands

| Artifact (`docs/research/`) | Bytes | SHA-256 |
| :--- | :---: | :--- |
| [`2026-12-30_forge1_open4_attempts.jsonl`](2026-12-30_forge1_open4_attempts.jsonl) | `119,911` | `66d94aafd55a28cb905c8ae8e642fb9ac452726eca0ebd1caf445a68b07e08c5` |
| [`2026-12-30_forge1_r6_lanes_attempts.jsonl`](2026-12-30_forge1_r6_lanes_attempts.jsonl) | `51,711` | `a1fbff968d96c02402b9fb88cad981cdbc60bf16bda0cbac6a5ec670eb5e68ad` |
| [`2026-12-30_forge1_h2h_protocol.json`](2026-12-30_forge1_h2h_protocol.json) | `9,770` | `5f2d3f92c68287d79a323d5d237f351d92dac2301c29e17621dab0894b214b96` |
| [`2026-12-30_forge1_h2h_engine_loop_attempts.jsonl`](2026-12-30_forge1_h2h_engine_loop_attempts.jsonl) | `76,592` | `cab88ee09b87b7250fe0f6d49cc10a5c24efec10f3e9910a38c2017f92061ed7` |
| [`2026-12-30_forge1_h2h_single_worker_attempts.jsonl`](2026-12-30_forge1_h2h_single_worker_attempts.jsonl) | `93,161` | `1834e7d8b2d4f664862856eb0fa8d1e99676fbd80251f058d4f44d2d26e7704a` |
| [`2026-12-30_forge1_h2h_report.json`](2026-12-30_forge1_h2h_report.json) | `15,722` | `7bcee821d41c43ac8840ceedf4256436b3265383331a8e897b432de3bf5b8f3e` |

To deterministically recompute the head-to-head report from the committed pre-registered protocol and JSONL attempt logs (pure Python `>= 3.10` stdlib, zero API keys, zero network):

```bash
python3 -m forge.engine_runner compare-h2h \
  --protocol docs/research/2026-12-30_forge1_h2h_protocol.json \
  --loop-log docs/research/2026-12-30_forge1_h2h_engine_loop_attempts.jsonl \
  --single-log docs/research/2026-12-30_forge1_h2h_single_worker_attempts.jsonl
```

To re-verify any single recorded `zero_axiom` candidate proof locally through stock `Lean v4.37.0` + `nanoda_lib 0.4.33` `kernel.wasm` + `noetheron.wasm`, extract `candidate_code` from any JSONL row and run `python3 -m forge.engine_runner probe-attempt ...`. Model sampling itself is non-deterministic and cannot be replayed bit-for-bit; every emitted proof, prompt, seed, gate verdict, and SHA-256 is recorded verbatim in the JSONL logs above.
