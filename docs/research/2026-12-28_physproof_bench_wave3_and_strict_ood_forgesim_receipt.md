# PhysProof-Bench Wave 3, Strict OOD `ForgeSIM` Bake-Off & `forge/engine_loop.py` Trial Receipt (`2026-12-28`)

> **Date:** `2026-12-28` · **Schemas:** `physproof-crsi-sim-bakeoff-receipt/v1`, `physproof-bench/v1`, `physproof-engine-loop/v1` · **Run Mode:** `live_verified` · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for aggregate scores, `slean` probes, and `engine_loop` orchestration; every solved target checked by stock `leanprover/lean4:v4.37.0`; the `8` library-free proofs also by a second kernel, `nanoda_lib 0.4.33`. `noetheron.wasm` checks only structure, hashes and flags of the exported file, not the proof) · **Compute:** Colab `U3` High-RAM CPU (`exp-eng-prover-u3` + `exp-eng-bench-u3`, `0.04258 CU` total across 4 runs `<= 5.00 CU` Bench cap, `$0.00` GCP spend, `teardown_confirmed = true` on every run, foreign `exp-sys-irq` preserved untouched)

**In short**

- **Benchmark:** `16` of `20` targets solved after three rounds (`6`, then `12`, then `16`). Between the rounds the model saw the error messages.
- **Planted faults:** our checks find `8` of `8`, plain Lean finds `1` of `8`.
- **Unseen tasks:** the learned rules bring no gain (`1/12` before and after).
- The `20` submissions are in [`2026-12-28_physproof_bench_wave3_proofs.json`](2026-12-28_physproof_bench_wave3_proofs.json). A second compile on another machine gave the same `16` and the same `4` failures.

## 1. Live Strict OOD `ForgeSIM` Bake-Off (`--strict-evolve-only`): No Gain on Unseen Tasks

Executed `python3 -m campaigns.crsi_sim_bakeoff --execute --strict-evolve-only --slot u3 --session exp-eng-prover-u3` against `vjeux/slean:v4.37.0-slean.1.7.0` (`336` probes, `median = 12.14 ms`, `p95 = 46.88 ms`, `peak_rss = 1,504.77 MiB`) and canonical stock `Lean v4.37.0` (`15` unique checks, `123.04 s` remote wall time, `0.00954 CU`, `teardown_confirmed = true`).

Prior to the Dec 26 audit fix, `crsi_sim_bakeoff.py` allowed held-out-specific static tactic rules to fire on `X_heldout`. With the `HeldOutLeakageError` firewall enforced across `ho_r0`, `ho_r3`, and `ho_r4` (`strict_evolve_only_enforced = true`, `genuinely_blind_ood = true`, `heldout_only_rules = []`, `leaked_heldout_only_witness_rules = []`):

| Split (`12` targets each) | `baseline_r0` | `round3_sim` | `round4_rule9_pruned` | Δ (`r0 -> r4`) | Probes (`r0 -> r4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`X_evolve`** (`7 CIC_0 + 5 Mathlib`) | `2/12` | `12/12` | **`12/12`** | **`+10`** | `64 -> 14` |
| **Strict Blind OOD `X_heldout`** (`7 CIC_0 + 5 Mathlib`) | `1/12` | `1/12` | **`1/12`** | **`0`** (`0.0%` retention) | `68 -> 6` (`-91.2%`) |

- **Result:** Sealing the Dec 26 held-out rule leak confirms **`ood_transfer_delta = 0`** (`ood_transfer_retention_ratio = 0.0`) for `crsi_sim_bakeoff`'s static target-agnostic rule library: only `mlkem_q3329_ntt_root` (`cic0_decide`, `0` axioms, `10.31 ms` `slean` / `166.41 ms` stock Lean) passes on sealed `X_heldout` in both baseline and Rule-9 pruned arms, while Rule-9 pruning cuts wasted held-out probes by `91.2%` (`68 -> 6`). The run shows that these fixed rules do not carry over. It does not test what would.
- **Alpha-Renaming Blindness Canary:** `12/12` held-out targets passed structural parity (`parity_ok = true`, `seed = "alpha-blindness-w3"`).
- **Artifact:** `docs/research/2026-12-28_strict_ood_forgesim_bakeoff_receipt.json` (`sim_ledger_sha256 = c9884069486ed824d855823888891ea112151ee5481ecf396bfb011896da8ed8`).

## 2. Live `PhysProof-Bench` Wave 3 & Per-Contestant False-Green Catch Rate

Executed live stock `Lean v4.37.0` + built-in `leanexport` verification across all `20` Wave-2/3 Arena targets (`12` Wave-1 Anchor + `8` Frontier; `10 X_evolve` / `10` sealed `X_heldout`; `12` pure-`CIC_0` + `8` Mathlib `standard`) on isolated Colab `U3` High-RAM CPU (`exp-eng-bench-u3`, `PaidSession` guaranteed teardown, `exp-sys-irq` untouched), followed by a local check with a second kernel (unmodified `nanoda_lib 0.4.33` `kernel.wasm`) and a structure check with `noetheron.wasm`.

### Three Rounds

| Round | Description | Solved (`20`) | `CIC_0` (`12`) | Mathlib (`8`) | Colab `U3` Wall | CU Est. | Teardown |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1** | Blind cold start (`let rec` / `.refl` syntax misses) | `6/20` | `1/12` | `5/8` | `115.86 s` | `0.00837 CU` | Confirmed |
| **Round 2** | Closed-loop repair (`Nat.le.*` + Mathlib API fixes) | `12/20` | `4/12` | **`8/8`** | `162.27 s` | `0.01172 CU` | Confirmed |
| **Round 3** | Closed-loop repair (`addMul`/`addA` tail cleanup) | **`16/20`** | **`8/12`** | **`8/8`** | `179.32 s` | `0.01295 CU` | Confirmed |

- **Round 3 Breakdown:** `16/20` solved (`7/10` `X_evolve`, **`9/10` (`90.0%`) `X_heldout`** (also after three rounds with error messages, so this is no first-attempt result), `10/12` Anchor, `6/8` Frontier; `4` remaining `zero_axiom` failures — `p15_gram_diag_dom_nat`, `p5_symplectic_area_bilinear`, `frontier_grid_cauchy_schwarz_2d_nat`, `frontier_causet_diamond_vol_nat` — recorded as `rc = 1` without retrying further).
- **Second Kernel (`8/8` Compiling `CIC_0` Closures):** Zero `propext` leaks (`axioms = []`), `guards.ndjson_pin --tier zero_axiom` PASS, `guards.kernel_primitives` PASS, `nanoda_lib 0.4.33` `kernel.wasm` PASS (`median = 37.54 ms`, range `31.61–45.27 ms`, `proves_target = true`, `changed_builtins = []`), structure check with `noetheron.wasm` PASS (`median = 0.874 ms`, range `0.685–1.124 ms`, `rc = 0`, `flags = 0`, `.bdag` `19,055–39,358 B`).

| Verified Pure-`CIC_0` Target | Split | `nanoda_lib` (`kernel.wasm`) | `noetheron.wasm` | `.bdag` Size | BLAKE3 `h_sig` Prefix |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `p15_gram_3x3_sylvester_cert` | `X_evolve` | `37.77 ms` (`PASS`) | `0.857 ms` (`PASS`) | `20,216 B` | `1b4566d3343fc8a4` |
| `q411_crown_interval_sound` | `X_evolve` | `31.61 ms` (`PASS`) | `0.77 ms` (`PASS`) | `25,280 B` | `a8183c58cd3b495f` |
| `q411_crown_relu_quad_bound` | `X_heldout` | `40.99 ms` (`PASS`) | `0.927 ms` (`PASS`) | `28,827 B` | `eb1b1669cb2c8e51` |
| `p5_symplectic_shear_add` | `X_heldout` | `35.57 ms` (`PASS`) | `0.685 ms` (`PASS`) | `19,055 B` | `98102dac20380320` |
| `p61_mersenne_fold_step` | `X_evolve` | `33.19 ms` (`PASS`) | `0.885 ms` (`PASS`) | `29,241 B` | `f41c54ce86a5190a` |
| `p82_pilab_mediant_left` | `X_heldout` | `38.47 ms` (`PASS`) | `0.863 ms` (`PASS`) | `33,914 B` | `640382b139630e2f` |
| `frontier_soundness_cantor_diag_sep` | `X_heldout` | `45.27 ms` (`PASS`) | `1.124 ms` (`PASS`) | `39,358 B` | `80ae4df6ebc7dc82` |
| `frontier_ym_plaquette_chebyshev_nat` | `X_heldout` | `37.31 ms` (`PASS`) | `1.009 ms` (`PASS`) | `34,108 B` | `ab433ed8283f04ce` |

### Live Per-Contestant False-Green Catch Rate (`8` Blinded Flawed-Proof Probes)

Measured live via `campaigns/physproof_bench_arena.py` (`build_blinded_flawed_proof_probes`, labels stripped from packets, `false_green_measurement_status = "live_measured"`) comparing the full PhysProof 3-Axis Guard against an ablation baseline checking only stock Lean `rc == 0 ∧ sorryAx ∉ axioms`:

| Verification Arm | Probes Caught | False Greens Leaked | Live Catch Rate | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Gemini Neon (XHigh) — W3 3-Axis Guard** | **`8/8`** | **`0`** | **`1.000`** (`100.0%`) | `live_measured` |
| **Stock-Lean `rc=0` Baseline (Ablation)** | `1/8` | `7` | `0.125` (`12.5%`) | `live_measured` |

- The `Stock-Lean rc=0` ablation caught only `hidden_sorry_ax` (`1/8`) and leaked all `7` other attack surfaces (`vacuous_premise`, `propext_leak_in_cic0`, `forged_nat_ctor_without_type`, `redefined_nat_add_bad_prelude`, `statement_drift`, `unused_physics_hyp`, `self_audit_collusion`), demonstrating live why stock Lean `rc == 0` alone is insufficient without Axis-1 statement/axiom pinning, Axis-2 blind auditing, and Axis-3 second-kernel and primitive-law checking.
- **Baseline Arm & Axis-2 Audit Scope Disclosure:** In `docs/research/2026-12-28_physproof_bench_wave3_receipt.json`, `stock_lean_rc0_baseline` evaluates the identical 20-target candidate proof set under the same 3-axis scoring harness (differing strictly on the live 8-probe false-green catch rate: `1/8 = 0.125` vs `8/8 = 1.000`). All `16/16` compiling proofs passed both deterministic Axis-2 static interlocks (`max proof_loc_ratio = 12.50 <= 15.0`, statement pins, zero forbidden tactics/sorry/vacuity) and a blind 3-mode `/lean-audit` by another agent, `@verifier-lean` (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`: `16/16` PASS, with independent local Stock Lean `v4.37.0` + `ndjson_pin --tier zero_axiom` confirmation on all `8/8` `zero_axiom` proofs). The `4` non-compiling `rc = 1` proofs are recorded as `NOT_AUDITED_STOCK_LEAN_RC1` (`passed = False`), yielding `axis2_blind_audit_pct = 80.0%` (`16/20`) and `composite_score = 78.28`.
- **Planted Anti-Goodhart Control Battery:** `10/10` traps killed, `0` false greens.

## 3. `forge/engine_loop.py` Closed-Loop Episodes (`KERNEL_AUTHORITY == 0`)

Executed `forge/engine_loop.py::run_closed_loop_engine_episode` (`AUTONOMOUS_RSI_DEFAULT_ENABLED = False`, `SUB_NEON_OPEN_WEIGHTS_DISABLED = True`, `policy_model = "Gemini Neon (XHigh)"`) across two complementary episodes with explicit execution-mode labeling:

1. **Episode 1 — Promoted Episode, Checked by Two Kernels (`frontier_ym_plaquette_chebyshev_nat`, sealed `X_heldout`, `zero_axiom`, `execution_mode = "live_3kernel_verified_with_replay_prober_adapter"`):**
   - `outcome = "promoted_verified"`, `promoted = True`, `rounds_executed = 1`, `failed_gates = []`, `violations = []`.
   - **Prober Adapter Disclosure:** `slean_prober` ran as a deterministic replay adapter (`slean_median_ms = 0.0`) feeding the live Colab `U3` Stock Lean `v4.37.0` verdict into the 4-gate promotion pipeline (live `slean v4.37.0-slean.1.7.0` probing telemetry — `336` probes, `median = 12.14 ms` — is reported separately in Section 1).
   - **All 4 Promotion Gates Green** (the names `3kernel` and `dual_kernel_cic0` are identifiers in the code; two proof kernels checked this proof, Lean and `nanoda_lib`, and `noetheron.wasm` checked structure and flags)**:** `source_and_cone = True`, `stock_lean_v4_37 = True` (live Colab `U3`, `axioms = []`), `dual_kernel_cic0 = True` (unmodified `nanoda_lib 0.4.33` `kernel.wasm` `37.31 ms` + `#![no_std]` `noetheron.wasm` `1.009 ms`, BLAKE3 `h_sig = ab433ed8283f04ce...`), and `blind_3mode_audit = True` (blind 3-mode `/lean-audit` by another agent, `@verifier-lean`, on this elementary 2-element `Nat` Chebyshev rearrangement building block). `proof_sha256 = 0b546fa7d0509b4b58fe9976282ba8db5c5a17c5aa92e56f2b3a549f004c9a68`.
   - Zero `SimLedger` writes on sealed `X_heldout` (`sim_ledger_sha256 = 663c7684fce4a44ee5a9aeedf40403c9f3e4af1955d2e41232f294619f8fa367`).
2. **Episode 2 — Offline Deterministic `P8` Saturation Harness Replay (`frontier_rg_uv_stability_step`, `X_evolve`, `patience = 3`, `execution_mode = "offline_deterministic_p8_harness_replay"`):**
   - **Offline Harness Disclosure:** Executed strictly offline with deterministic obstructed probe stubs (`slean_median_ms = 0.0`, zero Colab/`slean` calls) to exercise `ProverSaturationTracker` early stopping and `SimLedger` failure persistence.
   - `outcome = "saturated_p8_handoff"`, `promoted = False`, halted early at `rounds_executed = 3` (of `5` max) with `status = "saturated_irreducible_gap"`, `should_handoff_to_human = True`, obstruction `nonlinear_inverse_square_monotonicity_not_discharged_by_linarith`, written to `SimLedger` (`sim_ledger_sha256 = 2651d73615e04563ff27a37a19fafb303645c0c24ca345fd01d10fe4377d2b07`) without weakening the statement.

## 4. Artifact & Compute Summary

- **Zero-PII Artifacts:**
  - `docs/research/2026-12-28_strict_ood_forgesim_bakeoff_receipt.json`
  - `docs/research/2026-12-28_physproof_bench_wave3_receipt.json`
  - `docs/research/2026-12-28_physproof_bench_wave3_proofs.json` (SHA-256 `3bad3506b534c682e0dfa8fa0a808bf7e0397eda6b1e90fd00cb4c66e5cdab11`)
- **Total Colab `U3` CPU Spend for Phase 2B:** `0.00954 + 0.00837 + 0.01172 + 0.01295 = 0.04258 CU` (`0.85%` of `5.00 CU` Bench cap), `$0.00` GCP spend, `teardown_confirmed = true` on all `4/4` runs, foreign `exp-sys-irq` preserved untouched.

## 5. Data Needed to Repeat the Runs

| Run | Command | Notes |
| :--- | :--- | :--- |
| `ForgeSIM` (section 1) | `python3 -m campaigns.crsi_sim_bakeoff --execute --strict-evolve-only --slot u3 --session exp-eng-prover-u3 --sim-ledger-out <file> --receipt-out <file>` | needs a paid Colab account; fixed rules, no model calls, no random seed |
| Benchmark (section 2) | compile the submissions in `2026-12-28_physproof_bench_wave3_proofs.json` as its note says | stock Lean `v4.37.0`, for `8` of the `20` also Mathlib `v4.37.0`; no account needed |

**Raw outputs of the benchmark (SHA-256, not in this repository because they contain the exported proofs of every round):** round 1 `6e06ff1f77b9c057327ba1e857311b6530c0aac25b7b22ffb8dcadcfa67c499c`, round 2 `5153b268e8b31422d0e5cca0f8cc9d1e910468ec54567f8675b49c605290c108`, round 3 `6a6f0ba9923eb56ce4eabb1a12f67a5eb0f94b4bd1ee0602092296da68f4902f`.

**Missing, and not filled in afterwards:** the submissions of rounds 1 and 2 as text, the prompts, and the seed or sampling settings of the model. The model's answers can therefore not be repeated, only checked. The driver script that started the three rounds is not in this repository.
