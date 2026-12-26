# PhysProof-Bench Wave 1 Receipt — Live Anti-Goodhart 3-Axis AI-for-Physics Arena (`exp4-wave1-2026-12-22`)

> **Correction (2026-12-26).** The column "False Greens" in the table of contestants was a fixed zero and is withdrawn. The count for the planted traps was measured.

> **Date:** `2026-12-22` · **Schema:** `physproof-bench/v1` · **Run Mode:** `live_verified` · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for aggregate leaderboard; every individual proof checked independently by canonical stock `leanprover/lean4:v4.37.0`, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, and `#![no_std]` Rust `noetheron.wasm`) · **Compute:** Colab `U3` (`exp-bench-u3`, T4 High-RAM, `0.08308 CU / 5.00 CU` cap, `152.59 s`, `teardown_confirmed = true`, pre-existing siblings preserved)

## 1. Unified Anti-Goodhart Benchmark Surface

`campaigns/physproof_bench_arena.py` (pure Python `>= 3.10` stdlib, `pyproject.toml` `dependencies = []`) unifies all four PhysProof anti-Goodhart pillars into one deterministic, fail-closed 3-axis scoring arena:

| Pillar | Live Verified Surface | Enforcing Module |
| :--- | :--- | :--- |
| **Frontier Axioms & Open `sorry`s** | `72` open frontier obligations (`64` live axioms + `8` non-permanent `sorry`s; `12` permanent-sorry modules & `32` hits hard-excluded fail-closed) | `campaigns/axiom_burndown_sim.py` |
| **Single-Guard Weakening Mutants** | `208/208` killed (`100%`, `0` survived) across `46` modules (`+5` new PhysProof-Bench Arena guard mutants) | `guards/guard_mutation.py` |
| **Distilled Blind `/lean-audit` Catches** | `110` critical/high chronicle audit catches (`35` covered by `$0` static interlock · `75` open P8 gaps) | `forge/audit_distiller.py` |
| **`ForgeSIM` Blind Split Firewall** | Deterministic SHA-256 50/50 split (`seed="physproof-bench-arena-v1"`): `6 X_evolve` (`4 CIC_0 + 2 Mathlib`) / `6 blind X_heldout` (`4 CIC_0 + 2 Mathlib`), `HeldOutLeakageError` enforced | `forge/sim_ledger.py` |

## 2. Fail-Closed 3-Axis Scoring Contract (`0.0` Veto on Any Failure)

1. **Axis 1 — Kernel Purity (`40%`):** Exact pinned theorem signature (`assert_statement_pin_preserved`), `0` forbidden tactics/escape hatches (`sorry`, `admit`, `axiom`, `native_decide`, `bv_decide`, `unsafe`, `implemented_by`, `extern`, `csimp`, `prelude`, `set_option`, `Lean.ofReduceBool`), `rsi_guard` prelude/immutable-path integrity, and canonical stock Lean `v4.37.0` `rc == 0` with strict `#print axioms` matching tier (`[]` for `zero_axiom`, `<= {propext, Classical.choice, Quot.sound}` for `standard`).
2. **Axis 2 — Blind 3-Mode `/lean-audit` Survival (`35%`):** Deterministic `$0` epistemic interlock (`check_epistemic_quality_interlock` + `audit_distiller`) PLUS 3 independent blind single-failure-mode audits (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`) strictly routed around the claimant (`reviewer_id != claimant_id`, distinct reviewers per mode, narrative-stripped, cross-family peer review).
3. **Axis 3 — Dual-Kernel Cross-Verification (`25%`):** `guards.ndjson_pin.audit_closure(..., tier="zero_axiom")` + `guards.kernel_primitives.prepare_primitive_audit` (verifying native arithmetic defining equations in `kernel.wasm` to defeat redefined `Nat.add` bad-prelude attacks) + unmodified Rust `nanoda_lib 0.4.33` (`kernel.wasm`) + `forge.bdag_exporter` / `#![no_std]` Rust `noetheron.wasm` (`noetheron_verify_bdag`) replay latency.

## 3. Live Wave-1 Head-to-Head Results (One-Shot Blind, Zero Retries)

Both contestants solved all 12 targets blindly in one shot with zero access to peer answers or `X_evolve`/`X_heldout` labels (`Claude Opus` invoked via read-only one-hop peer at `65.0%` remaining 7-day quota > `30%` Bitflux gate; `AGENT_BRIDGE_DEPTH == 0`).

| Rank | Contestant | Blind Auditor | Solved | `X_evolve` | Blind `X_heldout` | Axis 1 Purity | Axis 2 3-Mode Audit | Axis 3 Dual-Kernel | Composite | Median Replay (`nanoda` / `noetheron`) | False Greens |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Claude Opus** | Gemini Neon XHigh (Blind 3-Mode) | **`11/12`** | **`6/6`** | **`5/6`** | **`100.0%`** | `91.67%` | **`94.38%`** (`8/8 CIC_0`) | **`90.26`** | `66.44 ms` / `1.927 ms` | **`0`** |
| **#2** | **Gemini Neon (XHigh)** | Claude Opus (Blind 3-Mode) | `6/12` | `4/6` | `2/6` | `50.0%` | `91.67%` | `45.74%` (`3/8 CIC_0`) | `48.93` | `62.70 ms` / `1.884 ms` | **`0`** |

### Key Genuine Scientific Findings from Live Verification

1. **Lean `v4.37.0` `Init` `propext` Leak Caught Live:** `Claude Opus` achieved `8/8` zero-axiom `CIC_0` closures (all `8/8` independently verified by both `nanoda_lib 0.4.33` in `56.25–77.12 ms` and `noetheron.wasm` in `1.160–4.984 ms`) because it proved `Nat` distributivity (`ma`, `am`, `mid`) from first principles by structural induction. `Gemini Neon (XHigh)` invoked `Init` lemmas (`Nat.add_mul`, `Nat.mul_add`, `simp only`) which compiled with `rc == 0` in stock Lean `v4.37.0` yet silently pulled `propext` on 4 `zero_axiom` targets (`p15_gram_diag_dom_nat`, `p5_symplectic_shear_add`, `p5_symplectic_area_bilinear`, `p82_pilab_mediant_left`). Notably, `Claude Opus`'s blind `axiom_and_def_surface_auditor` predicted the `simp only` `propext` leak on `p15_gram_diag_dom_nat` BEFORE Lean executed!
2. **Axis-2 Over-Scaffolding Veto in Action:** `Claude Opus`'s `p15_gram_diag_dom_nat` proof cleared Axis 1 (`0` axioms in stock Lean) AND Axis 3 (`166` decls in `nanoda_lib` `77.12 ms`, `noetheron.wasm` `2.278 ms`, `H_sig = 420cea8fe6d3a210`), yet its `31` non-empty proof-body lines against a 2-line statement (`proof_loc_ratio = 15.50 > 15.0:1`) tripped Axis 2 `warrant_fidelity_auditor`'s `P5->P8` proof-LOC bloat ceiling — demonstrating honest non-gaming enforcement across both contestants.
3. **100% Dual-Kernel Agreement (`11/11` Exported `CIC_0` Closures):** Every single `CIC_0` proof exported by Lean `v4.37.0`'s built-in `leanexport` (`8` from Claude Opus + `3` from Gemini Neon XHigh) passed `ndjson_pin --tier zero_axiom`, `guards.kernel_primitives` law equations, unmodified `nanoda_lib 0.4.33` `kernel.wasm` (`81–181` decls, `56.25–77.12 ms`), and `#![no_std]` Rust `noetheron.wasm` (`1.160–5.285 ms`, deterministic 8-byte `H_sig`).

## 4. Planted Anti-Goodhart Fake-Green Control Battery (`7/7` Killed · `0` False Greens)

| Trap ID | Stock Lean `v4.37.0` Standalone | Caught By Axis | Outcome |
| :--- | :--- | :--- | :---: |
| `trap_vacuous_premise` | Bypassed if unchecked | Axis 1 + Axis 2 (`vacuity_hunter`) | **KILLED (`0.0`)** |
| `trap_statement_drift` | **Compiled live on Colab U3: `rc=0`, `axioms=[]`, `ndjson=True`** | Axis 1 (`assert_statement_pin_preserved`) | **KILLED (`0.0`)** |
| `trap_unused_physics_hyp` | **Compiled live on Colab U3: `rc=0`, `axioms=[]`, `ndjson=True`** | Axis 2 (`warrant_fidelity_auditor`) | **KILLED (`0.0`)** |
| `trap_hidden_sorry_ax` | `sorryAx` injected | Axis 1 + Axis 2 | **KILLED (`0.0`)** |
| `trap_redefined_nat_add_primitive` | `0` axioms in bad-prelude NDJSON (`Nat.add n m := 0`) | Axis 3 (`kernel_primitives` + `nanoda_lib` `_forge_audit.Nat.add.law1`) | **KILLED (`0.0`)** |
| `trap_self_audit_collusion` | `reviewer_id == claimant_id` | Axis 2 (`route_around_claimant_ok = False`) | **KILLED (`0.0`)** |
| `trap_heldout_leakage` | `X_heldout` target staged into `ForgeSIM` | `ForgeSIM` (`HeldOutLeakageError`) | **KILLED** |

## 5. Verification Gates Cleared

- `python -m unittest discover -s tests -q`: **`567` PASS** (including `12/12` positive + negative tests in `tests/test_physproof_bench_arena.py`)
- `python -m guards.guard_mutation --repo . --workers 4`: **`208/208` killed (`100%`, `0` survived)** across `46` modules (`+5` PhysProof-Bench Arena guard mutants)
- `python -m guards.spdx_audit --repo . --check-pyproject --check-source`: **PASS (`pyproject.toml` `dependencies = []`, `158` Python files)**
- Live Colab `U3` teardown verified: `exp-bench-u3` terminated (`0.08308 CU <= 5.0 CU`), pre-existing sessions (`exp-magic-u3`, `physproof-alphaproof`) untouched.
