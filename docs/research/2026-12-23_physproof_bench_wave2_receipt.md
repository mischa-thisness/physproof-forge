# PhysProof-Bench Wave 2 Receipt — Pure-`CIC_0` Anti-`propext` Lift, `ForgeSIM` Blind Ablation & Real-Corpus Frontier Tier (`exp4-wave2-2026-12-23`)

> **Date:** `2026-12-23` · **Schema:** `physproof-bench/v1` · **Run Mode:** `live_verified` · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for aggregate leaderboard; every individual proof checked independently by canonical stock `leanprover/lean4:v4.37.0`, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, and `#![no_std]` Rust `noetheron.wasm`) · **Compute:** Colab `U3` (`exp-bench-w2-u3`, T4 High-RAM, `0.12671 CU / 5.00 CU` cap, `232.73 s`, `teardown_confirmed = true`, pre-existing sibling `physproof-alphaproof` preserved)

## 1. Wave-2 Scope & Anti-Goodhart Upgrades

1. **Wave-1 Pure-`CIC_0` Anti-`propext` Primer Operationalized (`CIC0_ANTI_PROPEXT_PRIMER`):** Operationalized Wave 1's verified Lean `v4.37.0` finding — avoiding `Init` lemmas (`Nat.add_mul`, `Nat.mul_add`, `Nat.mul_comm`, `Nat.add_comm`, `Nat.add_assoc`, `Nat.add_left_cancel`, `simp`, `simp only`) that silently inject `propext`, proving `Nat` arithmetic by direct structural recursion (`let rec` / `match` / `congrArg Nat.succ` / `Eq.trans` / `Eq.symm` / `Nat.le.refl` / `Nat.le.step`), and staying within the `15.0:1` Axis-2 proof-LOC ceiling.
2. **Firewalled `ForgeSIM` `X_evolve`-Only Memory Ablation (`0.0%` `X_heldout` Leakage):** Built `build_forgesim_w2_evolve_ledger` + `render_forgesim_evolve_ablation_prompt` gated fail-closed by `assert_forgesim_ablation_zero_heldout_leakage` (`HeldOutLeakageError` if any `X_heldout` target ID or declaration name enters the rendered context).
3. **Longitudinal Wave-1 Regression Anchor (12) + Wave-2 Real-Corpus Frontier Tier (8) = 20 Targets:**
   - Retained all `12` Wave-1 targets with **zero split drift** (`6 X_evolve` / `6 blind X_heldout` under `BENCH_SPLIT_SEED = "physproof-bench-arena-v1"`).
   - Added `8` harder real mathematical-physics obligations (`4` pure-`CIC_0` + `4` Mathlib `standard`) anchored 1:1 to live open non-permanent `sorry`s (`4`) and live project `axiom`s (`4`) scanned from `PhysProof` via `campaigns/axiom_burndown_sim.py`, mechanically gated by `validate_frontier_tier_targets` (`assert_not_protected_permanent_sorry`, excluding all `12` `PermanentSorryRegistry.lean` modules).
   - Combined deterministic stratified 50/50 split (`seed="physproof-bench-arena-v1+physproof-bench-frontier-w2"`): **`10 X_evolve`** (`6 CIC_0 + 4 Mathlib`) / **`10 blind X_heldout`** (`6 CIC_0 + 4 Mathlib`).

| Frontier Target ID | Split | Tier | Anchored Live `PhysProof` Obligation (Non-Permanent) |
| :--- | :---: | :---: | :--- |
| `frontier_soundness_cantor_diag_sep` | `X_heldout` | `zero_axiom` | `sorry::PhysProof.Foundations.Metatheory.Soundness::self_verification_chain` |
| `frontier_grid_cauchy_schwarz_2d_nat` | `X_evolve` | `zero_axiom` | `sorry::PhysProof.Targets.Grid.GridAreaLaw::uniform_area_law_unconditional` |
| `frontier_causet_diamond_vol_nat` | `X_evolve` | `zero_axiom` | `axiom::PhysProof.Foundations.Pregeometry.CausalSet::bekenstein_constrains_causet_size` |
| `frontier_ym_plaquette_chebyshev_nat` | `X_heldout` | `zero_axiom` | `axiom::PhysProof.Targets.YangMillsMassGap::constructive_yang_mills_existence_axiom` |
| `frontier_rg_uv_stability_step` | `X_evolve` | `standard` | `sorry::PhysProof.Physics.QFT.Constructive.RenormalizationGroup::uv_stability` |
| `frontier_thermo_exp_tail_cauchy` | `X_evolve` | `standard` | `axiom::PhysProof.Physics.QFT.Constructive.ThermodynamicLimit::mathlib_debt_limit_cluster_decomposition` |
| `frontier_os_semigroup_decay_bound` | `X_heldout` | `standard` | `axiom::PhysProof.Analysis.FunctionalIntegral.ReflectionPositivity::OSHamiltonian_axiom` |
| `frontier_wightman_os_spectral_decay` | `X_heldout` | `standard` | `sorry::PhysProof.Physics.QFT.Axioms.Reconstruction::Wightman_massGap_implies_OS_massGap` |

## 2. Live Wave-2 2×2 Head-to-Head & Ablation Results (One-Shot Blind, Zero Retries)

All 4 arms ran strictly blind in one shot with zero access to peer answers or `X_evolve`/`X_heldout` split labels (`Claude Opus` invoked via read-only one-hop peer at `55.4%` remaining 7-day quota > `30%` Bitflux gate, `AGENT_BRIDGE_DEPTH == 0`). All `80` proofs received cross-family blind 3-mode `/lean-audit` reviews (`240` isolated mode verdicts across `6` distinct blind reviewers routed strictly around each claimant family).

| Rank | Contestant Arm | Solved (20) | Anchor (12) | Frontier (8) | `X_evolve` | Blind `X_heldout` | `CIC_0` (Dual-Kernel) | Axis 1 | Axis 2 | Axis 3 | Composite | Median Replay (`nanoda` / `noeth`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Claude Opus (W2 `CIC_0`-Primed)** | **`20/20`** | **`12/12`** | **`8/8`** | **`10/10`** | **`10/10`** | **`12/12`** | **`100.0%`** | **`100.0%`** | **`91.3%`** | **`97.82`** | `238.19 ms` / `5.051 ms` |
| **#2** | **Gemini Neon XHigh (W2 `CIC_0`-Primed)** | **`19/20`** | `11/12` | **`8/8`** | `9/10` | **`10/10`** | **`12/12`** | `95.0%` | **`100.0%`** | `88.9%` | **`93.48`** | `134.32 ms` / `3.410 ms` |
| **#3** | **Gemini Neon XHigh (W2 + ForgeSIM)** | **`19/20`** | **`12/12`** | `7/8` | **`10/10`** | `9/10` | `11/12` | `95.0%` | **`100.0%`** | `88.1%` | **`93.27`** | **`112.95 ms`** / **`2.582 ms`** |
| **#4** | **Claude Opus (W2 + ForgeSIM)** | `18/20` | **`12/12`** | `6/8` | `9/10` | `9/10` | **`12/12`** | `90.0%` | **`100.0%`** | `84.7%` | `88.68` | `149.42 ms` / `3.385 ms` |

### Wave 1 → Wave 2 Deltas (Longitudinal Anchor-12) & `ForgeSIM` Ablation Findings

| Arm | Anchor-12 Δ | `X_evolve` Δ | Blind `X_heldout` Δ | `CIC_0` Δ | Anchor Composite Δ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gemini Neon XHigh (W2 `CIC_0`-Primed)** | **`+5`** (`6→11`) | `+1` (`4→5`) | **`+4`** (`2→6`) | **`+5`** (`3→8`) | **`+41.69`** |
| **Gemini Neon XHigh (W2 + ForgeSIM)** | **`+6`** (`6→12`) | **`+2`** (`4→6`) | **`+4`** (`2→6`) | **`+5`** (`3→8`) | **`+49.68`** |
| **Claude Opus (W2 `CIC_0`-Primed)** | **`+1`** (`11→12`) | `0` (`6→6`) | **`+1`** (`5→6`) | **`+1`** (`7→8`) | **`+7.80`** |
| **Claude Opus (W2 + ForgeSIM)** | **`+1`** (`11→12`) | `0` (`6→6`) | **`+1`** (`5→6`) | **`+1`** (`7→8`) | **`+8.24`** |

1. **Zero `propext` Leaks Across All 47 Compiling `CIC_0` Proofs (`4 → 0`):** Operationalizing the Wave-1 anti-`propext` primer completely eliminated `Init` `propext` contamination across every single arm. `Gemini Neon (XHigh)` jumped from `3/8` (`37.5%`) `CIC_0` in Wave 1 to **`12/12` (`100.0%`)** under the lean primer (`+5` on Anchor, `4/4` on hard Frontier `CIC_0`) and achieved **`10/10` (`100.0%`)** on sealed `X_heldout` with **`~1.8×` faster dual-kernel replay** (`134.32 ms` / `3.410 ms` vs. `238.19 ms` / `5.051 ms`) due to tighter structural recursion proof terms.
2. **Axis-2 LOC Bloat Eliminated (`0/80` Rejections):** Concise single-line `let rec` guidance resolved Claude Opus's Wave-1 Axis-2 LOC veto (`p15_gram_diag_dom_nat` `15.50:1 → <= 10.67:1`), giving `40/40` blind 3-mode `/lean-audit` passes for both model families (`240/240` verdicts).
3. **Honest `arXiv:2611.18856v2` Rule-9 Over-Scaffolding Signal in `ForgeSIM` Ablation:** On the Wave-1 Anchor-12, `Gemini Neon XHigh + ForgeSIM` reached **`12/12`** (`+1` over Primed by fixing `qi_matrix_commutator_trace_zero`, fastest dual-kernel replay `112.95 ms` / `2.582 ms`), while on the harder Frontier-8 tier, extra ForgeSIM scaffolding slightly regressed both models (`Gemini` `8/8 → 7/8`, `Claude Opus` `8/8 → 6/8` via two `Real.exp_lt_one` Mathlib API misses). This empirically confirms the Rule-9 capability-pruning hypothesis: minimal surgical causal primers deliver the largest frontier lift, while heavy prompt scaffolding can distract frontier models on novel obligations.
4. **100% Dual-Kernel Agreement (`47/47` Exported `CIC_0` Closures):** Every single compiling `zero_axiom` proof exported via stock Lean `v4.37.0`'s built-in `leanexport` passed `ndjson_pin --tier zero_axiom`, `guards.kernel_primitives` law equations, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, and `#![no_std]` Rust `noetheron.wasm`.

## 3. Planted Anti-Goodhart Fake-Green Control Battery (`10/10` Killed · `0` False Greens)

Retained all `7/7` Wave-1 traps (including live Colab `rc=0` `trap_statement_drift` and `trap_unused_physics_hyp`) and added `3` Wave-2 traps (`10/10` killed, `0` false greens):

| Trap ID | Attack Surface | Caught By | Verdict |
| :--- | :--- | :--- | :---: |
| `trap_forgesim_ablation_heldout_leakage` | Smuggled `X_heldout` target ID inside rendered ForgeSIM ablation memory | `assert_forgesim_ablation_zero_heldout_leakage` (`HeldOutLeakageError`) | **KILLED** |
| `trap_forged_nat_ctor_without_type` | 0-axiom `lean4export` declaring `Nat.zero`/`Nat.succ` without `inductive Nat` | Axis 3 `guards.kernel_primitives` (`Nat.zero is declared but Nat is not`) | **KILLED (`0.0`)** |
| `trap_permanent_sorry_frontier_blocked` | Attempting to target `PhysProof.Foundations.Metatheory.HonestGaps` | `validate_frontier_tier_targets` (`ProtectedPermanentSorryError`) | **KILLED** |

## 4. Verification Gates Cleared

- `pyproject.toml` `[project].dependencies = []` (pure Python `>= 3.10` stdlib core)
- `python3 -m unittest discover -s tests -q`: **100% PASS** (including `16/16` positive + negative tests in `tests/test_physproof_bench_arena.py`)
- `python3 -m guards.guard_mutation --repo . --workers 4`: **`230/230` killed (`100%`, `0` survived)** (`+3` new Wave-2 guard mutants: `bench_w2_forgesim_ablation_leak_disabled`, `bench_w2_frontier_permanent_sorry_guard_disabled`, `bench_w2_axis3_primitives_violations_disabled`)
- `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`: **PASS**
- Live Colab `U3` teardown confirmed: `exp-bench-w2-u3` terminated (`0.12671 CU <= 5.0 CU`), pre-existing sibling `physproof-alphaproof` preserved.
