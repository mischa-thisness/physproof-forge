# FORGE-1 Stage 2 Receipt: Fair Pre-Committed 12-Target Unseen Head-to-Head (`engine_loop` vs `single_worker`, Paired Exact McNemar, `2026-12-30`)

> **Date:** `2026-12-30` · **Protocol Commit (Pushed Before Execution):** `c7c23c0` (`protocol_id = r6-forge1-h2h-fair-v2-exact`, `protocol_sha256 = 7fcf6fec0781cbf918822827088ba12ca0aa8786130547e17ef3133ed4001aaf`) · **Schemas:** `physproof-engine-h2h-protocol/v1`, `physproof-engine-attempt/v1`, `physproof-engine-h2h-report/v1` · **Autonomous RSI:** `false` (`AUTONOMOUS_RSI_DEFAULT_ENABLED = False`; every round started by hand) · **Trust Tier:** `class_c_empirical_unverified_by_kernel` (`kernel_authority == 0` for orchestration, estimated token accounting, and aggregate scores; every passing `zero_axiom` proof checked by Lean `v4.37.0` and a second independent kernel, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, plus the `#![no_std]` structure/hash/flag checker `noetheron.wasm`; every passing `standard` proof checked by stock Lean `v4.37.0` + `PhysProof` Mathlib) · **Compute:** Local Linux CPU only (`0.00 CU` Colab spend, `$0.00` GCP spend)

**In short — Honest Answer to the Benchmark Question**

Does `forge/engine_loop.py` beat a single worker at the same budget on `12` genuinely unseen targets (`6` pure-`CIC_0` `zero_axiom` + `6` `standard` Mathlib, `<= 3` rounds/target, identical model `Gemini Neon (XHigh)`)?

- **Final solve rate (`<= 3` rounds): NO GAIN — EXACT TIE (`12/12` vs `12/12`).** Both arms solved all `12/12` targets under `success_rule = kernel_verified_strict` (discordant pairs `b = 0, c = 0`, two-sided paired exact McNemar `p = 1.0`).
- **Cold Round-1 solve rate: NOT STATISTICALLY SIGNIFICANT (`10/12` vs `7/12`, `p = 0.453125`).** Across all `12` targets, `engine_loop` solved `10/12` on Round 1 vs `7/12` for `single_worker` (discordant pairs `b = 5` loop-only, `c = 2` single-only; two-sided paired exact McNemar `p = 0.453125` at `α = 0.05`).
- **Opposing tier effects (both non-significant at `α = 0.05` on `n = 6` per tier):**
  - On the `6` pure-`CIC_0` (`zero_axiom`) unseen targets — even with BOTH arms explicitly told in identical Round-1 task text that `propext`, `Classical.choice`, and `Quot.sound` are ALL forbidden — `engine_loop` solved **`6/6` on Round 1** (`6` attempts, `6,152` estimated tokens [`utf8/4`], `0` `propext` leaks), whereas `single_worker` solved **`1/6` on Round 1** and recovered all remaining `5/5` on Round 3 (`16` attempts, `11,517` estimated tokens [`utf8/4`]; cold Round-1 discordant pairs `b = 5, c = 0`, paired exact McNemar `p = 0.0625`).
  - On the `6` `standard` Mathlib unseen targets — with ZERO per-target `Strategy:` lines or Mathlib lemma hints in EITHER arm — **`single_worker` beat `engine_loop` on cold Round 1 and token efficiency**: `single_worker` solved **`6/6` on Round 1** (`6` attempts, `3,069` estimated tokens [`utf8/4`]) vs `engine_loop` **`4/6` on Round 1 / `6/6` by Round 2** (`8` attempts, `6,512` estimated tokens [`utf8/4`] — `2.12×` estimated token spend for zero final solve-rate gain; cold Round-1 discordant pairs `b = 0, c = 2`, paired exact McNemar `p = 0.50`).
- **Overall efficiency:** Across all `12` targets, `engine_loop` used `14` total attempts (`2` compiler-refused, `12` compiled/kernel-verified lacking blind audit) and `12,664` estimated tokens (`utf8/4`), vs `single_worker`'s `22` total attempts (`10` compiler-refused, `12` compiled/kernel-verified lacking blind audit) and `14,586` estimated tokens (`utf8/4`) — a `13.2%` reduction in estimated tokens (`utf8/4`) and `36.4%` fewer attempts driven solely by the `zero_axiom` tier offsetting the `2.12×` `standard`-tier prompt overhead.

---

## 1. Fairness Protocol & Mechanical Guards Committed Before Execution (`c7c23c0`)

To eliminate every methodological confounder identified in the earlier Stage-1 trial review, the protocol and fail-closed harness upgrades were committed and pushed to `origin` and `zima` at commit `c7c23c0` **before** either fresh isolated worker (`f1v2-single-b`, `f1v2-loop-b`) was spawned:

1. **12 genuinely unseen targets (`0` overlap with `40` excluded prior IDs):** `6` `zero_axiom` pure-`CIC_0` targets spanning induction over `Nat.pow`, exponential growth, existential divisibility/number theory, degree-4 polynomial identity, and `List.foldl` structural recursion (none derived from `p15_gram_diag_dom_nat` or `frontier_grid_cauchy_schwarz_2d_nat`), plus `6` `standard` Mathlib targets spanning trig chord identity, `Fin`-indexed exponential Jensen, 3-variable log AM-GM, Hilbert Apollonius median identity, symmetric/skew-symmetric matrix trace orthogonality, and 3-variable harmonic-arithmetic bound.
2. **Identical base task text & explicit axiom rules in BOTH arms (`require_shared_round1_task_block = true`, `required_prompt_substrings_by_tier`):** Every `single_worker` Round-1 prompt appears byte-for-byte verbatim inside the corresponding `engine_loop` Round-1 prompt, and BOTH arms explicitly state from Round 1 that `zero_axiom` forbids `propext`, `Classical.choice`, and `Quot.sound`.
3. **Zero per-target strategy hints or Mathlib lemma names (`forbidden_prompt_substrings`):** Neither arm received any `Strategy:` line or target-specific Mathlib lemma list. `engine_loop` appended only a single target-agnostic `X_evolve` `ForgeSIM` block (anti-`propext` `Init` pitfalls + general CRSI Rules 1–9), billed directly into `engine_loop`'s estimated prompt tokens (`utf8/4`).
4. **Exact verbatim compiler-only repair (`compiler_only_repair = true`) & contiguous `round_idx`:** Every Round-2 and Round-3 prompt in BOTH arms was generated exclusively by `build_expected_compiler_only_repair_prompt` from the previous attempt's logged `kernel_metrics.raw_compiler_diagnostics`, `gate_verdicts`, and `axioms` (zero orchestrator prose diagnosis or hints), and verified byte-for-byte equal by `forge/engine_runner.py::evaluate_head_to_head_comparison` (with fail-closed negative tests and `+2` new killed guard mutants in `guards/guard_mutation.py`: `engine_runner_h2h_compiler_only_exact_match_disabled` and `engine_runner_h2h_contiguous_round_idx_disabled`).
5. **Isolated blind workers with zero hidden local compilation:** Two fresh `Gemini Neon (XHigh)` workers (`f1v2-single-b` and `f1v2-loop-b`) wrote candidate Lean files strictly from their own arm's prompt JSON with zero shell/Lean invocations, zero repository reads, and zero cross-arm visibility; all verification ran strictly through `forge/engine_runner.py::run_manual_probe_attempt`.
6. **Paired exact McNemar statistical test (`exact_mcnemar_two_sided`):** Because both arms ran on the identical `12` paired targets, every solve-rate and cold-Round-1 comparison uses the two-sided exact binomial McNemar test on discordant pairs `(b, c)`.

---

## 2. Overall & Tier-Stratified Paired Results

| Slice (`n` paired) | Arm | Final Solved (`<= 3` rds) | Cold Round-1 | Attempts (`refused` / `verified-no-audit`) | Prompt Est. Tokens (`utf8/4`) | Completion Est. Tokens (`utf8/4`) | Total Est. Tokens (`utf8/4`) | Paired Exact McNemar (`Final` / `Cold R1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Unseen (`n = 12`)** | `engine_loop` | `12/12` (`100%`) | `10/12` (`83.3%`) | `14` (`2` / `12`) | `7,250` | `5,414` | `12,664` | Final `(b=0,c=0)` **`p = 1.0`** |
| **All Unseen (`n = 12`)** | `single_worker` | `12/12` (`100%`) | `7/12` (`58.3%`) | `22` (`10` / `12`) | `5,781` | `8,805` | `14,586` | Cold R1 `(b=5,c=2)` **`p = 0.453125`** |
| `zero_axiom` (`n = 6`) | `engine_loop` | `6/6` (`100%`) | **`6/6`** (`100%`) | **`6`** (`0` / `6`) | `2,530` | `3,622` | **`6,152`** | Final `(b=0,c=0)` `p = 1.0` |
| `zero_axiom` (`n = 6`) | `single_worker` | `6/6` (`100%`) | `1/6` (`16.7%`) | `16` (`10` / `6`) | `4,219` | `7,298` | `11,517` | Cold R1 `(b=5,c=0)` `p = 0.0625` |
| `standard` (`n = 6`) | `engine_loop` | `6/6` (`100%`) | `4/6` (`66.7%`) | `8` (`2` / `6`) | `4,720` | `1,792` | `6,512` | Final `(b=0,c=0)` `p = 1.0` |
| `standard` (`n = 6`) | `single_worker` | `6/6` (`100%`) | **`6/6`** (`100%`) | **`6`** (`0` / `6`) | `1,562` | `1,507` | **`3,069`** | Cold R1 `(b=0,c=2)` `p = 0.50` |

---

## 3. Per-Target Paired Outcomes

| Unseen Target | Tier | `engine_loop` | `single_worker` | Paired Cold-R1 / Failure Notes |
| :--- | :---: | :--- | :--- | :--- |
| `unseen_v2_cic0_bernoulli_nat_pow` | `zero_axiom` | Solved r1 (`1,036` est. tok; `nanoda 124 decls`) | Solved r3 (`1,966` est. tok; `nanoda 86 decls`) | `single` r1 & r2 leaked `propext`; recovered r3 (`axioms=[]`) |
| `unseen_v2_cic0_quad_le_pow4_nat` | `zero_axiom` | Solved r1 (`1,108` est. tok; `nanoda 126 decls`) | Solved r3 (`2,173` est. tok; `nanoda 86 decls`) | `single` r1 & r2 leaked `propext`; recovered r3 (`axioms=[]`) |
| `unseen_v2_cic0_sum_sq_div6_nat` | `zero_axiom` | Solved r1 (`1,179` est. tok; `nanoda 84 decls`) | Solved r3 (`2,351` est. tok; `nanoda 66 decls`) | `single` r1 tactic error + `propext`, r2 `propext`; recovered r3 |
| `unseen_v2_cic0_fermat_cube_mod3_nat` | `zero_axiom` | Solved r1 (`1,023` est. tok; `nanoda 78 decls`) | Solved r3 (`2,505` est. tok; `nanoda 66 decls`) | `single` r1 rewrite error, r2 `propext`; recovered r3 |
| `unseen_v2_cic0_nicomachus_step_nat` | `zero_axiom` | Solved r1 (`1,213` est. tok; `nanoda 77 decls`) | Solved r3 (`2,235` est. tok; `nanoda 61 decls`) | `single` r1 & r2 leaked `propext`; recovered r3 (`axioms=[]`) |
| `unseen_v2_cic0_list_foldl_add_shift` | `zero_axiom` | Solved r1 (`593` est. tok; `nanoda 59 decls`) | Solved r1 (`287` est. tok; `nanoda 56 decls`) | Both solved r1 (`axioms=[]`); `loop` paid `2.07×` prompt tax |
| `unseen_v2_std_trig_chord_sq` | `standard` | Solved r1 (`651` est. tok) | Solved r1 (`388` est. tok) | Both solved r1; `loop` paid `1.68×` est. tokens |
| `unseen_v2_std_exp_jensen_fin` | `standard` | Solved r1 (`861` est. tok) | Solved r1 (`682` est. tok) | Both solved r1; `loop` paid `1.26×` est. tokens |
| `unseen_v2_std_log_three_am_gm` | `standard` | Solved r1 (`705` est. tok) | Solved r1 (`463` est. tok) | Both solved r1; `loop` paid `1.52×` est. tokens |
| `unseen_v2_std_hilbert_apollonius_median` | `standard` | Solved r2 (`1,796` est. tok) | **Solved r1** (`543` est. tok) | `single` won cold r1 (`3.31×` fewer est. tokens) |
| `unseen_v2_std_matrix_sym_skew_orthog` | `standard` | Solved r2 (`1,701` est. tok) | **Solved r1** (`602` est. tok) | `single` won cold r1 (`2.83×` fewer est. tokens) |
| `unseen_v2_std_harmonic_arith_three` | `standard` | Solved r1 (`798` est. tok) | Solved r1 (`391` est. tok) | Both solved r1; `loop` paid `2.04×` est. tokens |

All `12` passing `zero_axiom` attempts (`6/6` in `engine_loop`, `6/6` in `single_worker`) passed stock Lean `v4.37.0` (`axioms = []`), `guards.ndjson_pin`, `guards.kernel_primitives`, the second independent proof kernel `nanoda_lib 0.4.33` `kernel.wasm` (`ok = true`, `proves_target = true`, `changed_builtins = []`), and the structure/hash/flag checker `noetheron.wasm` (`rc = 0`, `flags = 0`). All `12` passing `standard` attempts compiled under stock Lean `v4.37.0` + `PhysProof` Mathlib with strictly `[Classical.choice, Quot.sound, propext]` and `0` `sorryAx`.

---

## 4. Explicit Limitations & Takeaway

1. **Statistical power (`n = 12`):** None of the paired exact McNemar tests reaches `p < 0.05` (`p = 1.0` final overall, `p = 0.453125` cold R1 overall, `p = 0.0625` `zero_axiom` cold R1, `p = 0.50` `standard` cold R1). Because both arms reached `12/12` by Round 3, these `12` targets had ceiling saturation on final solve rate under `<= 3` rounds.
2. **Estimated token count (`utf8/4`) excludes hidden reasoning tokens:** Every token count above is a deterministic `utf8/4` estimate (`ceil(len(utf8)/4)`) over the logged prompt text plus emitted Lean candidate code. Hidden chain-of-thought reasoning tokens are not exposed by the agent harness and are excluded from both arms.
3. **Wall-clock times reflect shared workstation load:** Total verifier wall time (`104.07 s` `engine_loop` vs `57.76 s` `single_worker`) includes Lake/Mathlib import startup under concurrent host work and is not a controlled latency benchmark.
4. **Audit status:** Under pre-registered `success_rule = kernel_verified_strict`, passing attempts were not routed through blind 3-mode `/lean-audit` (`promoted = false`, `compiled_lacking_audit_attempts = 12` per arm), and `standard`-tier attempts did not export `nanoda_lib`/`noetheron.wasm` closures.
5. **Engineering takeaway:** Unconditionally injecting `CIC_0` anti-`propext` `ForgeSIM` lessons into `standard` Mathlib prompts clearly wastes tokens (`2.12×`) and gave worse cold Round-1 performance (`4/6` vs `6/6`) without improving final solve rate. Future `forge/engine_loop.py` prompt routing should be strictly tier-conditional (`zero_axiom` anti-`propext` lessons on `zero_axiom` targets only) and evaluated on harder unseen `PhysProof` targets (`FORGE-3` 20 held-out targets) where final solve rate is below ceiling.

---

## 5. Artifacts & Exact Reproduction

| Artifact (`docs/research/`) | Bytes | SHA-256 |
| :--- | :---: | :--- |
| [`2026-12-30_forge1_h2h_fair_v2_protocol.json`](2026-12-30_forge1_h2h_fair_v2_protocol.json) | `14,158` | `fa78cf09b3b96e6c4fbb1a78d1f64e2e82a38639d221f33ce7bda9764511c71d` |
| [`2026-12-30_forge1_h2h_fair_v2_engine_loop_attempts.jsonl`](2026-12-30_forge1_h2h_fair_v2_engine_loop_attempts.jsonl) | `84,953` | `b6c69ec5c2dcd4f50483406ec630ac7456d7a45da3607fdb07e81865616aef5b` |
| [`2026-12-30_forge1_h2h_fair_v2_single_worker_attempts.jsonl`](2026-12-30_forge1_h2h_fair_v2_single_worker_attempts.jsonl) | `114,724` | `86d1544e17f176a138d8e9810b5bb68510f9169e53041b294fc547d3bd864393` |
| [`2026-12-30_forge1_h2h_fair_v2_report.json`](2026-12-30_forge1_h2h_fair_v2_report.json) | `22,288` | `02b298bc9a33660b5dd54109b12ad5d1473f10d9d9d579115842b0d656c5e2d7` |

To deterministically recompute and verify the full-string `compiler_only_repair` check, contiguous `round_idx` check, shared Round-1 task-block check, and paired exact McNemar report (pure Python `>= 3.10` stdlib, zero API keys, zero network):

```bash
python3 -m forge.engine_runner compare-h2h \
  --protocol docs/research/2026-12-30_forge1_h2h_fair_v2_protocol.json \
  --loop-log docs/research/2026-12-30_forge1_h2h_fair_v2_engine_loop_attempts.jsonl \
  --single-log docs/research/2026-12-30_forge1_h2h_fair_v2_single_worker_attempts.jsonl
```
