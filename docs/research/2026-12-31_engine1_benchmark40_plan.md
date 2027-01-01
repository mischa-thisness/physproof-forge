# ENGINE-1 Round 7: 40-Goal Benchmark Practice-Half Ablation & Pre-Registered Held-Out Evaluation Plan

- **Date:** 2026-12-31 (Stage A freeze prior to Stage B sealed evaluation)
- **Repository:** `mischa-thisness/physproof-forge` (Layer 6.5, `kernel_authority == 0`, `autonomous_rsi_default_enabled == False`, `sub_neon_open_weights_disabled == True`, pure Python `>= 3.10` stdlib core)
- **Protocol ID:** `r7-engine1-benchmark40-heldout-v1`
- **Harness:** `campaigns/engine1_benchmark40_eval_r7.py`
- **Benchmark Manifest:** `forge/benchmark40_manifest.json` (`manifest_sha256 = 217995625affc18635f81d5501c26c412cb444fb8ef17db404f53e8839c28571`)
  - **Stage A split (OPENED):** `practice` (`n = 20` goals, `practice_split_sha256 = 18e021f367c740d7f2c8edcfd6d6f019ae118ed45ca54356912e962c49a83a60`)
  - **Stage B split (SEALED / UNOPENED):** `held_out_test` (`n = 20` goals, `heldout_split_sha256 = 376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7`) — **0 accesses** during Stage A (`get_held_out_test_goals(sealed_eval_ack=True)` never called; `held_out_test` manifest rows never read)
- **Model (Constitutional Policy, `standard` scope):** `Gemini Neon (XHigh)` (canonical ID enforced fail-closed in harness)
- **Verification Kernel:** Single-file stock Lean `v4.37.0` (`leanprover/lean4:v4.37.0`) via cached `LEAN_PATH` (zero `lake build`), static forbidden-token prefilter, exact statement-header SHA-256 pin check, and strict multiline `#print axioms` tier check (`[]` for `zero_axiom`, subset of `{propext, Classical.choice, Quot.sound}` with zero `sorryAx` for `standard`)

---

## 1. Scientific Motivation & Stage-A Design

In Round 6 (`2026-12-30_forge1_h2h_fair_v2_receipt.md`), both the engine loop and a single worker solved `12/12` goals; the engine led on cold Round-1 solves (`10/12` vs `7/12`, exact paired two-sided McNemar `p = 0.453`, indistinguishable from chance) and fell behind on ordinary library goals after pasting pure-`CIC_0` rules into standard Mathlib targets.

Round 7 `ENGINE-1` separates exploratory component ablation from confirmatory testing using the 40-goal benchmark (`forge/benchmark40.py`):

1. **Stage A (Practice-Half Ablation, this document):** Run strictly on the `20` `practice` goals (`get_practice_goals()` ONLY) using one-change-at-a-time ablations to identify which individual engine component helps, hurts, or adds noise, followed by one practice-informed combination of only the non-regressing positive components.
2. **Freeze & Pre-Register (this commit):** Hard-code the winning arm and its `config_sha256` in `campaigns/engine1_benchmark40_eval_r7.py`, pre-register every statistical decision threshold (including small favorable imbalances such as `4-1` and `5-0`), and commit & push before anyone touches the held-out split.
3. **Stage B (Sealed Single-Shot Head-to-Head, executed by a separate Blind Referee):** Open `get_held_out_test_goals(sealed_eval_ack=True)` **once** and run the frozen engine arm against `baseline` under identical model, shared task prompt, round limit, token caps, timeout, verbatim `compiler_only_repair` feedback, and solver isolation.

### 1.1 Anti-Leakage & Solver Isolation Guarantees

Because the original proofs of all 40 goals live in `PhysProof`, every solver run in Stage A (and required identically in Stage B) enforces four mechanical barriers:

1. **Strict Split Firewall:** Stage A uses `get_practice_goals()` exclusively; `validate_engine1_receipt` runs `guards.benchmark40_guard.guard_practice_cache_write` on all practice summaries to assert zero held-out goal IDs, theorem names, or hashes.
2. **Blind Solver Subagents (`EnableWriteTools = False`):** Each solver subagent runs on `Gemini Neon (XHigh)` with zero shell tools, zero Lean access, and zero write tools. It is instructed to read ONLY its assigned self-contained batch prompt JSON file and return complete `.lean` proofs via message. Post-run transcript auditing inspects every tool call across every subagent conversation and verifies **`isolation_violations == 0`**.
3. **Zero Source-File Leakage in `compiled_search`:** `search_imported_declarations` walks ONLY `goal.imports` (transitive `PhysProof.*` up to `max_depth = 3`, plus direct `Mathlib.*` imports), fail-closed refuses `goal.source_file`, `goal.source_module`, `PhysProof.Validation.*`, `PhysProof.ThirdParty.*`, and `goal.theorem_name`, and strips ALL proof bodies (`:= ...` on `theorem`/`lemma` and embedded `:= by ...` inside `def`/`structure`). `build_round1_prompt` and `summarize_arm_attempts` additionally fail closed if `goal.source_file`, `import <source_module>`, or `[<source_module>]` ever appears in any prompt.
4. **Verbatim Compiler-Only Repair:** Rounds `>= 2` are generated strictly by `forge.engine_runner.build_expected_compiler_only_repair_prompt` from the raw stock Lean compiler error tail — zero human or orchestrator hints — and verified byte-for-byte in `summarize_arm_attempts`.

### 1.2 Practice Baseline Stub Verification

Before running any solver arm, all `20` practice stubs (`:= by sorry`) were checked with `campaigns/engine1_benchmark40_eval_r7.py verify-stubs --split practice`:

- **Result:** **`20/20` passed** (`sorryAx` confirmed present on every stub, `rc == 0` on all 20).
- **Lean compile wall time:** `45.13 s` total, `1.48 s` median, `10.89 s` max (`f3_f08_araki_commutant_unitary_inv`).

---

## 2. Stage-A Practice-Half Ablation Results (`n = 20`, `<= 2` Rounds)

All 5 arms ran under identical conditions on the 20 practice goals (`5` easy, `5` medium, `5` hard, `5` frontier; `2` `zero_axiom`, `18` `standard`), `<= 2` rounds per goal (Round 1 cold + Round 2 verbatim `compiler_only_repair`), `Gemini Neon (XHigh)`, `90 s` single-file Lean timeout, deterministic `utf8/4` token accounting, and independent batch subagents (`5` batches of `4` balanced goals per arm).

### 2.1 Tested Arm Configurations

1. **`baseline`** (`config_sha256 = 4b0c0bf0013acb55259fb5e45e32239c6e02954e0220e4b8d5c73581a9aa0088`): Shared Round-1 task block ONLY (`lessons = False`, `lessons_zero_axiom_only = False`, `compiled_search = False`, `counterexample_first = False`).
2. **`lessons`** (1 change vs baseline): Tier-conditional general lessons block (`LESSONS_ZERO_AXIOM_BLOCK` for `zero_axiom`, `LESSONS_STANDARD_BLOCK` for `standard`, distilled from `proving.md`).
3. **`compiled_search`** (1 change vs baseline): Read-only 1-hop imported public declaration-signature search (`top_k = 12`, `max_depth = 3`, `expand_defs = False`, proof bodies stripped, `source_file`/`source_module` excluded).
4. **`counterexample_first`** (1 change vs baseline): Pre-proof concrete boundary-case and hypothesis-ablation sanity check block (`COUNTEREXAMPLE_FIRST_BLOCK`).
5. **`compiled_search_2hop_z0lessons`** (`config_sha256 = dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c`; practice-informed synthesis of the two positive findings only):
   - `compiled_search = True`, `search_expand_defs = True`, `search_top_k = 16`, `search_max_depth = 3` (Pass 1 selects top 10 direct identifier hits; Pass 2 expands distinctive RHS identifiers of exact-matched `def`/`abbrev`/`structure` signatures strictly over the *already-scanned* imported declarations to surface lemmas about unfolded definitions — e.g. unfolding `su2Character` to surface `normalizedMatrix_mul`),
   - `lessons = False`, `lessons_zero_axiom_only = True` (injects `LESSONS_ZERO_AXIOM_BLOCK` ONLY on `zero_axiom` goals; injects ZERO lessons on `standard` Mathlib goals),
   - `counterexample_first = False`.

### 2.2 Aggregate Practice Ablation Table

| Arm | Final (`<=2` rds) | Cold R1 | Final `(b-c)` vs Base (`p`) | R1 `(b-c)` vs Base (`p`) | Easy / Med / Hard / Fron | `zero_axiom` / `standard` | Attempts (`ratio`) | Prompt / Comp / Total Tok (`ratio`) | Med / Max Tok | Lean Wall | Isolation / Aborted |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **`baseline`** | **10/20** (`50%`) | 7/20 (`35%`) | — | — | `3/5 · 2/5 · 4/5 · 1/5` | `0/2 · 10/18` | 33 (`1.000x`) | `19,040 / 111,760 / 130,800` (`1.000x`) | `3,919 / 44,024` | `351.1 s` | `0` viol · `0` abort |
| **`lessons`** | **10/20** (`50%`) | 6/20 (`30%`) | `2-2` (`p = 1.000`) | `2-3` (`p = 1.000`) | `3/5 · 3/5 · 3/5 · 1/5` | **`2/2`** · `8/18` | 34 (`1.030x`) | `32,561 / 134,918 / 167,479` (`1.280x`) | `5,281 / 45,840` | `550.5 s` | `0` viol · `0` abort |
| **`compiled_search`** | **13/20** (`65%`) | 7/20 (`35%`) | `3-0` (`p = 0.250`) | `2-2` (`p = 1.000`) | `3/5 · 4/5 · 4/5 · 2/5` | `1/2 · 12/18` | 33 (`1.000x`) | `40,126 / 81,268 / 121,394` (`0.928x`) | `3,903 / 29,167` | `197.3 s` | `0` viol · `0` abort |
| **`counterexample_first`** | **9/20** (`45%`) | 4/20 (`20%`) | `2-3` (`p = 1.000`) | `0-3` (`p = 0.250`) | `3/5 · 1/5 · 4/5 · 1/5` | `1/2 · 8/18` | 36 (`1.091x`) | `30,024 / 116,643 / 146,667` (`1.121x`) | `4,612 / 32,901` | `174.5 s` | `0` viol · `0` abort |
| **`compiled_search_2hop_z0lessons`** *(frozen)* | **14/20** (`70%`) | **10/20** (`50%`) | **`4-0`** (`p = 0.125`) | **`5-2`** (`p = 0.453`) | **`4/5 · 4/5 · 5/5 · 1/5`** | **`2/2 · 12/18`** | **30 (`0.909x`)** | `42,696 / 77,739 / 120,435` (**`0.921x`**) | **`3,132 / 29,133`** | **`72.8 s`** | `0` viol · `0` abort |

*Note on practice significance:* Practice ablation is strictly exploratory model selection. Even the strongest practice arm (`4-0` vs baseline, `p = 0.125`) does not reach `p < 0.05` on `n = 20` practice goals; confirmatory evaluation occurs strictly in Stage B on the sealed held-out split.

### 2.3 Per-Goal Practice Matrix (`R1`/`R2` = first verified round; `--` = unsolved within 2 rounds; total tokens in parentheses)

| Goal ID | Diff | Tier | `baseline` | `lessons` | `compiled_search` | `counterexample_first` | `compiled_search_2hop_z0lessons` |
|---|---|---|---:|---:|---:|---:|---:|
| `f3_e01_su2_character_conj` | easy | standard | `-- (3,483)` | `-- (5,137)` | `-- (3,537)` | `R2 (4,109)` | **`R1 (1,495)`** |
| `f3_e05_entanglement_first_law` | easy | standard | `-- (5,813)` | `-- (6,406)` | `-- (11,585)` | `-- (4,272)` | `-- (10,259)` |
| `f3_e06_bd4d_gamma_three_halves` | easy | standard | `R1 (566)` | `R1 (944)` | `R1 (1,010)` | `R1 (765)` | `R2 (8,105)` |
| `f3_e07_matrix_center_idempotent_orth` | easy | standard | `R1 (1,275)` | `R2 (3,256)` | `R1 (1,246)` | `-- (3,497)` | `R1 (1,406)` |
| `f3_e10_circular_ensemble_pair_corr` | easy | standard | `R1 (856)` | `R1 (1,237)` | `R2 (3,306)` | `R1 (1,126)` | `R1 (1,603)` |
| `f3_m01_su2_cg_matrix_conj` | medium | standard | `-- (2,483)` | `-- (5,808)` | `-- (3,686)` | `-- (6,828)` | `-- (3,655)` |
| `f3_m03_simplex_envelope_int_mul_le` | medium | zero_axiom | `-- (4,733)` | `R2 (5,178)` | `R2 (4,359)` | `-- (4,717)` | **`R1 (2,431)`** |
| `f3_m04_cdt2d_fixed_fugacity_limit` | medium | standard | `-- (11,314)` | `-- (21,459)` | `R2 (4,120)` | `-- (15,706)` | `R2 (4,253)` |
| `f3_m05_cq_tv_dist_le_one` | medium | standard | `R1 (2,436)` | `R1 (3,207)` | `R1 (1,479)` | `R1 (2,394)` | `R1 (1,705)` |
| `f3_m06_pi_zero_run_iff_fract` | medium | standard | `R2 (8,929)` | `R2 (8,523)` | `R2 (5,142)` | `-- (10,431)` | **`R1 (2,609)`** |
| `f3_h02_cell_probe_pigeonhole0` | hard | zero_axiom | `-- (4,355)` | `R2 (5,384)` | `-- (5,010)` | `R2 (5,194)` | **`R2 (4,782)`** |
| `f3_h04_nested_memory_bin_entropy` | hard | standard | `R1 (1,758)` | `-- (4,606)` | `R2 (5,481)` | `-- (4,507)` | `R2 (6,219)` |
| `f3_h06_tv_dist_point_uniform` | hard | standard | `R2 (5,055)` | `R1 (2,661)` | `R1 (1,502)` | `R2 (5,515)` | `R1 (1,768)` |
| `f3_h07_madhava_leibniz_paired_tsum` | hard | standard | `R2 (3,469)` | `R1 (1,357)` | `R1 (1,457)` | `R2 (3,276)` | `R1 (1,561)` |
| `f3_h10_unruh_strip_contour_shift` | hard | standard | `R1 (1,662)` | `-- (11,013)` | `R1 (2,388)` | `R1 (1,904)` | `R1 (2,539)` |
| `f3_f04_conformally_flat_layer_limit` | frontier | standard | `-- (44,024)` | `-- (45,840)` | `-- (29,167)` | `-- (32,901)` | `-- (29,133)` |
| `f3_f05_irrational_log_two` | frontier | standard | `-- (12,403)` | `-- (13,532)` | `-- (15,845)` | `-- (17,277)` | `-- (14,932)` |
| `f3_f07_plane_div_eq_zero_littleO` | frontier | standard | `-- (10,810)` | `-- (13,363)` | **`R2 (13,210)`** | `-- (13,887)` | `-- (14,307)` |
| `f3_f08_araki_commutant_unitary_inv` | frontier | standard | `-- (4,408)` | `-- (7,278)` | `-- (6,675)` | `-- (5,189)` | `-- (6,318)` |
| `f3_f10_riemann_zeta_zero_re_pos` | frontier | standard | `R1 (968)` | `R1 (1,290)` | `R1 (1,189)` | `R2 (3,172)` | `R1 (1,355)` |

### 2.4 Mechanistic Findings from Stage A

1. **`compiled_search` is the clearest single-component gain (`13/20`, `3-0`, `0.928x` tokens):** Surfacing real compiled `PhysProof` signatures directly eliminated blind library-name guessing. On `f3_m04_cdt2d_fixed_fugacity_limit`, all three arms without search failed while burning `11,314`–`21,459` tokens guessing `fixedFugacity`/`correlationLength` lemma names; both search arms solved it in Round 2 using `4,120`–`4,253` tokens. Overall completion tokens dropped `27.3%` (`81,268` vs `111,760`), offsetting the extra prompt tokens so total tokens fell below baseline.
2. **`lessons` reproduced Round 6's exact bimodal split (`+2/2` on `zero_axiom`, `-2/18` on `standard`):** The concise pure-`CIC_0` anti-`propext` rules lifted `zero_axiom` from `0/2` (baseline) to `2/2` (`f3_m03` and `f3_h02`). By contrast, injecting general Mathlib lessons into `standard` goals degraded `standard` from `10/18` to `8/18` (losing `f3_h04` and `f3_h10`), increased total tokens by `+28.0%`, and raised Lean verification time from `351.1 s` to `550.5 s`.
3. **`counterexample_first` regressed (`9/20` final, `4/20` cold R1, `1.121x` tokens):** Extra pre-proof framing hurt cold Round-1 accuracy (`0-3` discordant pairs vs baseline) and lost `f3_e07`, `f3_m06`, and `f3_h04`. It is excluded from the frozen engine.
4. **2-hop definition expansion + `zero_axiom`-only lessons (`compiled_search_2hop_z0lessons`) dominated every metric on practice (`14/20`, `4-0`, `10/20` cold R1, `0.921x` tokens, `72.8 s` Lean wall time):**
   - **Verified 2-hop mechanism:** On `f3_e01_su2_character_conj`, 1-hop `compiled_search` found `def su2Character (n : ℕ) (U : SU2) : ℂ := (normalizedMatrix n U).trace` but did not surface `normalizedMatrix_mul` (`has normalizedMatrix_mul = False`) and failed both rounds. Pass-2 definition expansion unfolded `normalizedMatrix` from `su2Character`'s signature, surfaced `normalizedMatrix_mul`, and solved `f3_e01` on Cold Round 1 in `1,495` tokens.
   - **Targeted `zero_axiom` lessons without `standard` regression:** Enabling lessons strictly for `zero_axiom` achieved `2/2` on `zero_axiom` (including the only Cold Round-1 `zero_axiom` solve across all 5 arms, `f3_m03` in `2,431` tokens) while keeping `12/18` on `standard` (`5/5` on hard).
   - **Honest variance note:** On the ~180-line frontier analysis goal `f3_f07_plane_div_eq_zero_littleO`, 1-hop `compiled_search` passed in R2 while `compiled_search_2hop_z0lessons` missed in R2 (`lean_rc_1`). Because `compiled_search_2hop_z0lessons` nonetheless strictly outperformed 1-hop `compiled_search` on final solves (`14/20` vs `13/20`, `4-0` vs `3-0`), cold R1 (`10/20` vs `7/20`), `zero_axiom` (`2/2` vs `1/2`), attempts (`30` vs `33`), total tokens (`120,435` vs `121,394`), median tokens (`3,132` vs `3,903`), and Lean wall time (`72.8 s` vs `197.3 s`), it is frozen for Stage B.

---

## 3. Frozen Stage-B Configuration & Equal-Budget Protocol

Frozen and hard-coded in `campaigns/engine1_benchmark40_eval_r7.py` prior to opening `held_out_test`:

```json
{
  "protocol_id": "r7-engine1-benchmark40-heldout-v1",
  "model_canonical_id": "Gemini Neon (XHigh)",
  "manifest_sha256": "217995625affc18635f81d5501c26c412cb444fb8ef17db404f53e8839c28571",
  "heldout_split_sha256": "376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7",
  "baseline_arm": {
    "arm_id": "baseline",
    "config_sha256": "4b0c0bf0013acb55259fb5e45e32239c6e02954e0220e4b8d5c73581a9aa0088",
    "lessons": false,
    "lessons_zero_axiom_only": false,
    "compiled_search": false,
    "counterexample_first": false,
    "search_expand_defs": false,
    "search_top_k": 12,
    "search_max_depth": 3
  },
  "frozen_engine_arm": {
    "arm_id": "compiled_search_2hop_z0lessons",
    "config_sha256": "dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c",
    "lessons": false,
    "lessons_zero_axiom_only": true,
    "compiled_search": true,
    "counterexample_first": false,
    "search_expand_defs": true,
    "search_top_k": 16,
    "search_max_depth": 3
  },
  "stage_b_limits": {
    "max_rounds": 3,
    "token_budget_per_goal": 120000,
    "total_token_budget": 1200000,
    "lean_timeout_s": 90,
    "alpha": 0.05
  }
}
```

### 3.1 Fairness & Symmetry Invariants (Identical Across Both Arms)

| Dimension | `baseline` | `frozen` (`compiled_search_2hop_z0lessons`) | Enforcement |
|---|---|---|---|
| **Model** | `Gemini Neon (XHigh)` | `Gemini Neon (XHigh)` | `assert_strict_neon_xhigh` fail-closed |
| **Split & Opening Count** | `held_out_test` (`n = 20`), opened **ONCE** | `held_out_test` (`n = 20`), opened **ONCE** | Separate Blind Referee; zero post-open tuning |
| **Shared Round-1 Task Block** | `build_shared_task_prompt(goal)` | Exact verbatim `build_shared_task_prompt(goal)` + frozen components | Checked verbatim in `compare_arm_against_baseline` |
| **Max Rounds per Goal** | `3` (R1 cold + up to 2 repair rounds) | `3` (R1 cold + up to 2 repair rounds) | Checked in `summarize_arm_attempts` & `validate_engine1_receipt` |
| **Repair Prompt Policy** | Verbatim `compiler_only_repair` (zero hints) | Verbatim `compiler_only_repair` (zero hints) | Byte-for-byte check via `build_expected_compiler_only_repair_prompt` |
| **Token Budget Cap (`utf8/4`)** | `<= 120,000`/goal, `<= 1,200,000`/arm | `<= 120,000`/goal, `<= 1,200,000`/arm | Calibrated from Stage A max (`45,840` in 2 rds); checked fail-closed |
| **Lean Verification** | Stock Lean `v4.37.0`, `90 s` timeout, `#print axioms` | Stock Lean `v4.37.0`, `90 s` timeout, `#print axioms` | Identical `Benchmark40LeanVerifier` |
| **Solver Isolation** | `blind-lean-solver`, `EnableWriteTools = False`, batch JSONs only | `blind-lean-solver`, `EnableWriteTools = False`, batch JSONs only | Transcript audit enforcing `isolation_violations == 0` |

---

## 4. Pre-Registered Stage-B Statistical Decision Rules (`n = 20` Paired Goals)

The primary endpoint is **paired final solve outcome (`<= 3` rounds)** on the `20` held-out goals; the secondary endpoint is **paired cold Round-1 solve outcome**. For each endpoint, let:
- `b` = number of goals solved by **`frozen` only** (engine wins, baseline fails),
- `c` = number of goals solved by **`baseline` only** (baseline wins, engine fails).

Statistical significance is tested by the **exact two-sided paired binomial McNemar test** (`forge.engine_runner.exact_mcnemar_two_sided(b, c, alpha=0.05)`), implemented and verified fail-closed inside `classify_stage_b_outcome` and `validate_engine1_receipt`.

### 4.1 Exact Two-Sided McNemar Reference Table for `n = 20`

| Discordant Pair `(b - c)` | Exact Two-Sided `p` | `p < 0.05`? | Pre-Registered Verdict Code (if Primary) | Pre-Registered Reporting Language |
|---|---:|:---:|---|---|
| `6 - 0` | `0.03125` | **YES** | `ENGINE_HELPS_FINAL` | *"Frozen engine significantly beat baseline on held-out final solve rate (`6-0`, exact McNemar `p = 0.031`)."* |
| `7 - 0` | `0.01563` | **YES** | `ENGINE_HELPS_FINAL` | *"Frozen engine significantly beat baseline on held-out final solve rate (`7-0`, `p = 0.016`)."* |
| `8 - 1` | `0.03906` | **YES** | `ENGINE_HELPS_FINAL` | *"Frozen engine significantly beat baseline on held-out final solve rate (`8-1`, `p = 0.039`)."* |
| `9 - 1` | `0.02148` | **YES** | `ENGINE_HELPS_FINAL` | *"Frozen engine significantly beat baseline on held-out final solve rate (`9-1`, `p = 0.021`)."* |
| `10 - 2` | `0.03857` | **YES** | `ENGINE_HELPS_FINAL` | *"Frozen engine significantly beat baseline on held-out final solve rate (`10-2`, `p = 0.039`)."* |
| **`5 - 0`** | **`0.06250`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Engine solved 5 extra goals with 0 regressions, but `p = 0.0625 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| **`7 - 1`** | **`0.07031`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Favorable imbalance (`7-1`), but `p = 0.070 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| **`4 - 0`** | **`0.12500`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Favorable imbalance (`4-0`), but `p = 0.125 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| **`5 - 1`** | **`0.21875`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Favorable imbalance (`5-1`), but `p = 0.219 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| **`3 - 0`** | **`0.25000`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Favorable imbalance (`3-0`), but `p = 0.250 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| **`4 - 1`** | **`0.37500`** | **NO** | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** | *"Favorable imbalance (`4-1`), but `p = 0.375 >= 0.05` — **no statistically significant improvement (could be chance)**; do NOT claim a win."* |
| `0 - 0`, `2 - 2`, `1 - 4` | `>= 0.375` | **NO** | `TIE_OR_NO_GAIN` | *"Frozen engine did not improve on baseline on the held-out benchmark (`p >= 0.05`); null result published in full."* |
| `0 - 6`, `1 - 8` | `< 0.05` | **YES** | `ENGINE_HURTS` | *"Frozen engine significantly regressed relative to baseline (`p < 0.05`)."* |

### 4.2 Full Pre-Registered Outcome Hierarchy

1. **`ENGINE_HELPS_FINAL`:** `final_b > final_c` and `exact_mcnemar_two_sided(final_b, final_c).p < 0.05`.
2. **`ENGINE_HURTS`:** `final_c > final_b` and `p < 0.05` (or `final_c >= final_b` and `r1_c > r1_b` with cold-R1 `p < 0.05`).
3. **`ENGINE_HELPS_COLD_R1_ONLY`:** Final solve rate not significant (`final_b >= final_c`, `p >= 0.05`), AND cold Round-1 `r1_b > r1_c` with cold-R1 `p < 0.05`.
4. **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`:** Any positive raw difference (`final_b > final_c`, or `final_b == final_c` with `r1_b > r1_c`) with `p >= 0.05` (explicitly including **`4-1`** [`p = 0.375`], **`5-0`** [`p = 0.0625`], **`4-0`** [`p = 0.125`], **`3-0`** [`p = 0.250`]). We explicitly report **no statistically significant improvement (could be chance)** and do **NOT** claim the engine won.
5. **`TIE_OR_NO_GAIN`:** `b <= c` and `p >= 0.05`. We report honestly that the engine did not help on the held-out benchmark.

Secondary diagnostics (`token_ratio_engine_over_baseline`, `attempt_ratio_engine_over_baseline`, paired Wilcoxon signed-rank summary, per-difficulty and per-tier breakdowns) are reported alongside the primary verdict for transparency, and **never** override a null or inconclusive primary verdict.

---

## 5. Aborted-Run Publication & Skill-Governance Rules

1. **Aborted Runs Published Unconditionally:** Stage A had **`0` aborted runs** across all `5` arms (`166` total verified attempts). In Stage B, if ANY arm, batch, or goal run aborts (timeout, infrastructure error, truncation, isolation failure, or manual stop), the Blind Referee MUST preserve its raw JSONL (`aborted: true`, `abort_reason`) and publish it in the final Stage-B receipt alongside any clean run — never silently discard or re-roll.
2. **Single-Shot Discipline:** The held-out split is opened **once**. Regardless of whether Stage B produces `ENGINE_HELPS_FINAL`, `INCONCLUSIVE_NO_SIGNIFICANT_GAIN`, `TIE_OR_NO_GAIN`, or `ENGINE_HURTS`, that exact result is published as the final Stage-B receipt without iterative retuning on `held_out_test`.
3. **Coordination-Board Proposal Only (Never Edit Skills Directly):** Whatever component is supported by the Stage-B result (or if only a specific sub-mechanism such as `compiled_search` or `zero_axiom`-scoped lessons shows clean evidence) MUST be sent to **Claude on the coordination board** (`physproof-coord msg --to claude --stdin`) as a concise proposal for `proving.md` — NEVER edited directly into `proving.md` or any installed skill.

---

## 6. Exact Verbatim CLI Commands for the Stage-B Blind Referee

Run from the root of `physproof-forge` at this frozen Stage-A commit, using an external temporary directory `<STAGE_B_TMP>` (never inside the repo) and a read-only hydrated `PhysProof` `.lake` workspace `<PHYSPROOF_ENV_DIR>` (no `lake build`):

```bash
# 0. Verify frozen Stage-B arm & config_sha256 pin BEFORE opening held_out_test
python3 -m campaigns.engine1_benchmark40_eval_r7 show-frozen-config
# Expected:
#   frozen_stage_b_arm_id        = "compiled_search_2hop_z0lessons"
#   frozen_stage_b_config_sha256 = "dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c"
#   baseline config_sha256       = "4b0c0bf0013acb55259fb5e45e32239c6e02954e0220e4b8d5c73581a9aa0088"

# 1. Single-shot opening: verify all 20 held-out stubs typecheck in stock Lean v4.37.0
TMPDIR="<STAGE_B_TMP>" python3 -m campaigns.engine1_benchmark40_eval_r7 verify-stubs \
  --split held_out_test --sealed-eval-ack \
  --physproof-env-dir "<PHYSPROOF_ENV_DIR>" \
  --timeout-s 90 \
  --out-json "<STAGE_B_TMP>/heldout_stubs_verify.json"

# 2. Export Round-1 prompts for BOTH arms (baseline and frozen)
for ARM in baseline frozen; do
  TMPDIR="<STAGE_B_TMP>" python3 -m campaigns.engine1_benchmark40_eval_r7 export-prompts \
    --split held_out_test --sealed-eval-ack \
    --arm "$ARM" --round 1 \
    --physproof-src-dir "<PHYSPROOF_ENV_DIR>" \
    --out-json "<STAGE_B_TMP>/${ARM}/r1_prompts.json"
done

# 3. For each round R in {1, 2, 3} and each arm in {baseline, frozen}:
#    (a) Dispatch isolated `blind-lean-solver` subagents on `Gemini Neon (XHigh)`
#        (`EnableWriteTools = False`, strictly reading ONLY their own batch JSON in `<STAGE_B_TMP>/${ARM}/`)
#    (b) Extract candidates losslessly & audit transcript tool calls (`isolation_violations == 0`)
#    (c) Verify candidates in stock Lean v4.37.0 and append attempts JSONL:
TMPDIR="<STAGE_B_TMP>" python3 -m campaigns.engine1_benchmark40_eval_r7 eval-round \
  --split held_out_test --sealed-eval-ack \
  --arm "<ARM>" --round "<R>" \
  --model "Gemini Neon (XHigh)" \
  --prompts-json "<STAGE_B_TMP>/<ARM>/r<R>_prompts.json" \
  --candidates-dir "<STAGE_B_TMP>/<ARM>/r<R>_candidates" \
  --out-jsonl "<STAGE_B_TMP>/<ARM>/attempts.jsonl" \
  --physproof-env-dir "<PHYSPROOF_ENV_DIR>" \
  --timeout-s 90

#    (d) For R in {1, 2}, export verbatim compiler-only repair prompts for R+1:
TMPDIR="<STAGE_B_TMP>" python3 -m campaigns.engine1_benchmark40_eval_r7 export-prompts \
  --split held_out_test --sealed-eval-ack \
  --arm "<ARM>" --round "$((R + 1))" \
  --prev-jsonl "<STAGE_B_TMP>/<ARM>/attempts.jsonl" \
  --out-json "<STAGE_B_TMP>/<ARM>/r$((R + 1))_prompts.json"

# 4. Paired exact McNemar comparison & fail-closed receipt validation
TMPDIR="<STAGE_B_TMP>" python3 -m campaigns.engine1_benchmark40_eval_r7 compare-arms \
  --split held_out_test --sealed-eval-ack \
  --engine-arm frozen \
  --baseline-jsonl "<STAGE_B_TMP>/baseline/attempts.jsonl" \
  --engine-jsonl "<STAGE_B_TMP>/frozen/attempts.jsonl" \
  --max-rounds 3 \
  --token-budget-per-goal 120000 \
  --total-token-budget 1200000 \
  --out-json "<STAGE_B_TMP>/stage_b_comparison.json"

python3 -m campaigns.engine1_benchmark40_eval_r7 validate-receipt \
  --receipt-json "<STAGE_B_TMP>/stage_b_comparison.json"
```
