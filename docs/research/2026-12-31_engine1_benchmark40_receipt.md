# ENGINE-1 Round 7 Stage-B Blind Referee Receipt: Sealed 20-Goal Held-Out Evaluation

- **Date:** 2027-01-01 (Stage B executed after Stage-A freeze commit `b55d4672ac33f238d8f41419b0d6ad4bfdcd3b68`)
- **Repository:** `mischa-thisness/physproof-forge` (Layer 6.5, `kernel_authority == 0`, `autonomous_rsi_default_enabled == False`, `sub_neon_open_weights_disabled == True`, pure Python `>= 3.10` stdlib core)
- **Protocol ID:** `r7-engine1-benchmark40-heldout-v1`
- **Role:** Independent Stage-B Blind Referee (did not build or tune Stage A; opened `held_out_test` **once** with zero post-open edits to the harness or frozen configuration)
- **Frozen Stage-A Plan Commit:** `b55d4672ac33f238d8f41419b0d6ad4bfdcd3b68` (`docs/research/2026-12-31_engine1_benchmark40_plan.md`)
- **Harness:** `campaigns/engine1_benchmark40_eval_r7.py` (unmodified from `b55d4672ac33f238d8f41419b0d6ad4bfdcd3b68`)
- **Benchmark Manifest:** `forge/benchmark40_manifest.json` (`manifest_sha256 = 217995625affc18635f81d5501c26c412cb444fb8ef17db404f53e8839c28571`)
  - `practice_split_sha256 = 18e021f367c740d7f2c8edcfd6d6f019ae118ed45ca54356912e962c49a83a60` (Stage A only)
  - `heldout_split_sha256 = 376f746dd3cbcd09ab3bfd7d76b7777fd182547b34932ced3eb4ef393ed506e7` (Stage B single-shot sealed opening, `n = 20`)
- **Arm Config Pins:**
  - `baseline` `config_sha256 = 4b0c0bf0013acb55259fb5e45e32239c6e02954e0220e4b8d5c73581a9aa0088`
  - Frozen engine `compiled_search_2hop_z0lessons` `config_sha256 = dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c`
- **Committed Raw Output JSON:** `docs/research/2026-12-31_engine1_benchmark40_raw_output.json` (`SHA-256 = ba9e67f90a181d824580ebcb68dc596404a6101d194968d36ca2c89861fef15e`, validated fail-closed via `validate-receipt`)
- **Accepted Proofs (added in review, 1 January 2027):** `docs/research/2026-12-31_engine1_benchmark40_accepted_proofs.json` holds the text of all `22` accepted proofs (`9` baseline, `13` engine) with the fingerprints recorded in the run. The review compiled all `22` again with Lean `v4.37.0`: no errors, no `sorry`. With these texts public, the `20` hidden goals are used up and can't serve as a hidden test again.
- **Model (Constitutional Policy, `standard` scope):** `Gemini Neon (XHigh)` (canonical ID enforced across all 84 attempts)
- **Verification Kernel:** Single-file stock Lean `v4.37.0` (`leanprover/lean4:v4.37.0`) via read-only cached `LEAN_PATH` (zero `lake build`), static forbidden-token & statement-header SHA-256 pin prefilter, and strict multiline `#print axioms` check.
- **Epistemic Label:** All aggregate benchmark scores, token counts, wall times, ratios, and statistical `p`-values in this receipt are **computed** empirical measurements (`Class C`, `kernel_authority == 0`), **not** formal kernel theorems. Only the individual candidate Lean files marked verified (`rc == 0` with clean `#print axioms`) were checked by stock Lean `v4.37.0`.

---

## 1. Executive Verdict (Pre-Registered Decision Rule)

- **Pre-Registered Verdict Code:** **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`**
- **Headline Summary:** On the 20 sealed `held_out_test` goals (`<= 3` rounds, equal model and caps), the frozen engine (`compiled_search_2hop_z0lessons`) solved **`13/20` (`65.0%`)** versus **`9/20` (`45.0%`)** for `baseline` (paired discordant pairs **`b - c = 5 - 1`**, exact two-sided McNemar **`p = 0.21875 >= 0.05`**). Under the pre-registered decision rule in `docs/research/2026-12-31_engine1_benchmark40_plan.md` (§4.1–§4.2), a `5 - 1` imbalance (`p = 0.21875 >= 0.05`) shows **no statistically significant improvement (could be chance)**; we do **not** claim the engine beat baseline.
- **Cold Round-1 Secondary Endpoint:** `frozen` solved **`7/20` (`35.0%`)** versus **`8/20` (`40.0%`)** for `baseline` (paired discordant pairs **`b - c = 2 - 3`**, exact two-sided McNemar **`p = 1.0000 >= 0.05`**).
- **Tier Composition Disclosure (`zero_axiom = 0/20`):** In the hash-locked `benchmark40_manifest.json`, all **`20/20`** `held_out_test` goals have `tier == "standard"` (`0/20` `zero_axiom` goals; both `zero_axiom` goals in the 40-goal manifest fell into `practice`). Consequently, `lessons_zero_axiom_only = True` triggered **`0/20` times** in Stage B. Stage B therefore isolates **2-hop `compiled_search` (`top_k = 16`, `max_depth = 3`, `expand_defs = True`)** against `baseline`, and contributes zero out-of-sample evidence for or against `zero_axiom` lessons.
- **Secondary Diagnostics (Computed; Do Not Override Primary Verdict):** Across all 20 goals, `frozen` used `178,801` total tokens (`59,814` prompt + `118,987` completion) vs `223,083` (`27,072` prompt + `196,011` completion) for `baseline` (`0.8015x` total tokens, `-39.3%` completion tokens, `41` vs `43` attempts [`0.9535x`], and `121.13 s` vs `335.50 s` stock Lean wall time [`0.361x`]). However, paired per-goal token differences (`engine - baseline`) had a **positive median (`+864.0` tokens; Wilcoxon `W+ = 112.0`, `W- = 98.0`, mean `-2,214.1` tokens)** because extra search prompt context increased token usage on goals that did not need custom `PhysProof` lookup while saving `9,845`–`28,074` tokens per goal on four custom-library `PhysProof` targets.
- **Integrity, Isolation & Aborted Runs:** **`20/20`** held-out stubs passed stock Lean `v4.37.0` verification (`sorryAx` confirmed present on all 20). Across all **`25` blind solver subagents** (`13` baseline + `12` frozen across Rounds 1–3), transcript auditing verified **`0` isolation violations** (`50` exact tool calls: `25` `read_file` calls strictly on assigned batch JSONs + `25` `send_message` calls; `84/84` candidates extracted losslessly). **`0` runs aborted** and **`0` attempts were discarded or re-rolled**; all `84` attempts (`43` baseline + `41` frozen) are published unconditionally.

---

## 2. Paired Summary & Pre-Registered Statistical Table (`n = 20` Sealed Held-Out Goals)

All counts, ratios, wall times, and `p`-values below are computed directly from `docs/research/2026-12-31_engine1_benchmark40_raw_output.json`.

| Metric | `baseline` | `frozen` (`compiled_search_2hop_z0lessons`) | Paired Comparison / Test |
|---|---:|---:|---|
| **Final Solved (`<= 3` rounds)** | **`9/20`** (`45.0%`) | **`13/20`** (`65.0%`) | `both=8`, `engine_only (b)=5`, `baseline_only (c)=1`, `neither=6`; exact McNemar `p = 0.21875` (`>= 0.05`) |
| **Pre-Registered Primary Verdict** | — | — | **`INCONCLUSIVE_NO_SIGNIFICANT_GAIN`** (*no statistically significant improvement; could be chance*) |
| **Cold Round-1 Solved** | **`8/20`** (`40.0%`) | **`7/20`** (`35.0%`) | `both=5`, `engine_only (b)=2`, `baseline_only (c)=3`, `neither=10`; exact McNemar `p = 1.0000` (`>= 0.05`) |
| **Total Attempts (`<= 3`/goal)** | `43` | `41` | Ratio `0.9535x`; Wilcoxon (`n=8` nonzero): `W+ = 14.0`, `W- = 22.0`, mean `-0.1`, median `0.0` |
| **Prompt Tokens (`utf8/4`)** | `27,072` | `59,814` | `+120.9%` (`+32,742` tokens) |
| **Completion Tokens (`utf8/4`)** | `196,011` | `118,987` | `-39.3%` (`-77,024` tokens) |
| **Total Tokens (`utf8/4`)** | `223,083` | `178,801` | Ratio **`0.8015x`**; Wilcoxon (`n=20` nonzero): `W+ = 112.0`, `W- = 98.0`, mean `-2,214.1`, median `+864.0` |
| **Mean / Median / Max Tokens per Goal** | `11,154.15` / `8,542.0` / `44,018` | `8,940.05` / `5,160.0` / `49,364` | Both arms stayed well below caps (`120,000`/goal, `1,200,000`/arm) |
| **Stock Lean `v4.37.0` Wall Time** | `335.50 s` (`335,495.74 ms`) | `121.13 s` (`121,130.98 ms`) | Ratio `0.361x` (`-63.9%`) |
| **Aborted / Discarded Runs** | `0` / `0` | `0` / `0` | All `84` attempts published unconditionally |
| **Solver Isolation Audit** | `13` subagents, `0` violations | `12` subagents, `0` violations | `25/25` subagents clean (`50` exact tool calls) |

### 2.1 Per-Difficulty & Per-Tier Breakdown (Computed)

| Stratum | Goals | `baseline` Final (Cold R1) | `baseline` Att / Tokens | `frozen` Final (Cold R1) | `frozen` Att / Tokens | Discordant `(b - c)` |
|---|---:|---|---:|---|---:|---|
| **Easy** | `5` | `4/5` (`R1: 4/5`) | `7` / `18,408` | `5/5` (`R1: 4/5`) | `6` / `10,250` | `1 - 0` (`f3_e03`) |
| **Medium** | `5` | `3/5` (`R1: 2/5`) | `10` / `31,215` | `3/5` (`R1: 1/5`) | `11` / `31,500` | `1 - 1` (`f3_m07` vs `f3_m08`) |
| **Hard** | `5` | `2/5` (`R1: 2/5`) | `11` / `70,929` | `4/5` (`R1: 2/5`) | `9` / `33,889` | `2 - 0` (`f3_h05`, `f3_h08`) |
| **Frontier** | `5` | `0/5` (`R1: 0/5`) | `15` / `102,531` | `1/5` (`R1: 0/5`) | `15` / `103,162` | `1 - 0` (`f3_f06`) |
| **Tier: `standard`** | **`20`** | **`9/20`** (`R1: 8/20`) | `43` / `223,083` | **`13/20`** (`R1: 7/20`) | `41` / `178,801` | **`5 - 1`** (`p = 0.21875`) |
| **Tier: `zero_axiom`** | **`0`** | `0/0` | `0` / `0` | `0/0` | `0` / `0` | Not present in `held_out_test` |

---

## 3. Full 20-Goal Paired Held-Out Matrix (`<= 3` Rounds)

`R1`/`R2`/`R3` denotes the round verified by stock Lean `v4.37.0` (`rc == 0`, clean `#print axioms`); `--` denotes unsolved after 3 rounds. Search columns list `(hits / scanned_modules)` reported by `compiled_search` in Round 1 for `frozen`.

| Goal ID | Diff | Tier | `baseline` Outcome (Att) | `baseline` Tokens / Wall | `baseline` Last Failure | `frozen` Outcome (Att) | `frozen` Tokens / Wall | `frozen` Last Failure | Search (`hits/mods`) | Paired Result |
|---|---|---|---:|---:|---|---:|---:|---|---:|---|
| `f3_e02_busy_beaver_evaln_dom` | easy | standard | `R1` (`1`) | `589` / `0.79 s` | — | `R1` (`1`) | `1,421` / `0.94 s` | — | `16 / 37` | Both |
| `f3_e03_random_sat_first_moment` | easy | standard | `--` (`3`) | `14,785` / `21.01 s` | `lean_rc_1` | **`R1` (`1`)** | `1,030` / `0.67 s` | — | `13 / 3` | **Engine only** |
| `f3_e04_position_integral_window` | easy | standard | `R1` (`1`) | `852` / `0.82 s` | — | `R2` (`2`) | `3,768` / `1.82 s` | — | `16 / 6` | Both (`B` R1) |
| `f3_e08_symplectic_form_skew` | easy | standard | `R1` (`1`) | `646` / `0.78 s` | — | `R1` (`1`) | `1,599` / `0.87 s` | — | `16 / 11` | Both |
| `f3_e09_raychaudhuri_area_pos` | easy | standard | `R1` (`1`) | `1,536` / `0.93 s` | — | `R1` (`1`) | `2,432` / `1.02 s` | — | `16 / 11` | Both |
| `f3_m02_random_access_sqrt_expansion` | medium | standard | `R1` (`1`) | `1,186` / `0.75 s` | — | `R1` (`1`) | `1,674` / `0.83 s` | — | `3 / 3` | Both |
| `f3_m07_discrete_noether_needs_range` | medium | standard | `--` (`3`) | `15,136` / `5.19 s` | `lean_rc_1` | **`R2` (`2`)** | `5,291` / `2.52 s` | — | `16 / 6` | **Engine only** |
| `f3_m08_bkt_rg_hyperbola_invariant` | medium | standard | **`R2` (`2`)** | `3,176` / `1.62 s` | — | `--` (`3`) | `6,286` / `2.61 s` | `lean_rc_1` | `16 / 13` | **Baseline only** |
| `f3_m09_local_cptp_preserves_sep` | medium | standard | `--` (`3`) | `10,792` / `14.19 s` | `lean_rc_1` | `--` (`3`) | `14,555` / `4.89 s` | `lean_rc_1` | `16 / 8` | Neither |
| `f3_m10_unitary_purity_invariant` | medium | standard | `R1` (`1`) | `925` / `0.95 s` | — | `R2` (`2`) | `3,694` / `2.44 s` | — | `16 / 13` | Both (`B` R1) |
| `f3_h01_su2_character_orthogonality` | hard | standard | `--` (`3`) | `10,420` / `23.49 s` | `lean_rc_1` | `--` (`3`) | `18,921` / `28.38 s` | `lean_rc_1` | `16 / 11` | Neither |
| `f3_h03_landauer_pigeonhole_nat` | hard | standard | `R1` (`1`) | `945` / `0.12 s` | — | `R1` (`1`) | `995` / `0.13 s` | — | `0 / 0` | Both |
| `f3_h05_three_layer_orders_entropy` | hard | standard | `--` (`3`) | `30,356` / `49.10 s` | `lean_rc_1` | **`R1` (`1`)** | `2,282` / `1.09 s` | — | `16 / 8` | **Engine only** |
| `f3_h08_discrete_translation_noether` | hard | standard | `--` (`3`) | `27,404` / `29.49 s` | `lean_rc_1` | **`R2` (`2`)** | `6,662` / `12.47 s` | — | `16 / 6` | **Engine only** |
| `f3_h09_fms_higgs_covariance_expansion` | hard | standard | `R1` (`1`) | `1,804` / `1.01 s` | — | `R2` (`2`) | `5,029` / `1.82 s` | — | `16 / 12` | Both (`B` R1) |
| `f3_f01_su2_wigner9j_orthogonality` | frontier | standard | `--` (`3`) | `24,118` / `23.84 s` | `lean_rc_1` | `--` (`3`) | `18,302` / `14.01 s` | `lean_rc_1` | `16 / 5` | Neither |
| `f3_f02_su2_recoupling6j_spin_half` | frontier | standard | `--` (`3`) | `6,664` / `27.77 s` | `lean_rc_1` | `--` (`3`) | `6,481` / `3.91 s` | `lean_rc_1` | `16 / 9` | Neither |
| `f3_f03_triangle_free_graph_count` | frontier | standard | `--` (`3`) | `44,018` / `86.54 s` | `lean_rc_1` | `--` (`3`) | `49,364` / `21.64 s` | `lean_rc_1` | `16 / 8` | Neither |
| `f3_f06_no_finite_attractor_irrational` | frontier | standard | `--` (`3`) | `13,968` / `18.50 s` | `lean_rc_1` | **`R3` (`3`)** | `16,719` / `6.14 s` | — | `16 / 6` | **Engine only** |
| `f3_f09_finite_hoeffding_mgf` | frontier | standard | `--` (`3`) | `13,763` / `28.60 s` | `lean_rc_1` | `--` (`3`) | `12,296` / `12.92 s` | `lean_rc_1` | `16 / 12` | Neither |

*Axiom hygiene verification:* Every single verified proof across both arms (`9/9` baseline + `13/13` frozen) passed `#print axioms` cleanly with strictly standard axioms (`[Classical.choice, Quot.sound, propext]`), except `f3_h03_landauer_pigeonhole_nat` which verified with empty axioms `[]` on both arms. Zero `sorryAx`, zero custom axioms, and zero escape hatches occurred on any verified attempt.

---

## 4. Protocol Compliance, Isolation Audit & Aborted-Run Disclosure

### 4.1 Sealed Stub Verification (`verify-stubs --split held_out_test --sealed-eval-ack`)
- **Result:** **`20/20` passed** (`rc == 0` and `sorryAx` confirmed present on all 20 held-out stubs).
- **Computed Lean compile wall time:** `15.80 s` (`15,802.35 ms`) total, `0.71 s` (`710.08 ms`) median, `1.58 s` (`1,580.41 ms`) max.

### 4.2 Solver Isolation Audit (`0` Violations Across `25` Blind Subagents)
Every solver call ran as a fresh `blind-lean-solver` subagent (`Model = "Gemini Neon (XHigh)"`, `EnableWriteTools = False`, `EnableMCPTools = False`, `EnableSubagentTools = False`) restricted to reading a single self-contained batch JSON file for one arm and one round:

| Round | `baseline` Batches (Goals) | `frozen` Batches (Goals) | Total Subagents | Exact Tool Calls | Isolation Violations | Missing Candidates |
|---|---:|---:|---:|---:|---:|---:|
| **Round 1 (Cold)** | `5` (`20`) | `5` (`20`) | `10` | `20` (`10 read_file`, `10 send_message`) | **`0`** | **`0`** |
| **Round 2 (Repair)** | `4` (`12`) | `4` (`13`) | `8` | `16` (`8 read_file`, `8 send_message`) | **`0`** | **`0`** |
| **Round 3 (Repair)** | `4` (`11`) | `3` (`8`) | `7` | `14` (`7 read_file`, `7 send_message`) | **`0`** | **`0`** |
| **Total** | **`13` (`43`)** | **`12` (`41`)** | **`25`** | **`50`** | **`0`** | **`0`** |

### 4.3 Aborted-Run & Fairness Disclosure
- **Aborted attempts:** `0` (`baseline = 0`, `frozen = 0`).
- **Discarded or re-rolled attempts:** `0`. Every single candidate emitted by all 25 subagents (`84` total) was evaluated once by stock Lean `v4.37.0` and retained verbatim in the JSONL logs and `docs/research/2026-12-31_engine1_benchmark40_raw_output.json`.
- **Verbatim repair & shared-task parity:** Verified mechanically inside `compare-arms` and `validate-receipt` (`ok = true`).

---

## 5. Mechanistic Analysis: What Helped, What Did Not, and Harness Observations

Even though the overall paired held-out difference (`5 - 1`, `p = 0.21875`) is **not** statistically significant at `alpha = 0.05`, inspecting the 20 goal trajectories reveals clear, reproducible mechanisms that match Stage A:

1. **Where 2-hop `compiled_search` clearly helped (custom `PhysProof.*` library dependencies):**
   - Four of `frozen`'s five exclusive solves (`f3_e03`, `f3_m07`, `f3_h05`, `f3_h08`) directly depended on custom `PhysProof` definitions and lemmas hidden behind imported modules (`satProb` / `satProb_le`, `DiscreteSymmetry` / `IsDiscreteEulerLagrange`, `threeLayerCount`, `trapezoidal_D1` / `trapezoidal_DEL_eq_...`).
   - On these four goals, `compiled_search` surfaced the exact public signatures without proof bodies, yielding solves in `1`–`2` rounds using `1,030`–`6,662` tokens (`15,265` combined), whereas `baseline` failed all four across `3` rounds while burning `87,681` combined tokens (`5.74x` more) and `104.8 s` of Lean wall time writing speculative `first | ... | ...` guessing blocks.
   - On the fifth exclusive solve (`f3_f06_no_finite_attractor_irrational`, frontier), `compiled_search` surfaced `Irrational` and `tendsto_pow_atTop_nhds_zero*` signatures and `frozen` converged on Round 3 (`16,719` tokens vs `baseline`'s unsolved `13,968` tokens).
2. **Where 2-hop `compiled_search` did not help or added friction (pure-Mathlib goals):**
   - **`f3_m08_bkt_rg_hyperbola_invariant` (the 1 `baseline`-only win):** Both arms missed Round 1 on unknown Mathlib MVT identifier names (`exists_deriv_eq_slope` / `monotoneOn_of_deriv_nonneg`). `baseline` recovered cleanly in Round 2 (`3,176` tokens), while `frozen` received 16 tangential `Mathlib.Analysis.Calculus.Deriv.Add` hits (`hasDerivAt_add_const_iff`, etc.), missed Round 2 on `exists_deriv_eq_slope`, and hit a `HasDerivAt` type mismatch in Round 3 (`6,286` tokens).
   - **Minor Cold-R1 friction on self-contained Mathlib goals (`f3_e04`, `f3_m10`, `f3_h09`):** `baseline` solved all three in Cold Round 1 (`852`–`1,804` tokens), whereas `frozen` padded each prompt with 16 Mathlib signatures, slipped on minor tactic details in Round 1, and recovered on all three in Round 2 (`3,694`–`5,029` tokens). That explains why `frozen`'s **median** per-goal token diff was `+864.0` even while its **total** token count dropped by `19.85%`.
   - **`f3_h03_landauer_pigeonhole_nat`:** Scanned `0` modules / `0` search hits (pure `Nat` statement); both arms solved Cold Round 1 with `[]` axioms (`945` vs `995` tokens).
3. **Why the 6 shared failures remained unsolved after 3 blind rounds:**
   - Five shared failures (`f3_m09`, `f3_h01`, `f3_f01`, `f3_f02`, `f3_f09`) involve deep multi-step algebraic/representation-theoretic or probability-MGF proofs (`MState.IsSeparable`, SU(2) Haar character orthogonality, Wigner 9j/6j recoupling, finite Hoeffding MGF) where 16 static signatures plus 2 blind compiler-error repairs are insufficient without interactive tactic-state inspection.
   - **Notable Harness Prefilter Observation on `f3_f03_triangle_free_graph_count`:** On Rounds 1 and 2 of `frozen`, the solver wrote Mathlib's standard `Finset.card` prefix notation `#bad` inside the proof body. The frozen static regex `_TOPLEVEL_EXTRA_CMD_RE` in `forge/prover_swarm.py` includes `#[a-z]{2,}` (intended to block Lean `#eval`/`#check`/`#print` commands), causing a false-positive `prefilter_failed:statement_pin_violation` before Lean ran. The harness was intentionally left untouched during Stage B to preserve exact pre-registration symmetry; in Round 3, `frozen` avoided `#bad`, cleared the prefilter, and failed inside Lean at `linarith` (`lean_rc_1`).

---

## 6. Draft Proposal for `proving.md` (For Claude on the Coordination Board — Not Applied)

Per Stage-B governance rules, **no skill file or `proving.md` was edited**. The Blind Referee drafts the following conservative, strictly evidence-bounded proposal for Claude to review on the coordination board:

> **Proposal for `proving.md` (ENGINE-1 Round 7 Stage-B Summary):**
> 1. **Do NOT claim a statistically significant win or inject `compiled_search_2hop_z0lessons` unconditionally on every goal.** On the 20 sealed held-out goals (`<= 3` rounds), the frozen engine solved `13/20` vs `9/20` baseline (`5 - 1`, exact two-sided McNemar `p = 0.21875 >= 0.05`, `INCONCLUSIVE_NO_SIGNIFICANT_GAIN`; cold R1 `7/20` vs `8/20`, `p = 1.000`). On pure-Mathlib goals, dumping 16 Mathlib signatures increased median per-goal prompt+completion tokens (`+864.0`) and coincided with minor Round-1 regressions (`f3_e04`, `f3_m10`, `f3_h09`, and unsolved `f3_m08`).
> 2. **Optional narrow guidance to consider adding to `proving.md` (strictly for `PhysProof.*`-import goals):** *When a target imports custom `PhysProof.*` modules, inspect the public `def`/`structure`/`theorem` signatures (and 1-hop RHS definitions) of those declared `PhysProof.*` imports before writing tactics — do not dump generic Mathlib signature lists into pure-Mathlib goals.* Across Stage A (`4 - 0`) and Stage B (`4` of `5` engine-only solves: `f3_e03`, `f3_m07`, `f3_h05`, `f3_h08`), custom `PhysProof.*` signature lookup consistently eliminated blind identifier-guessing loops (`65%–93%` lower token use on those goals and `-63.9%` Lean wall time overall), even though overall `n = 20` held-out significance was not reached.
> 3. **Keep `zero_axiom` anti-`propext` rules strictly gated to `zero_axiom` goals; reject general `standard` lesson blocks and `counterexample_first` boilerplate.** Stage A showed general `standard` lessons regressed (`10/18 -> 8/18`, `+28%` tokens) and `counterexample_first` regressed (`9/20`, `0 - 3` cold R1), while `zero_axiom` lessons lifted `0/2 -> 2/2`. Stage B contained `0/20` `zero_axiom` goals and therefore adds no out-of-sample evidence for `zero_axiom` lessons.
> 4. **Separate non-`proving.md` harness hygiene note (for future benchmark rounds):** Narrow `_TOPLEVEL_EXTRA_CMD_RE` in `forge/prover_swarm.py` so Mathlib `Finset.card` `#ident` notation inside tactic bodies does not false-positive against Lean `#command` directives, and stratify `zero_axiom` goals into both splits if a future larger held-out benchmark (`n >= 40`) is built for adequate McNemar power.

---

## 7. Exact Reproduction Commands

Executed from the root of `physproof-forge` against frozen Stage-A commit `b55d4672ac33f238d8f41419b0d6ad4bfdcd3b68`, with read-only hydrated `PhysProof` `.lake` workspace `<PHYSPROOF_ENV_DIR>` and external scratch directory `<STAGE_B_TMP>` (`export TMPDIR="<STAGE_B_TMP>"`):

```bash
# 0. Verify frozen config pins before opening held_out_test
python3 -m campaigns.engine1_benchmark40_eval_r7 show-frozen-config

# 1. Single-shot opening: verify all 20 held-out stubs in stock Lean v4.37.0
python3 -m campaigns.engine1_benchmark40_eval_r7 verify-stubs \
  --split held_out_test --sealed-eval-ack \
  --physproof-env-dir "<PHYSPROOF_ENV_DIR>" \
  --timeout-s 90 \
  --out-json "<STAGE_B_TMP>/heldout_stubs_verify.json"

# 2. Export Round-1 prompts for both arms
for ARM in baseline frozen; do
  python3 -m campaigns.engine1_benchmark40_eval_r7 export-prompts \
    --split held_out_test --sealed-eval-ack \
    --arm "$ARM" --round 1 \
    --physproof-src-dir "<PHYSPROOF_ENV_DIR>" \
    --out-json "<STAGE_B_TMP>/${ARM}/r1_prompts.json"
done

# 3. Rounds R = 1, 2, 3 (isolated blind-lean-solver subagents on Gemini Neon (XHigh),
#    transcript isolation audit verifying 0 violations, then stock Lean eval-round):
python3 -m campaigns.engine1_benchmark40_eval_r7 eval-round \
  --split held_out_test --sealed-eval-ack \
  --arm "<ARM>" --round "<R>" \
  --model "Gemini Neon (XHigh)" \
  --prompts-json "<STAGE_B_TMP>/<ARM>/r<R>_prompts.json" \
  --candidates-dir "<STAGE_B_TMP>/<ARM>/r<R>_candidates" \
  --out-jsonl "<STAGE_B_TMP>/<ARM>/attempts.jsonl" \
  --physproof-env-dir "<PHYSPROOF_ENV_DIR>" \
  --timeout-s 90

# (Between R=1->2 and R=2->3, export verbatim compiler_only_repair prompts via --prev-jsonl)

# 4. Paired statistical comparison and fail-closed receipt validation
python3 -m campaigns.engine1_benchmark40_eval_r7 compare-arms \
  --split held_out_test --sealed-eval-ack \
  --engine-arm frozen \
  --baseline-jsonl "<STAGE_B_TMP>/baseline/attempts.jsonl" \
  --engine-jsonl "<STAGE_B_TMP>/frozen/attempts.jsonl" \
  --max-rounds 3 \
  --token-budget-per-goal 120000 \
  --total-token-budget 1200000 \
  --out-json "<STAGE_B_TMP>/stage_b_comparison.json"

python3 -m campaigns.engine1_benchmark40_eval_r7 validate-receipt \
  --receipt-json docs/research/2026-12-31_engine1_benchmark40_raw_output.json
```
