# Round 8 TEACH Pre-Registered Plan: From-Scratch Lean 4 Premise Selection, Abstention Gating, and Manual Generation Progression

- **Job / Lane:** `TEACH` (`TEACH-1` through `TEACH-6`; plan authored in `TEACH-1`, revised after blind plan review by `teach-plan-critic` and Claude's 2027-01-01 15:35 PT plan review prior to any training run, hash lock, or exam opening)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-teach-3` (joined from `gemini/r8-teach-1` + `gemini/r8-teach-2`)
- **Date Pre-Registered:** `2027-01-01` (committed and pushed **before** any model trains or any sealed exam goal is opened)
- **Pinned `PhysProof` Snapshot Commit:** `1ab3fce0f79c294402562f657bef16579d23e6bf` (`2027-01-01T11:42:34-08:00`, unix timestamp `1798832554`)
- **Pinned `lake-manifest.json` SHA-256:** `de01a3a34c36d3d9f083bfb0d469223c3ad5c9575bc095d72bac31216c4c7126` (locking `TauCeti` at `5eceea9073037a033fd61c84f586d182422eb7f2` and `mathlib` at `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`)
- **Toolchain & Core Constraints:** Lean `v4.37.0` (`leanprover/lean4:v4.37.0`), Python `>= 3.10` zero-dependency stdlib core (`pyproject.toml` `[project].dependencies == []`; PyTorch training code belongs strictly in optional `[gpu]` extra and is lazy-imported only at training runtime).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every retrieval score, Recall@10 delta, confidence interval, solve count, and McNemar `p`-value produced by `TEACH` is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`, Class C off-kernel tool). Only the Lean `v4.37.0` kernel (and independent second kernels where applicable) proves theorems. Small premise-selection models are off-kernel retrieval tools, never proving models in `guards/model_policy.py` or any verification ledger.
- **Autonomous RSI Policy (`autonomous_rsi_default_enabled == false`):** Nothing trains, selects, or promotes itself automatically. Every generation transition (`G1 -> G2 -> G3`) requires manual inspection and manual launch by the round lead.
- **Compute Unit Approval:** Mischa explicitly approved using existing Tri-Ultra Google Colab compute units across Round 8 (`700 CU` stage estimate for `TEACH` across `Stage 1: 100 CU`, `Stage 2: 400 CU`, `Stage 3: 200 CU`). Purchasing additional units, Google Cloud spend, and any other paid services remain strictly excluded (`$0.00`).
- **Map & Claim Scope:** No statement in this job makes claims about the physical universe, and the count of proved steps on the PhysProof roadmap remains unchanged (`5` of `14`).

---

## 1. Research Question & Prior Grounding

### 1.1 Primary Question

> Can a small from-scratch premise-selection model (`<= 10M` weights, trained without downloaded weights or ready-made language models) learn which earlier theorems in `PhysProof`, `TauCeti`, and `Mathlib` (excluding `Mathlib.Tactic.*` and `Mathlib.Meta.*` tactic helpers) a proof needs, raise blind proving success on sealed goals under a fixed `Gemini Neon (XHigh)` budget (beating no-search, ungated two-step search, and identically gated two-step search), and gain further across manually promoted generations (`G1 -> G2 -> G3`) when trained on subsequent Lean-checked proofs?

### 1.2 Grounding in Opened Prior Work & Internal Baseline

1. **Retired `ENGINE-1` Round-7 Blind Test (`docs/research/2026-12-31_engine1_benchmark40_receipt.md` on `gemini/r7-engine-1`):**
   - On `20` held-out `benchmark40` goals (`<= 3` rounds, `Gemini Neon (XHigh)`), 2-hop `compiled_search` solved `13/20` (`65.0%`) vs `9/20` (`45.0%`) baseline (`5 - 1` discordant pairs, exact two-sided McNemar `p = 0.21875 >= 0.05` -> `INCONCLUSIVE_NO_SIGNIFICANT_GAIN`).
   - Four of the five engine-only wins relied on custom `PhysProof` definitions, while on plain-Mathlib goals extra search context increased median per-goal prompt tokens (`+864.0` tokens) and slightly trailed on cold Round 1 (`7/20` vs `8/20`, `p = 1.000`).
   - **Permanent retirement rule:** Both halves (`practice` and `held_out_test`) of `forge/benchmark40_manifest.json` (`ENGINE-1`) have been opened and are **permanently retired**. Zero goals from `benchmark40` may appear in Round 8 practice or exam sets.
2. **Miao, Wang, Dong, Wu, Wen (2026-12-04), *Directed Multi-Relational GCNs for Premise Selection in Lean* (`arXiv:2612.07376`, abstract read):**
   - Introduces R-DGCN over Lean expression graphs with typed constructor-field edges, paired reverse edges exposing subterms to surrounding context, relation-specific graph convolutions with mean + attention pooling into shared query-theorem embeddings, and precomputed theorem embeddings with directed collapse-match reranking.
3. **Ji (2026-05-14), *CSLibPremiseBench: Structure-Guided Premise Retrieval and Label Robustness for Lean 4 Computer-Science Theorems* (`arXiv:2605.14549`, abstract read):**
   - Finds that lexical BM25 plus symbol/name overlap is a strong baseline on specialized Lean 4 repositories, and distinguishes source-visible reference proxies from elaborated Lean environment dependency traces. This motivates both our kernel-term `.olean` extraction and including BM25 + name matching as primary competitors.
4. **Gao, Sun, Jiang, Wang, Xu, Wu, Dai, Dong (2026-05-13), *LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving* (`arXiv:2605.13137`, abstract read):**
   - Reports in a controlled fixed-prover evaluation that stronger premise retrieval raised proof success (`20%` vs `16%` next-best and `4%` without retrieval), motivating our requirement that downstream proving (`T2`) — not offline retrieval (`T1`) alone — decides adoption.

---

## 2. Snapshot Cut, Provenance, Extraction Protocol & Pre-Registered Filters (`TEACH-1`)

Implementation: [`campaigns/r8_teach_extract.py`](../../campaigns/r8_teach_extract.py) (zero third-party dependencies).

### 2.1 Fixed Snapshot, `.olean` Provenance & Unified Module Allowlist (`C4`, `C6`)

- **Snapshot commit:** `PhysProof` commit **`1ab3fce0f79c294402562f657bef16579d23e6bf`** (`2027-01-01T11:42:34-08:00`, unix `1798832554`).
- **Mandatory `.olean` provenance gate (`verify_olean_provenance`, required by default for canonical `extract`/`package` unless explicit `--allow-unverified-smoke` is set):** Before dataset packaging or any training run, `verify_olean_provenance` fails closed unless:
  1. `PhysProof` checkout `HEAD` matches `1ab3fce0f79c294402562f657bef16579d23e6bf`,
  2. `lake-manifest.json` matches pinned SHA-256 `de01a3a34c36d3d9f083bfb0d469223c3ad5c9575bc095d72bac31216c4c7126` (locking `TauCeti` `5eceea9073037a033fd61c84f586d182422eb7f2` and `mathlib` `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`), and whenever `.git` is present inside `base-lake/packages/{TauCeti,mathlib}`, its `HEAD` equals the pinned manifest revision,
  3. Every allowed `PhysProof.*.olean` under `base-lake/build/lib/lean/PhysProof` has a matching `.lean` source file at `1ab3fce0f79c294402562f657bef16579d23e6bf` (`orphan_olean_count == 0`, rejecting post-snapshot `.olean` caches), and
  4. `.olean` mtime bounds and any stale-vs-source modules are recorded in `dataset_metadata.json`.
- **Hard temporal boundary:** Training for `G1` uses **strictly nothing newer** than `1ab3fce0f79c294402562f657bef16579d23e6bf` (enforced fail-closed by `validate_snapshot_commit`).
- **Unified candidate & module allowlist (identical across `TEACH-1`, `TEACH-2`, `TEACH-3`, `TEACH-5`):**
  - **`PhysProof.Validation`, `PhysProof.Validation.*`, `Mathlib.Tactic`, `Mathlib.Tactic.*`, `Mathlib.Meta`, and `Mathlib.Meta.*` are excluded everywhere** (enforced fail-closed by `assert_module_allowed` and `FORBIDDEN_MODULE_PREFIXES`).
  - **`PhysProof.ThirdParty.*` is included everywhere** alongside all non-Validation `PhysProof.*`, `TauCeti.*`, and non-Tactic/non-Meta `Mathlib.*` modules.
- **Module-by-module `.exported` memory safety:** Every extraction invocation loads one module's `.olean` / `.olean.server` / `.olean.private` parts (`readModuleDataParts`), imports dependencies strictly at `OLeanLevel.exported` (`importModulesCore mod.imports (globalLevel := .exported)`), and runs inside a fail-closed cgroup cap (`systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`, validated by `validate_memory_scoped_command`, which strips shell `# ...` comments before token parsing). Prebuilt `.olean` caches (`~/.cache/physproof-r6/base-lake`, `~/.cache/physproof-r5/base-lake`) are strictly read-only.
- **Local storage & `<= 8 MiB` chunked transfer:** Extracted JSONL datasets stay strictly local under `~/.cache/physproof-r8/teach-data/` (never committed to git). `chunk_file` splits `theorems.jsonl`, `defs.jsonl`, and `have_steps.jsonl` into pieces strictly `<= 8,388,608` bytes (`8 MiB`) with per-chunk SHA-256 manifests (`chunks_manifest.json`) checked fail-closed on reassembly (`verify_and_reassemble_chunks`).

### 2.2 Baseline-Parity Theorem, Definition & `have`-Step Schemas (`C4`, `M1`)

1. **Theorem statements (`theorems.jsonl` across `PhysProof`, `TauCeti`, `Mathlib`):**
   - Extracts every non-auto-generated, non-instance, `sorryAx`-free `thmInfo` (and non-instance `Prop`-typed `defnInfo`).
   - **Binder-telescope safety (`M1`):** `isPropType` uses a dedicated binder budget (`binderFuel = 256`) independent of definition-unfolding fuel (`unfoldFuel = 12`) so declarations and `have` steps with `>= 10` binders are never silently dropped.
   - **`sorryAx` exclusion (`M1`):** Any declaration whose proof references `sorryAx` directly or via a looked-through auto-generated helper is excluded and counted in `skipped_sorry_theorems` (enforced fail-closed in Python by `assert_no_sorry_ax`).
   - **Typeclass `instance` exclusion (`M1`, `V2-M1`):** Registered Lean typeclass instances (scanned directly from `Lean.Meta.instanceExtension` inside `.olean` `moduleData.entries`) are excluded from theorem queries and premise targets (`is_instance: false` recorded; skipped count logged in `skipped_instances`). For `.thmInfo`, **only** membership in `instanceNames` excludes a theorem (preserving real physics theorems such as `instanton_*`, `instability_*`, and theorems concluding `Finite`/`Nontrivial`/`IsProbabilityMeasure`); for `.defnInfo`, camelCase `inst<Upper>...` serves as an auxiliary fallback without touching lowercase `instanton`/`instability`.
   - **Baseline-parity & causal-order fields on every theorem record (`C4`, `V2-C1`):**
     - `decl_index`: 0-based source declaration order within the module (derived from `Lean.declRangeExt` `(line, column)` inside `.olean` `moduleData.entries`, with prefix-range and deterministic fallback order, preserved on every theorem and def record so `T1` enforces exact same-module causal exclusion even after canonical sorting),
     - `statement`: compact deterministic pretty-printed Lean type signature (up to `1,500` chars),
     - `constants`: sorted deduplicated list of ALL constant names appearing in `type_graph` (never truncated),
     - `module_imports`: sorted direct module imports of the declaring module,
     - `type_graph`: deterministic preorder DAG (closed subterms hash-consed; open subterms with loose `bvar`s never merged across branches; max `1,024` nodes/graph with explicit `"truncated"` flag; node kinds `const`, `app`, `lam`, `forallE`, `letE`, `bvar`, `sort`, `lit`, `proj` [+ defensive `fvar`, `mvar`, `truncated`]; 10 typed directed edges `app_fn`, `app_arg`, `forall_dom`, `forall_body`, `lam_dom`, `lam_body`, `let_type`, `let_val`, `let_body`, `proj_struct`).
2. **Definition & type signatures (`defs.jsonl` — `C4`, `V2-C1` parity):**
   - Exports all non-auto-generated, non-instance non-`Prop` definitions (`def`, `abbrev`, `structure`, `inductive`, `class`, `opaque`) with `name`, `decl_index`, `kind`, `module`, `library`, `statement`, `constants` (in signature), `rhs_constants` (in definition body / constructors), and `module_imports`, giving `BM25Finder`, `NameMatchFinder`, and `TwoStepSearchFinder` 100% parity with neural models.
3. **Intermediate `have` steps (`have_steps.jsonl`):**
   - Extracted directly from kernel proof terms in `.olean` / `.olean.private` (`letE`, beta-redex `app (lam ...)`, and `letFun` bindings whose domain is a `Prop` and whose body is a proof term), yielding `(statement, constants, local_hyps_exprs, have_goal_type_expr, used_theorems_in_have_proof)` for `PhysProof` modules AND for the pre-reserved held-out `Mathlib` reservoir (`--extract-haves-all` / `extract_haves_modules`) so `G3_ctrl` matches `G3` on `have` steps.

### 2.3 Auto-Generated Lemma Look-Through Rule (Fail-Closed)

Lean compiler-generated and module-private auxiliary constants are expanded recursively through their proof/definition bodies (`modConstants` + imported `env`, cycle-checked, bounded to `4,096` steps) and are **never emitted as target answers** (enforced in both Lean and Python's `assert_no_autogen_leakage`).

A constant is classified as auto-generated (`is_auto_generated_constant`) iff any dot-separated `Name` component satisfies:
- **Exact auxiliary components:** `recOn`, `casesOn`, `brecOn`, `binductionOn`, `below`, `ibelow`, `noConfusion`, `noConfusionType`, `injEq` (covering `.mk.injEq`), `inj`, `sizeOf_spec`, `ctorIdx`, `splitter`, `fun_cases`, `congr_simp`, `induct`, `induct_unfolding`, `mutual_induct`, `aux`, `_private`.
- **Auxiliary prefixes:** `_proof_`, `_private`, `_hyg`, `_aux`, `_sunfold`, `_unary`, `_mutual`, `_cstage`, `_boxed`, `_rarg`, `_lambda_`, `_closed_`, `_unsafe_rec`, `_simp_`, `_elided`, `_match_`.
- **Indexed auxiliary patterns:** `^eq_(?:\d+|def|unfold)$`, `^match_\d+$`, `^aux_?\d+$`.

Component-level matching intentionally preserves real mathematical declarations whose identifiers contain substrings such as `eq_` or `aux` (e.g., `Nat.eq_zero_of_le_zero`, `casimirLamoreauxTest_consistent`).

### 2.4 Unified Multi-Library Ubiquitous-Lemma & `Mathlib.Tactic`/`Mathlib.Meta` Filter (`C4`, `C6`, Claude 15:35 PT Review #1)

Computed **once** over the unified multi-library snapshot (`PhysProof + TauCeti + Mathlib`, excluding `PhysProof.Validation.*`, `Mathlib.Tactic.*`, and `Mathlib.Meta.*`), written to `ubiquitous_filter.json`, and locked by `UBIQUITOUS_FILTER_SHA256` (plus `TACTIC_META_CONSTANTS_SHA256`) across every baseline, neural model, `T1` evaluation, and `T3` evaluation:
1. **Static core primitive list (`29` constants):**
   `{Eq, Eq.refl, Eq.symm, Eq.trans, Eq.mp, Eq.mpr, Eq.ndrec, Eq.rec, congrArg, congrFun, congr, propext, Classical.choice, Quot.sound, id, Function.comp, And, Or, Not, Iff, Exists, True, False, True.intro, False.elim, rfl, of_eq_true, eq_true, id_eq}`.
2. **Corpus document-frequency cutoff:** Any constant appearing in strictly **`> 5%`** (`doc_freq / total_theorems > 0.05`) of all theorems in the unified snapshot.
3. **`Mathlib.Tactic.*` & `Mathlib.Meta.*` exclusion in BOTH training AND scoring (while preserving the old unfiltered count):**
   - Independent sampling on `35` `PhysProof` files (`751` theorems) showed ~`49%` of raw premise targets were tactic-inserted helpers (such as `Mathlib.Tactic.Ring.Common.mul_pf_left`), letting a fixed 10-helper list gain `+4.7` pp Recall@10.
   - Every query/candidate theorem whose own `module` is `Mathlib.Tactic`, `Mathlib.Tactic.*`, `Mathlib.Meta`, or `Mathlib.Meta.*` is excluded everywhere.
   - Every constant whose defining module starts with `Mathlib.Tactic` or `Mathlib.Meta` is collected into a deterministic `tactic_meta_constants` set via `build_tactic_meta_constant_set` — combining the extracted `theorems.jsonl`+`defs.jsonl` `name -> module` map, a fast `< 30 s` `.olean` header scan (`r8_teach_extract.py dump-tactic-meta-constants` / `--dump-tactic-meta-constants` via `readModuleDataParts`, catching tactic helpers defined in `Mathlib.Tactic.*` even under `Nat.*` or `Ring.*` namespaces without re-extracting already extracted modules), and prefix fallback (`Mathlib.Tactic.*` / `Mathlib.Meta.*`) — and locked (`tactic_meta_constants`, count, and `tactic_meta_constants_sha256`) inside `ubiquitous_filter.json`.
   - `tactic_meta_constants` are stripped from BOTH `used_theorems` training targets (`assert_no_tactic_meta_leakage`) AND `T1`/`T3` scoring gold sets (`evaluate_finder`), while preserving `used_theorems_with_tactic_helpers` on theorem records and ALWAYS ALSO reporting the old unfiltered-for-tactic-helpers counts and Recall@10 (`legacy_unfiltered_*`) alongside the primary filtered score.

---

## 3. Competitors, From-Scratch Models, Splits, Hard Negatives & Controls (`TEACH-2`, `TEACH-3`)

### 3.1 Six Simple Competitors & Unified `T1` Evaluation Policy (`C4`, `M4`, Claude 15:35 PT Review #2, #3, #6)

Every learned model is benchmarked directly against **all six** simple baselines (`ALL_BASELINE_NAMES`) using the identical `theorems.jsonl` + `defs.jsonl` + `ubiquitous_filter.json` index (with `Mathlib.Tactic.*` / `Mathlib.Meta.*` excluded):
1. **BM25** (`bm25`): lexical search over `statement` and `constants`,
2. **Name matching** (`name_match`): exact and segmented identifier/namespace overlap,
3. **BM25 + Name matching** (`hybrid_bm25_name`): calibrated lexical + identifier hybrid,
4. **Present two-step search** (`two_step_search`): 2-hop definition/dependency expansion using `defs.jsonl` `rhs_constants` and `module_imports`,
5. **Most-used theorems prior** (`most_used`): global unified-snapshot document-frequency ranking,
6. **Same-file top-10 prior** (`same_file_top10`, `SameFileTop10Finder`): ranks candidate premises by how frequently they are used by **strictly earlier theorems of the SAME Lean file** (`other.module == query.source_module` and `other.decl_index < query.decl_index`, using causal `decl_index` ordering from `Lean.declRangeExt`, deterministic tie-break by global count then alphabetical name; strictly zero future-theorem leakage). At exam time (`T2`), uses strictly earlier theorems of the same file ONLY (returning empty / 0-score gracefully on standalone goal files with no earlier theorems).

- **Pre-registered `T1` closing cutoff & minimum file count (`>= 25` distinct scorable files):**
  - "Theorems newer than the snapshot (`1ab3fce0f79c294402562f657bef16579d23e6bf`)" is fixed deterministically (`select_t1_cutoff_commit`) as: all `sorryAx`-free, non-empty-gold (after ubiquitous + `Mathlib.Tactic*`/`Mathlib.Meta*` filtering), non-`PhysProof.Validation.*`, non-`Mathlib.Tactic.*`/`Mathlib.Meta.*`, training-`type_graph`-deduplicated theorems on `PhysProof` `main` strictly after `1ab3fce0f79c294402562f657bef16579d23e6bf` up to and including the **first `main` commit reaching `>= 25` distinct non-Validation `PhysProof` files that each retain `>= 1` scorable theorem after ALL filters OR `2027-01-04T00:00:00Z`**, whichever comes first (raw touched files with 0 scorable theorems after filtering NEVER count toward the 25-file closing threshold).
  - If fewer than **`25`** distinct non-Validation `PhysProof` files with `>= 1` scorable theorem exist at the cutoff, `T1` MUST fail closed and output `status = "not_tested_insufficient_files"` (never passing on ~10 files and never closing early on unscorable touched files).
- **`T1` `type_graph` deduplication against training (`deduplicate_t1_against_train` / `assert_t1_type_graph_dedup`):** Drop any `T1` theorem whose normalized `type_graph` SHA-256 hash already appeared in the training dataset (identical to the `T3` dedup firewall).
- **Unified causal exclusion on `T1`:** When scoring any post-snapshot theorem `t`, exclude `t` itself, any theorem declared at or after `t` in the same module (`decl_index >= t.decl_index`), any `PhysProof.Validation.*` / `Mathlib.Tactic.*` / `Mathlib.Meta.*` premise, and any declaration outside `t`'s transitive import cone.
- **Empty-gold, `sorryAx`, and dual filtered/unfiltered accounting on `T1`:** Exclude post-snapshot theorems with `gold == []` (after tactic/meta filtering) or `sorryAx` contamination from primary `T1` Recall@10, report the exact excluded counts, and ALWAYS ALSO report the old unfiltered-for-tactic-helpers premise count and Recall@10 (`legacy_unfiltered_*`).
- **Module-clustered uncertainty & fail-closed gate (`M4`, Review #6):** Report **both** theorem-level paired bootstrap 95% CIs **and** module-clustered paired bootstrap 95% CIs (`10,000` resamples) on `(Neural - Baseline)` for **every one** of the `6` simple baselines. `evaluate_t1_t2_t3_gates` fails closed (`meets_t1_gate == False`) whenever any of the `6` required baselines is missing, `t1_modules` is missing or has `< 25` distinct files, `t1_type_graph_dedup_verified` is not `True`, or `tactic_meta_filtered` is not `True`.

### 3.2 From-Scratch Neural Models & Mechanical Guards (`TEACH-3`, `M3`, `M5`)

- **Module-grouped `train`/`val` splits (`M3`):** Internal `train`/`val` partitioning MUST group by full Lean module and pass fail-closed `assert_disjoint_modules(train_records, val_records)` across both theorems and `have` steps so sibling lemmas and intermediate `have` steps never cross `train`/`val`.
- **Strict from-scratch & mechanical checkpoint guard (`M5`):** Every neural model is initialized from random weights (`<= 10,000,000` trainable weights) with zero downloaded weights and zero ready-made LLMs (compliant with `guards/model_policy.py`; small retrievers are strictly off-kernel search tools, never proving models). Every saved checkpoint must pass a mechanical guard verifying:
  - `param_count <= 10_000_000`,
  - `pretrained == False`,
  - exact `VOCAB_SHA256` built strictly from the pinned snapshot training split, and
  - static AST ban on `from_pretrained`, HuggingFace hub downloads, or external weight URLs in `TEACH-3` code.
- **Required architectural diversity (at least two distinct designs, `<= 10M` weights each):**
  1. **Typed-Edge Lean `Expr` GNN:** Directed multi-relational graph neural network over the 10 typed constructor-field edges of §2.2 plus paired reverse edges (inspired by R-DGCN in `arXiv:2612.07376`), combining relation-specific message passing with mean + attention pooling into shared query-theorem embeddings.
  2. **Small From-Scratch Transformer:** Encoder over linearized preorder `Expr` AST / token sequences with a snapshot-only vocabulary (`<= 10M` weights).
- **Hard negative sampling:** Every batch pairs random in-batch negatives with hard negatives drawn from the **same module** and from **theorems with similar names**.
- **Low-DoF Abstention Gate (`C3`, `n = 40` practice split):**
  - Calibrate **`<= 2` scalar parameters** (score threshold and/or margin threshold) on the `40` practice goals — **no high-DoF grid search** (explicitly rejecting 4,096-combo sweeps that overfit `n = 40`).
  - Explicitly recognizes custom definitions in **both `PhysProof` and `TauCeti`** namespaces alongside `Mathlib`.
  - The identical low-DoF abstention gate architecture is also calibrated on the same `40` practice goals for `TwoStepSearch + AbstentionGate` (creating the mandatory `C3` control arm in `T2`).
- **Atomic checkpoint & metadata writes (Review #7):** Every `torch.save` checkpoint and every JSON/JSONL metadata write in `campaigns/r8_teach_models.py` writes to a sibling `.tmp` file, calls `fsync`, and atomically `os.replace(tmp, path)` so `colab_gpu.py`'s `cp -al` snapshots never capture a half-written checkpoint or metadata file.
- **Pre-registered training seeds:** `3` fixed seeds (`20270101`, `20270102`, `20270103`); all failed or cut-off runs are reported alongside completed runs.

### 3.3 Mandatory Scientific Controls (`C2`, `M2`)

1. **Matched From-Scratch All-Names-Hidden Ablation (`M2`, `V2-M2`):**
   - Build a globally consistent, randomly shuffled bijective anonymization map (`build_global_anonymization_map` + `anonymize_expr_graph`, shared 1:1 between `TEACH-1` and `TEACH-2`) across the snapshot corpus that preserves pure logical connectives (`DEFAULT_PRIMITIVE_CONSTANTS = {Eq, Iff, And, Or, Not, True, False, Exists, HEq}`) while hiding **all** domain constants (`Nat`, `Int`, `Real`, `List`, ...), `proj.type_name`, `fvar.name`, `lit.value` (nat & string), binder names, module paths, and subword tokens — mapping domain constants to 1-based 6-digit `C_000001..` (`C_UNK` for unseen) and literals to 1-based 6-digit `L_000001..` (`L_UNK` for unseen).
   - **Train a matched from-scratch anonymized model** on this globally anonymized corpus with identical architecture, hyperparameters, and seeds — never merely evaluate a real-name model on unseen `C_xxxxxx` tokens!
   - **Pre-registered diagnostic:** Compare the matched anonymized-from-scratch model against chance and against the real-name model. If the anonymized-from-scratch model collapses to chance, report honestly that the finder relied on surface names rather than mathematical structure.
2. **Pre-Reserved Held-Out `Mathlib` Reservoir & Matched `G2_ctrl` / `G3_ctrl` Control (`C2`):**
   - **Before `G1` trains**, reserve and hash-lock a held-out `Mathlib` module reservoir (`MATHLIB_RESERVOIR_SHA256`, strictly excluded from `G1` training, with `have` steps extracted via `--extract-haves-all` / `extract_haves_modules`).
   - When constructing `G2` and `G3`, `G2_ctrl` and `G3_ctrl` MUST match `G2` and `G3` identically on:
     1. Exact count of added theorems (`N_thm`) AND exact count of added `have` steps (`N_have`),
     2. Identical hard-negative mining procedure and hard-negative ratio from the prior generation's retrieval mistakes,
     3. Identical initialization (both initialized from the exact same `G1` checkpoint — or both trained from scratch with identical recipe, locked in the pre-`G2` manifest),
     4. Identical total optimizer steps, LR schedule, batch size, and all `3` seeds (`20270101`, `20270102`, `20270103`).

---

## 4. Sealed 160-Goal Benchmark, Pre-Eval Freeze, Blind Exam & Manual Generations (`TEACH-4`, `TEACH-5`, `TEACH-6`)

### 4.1 Sealed 160 Goals (`TEACH-4`), Training vs Exam Allocation & `T3` Floor (`C1`, Review #4)

- **Size & split:** **160** goals not present in any library, authored across 4 workers:
  - **40 practice goals** (used for low-DoF abstention calibration and Stage-1 verification),
  - **120 sealed exam goals**: **80 `PhysProof`** goals (requiring `PhysProof` definitions, authored freshly as standalone unseen lemmas) + **40 `Mathlib`-only** goals.
- **Strict training-vs-exam allocation (Review #4):**
  - **`ORDER-5`, `AREA-5` (already proved on public branch since 2027-01-01 15:21 PT -> zero exam goals!), and `AREA-6` (plus any other Round 8 Lean lanes) donate ZERO exam goals** and go strictly to `G2`/`G3` training (alongside Lean-verified proofs harvested from non-exam proving runs disjoint from `exam_120` and `T3_eval`).
- **Disjointness & quality gates:**
  - Practice and exam goals come from **disjoint modules**; zero overlap with retired `ENGINE-1` `benchmark40` and zero overlap with `ORDER-5`, `AREA-5`, `AREA-6`, or any other Round 8 Lean lane.
  - Every goal compiles cleanly under Lean `v4.37.0` with `sorry`, has been checked against counterexamples, and has been proved once by an author worker who takes no further part in training or evaluation.
  - Both `PRACTICE_40_GOALS_SHA256` and `SEALED_EXAM_120_GOALS_SHA256` are committed and pushed **before** `G1` trains; the exam file stays sealed under `round8/exam/` until `TEACH-5` opens it once.
- **`T3` evaluation set, contamination firewall & minimum added-theorem floor (`C1`, Review #4):**
  - The **`T3` evaluation set** is explicitly hash-locked before `G1` trains (`T3_EVAL_GOALS_SHA256`): it consists of pre-`G1` sealed goals strictly disjoint from every `G2`/`G3` training source (including `ORDER-5`, `AREA-5`, `AREA-6`, and non-exam proving runs).
  - Every candidate `G2`/`G3` training addition (theorems, `have` steps, and mined hard negatives) MUST pass fail-closed `assert_disjoint_from_t3_eval(extra_records, t3_eval_manifest)` blocking any overlap on `goal_names`, `modules`, `donating_lanes`, or normalized `type_graph` SHA-256 hashes.
  - **Fail-closed minimum added-theorem floor (`check_t3_added_theorem_floor` / `check_t3_generation_floor`):** `T3` requires at least **`50`** newly proved theorems in `G2` and **`>= 100`** cumulative newly proved theorems by `G3` (disjoint from `T3_eval` and `exam_120` by module, name, and normalized `type_graph` hash). If fewer than `100` cumulative new theorems are available, `T3` MUST output `"not_tested_insufficient_new_theorems"` and skip `G2`/`G3`/`G3_ctrl` GPU training!
- **Statistical power context (`n = 120`, exact two-sided McNemar):**
  - At `25%` wins vs `5%` losses: `98%` power; at `20%` vs `8%`: `65%`; at `15%` vs `8%`: `29%`. Non-significance (`p >= 0.05`) is reported honestly as undecided at `n = 120`.

### 4.2 Mandatory Pre-Evaluation Freeze Manifest (`C5`)

Before scoring final `T1` or opening `round8/exam/` for `TEACH-5`, the lead MUST commit and push `docs/research/2027-01-01_r8_teach_freeze_manifest.json` locking:
- `PRIMARY_MODEL_ARCH` (single selected architecture: GNN or Transformer — no post-hoc cherry-picking across architectures or seeds!),
- `PRIMARY_SEED_OR_ENSEMBLE` (single locked seed or pre-registered 3-seed ensemble rule),
- `PRIMARY_CHECKPOINT_SHA256`,
- `ABSTENTION_THRESHOLDS_SHA256` (covering both `Neural + Gate` and `TwoStepSearch + Gate`),
- `VOCAB_SHA256`, and
- `UBIQUITOUS_FILTER_SHA256`.

### 4.3 Blind Proving Exam (`TEACH-5`) & Execution Hygiene (`C3`, `C7`, Review #5)

- **Pre-exam harness prerequisite (`#s` filter fix):** Before `TEACH-5` starts, fix the static prefilter in `forge/prover_swarm.py` (`_TOPLEVEL_EXTRA_CMD_RE`) that falsely rejects Mathlib's `Finset` cardinality notation `#s` (fixed and mutation-tested).
- **Four interleaved paired arms (all sharing the identical patched `physproof-forge` commit, retrieval cutoff `k`, proof-stripped snippet format, and prompt token cap):**
  1. `no_search` (Review #5 zero-retrieval control): prover with ZERO premise search / empty retrieval packet,
  2. `two_step_ungated`: present two-step search (`TwoStepSearchFinder`, ungated),
  3. `two_step_gated` (`C3` control): present two-step search + identically practice-calibrated low-DoF `AbstentionGate`,
  4. `neural_gated` (treatment): frozen primary learned finder + practice-calibrated low-DoF `AbstentionGate`.
- **Execution hygiene (`C7`):**
  - **Interleaved randomized per-goal arm ordering:** For each goal `g`, run all 4 paired arms back-to-back in a pre-registered randomized order (seeded by `20270101`) to remove time-of-day and backend-drift confounders.
  - **Bounded infrastructure retry + worst-case sensitivity:** Allow up to `2` retries strictly for transient infrastructure failures (network/5xx/rate-limit, logged transparently). If any infrastructure failure remains unresolved, publish both the primary score and a **worst-case sensitivity analysis** counting every unresolved infrastructure failure against `neural_gated`.
  - **Prover model & isolation:** `Gemini Neon (XHigh)` (`run_scope="standard"`, validated by `guards/model_policy.py` and logged on every attempt of every arm), `<= 3` rounds per goal, fresh isolated solver workers seeing only one goal file and their arm's retrieval packet.
  - **Kernel check:** Stock Lean `v4.37.0` typechecking with statement-header SHA-256 pinning and clean `#print axioms` (`{propext, Classical.choice, Quot.sound}` or `{}` for `zero_axiom`).

### 4.4 Manual Generation Promotion (`TEACH-6`)

`autonomous_rsi_default_enabled == false` is strictly enforced throughout:
1. **`G1`:** Trained strictly on the pinned snapshot (`1ab3fce0f79c294402562f657bef16579d23e6bf`, excluding the pre-reserved `Mathlib` reservoir and `Mathlib.Tactic*`/`Mathlib.Meta*`). Lead evaluates `G1` and manually decides whether to launch `G2`.
2. **`G2` / `G2_ctrl` (manual lead launch, `>= 50` added-theorem floor):** Requires at least `50` newly proved theorems (from `ORDER-5`/`AREA-5`/`AREA-6` and non-exam proving runs passing `assert_disjoint_from_t3_eval`) and at least `100` cumulative new theorems projected/available by `G3` (otherwise `T3` outputs `"not_tested_insufficient_new_theorems"` and skips `G2`/`G3`/`G3_ctrl` GPU training). `G2` adds those Lean-checked proofs + mined hard negatives from `G1`; `G2_ctrl` adds the exact matched count of theorems and `have` steps from the pre-reserved `Mathlib` reservoir under identical optimization budget. Lead inspects before launching `G3`.
3. **`G3` / `G3_ctrl` (manual lead launch, `>= 100` cumulative added-theorem floor):** Same matched manual protocol on cumulative `>= 100` newly proved theorems vs the pre-reserved `Mathlib` reservoir. Lead evaluates `T3` on the pre-`G1` sealed `T3` eval set against the **identical frozen pre-`G1` candidate index** (with `Mathlib.Tactic*`/`Mathlib.Meta*` excluded and old unfiltered counts also reported).

---

## 5. Pre-Registered Pass Marks (`T1`, `T2`, `T3` — Verbatim + Critic & 15:35 PT Closures)

All three marks are fixed before training begins. Any later modification must keep the original mark visible with timestamp and reason.

| Mark | Pre-Registered Pass Criterion (Counts as **YES** iff all clauses hold) |
| :--- | :--- |
| **`T1` finding** | On all `sorryAx`-free, non-empty-gold, non-`PhysProof.Validation.*`, `type_graph`-deduplicated `PhysProof` theorems on `main` strictly after `1ab3fce0f79c294402562f657bef16579d23e6bf` up to and including the first `main` commit reaching `>= 25` distinct non-Validation `PhysProof` files that each retain `>= 1` scorable theorem after all filters (excluding `PhysProof.Validation.*`, `Mathlib.Tactic.*`/`Mathlib.Meta.*`, `sorryAx`, empty gold after ubiquitous + tactic/meta filtering, and training `type_graph` duplicates) OR `2027-01-04T00:00:00Z` whichever comes first (with `Mathlib.Tactic.*`/`Mathlib.Meta.*` premises excluded and old unfiltered counts also reported; failing closed as `status = "not_tested_insufficient_files"` if `< 25` distinct scorable files exist at cutoff), the frozen primary model's Recall@10 is **`>= +5` percentage points** above **every one** of the **`6`** simple search competitors (`BM25`, `NameMatch`, `BM25+Name`, `TwoStepSearch`, `MostUsed`, `SameFileTop10`), **and** both theorem-level and module-clustered paired 95% confidence intervals lie strictly **`> 0`**. |
| **`T2` proving** | On the **120 sealed exam goals** (`Gemini Neon (XHigh)`, `<= 3` rounds per goal, `#s` filter bug fixed, 4 interleaved back-to-back arms), `neural_gated` beats **ALL THREE** control arms — **`no_search`**, **`two_step_ungated`**, **AND** the identically practice-calibrated **`two_step_gated`** control — with exact two-sided paired McNemar **`p < 0.05`** on **all three** comparisons, **and** achieves **strictly positive net wins (`> 0`)** on the **`80 PhysProof`** stratum **and** **non-negative net wins (`>= 0`)** on the **`40 Mathlib`** stratum (both strata reported separately). If `neural_gated` beats `two_step_*` without beating `no_search` at `p < 0.05`, the pre-registered verdict is **`BEATS_OLD_SEARCH_NOT_NO_SEARCH`** (not `T2` YES); if it beats `no_search` and `two_step_ungated` at `p < 0.05` without beating `two_step_gated` at `p < 0.05`, the verdict is **`ABSTENTION_GATE_ONLY_GAIN`** (not `T2` YES). |
| **`T3` learning from itself** | Requires **`>= 50`** newly proved theorems in `G2` and **`>= 100`** cumulative newly proved theorems by `G3` (from `ORDER-5`/`AREA-5`/`AREA-6` and non-exam proving runs, strictly disjoint from `T3_eval` and `exam_120` by module/name/`type_graph`; otherwise outputs `"not_tested_insufficient_new_theorems"` and skips `G2`/`G3`/`G3_ctrl` GPU training). On the pre-`G1` sealed, contamination-checked `T3` eval set scored against the **identical frozen pre-`G1` candidate index** (`Mathlib.Tactic.*`/`Mathlib.Meta.*` excluded), **`G3` Recall@10 is `>= +3` percentage points above `G1`** with paired 95% CI strictly **`> 0`**, **and** **`G3` beats the matched `Mathlib`-reservoir control `G3_ctrl`** with paired 95% CI on `(G3 - G3_ctrl)` strictly **`> 0`** (optional secondary `T2`-protocol proving solve rate on the same set reported alongside). |

### Decision & Reporting Rules

- **`T2` decides engine adoption.** If `T1` is YES and `T2` is NO, the required conclusion is: *"It finds the theorems better, and we cannot show that it proves more."* If `neural_gated` beats `two_step_*` without beating `no_search` at `p < 0.05`, the required classification is **`BEATS_OLD_SEARCH_NOT_NO_SEARCH`** (NOT `T2` YES). If `neural_gated` beats `no_search` and `two_step_ungated` at `p < 0.05` without beating `two_step_gated` at `p < 0.05`, the required classification is **`ABSTENTION_GATE_ONLY_GAIN`** (attributing the gain to the abstention gate rather than learned premise retrieval, NOT `T2` YES).
- Never claim the system "improves itself" unless **`T3` is YES**.
- A clear NO (or fail-closed `"not_tested_insufficient_files"` / `"not_tested_insufficient_new_theorems"`) on `T1`, `T2`, or `T3` is a complete, publishable result reported with the same rigor as a YES, including per-stratum (`80 PhysProof` vs `40 Mathlib`) numbers, filtered vs legacy unfiltered-tactic-helper counts, abstention rates, matched anonymized-from-scratch ablation numbers, worst-case infra-failure sensitivity, and every failed or aborted run.
- If `T2` is YES, propose the learned finder for `physproof-forge` engine integration; Claude reviews and decides at landing.

---

## 6. Pre-Training Cryptographic Hash Locks & Compute Budget

### 6.1 Required Hash Locks (Must Be Populated and Pushed Before First Training Run / Eval)

| Lock Field | Stage Required | Status | Value |
| :--- | :---: | :---: | :--- |
| `PHYSPROOF_SNAPSHOT_COMMIT` | Pre-Extract | **LOCKED** | `1ab3fce0f79c294402562f657bef16579d23e6bf` |
| `PHYSPROOF_SNAPSHOT_COMMIT_ISO` | Pre-Extract | **LOCKED** | `2027-01-01T11:42:34-08:00` |
| `LAKE_MANIFEST_SHA256` | Pre-Extract | **LOCKED** | `de01a3a34c36d3d9f083bfb0d469223c3ad5c9575bc095d72bac31216c4c7126` |
| `CANONICAL_DATASET_SHA256` | Pre-`G1` Train | **LOCKED** | `d178b65ea72385a8397f91838ff93ecbc33bac69373d569e87917dd7a4aab116` |
| `THEOREMS_JSONL_SHA256` | Pre-`G1` Train | **LOCKED** | `e01007c6bfa4bc77906a51e7724cb131bf014bce90ceaf02c540740130c63e36` |
| `DEFS_JSONL_SHA256` | Pre-`G1` Train | **LOCKED** | `fe4c78209c03862237d9e8ae05461be12d9b2f943b4ccd7a2cb6e2cc14f8f91a` |
| `HAVE_STEPS_JSONL_SHA256` | Pre-`G1` Train | **LOCKED** | `922239525406c46b75d764ed2f42064c8f5357ede21d42eb1e76bee73eb5d2e7` |
| `UBIQUITOUS_FILTER_SHA256` | Pre-`G1` Train | **LOCKED** | `0adcb4e8abb5870bf610fda02129cf6fab1c15df2ae44dd5863b2903f111e6f3` |
| `TACTIC_META_CONSTANTS_SHA256` | Pre-`G1` Train | **LOCKED** | `a2247fe38a8d7f0e2fc40b40db9ca3729605648caf234eaaffda4b08c1bf2710` |
| `MATHLIB_RESERVOIR_SHA256` | Pre-`G1` Train | **LOCKED** | `02b3bc0f7e1a80045a5ea1eab02947411621d19d153eb8f46b6acb2173a28f46` |
| `PRACTICE_40_GOALS_SHA256` | Pre-`G1` Train | **LOCKED** | `92c2c415b8431ec252d095699317371171fa7490a481680076ebea35b0695138` |
| `SEALED_EXAM_120_GOALS_SHA256` | Pre-`G1` Train | **LOCKED** | `3c1b497b78b38f8b88bf5bf51b27d46a85944eb1d1aa4bd85c371c25b0723191` |
| `T3_EVAL_GOALS_SHA256` | Pre-`G1` Train | **LOCKED** | `dbe160f16d6f115754a8027369bc09a4410bec249733b30596065b0206f3e8db` |
| `FREEZE_MANIFEST_SHA256` (`C5`) | Pre-`T1`/`T2` Eval | `PENDING` | `<FILL_64_HEX_OF_2027-01-01_r8_teach_freeze_manifest.json_BEFORE_EVAL>` |
| `TRAINING_SEEDS` | Pre-`G1` Train | **LOCKED** | `[20270101, 20270102, 20270103]` |

### 6.2 Hardware Routing & Stage Budget Estimates

- **Training card preference:** `G4` -> `A100` -> `H100` -> `L4` (smaller batches) -> local RTX 5090 fallback (serialized via `~/.cache/physproof-r8/gpu.lock` inside `MemoryMax=12G` scope). No TPUs; no paid Google Cloud; no `T4` for production training (`T4` is runner-trial only).
- **Stage CU estimates (pre-trial estimates under Mischa's Round 8 existing-CU approval; updated after `RUN-1` measured rates):**
  - Stage 1 (end-to-end 1/10-scale pipeline & trap checks): `100 CU`
  - Stage 2 (architecture sweep, hard negatives, abstention gate, matched anonymized-from-scratch ablation, `G2`/`G2_ctrl`): `400 CU`
  - Stage 3 (final models, blind 120-goal 4-arm exam, `G3`/`G3_ctrl`): `200 CU`
  - Total estimated budget: `700 CU` (stop-and-report at the end of every stage and whenever a stage reaches `1.5x` its estimate).

---

## 7. Fail-Closed Integrity Gates (`TEACH-1`)

Every dataset build, split, and receipt must pass all mechanical fail-closed guards in [`campaigns/r8_teach_extract.py`](../../campaigns/r8_teach_extract.py) (covered by positive tests, negative tests, and killed single-guard weakening mutants in `guards/guard_mutation.py`):

1. **Zero Auto-Generated Answer Leakage (`assert_no_autogen_leakage`):** Rejects any theorem or `have`-step answer list containing a Lean compiler-generated or `_private` constant.
2. **Zero `sorryAx` Leakage (`assert_no_sorry_ax`):** Rejects any theorem or `have`-step record tainted by `sorryAx` directly or via looked-through helpers.
3. **Unified Module Allowlist & `Mathlib.Tactic*`/`Mathlib.Meta*` Exclusion (`assert_module_allowed`, `assert_no_tactic_meta_leakage`):** Excludes `PhysProof.Validation.*`, `Mathlib.Tactic.*`, and `Mathlib.Meta.*` modules and target premises everywhere while including `PhysProof.ThirdParty.*`, other `PhysProof.*`, `TauCeti.*`, and non-tactic/meta `Mathlib.*`, and preserving old unfiltered counts for secondary reporting.
4. **Snapshot Commit & `.olean` Provenance Lock (`validate_snapshot_commit`, `verify_olean_provenance`):** Rejects missing, malformed, mismatched, or post-snapshot (`> 1798832554`) commits and enforces exact `lake-manifest.json` SHA-256 (`de01a3a3...`).
5. **Module-Grouped `train`/`val`, `T1` `type_graph` Dedup & `T3` Disjointness (`assert_disjoint_modules`, `assert_t1_type_graph_dedup`, `assert_disjoint_from_t3_eval`):** Blocks sibling-theorem / `have`-step leakage across `train`/`val`, drops any `T1` theorem whose normalized `type_graph` hash overlaps training, and blocks any `G2`/`G3` record overlapping `T3` goal names, modules, donating lanes, or normalized `type_graph` hashes.
6. **Fail-Closed `T1`/`T2`/`T3` Gate Evaluator (`evaluate_t1_t2_t3_gates`):** Rejects `< 6` baselines, missing `t1_modules` or `< 25` distinct `T1` files (`status = "not_tested_insufficient_files"`), unverified `T1` `type_graph` dedup, unfiltered tactic/meta targets, missing/unbeaten `no_search` or `two_step_gated` arms in `T2`, and `< 50` (`G2`) / `< 100` (`G3` cumulative) added theorems in `T3` (`status = "not_tested_insufficient_new_theorems"`).
7. **Memory-Capped Local Extraction Scope & Atomic Checkpoints (`validate_memory_scoped_command`, `_atomic_torch_save`, `_atomic_write_text`):** Strips shell `# ...` comments before token checks, rejects any unscoped `lean --run` call lacking `systemd-run --user --scope` with `MemoryMax<=12G` and `MemorySwapMax=0`, and writes every checkpoint and JSON metadata artifact via `.tmp` + `fsync` + atomic `os.replace`.
8. **Chunk Integrity, Metadata & Zero-PII (`chunk_file`, `verify_and_reassemble_chunks`, `validate_dataset_metadata`, `guards.spdx_audit`):** Enforces `<= 8 MiB` chunks, contiguous indices, exact per-chunk & full SHA-256 checks, `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`, `autonomous_rsi_default_enabled == False`, locked `ubiquitous_filter_sha256` & `tactic_meta_constants_sha256`, `pyproject.toml` `dependencies == []`, and `assert_zero_pii`.
