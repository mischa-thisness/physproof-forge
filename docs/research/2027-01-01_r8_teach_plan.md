# Round 8 TEACH Pre-Registered Plan: From-Scratch Lean 4 Premise Selection, Abstention Gating, and Manual Generation Progression

- **Job / Lane:** `TEACH` (`TEACH-1` through `TEACH-6`; plan authored in `TEACH-1`)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-teach-1`
- **Date Pre-Registered:** `2027-01-01` (committed and pushed **before** any model trains or any sealed exam goal is opened)
- **Pinned `PhysProof` Snapshot Commit:** `1ab3fce0f79c294402562f657bef16579d23e6bf` (`2027-01-01T11:42:34-08:00`, unix timestamp `1798832554`)
- **Toolchain & Core Constraints:** Lean `v4.37.0` (`leanprover/lean4:v4.37.0`), Python `>= 3.10` zero-dependency stdlib core (`pyproject.toml` `[project].dependencies == []`; PyTorch training code belongs strictly in optional `[gpu]` extra and is lazy-imported only at training runtime).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every retrieval score, Recall@10 delta, confidence interval, solve count, and McNemar `p`-value produced by `TEACH` is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`, Class C off-kernel tool). Only the Lean `v4.37.0` kernel (and independent second kernels where applicable) proves theorems. Small premise-selection models are off-kernel retrieval tools, never proving models in `guards/model_policy.py` or any verification ledger.
- **Autonomous RSI Policy (`autonomous_rsi_default_enabled == false`):** Nothing trains, selects, or promotes itself automatically. Every generation transition (`G1 -> G2 -> G3`) requires manual inspection and manual launch by the round lead.
- **Map & Claim Scope:** No statement in this job makes claims about the physical universe, and the count of proved steps on the PhysProof roadmap remains unchanged (`5` of `14`).

---

## 1. Research Question & Prior Grounding

### 1.1 Primary Question

> Can a small from-scratch premise-selection model (`<= 10M` weights, trained without downloaded weights or ready-made language models) learn which earlier theorems in `PhysProof`, `TauCeti`, and `Mathlib` a proof needs, raise blind proving success on sealed goals under a fixed `Gemini Neon (XHigh)` budget, and gain further across manually promoted generations (`G1 -> G2 -> G3`) when trained on subsequent Lean-checked proofs?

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

## 2. Snapshot Cut, Extraction Protocol & Pre-Registered Filters (`TEACH-1`)

Implementation: [`campaigns/r8_teach_extract.py`](../../campaigns/r8_teach_extract.py) (zero third-party dependencies).

### 2.1 Fixed Snapshot & Leakage Firewall

- **Snapshot commit:** `PhysProof` commit **`1ab3fce0f79c294402562f657bef16579d23e6bf`** (`2027-01-01T11:42:34-08:00`, unix `1798832554`).
- **Hard temporal boundary:** Training for `G1` uses **strictly nothing newer** than `1ab3fce0f79c294402562f657bef16579d23e6bf`. Any training record referencing a mismatched or post-snapshot commit or commit timestamp (`> 1798832554`) is rejected fail-closed by `validate_snapshot_commit`.
- **Module-by-module `.exported` memory safety:** Loading all of `PhysProof` into one Lean process exceeds host RAM (`~24 GB` OOM). Every extraction invocation loads one module's `.olean` / `.olean.server` / `.olean.private` parts (`readModuleDataParts`), imports dependencies strictly at `OLeanLevel.exported` (`importModulesCore mod.imports (globalLevel := .exported)`), and runs inside a fail-closed cgroup cap (`systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`, validated by `validate_memory_scoped_command`). Prebuilt `.olean` caches (`~/.cache/physproof-r6/base-lake`, `~/.cache/physproof-r5/base-lake`) are strictly read-only.
- **Local storage & `<= 8 MiB` chunked transfer:** Extracted JSONL datasets stay strictly local under `~/.cache/physproof-r8/teach-data/` (never committed to git). For reliable Colab upload, `chunk_file` splits each canonical JSONL file into pieces of strictly `<= 8,388,608` bytes (`8 MiB`) with a per-chunk SHA-256 manifest (`chunks_manifest.json`) checked fail-closed on reassembly (`verify_and_reassemble_chunks`). The `Mathlib` partition may alternatively be extracted directly on the rented card using the same committed script.

### 2.2 Structured `Lean.Expr` Typed-Edge Graph & Intermediate `have` Steps

1. **Theorem statements (`PhysProof`, `TauCeti`, `Mathlib`):**
   - Every non-auto-generated `thmInfo` (and `Prop`-typed `defnInfo`) serializes `type : Expr` into a deterministic preorder DAG (closed subterms hash-consed; open subterms with loose `bvar`s never merged across branches; max `1,024` nodes per graph with explicit `"truncated"` flag).
   - **Node kinds:** `const`, `app`, `lam`, `forallE`, `letE`, `bvar`, `sort`, `lit`, `proj` (plus defensive `fvar`, `mvar`, `truncated`).
   - **Typed directed edges (10 types):** `app_fn`, `app_arg`, `forall_dom`, `forall_body`, `lam_dom`, `lam_body`, `let_type`, `let_val`, `let_body`, `proj_struct`.
2. **Intermediate `have` steps (`PhysProof` modules):**
   - Extracted directly from kernel proof terms in `.olean` / `.olean.private` without slow full re-elaboration: walks proof terms tracking enclosing binders and captures `letE`, beta-redex `app (lam ...)`, and `letFun` bindings whose domain is a `Prop` and whose body is a proof term, yielding `(local_hyps_exprs, have_goal_type_expr, used_theorems_in_have_proof)`.

### 2.3 Auto-Generated Lemma Look-Through Rule (Fail-Closed)

Lean compiler-generated and module-private auxiliary constants are expanded recursively through their proof/definition bodies (`modConstants` + imported `env`, cycle-checked, bounded to `4,096` steps) and are **never emitted as target answers** (enforced in both the Lean extractor and Python's fail-closed `assert_no_autogen_leakage`).

A constant is classified as auto-generated (`is_auto_generated_constant`) iff any dot-separated `Name` component satisfies:
- **Exact auxiliary components:** `recOn`, `casesOn`, `brecOn`, `binductionOn`, `below`, `ibelow`, `noConfusion`, `noConfusionType`, `injEq` (covering `.mk.injEq`), `inj`, `sizeOf_spec`, `ctorIdx`, `splitter`, `fun_cases`, `congr_simp`, `induct`, `induct_unfolding`, `mutual_induct`, `aux`, `_private`.
- **Auxiliary prefixes:** `_proof_`, `_private`, `_hyg`, `_aux`, `_sunfold`, `_unary`, `_mutual`, `_cstage`, `_boxed`, `_rarg`, `_lambda_`, `_closed_`, `_unsafe_rec`, `_simp_`, `_elided`, `_match_`.
- **Indexed auxiliary patterns:** `^eq_(?:\d+|def|unfold)$`, `^match_\d+$`, `^aux_?\d+$`.

Component-level matching intentionally preserves real mathematical declarations whose identifiers contain substrings such as `eq_` or `aux` (for example `Nat.eq_zero_of_le_zero` or `casimirLamoreauxTest_consistent`).

### 2.4 Fixed Ubiquitous-Lemma Filter (Pre-Registered)

A target answer is dropped iff it satisfies **either** rule (recorded explicitly in `dataset_metadata.json`):
1. **Static core primitive list (`29` constants):**
   `{Eq, Eq.refl, Eq.symm, Eq.trans, Eq.mp, Eq.mpr, Eq.ndrec, Eq.rec, congrArg, congrFun, congr, propext, Classical.choice, Quot.sound, id, Function.comp, And, Or, Not, Iff, Exists, True, False, True.intro, False.elim, rfl, of_eq_true, eq_true, id_eq}`.
2. **Corpus document-frequency cutoff:** Any constant appearing in strictly **`> 5%`** (`doc_freq / total_theorems > 0.05`) of all theorems in the snapshot.

---

## 3. Competitors, From-Scratch Models, Hard Negatives & Controls (`TEACH-2`, `TEACH-3`)

### 3.1 Simple & Baseline Competitors (`TEACH-2`)

Every learned model is benchmarked directly against five fixed non-neural baselines on identical candidate pools:
1. **BM25** lexical search over statement constant/type tokens,
2. **Name matching** (exact and segmented identifier/namespace overlap),
3. **BM25 + Name matching** (calibrated lexical + identifier hybrid),
4. **Present two-step search** (the 2-hop `compiled_search` retrieval pipeline used in `ENGINE-1`),
5. **Most-used theorems prior** (global snapshot document-frequency ranking).

### 3.2 From-Scratch Neural Models (`TEACH-3`, `<= 10M` Weights Each)

- **Strict from-scratch & model-policy compliance:** Every model is initialized from random weights and trained solely on the snapshot dataset. **Zero downloaded weights, zero pretrained checkpoints, and zero ready-made LLMs** are permitted (compliant with `guards/model_policy.py` and eliminating library memorization from web pretraining). Parameter count is capped at **`<= 10,000,000` weights** per model so checkpoints remain compact for periodic Colab sync/resume.
- **Required architectural diversity (at least two distinct designs):**
  1. **Typed-Edge Lean `Expr` GNN:** Directed multi-relational graph neural network over the 10 typed constructor-field edges of §2.2 plus paired reverse edges (inspired by R-DGCN in `arXiv:2612.07376`), combining relation-specific message passing with mean and attention pooling into shared query-theorem embeddings.
  2. **Small From-Scratch Transformer:** Encoder over linearized preorder `Expr` AST / token sequences with a vocabulary constructed strictly from the snapshot corpus (`<= 10M` weights).
- **Hard negative sampling:** In addition to in-batch random negatives, every training batch includes hard wrong answers drawn from:
  - theorems declared in the **same module** as the target theorem, and
  - theorems with **high lexical/name similarity** to the target theorem or true premises.
- **Abstention gate ("when to show nothing"):** Because `ENGINE-1` showed hints helped on custom `PhysProof` definitions and hurt on plain-Mathlib goals, a calibrated third module predicts whether retrieval should **abstain** (return an empty hint list) based on top-k score margin, candidate library mix (`PhysProof`/`TauCeti` vs `Mathlib`), and query structure. Its threshold is frozen strictly on the 40 practice goals before opening the 120 sealed exam goals.
- **Pre-registered training seeds:** `3` fixed random seeds (`20270101`, `20270102`, `20270103`) for final variance reporting; all failed or cut-off runs are reported alongside completed runs.

### 3.3 Mandatory Scientific Controls

1. **All-names-hidden ablation (`anonymize_expr_graph`):**
   - Replaces every `const.name` and `proj.type_name` inside each expression graph with deterministic per-graph anonymous tokens `C0, C1, ...` (preserving graph topology, edge types, `bvar` indices, `sort` levels, and equality of repeated constants while erasing every identifier string).
   - Both neural architectures are evaluated under names-hidden inputs. **Pre-registered diagnostic:** if performance collapses to chance when names are hidden, we explicitly report that the model learned surface names rather than mathematical structure.
2. **Matched Mathlib extra-theorem control (`G2_ctrl`, `G3_ctrl`):**
   - Whenever `G2` or `G3` adds $K$ subsequent Lean-checked `PhysProof`/Round-8 proofs (plus hard negatives from prior finder mistakes), a parallel control model adds the **exact same count $K$** of additional theorems drawn from `Mathlib` (held out from `G1`'s subset or matched in count and step budget, with identical seeds and hyperparameters).
   - This control isolates whether domain-specific `PhysProof` lemmas drive `T3` gains rather than sheer sample count or extra training steps.

---

## 4. Sealed 160-Goal Benchmark, Blind Exam & Manual Generations (`TEACH-4`, `TEACH-5`, `TEACH-6`)

### 4.1 Sealed 160 Goals (`TEACH-4`)

- **Size & split:** **160** goals not present in any library, authored across 4 workers:
  - **40 practice goals** (open for abstention-gate tuning and Stage-1 verification),
  - **120 sealed exam goals**: **80 `PhysProof`** goals (requiring `PhysProof` definitions, with up to `40` drawn from real lemmas needed by `ORDER-5`, `AREA-5`, and `AREA-6`) + **40 `Mathlib`-only** goals.
- **Disjointness & quality gates:**
  - Practice and exam goals come from **disjoint modules**.
  - Zero overlap with retired `ENGINE-1` `benchmark40`.
  - Every goal compiles cleanly under Lean `v4.37.0` with `sorry`, has been checked against counterexamples, and has been proved once by an author worker who takes no further part in training or evaluation.
  - The SHA-256 hash of the sealed 120-goal exam file is committed and pushed **before** the first model trains; the exam file itself stays sealed under `round8/exam/` until `TEACH-5` opens it once.
- **Statistical power context (`n = 120`, exact two-sided McNemar):**
  - At `25%` wins vs `5%` losses: `98%` power.
  - At `20%` wins vs `8%` losses: `65%` power.
  - At `15%` wins vs `8%` losses: `29%` power.
  - Accordingly, `p >= 0.05` never establishes "no effect"; it is reported honestly as undecided at `n = 120`.

### 4.2 Blind Proving Exam (`TEACH-5`)

- **Pre-exam harness prerequisite (`#s` filter fix):** Before `TEACH-5` starts, fix the static prefilter in `forge/prover_swarm.py` (`_TOPLEVEL_EXTRA_CMD_RE`) that falsely rejects Mathlib's `Finset` cardinality notation `#s` (matching multi-letter identifiers after `#` as top-level `#cmd` directives).
- **Paired protocol:**
  - **Prover model:** `Gemini Neon (XHigh)` (`run_scope="standard"`, enforced by `guards/model_policy.py`) on both arms.
  - **Budget:** `<= 3` rounds per goal, identical token/wall caps, fresh isolated solver workers that see only one goal file and their arm's search output.
  - **Comparison:** Present two-step search vs learned finder (with frozen abstention gate).
  - **Kernel check:** Stock Lean `v4.37.0` typechecking with statement-header SHA-256 pinning and clean `#print axioms` (strictly `{propext, Classical.choice, Quot.sound}` or `{}` for `zero_axiom`).

### 4.3 Manual Generation Promotion (`TEACH-6`)

`autonomous_rsi_default_enabled == false` is strictly enforced throughout:
1. **`G1`:** Trained strictly on the pinned snapshot (`1ab3fce0f79c294402562f657bef16579d23e6bf`). Lead evaluates `G1` on post-snapshot `PhysProof` theorems (`T1`) and pre-`G1` sealed goals, then manually decides whether to launch `G2`.
2. **`G2` (manual lead launch):** Trains on `G1` data + Lean-checked proofs collected after the snapshot + hard negatives from `G1`'s retrieval mistakes. Parallel `G2_ctrl` adds the identical count of extra `Mathlib` theorems. Lead inspects before launching `G3`.
3. **`G3` (manual lead launch):** Trains on `G2` data + Lean-checked proofs collected after `G2` + hard negatives from `G2`'s retrieval mistakes. Parallel `G3_ctrl` adds the identical count of extra `Mathlib` theorems. Lead evaluates `T3` on goals sealed prior to `G1`.

---

## 5. Pre-Registered Pass Marks (`T1`, `T2`, `T3` — Verbatim)

All three marks are fixed before training begins. Any later modification must keep the original mark visible with timestamp and reason.

| Mark | Pre-Registered Pass Criterion (Counts as **YES** iff all clauses hold) |
| :--- | :--- |
| **`T1` finding** | On all `PhysProof` theorems newer than the snapshot (`1ab3fce0f79c294402562f657bef16579d23e6bf`), Recall@10 (share of needed theorems among the first ten) is **`>= +5` percentage points** above the best simple search competitor, **and** the paired 95% confidence interval lies strictly **`> 0`**. |
| **`T2` proving** | On the **120 sealed exam goals** (`Gemini Neon (XHigh)`, `<= 3` rounds per goal, `#s` filter bug fixed), the exact two-sided paired McNemar test achieves **`p < 0.05`** in favor of the learned finder over present two-step search. |
| **`T3` learning from itself** | **`G3 >= +3` percentage points above `G1`** on goals sealed before `G1`, the paired 95% confidence interval lies strictly **`> 0`**, **and** `G3` beats the matched Mathlib-extra control (`G3_ctrl`). |

### Decision & Reporting Rules

- **`T2` decides engine adoption.** If `T1` is YES and `T2` is NO, the required conclusion is: *"It finds the theorems better, and we cannot show that it proves more."*
- Never claim the system "improves itself" unless **`T3` is YES**.
- A clear NO on `T1`, `T2`, or `T3` is a complete, publishable result reported with the same rigor as a YES, including per-stratum (`PhysProof` vs `Mathlib`) numbers, abstention rates, names-hidden ablation numbers, and every failed or aborted run.
- If `T2` is YES, propose the learned finder for `physproof-forge` engine integration; Claude reviews and decides at landing.

---

## 6. Pre-Training Cryptographic Hash Locks & Compute Budget

### 6.1 Required Hash Locks (Must Be Populated and Pushed Before First Training Run)

| Lock Field | Status | Value |
| :--- | :---: | :--- |
| `PHYSPROOF_SNAPSHOT_COMMIT` | **LOCKED** | `1ab3fce0f79c294402562f657bef16579d23e6bf` |
| `PHYSPROOF_SNAPSHOT_COMMIT_ISO` | **LOCKED** | `2027-01-01T11:42:34-08:00` |
| `CANONICAL_DATASET_SHA256` | `PENDING_BEFORE_G1_TRAIN` | `<FILL_64_HEX_FROM_dataset_metadata.json_BEFORE_FIRST_TRAIN>` |
| `THEOREMS_JSONL_SHA256` | `PENDING_BEFORE_G1_TRAIN` | `<FILL_64_HEX_FROM_dataset_metadata.json_BEFORE_FIRST_TRAIN>` |
| `HAVE_STEPS_JSONL_SHA256` | `PENDING_BEFORE_G1_TRAIN` | `<FILL_64_HEX_FROM_dataset_metadata.json_BEFORE_FIRST_TRAIN>` |
| `PRACTICE_40_GOALS_SHA256` | `PENDING_BEFORE_G1_TRAIN` | `<FILL_64_HEX_FROM_TEACH4_PRACTICE_SEAL_BEFORE_FIRST_TRAIN>` |
| `SEALED_EXAM_120_GOALS_SHA256` | `PENDING_BEFORE_G1_TRAIN` | `<FILL_64_HEX_FROM_TEACH4_EXAM_SEAL_BEFORE_FIRST_TRAIN>` |
| `TRAINING_SEEDS` | **LOCKED** | `[20270101, 20270102, 20270103]` |

### 6.2 Hardware Routing & Stage Budget Estimates

- **Training card preference:** `G4` -> `A100` -> `H100` -> `L4` (smaller batches) -> local RTX 5090 fallback (serialized via `~/.cache/physproof-r8/gpu.lock` inside `MemoryMax=12G` scope). No TPUs; no paid Google Cloud; no `T4` for production training (`T4` is runner-trial only).
- **Stage CU estimates (pre-trial estimates; updated after `RUN-1` measured rates):**
  - Stage 1 (end-to-end 1/10-scale pipeline & trap checks): `100 CU`
  - Stage 2 (architecture sweep, hard negatives, abstention gate, names-hidden ablation, `G2`): `400 CU`
  - Stage 3 (final models, blind 120-goal exam, `G3` + control): `200 CU`
  - Total estimated budget: `700 CU` (stop-and-report at the end of every stage and whenever a stage reaches `1.5x` its estimate).

---

## 7. Fail-Closed Integrity Gates (`TEACH-1`)

Every dataset build and receipt must pass all five mechanical fail-closed guards in [`campaigns/r8_teach_extract.py`](../../campaigns/r8_teach_extract.py) (each covered by positive tests, negative tests, and killed single-guard weakening mutants in `guards/guard_mutation.py`):

1. **Zero Auto-Generated Answer Leakage (`assert_no_autogen_leakage`):** Rejects any theorem or `have`-step answer list containing a Lean compiler-generated or `_private` constant.
2. **Snapshot Commit Pin (`validate_snapshot_commit`):** Rejects missing, malformed, mismatched, or post-snapshot (`> 1798832554`) training commits.
3. **Memory-Capped Local Extraction Scope (`validate_memory_scoped_command`):** Rejects any unscoped `lean --run` call lacking `systemd-run --user --scope` with `MemoryMax<=12G` and `MemorySwapMax=0` (or a checked wrapper enforcing it).
4. **Chunk Integrity & Reassembly (`chunk_file` + `verify_and_reassemble_chunks`):** Enforces `<= 8 MiB` chunk ceiling, contiguous chunk indexing, exact per-chunk SHA-256 checks, and full reassembled SHA-256 checks with zero partial-output remnants on error.
5. **Metadata & Zero-PII Gate (`validate_dataset_metadata` + `guards.spdx_audit`):** Enforces `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`, `autonomous_rsi_default_enabled == False`, pinned ubiquitous filter (`29` core primitives + `0.05` doc-frequency cutoff), `pyproject.toml` `dependencies == []`, and `assert_zero_pii`.

---

## 8. Extractor Tool Smoke Check (Pre-Training, Zero Models Trained)

Before launching full corpus extraction across `PhysProof`, `TauCeti`, and `Mathlib`, `campaigns/r8_teach_extract.py` was exercised read-only against `~/.cache/physproof-r6/base-lake` inside `~/.cache/physproof-r8/run-heavy.sh` (`MemoryMax=12G`, `MemorySwapMax=0`, `0.00 CU` cloud spend, `0` models trained) on `3` pre-snapshot `PhysProof` modules covering both non-`module` `.olean` and Lean `v4.37.0` `module`-syntax `.olean.private` formats:

| Module | `.olean` Parts | Imported Modules (`.exported`) | Theorems | `have` Steps | Lean Time (`ms`) | Peak RSS (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PhysProof.Foundations.BennettReversibility` | `1` | `2,527` | `8` | `10` | `3,297` | `2,996.4` |
| `PhysProof.Combinatorics.MoserSpindle` | `1` | `3,806` | `18` | `14` | `2,213` | `3,400.2` |
| `PhysProof.ThirdParty.DeepMind.AQFTDHR.LatticeAlgebra` | `3` | `4,659` | `35` | `114` | `4,197` | `3,652.2` |

- **Totals:** `3/3` modules succeeded (`0` failed), `61` theorems, `138` intermediate `have` steps (`112` with non-empty looked-through premise sets), `0` auto-generated answer leaks.
- **Chunking & reassembly check:** `theorems.jsonl` (`516,608` B -> `1` chunk) and `have_steps.jsonl` (`10,811,872` B -> `2` chunks `<= 8 MiB`) round-tripped bit-identically through `verify_and_reassemble_chunks` (`SHA-256` matched `dataset_metadata.json`).
- **Peak memory:** `<= 3.57 GiB` (`< 30%` of the `12G` `MemoryMax` scope cap). These smoke outputs live strictly under `~/.cache/physproof-r8/teach-data/smoke3/` and are not committed.

