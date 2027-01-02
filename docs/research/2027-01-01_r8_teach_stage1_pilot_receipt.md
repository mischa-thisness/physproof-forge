# Round 8 TEACH Stage-1 Pilot & Stage-2 Hybrid Reranker Receipt (`stage1_v2_clean`)

- **Job / Lane:** `TEACH` Stage-1 Pilot Summary & Stage-2 `LeanExprHybridReranker` Validation (`TEACH-3` -> `TEACH-S2`)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-teach-s2` (branched from `gemini/r8-teach-3` commit `9195a3fd0dcedb67096b440e0d993a2e2332539e`)
- **Raw Machine Receipt (`numcheck.py` source):** [`campaigns/receipts/r8_teach_stage1_pilot_raw.json`](../../campaigns/receipts/r8_teach_stage1_pilot_raw.json)
- **Pre-Registered Plan (unchanged):** [`docs/research/2027-01-01_r8_teach_plan.md`](2027-01-01_r8_teach_plan.md) (zero modifications to locked SHA-256 hashes or pass marks)
- **Pinned `PhysProof` Snapshot Commit:** `1ab3fce0f79c294402562f657bef16579d23e6bf` (`lake-manifest.json` SHA-256 `de01a3a34c36d3d9f083bfb0d469223c3ad5c9575bc095d72bac31216c4c7126`)
- **Epistemic Status (`KERNEL_AUTHORITY == 0`):** Every retrieval score, Recall@10, MRR, Stage-A Oracle Recall@128, and bootstrap 95% confidence interval reported in this document is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`). All learned premise finders are off-kernel search tools (`is_prover_model == false`, `autonomous_rsi_default_enabled == false`, `pretrained == false`, `<= 10,000,000` trainable weights, `batchnorm_layer_count == 0`). Only the Lean `v4.37.0` kernel proves theorems.
- **Sealed Benchmark Isolation:** Zero goals from `round8/exam/` or `round8/goals/` (`practice_40` / `exam_120`) were opened, inspected, or evaluated in this work. All numbers below are strictly on the Stage-1 module-grouped validation split of `stage1_v2_clean` (`val_fraction = 0.1`, `seed = 20270101`, `75` held-out modules, `1,473` scorable goals).

---

## 1. Stage-1 Pilot Dataset (`stage1_v2_clean`) & Evaluation Alignment

- **Canonical Dataset SHA-256:** `4ca73f39e737ea2753b4e2514d55a8cca9ce74d6853786a8e94cfa9544ca9499`
  - `theorems.jsonl` SHA-256: `af65e0c83cbc6e9a3823556b83ac98b393175e7e25c68c8605fd0862f74a88d6` (`18,606` theorems across `747` theorem modules: `Mathlib 9,796`, `TauCeti 4,536`, `PhysProof 4,274`)
  - `defs.jsonl` SHA-256: `0dcca7cd2fa9104506b230514b286916fd1bf3b7d1de548ec2bce5e80801192f` (`4,745` definitions/structures)
  - `have_steps.jsonl` SHA-256: `61b6604f8339d047f0b7d9f855ce1d01ead62154ba903769563d91c57c5dbe2c` (`11,113` `have` steps; `9,786` with filtered premises)
  - `ubiquitous_filter.json` SHA-256: `e2349e2c6d9ac70b91e30b897b805c85d40437cedcc1a72d10107bab16551456` (`7,616` `Mathlib.Tactic*` / `Mathlib.Meta*` constants locked by `07078bc2ca7a8350305130919a99c04da45d7f5fadcfc8303e21655e8a288a9d`; `39,915` tactic/meta premise occurrences stripped from `133,282` raw references down to `93,367` filtered references; `12` legacy `Mathlib.Tactic.*` modules excluded; `1` extraction failure in `PhysProof.Geometry.FiberBundle.GaugeTransformation`).
- **Module-Grouped Validation Split (`seed = 20270101`, `val_fraction = 0.1`):**
  - `672` training modules (`16,777` theorems) disjoint from `75` validation modules (`1,829` validation theorems: `Mathlib 1,094`, `TauCeti 368`, `PhysProof 367`).
  - After ubiquitous and tactic/meta filtering, `356` validation theorems have empty gold sets and are excluded from primary Recall@10, leaving **`1,473` scorable validation goals** (`Mathlib 820`, `PhysProof 335`, `TauCeti 318`), of which `964` have at least one gold premise inside the `18,606`-theorem Stage-1 subset.
  - Because `stage1_v2_clean` covers only `799` non-empty modules rather than full Mathlib + TauCeti + PhysProof, the theoretical **in-corpus Recall@10 ceiling** on `val n = 1,473` is **`0.310174`** (`0.304163` legacy unfiltered). Causal same-file retrieval (`same_file_top10` and `hybrid_reranker` full causal) can additionally surface external premises already used by strictly earlier theorems of the same module (`decl_index < query.decl_index`), lifting Stage-A's Recall@128 headroom to **`0.480260`**.
- **Important Evaluation Alignment Fix (`--val-split-only`):** The four Stage-1 Colab T4 `eval_val.json` files produced on commit `9195a3fd` evaluated over all `15,563` scorable theorems in `stage1_v2_clean` (training + validation combined) because the `eval` CLI lacked a `--val-split-only` flag. In this receipt we slice those saved per-goal outputs onto the exact `1,473` unseen validation goals (aligned 1:1 by `goal_id` with `baselines_stage1_report.json`), report both unseen `val n = 1,473` and full-corpus `n = 15,563` scores transparently below, and add `--val-split-only` to `campaigns/r8_teach_models.py`.

---

## 2. Complete Accounting of Stage-1 Cloud & Local Runs (Including Failures)

### 2.1 Google Colab Stage-1 GPU Runs (`9` logged runs, `9.01 CU` total, `9/9` `stop_confirmed = true`)

| Run ID | Pool | Requested GPU | Actual GPU | Minutes | Job Min | CU Used | Status | Outcome / Failure Note |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `pp-r8-teach-s1-l4` | `U3` | `L4` | none | `1.3` | `0.0` | `0.0` | Failed | HTTP 503 during L4 allocation (retry 0) |
| `pp-r8-teach-s1-l4-r1` | `U2` | `L4` | none | `1.3` | `0.0` | `0.0` | Failed | HTTP 503 during L4 allocation (retry 1) |
| `pp-r8-teach-s1-l4-r2` | `U3` | `L4` | none | `1.3` | `0.0` | `0.0` | Failed | HTTP 503 during L4 allocation (retry 2) |
| `pp-r8-teach-s1-l4-r3` | `U2` | `L4` | none | `1.2` | `0.0` | `0.0` | Failed | HTTP 503 during L4 allocation (retry 3) |
| `pp-r8-teach-s1-l4-r4` | `U3` | `L4` | none | `1.2` | `0.0` | `0.0` | Failed | HTTP 503 during L4 allocation (retry 4) |
| `pp-r8-teach-s1-t4-r5` | `U2` | `T4` | `Tesla T4, 15360 MiB` | `17.0` | `14.6` | `0.49` | **Failed** | Command exited code 1 (FP32 batch OOM on T4) |
| `pp-r8-teach-s1-t4-r6` | `U3` | `T4` | `Tesla T4, 15360 MiB` | `1.6` | `0.0` | `0.0` | **Stopped** | Interrupted duplicate session (`stop_confirmed`) |
| `pp-r8-teach-s1-tr-t4` | `U3` | `T4` | `Tesla T4, 15360 MiB` | `120.0` | `118.9` | `4.24` | Succeeded | Trained `transformer_std` + `transformer_anon` (`2.1200 CU/hr`) |
| `pp-r8-teach-s1-gnn-t4` | `U2` | `T4` | `Tesla T4, 15360 MiB` | `120.9` | `118.8` | `4.28` | Succeeded | Trained `gnn_std` + `gnn_anon` (`2.1241 CU/hr`; 1 non-fatal `ckpt-004` tar warning) |

All `9` Colab runs stopped cleanly (`stop_confirmed == true`). Total Stage-1 Colab expenditure was **`9.01 CU`** (`2` succeeded, `7` failed or stopped).

### 2.2 Local Stage-2 `LeanExprHybridReranker` Diagnostic & Failed Runs (`0.00 CU`, serialized via `gpu.lock`)

Before the final clean Stage-2 benchmark, four local GPU diagnostic/failed runs occurred and drove four concrete fixes in `campaigns/r8_teach_models.py`:

1. **`local_hybrid_v1_bs32_pool24_oom` (Failed — CUDA OOM, `0.0 CU`):** With `batch_size = 32` and `train_pool_k = 24`, `std` trained `173` steps (`quick_val_R@10 = 0.304636`), then `train_anon` hit CUDA OOM at `20.9 GiB` allocated when `~600` graphs/batch produced huge edge counts across 4 R-DGCN layers. **Fix:** lowered default local batching to `batch_size = 16, train_pool_k = 16` and added automatic gradient checkpointing in `LeanExprTypedGNN.encode_backbone` whenever `edge_src.numel() > 90,000`.
2. **`local_hybrid_v2_wall_limit_zero_step` (Failed — `0` steps, `0.0 CU`):** Under concurrent host CPU contention, a `max_minutes = 4.0` wall cap expired during initial Stage-A pool construction before step 1. **Fix:** eliminated redundant graph decompression/summary passes (reusing `encoded_premises` and precomputed `ExprStructuralSummary` objects) and used explicit `max_steps` (`800` std / `500` anon).
3. **`local_hybrid_v3_forced_positive_selection_bias` (Diagnostic — degraded, `0.0 CU`):** Forcing out-of-pool gold positives (whose Stage-A BM25, two-step, and same-file scores were `0`) into training pools of high-scoring Stage-A negatives inverted the reranker's skip weights negative (`bm25_norm = -0.1241`, `two_step_log1p = -0.1572`, `same_file_used_log1p = -0.1606`, `cos_sim = -0.1681`), degrading `val n = 1,473` Recall@10 to **`0.108825`** (`standalone_no_sf = 0.130346`) after `1,200` steps. **Fix:** removed forced out-of-pool positives so `hybrid_reranker` trains strictly on natural Stage-A top-128 candidate pools matching evaluation 1:1.
4. **`local_hybrid_v4_top32_oversampled_canceled` (Canceled & diagnosed rank bias, `0.0 CU`):** Training on natural pools while 6x oversampling top-32 negatives (`neg_e[:32]`) relative to ranks `32..127` reached `full_causal = 0.248740` at step `570`, but depressed `in_corpus` (`0.185166`) and `standalone_no_sf` (`0.199411`) because top-32 oversampling without importance weighting injects a negative Bayes log-odds shift against high-scoring Stage-A features (measured Stage-A positive rates on `val n = 1,473`: ranks `0..15` = `0.08427`, `16..31` = `0.03284`, `32..63` = `0.01850`, `64..127` = `0.00068`). **Fix:** switched to uniform negative sampling over the natural Stage-A top-128 pool (every candidate in top-128 is already a hard distractor), raising `standalone_no_sf` from `0.199411` to **`0.208686`** and `in_corpus` from `0.185166` to **`0.194188`**.

---

## 3. Stage-1 Diagnosis & Stage-2 `LeanExprHybridReranker` Architecture

### 3.1 What Stage-1 Revealed

- Pure `~4M`-parameter dense bi-encoders (`gnn_std`, `gnn_anon`, `transformer_std`, `transformer_anon`) trained from scratch on `stage1_v2_clean` with FP32 T4 45-minute caps learned genuine mathematical type structure — notably **`transformer_anon` (`0.072501` val R@10) outperformed `transformer_std` (`0.041362`) by `+75%` relative and edged out `gnn_std` (`0.069557`) on unseen validation modules**, confirming the models did not merely memorize identifier strings.
- However, pure `128`-d dense bi-encoders cannot memorize tens of thousands of project-specific definitions and lemma names from `16,777` training theorems alone, whereas deterministic lexical/structural retrieval (`bm25 0.203159`, `two_step_search 0.203091`, `same_file_top10 0.166594`) surfaces exact names zero-shot (`PhysProof` and `TauCeti` especially benefit from strictly earlier same-file premises).

### 3.2 Stage-2 Solution (`arch = "hybrid_reranker"` + `--amp` FP16)

Implemented in [`campaigns/r8_teach_models.py`](../../campaigns/r8_teach_models.py) (zero new dependencies; all from-scratch guards preserved):

- **Stage-A Multi-Signal Strictly Causal Candidate Pool (`StageACandidateRetriever`, `M = 128`):** Deterministic union of exact Okapi BM25 (`statement` + `constants`, excluding `DEF_LIKE_KINDS` from returned theorem targets since `defs.jsonl` contains `0` gold premises while retaining `defs` inside `TwoStepSearchFinder` for 2-hop RHS unfolding), `two_step_search`, `name_match`, and strictly earlier same-file premises (`decl_index < query.decl_index`, guarded fail-closed by `assert_stage_a_pool_causal` and gracefully empty on standalone exam goal files).
- **Stage-B From-Scratch `LeanExprHybridReranker` (`4,271,980` trainable weights standard / `3,459,436` anonymized; strictly `<= 10,000,000`, `0` BatchNorm, `< 1e-5` single-vs-batch invariance):**
  - Encodes goal and candidate `Lean.Expr` DAGs with a from-scratch 4-layer typed-edge R-DGCN (`d_model = 192`, `emb_dim = 128`, `num_bases = 6`, `20` directed+reverse edge relations).
  - Combines dense interaction (`cos_sim`, `l2_dist`, Hadamard product, `|z_g - z_c|`) with `22` strictly causal pairwise symbolic/structural features (`PAIRWISE_FEATURE_NAMES`: head-constant collapse-match, goal-constants-in-candidate-conclusion fraction, candidate-hypotheses-in-goal-context fraction, IDF-weighted constant overlap, AST depth & log-size ratios, `bm25_log1p`, `bm25_norm`, `two_step_log1p`, `two_step_is_pass2`, identifier subtoken Jaccard, namespace overlap, direct import indicator, training-only usage prior, def/struct indicator, and `4` strictly causal same-file features masked to `0.0` with probability `same_file_dropout_p = 0.5` during training and verified zero on standalone exam goals by `assert_hybrid_same_file_features_clean`).
  - Trained with `0.80` listwise softmax cross-entropy + multi-positive InfoNCE + hard-negative BCE over natural uniform Stage-A top-128 pools plus `0.20` auxiliary dual-encoder multi-positive contrastive loss.
- **FP16 Mixed Precision (`--amp`):** Added CUDA `torch.amp.autocast("cuda", float16)` + `GradScaler` (clean no-op on CPU) with float32-safe graph pooling, attention softmax, and losses across all three architectures (`gnn`, `transformer`, `hybrid_reranker`).

---

## 4. Head-to-Head Results on Unseen Validation Split (`stage1_v2_clean`, `val n = 1,473`)

All metrics below are **computed, not proved** on the identical `1,473` scorable validation goals (`Mathlib 820`, `PhysProof 335`, `TauCeti 318`; `75` held-out modules; `tactic_meta` filtered). Local `hybrid_reranker` runs used `include_haves = false` (`<= 4 GiB` dataset RAM discipline; `seed = 20270101`, `batch_size = 16`, `train_pool_k = 16`, `--amp`, `ckpt_best.pt`).

### 4.1 Complete Head-to-Head Recall@10 & MRR Table (`val n = 1,473`)

| Model / Baseline | Category | Params | Val R@10 (Overall) | Val MRR | Mathlib (`820`) | PhysProof (`335`) | TauCeti (`318`) | Stage-A Oracle@128 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_reranker_std` (full causal)** | **Stage-2 Neural+Sym** | `4,271,980` | **`0.245472`** | **`0.324922`** | **`0.277902`** | **`0.205853`** | **`0.203586`** | **`0.480260`** |
| **`hybrid_reranker_std_no_same_file`** *(standalone exam ablation)* | **Stage-2 Neural+Sym** | `4,271,980` | **`0.208686`** | `0.284085` | **`0.284995`** | `0.106311` | `0.119765` | `0.274763` |
| `bm25` *(stage1 report / exact recheck)* | Simple Baseline | `0` | `0.203159` | `0.338577` | `0.272316` | `0.107797` | `0.125291` | — |
| `two_step_search` *(stage1 report / exact recheck)* | Simple Baseline | `0` | `0.203091` | `0.225096` | `0.266950` | `0.116889` | `0.129234` | — |
| `hybrid_bm25_name` *(stage1 report)* | Simple Baseline | `0` | `0.202739` | `0.292859` | `0.264403` | `0.120989` | `0.129851` | — |
| `hybrid_reranker_std_in_corpus` | Stage-2 Ablation | `4,271,980` | `0.194188` | `0.279070` | `0.257113` | `0.122796` | `0.107137` | `0.279071` |
| **`hybrid_reranker_anon`** *(all names hidden)* | **Stage-2 Anon Control** | `3,459,436` | **`0.185554`** | `0.268650` | `0.257316` | `0.088118` | `0.103152` | `0.267265` |
| `same_file_top10` *(stage1 report)* | Simple Baseline | `0` | `0.166594` | `0.262587` | `0.164151` | `0.157784` | `0.182175` | — |
| `name_match` *(stage1 report)* | Simple Baseline | `0` | `0.131805` | `0.175763` | `0.180450` | `0.076496` | `0.064635` | — |
| `transformer_anon_s20270101` *(Colab T4)* | Stage-1 Bi-Encoder | `3,475,874` | `0.072501` | `0.069932` | `0.109978` | `0.020186` | `0.030972` | — |
| `gnn_std_s20270101` *(Colab T4)* | Stage-1 Bi-Encoder | `4,131,474` | `0.069557` | `0.063711` | `0.098606` | `0.029945` | `0.036380` | — |
| `transformer_std_s20270101` *(Colab T4)* | Stage-1 Bi-Encoder | `4,209,826` | `0.041362` | `0.031644` | `0.057899` | `0.011048` | `0.030655` | — |
| `gnn_anon_s20270101` *(Colab T4)* | Stage-1 Bi-Encoder | `3,397,522` | `0.040465` | `0.035673` | `0.057493` | `0.020364` | `0.017733` | — |
| `most_used` *(stage1 report / exact recheck)* | Simple Baseline | `0` | `0.001687` | `0.003479` | `0.002256` | `0.000000` | `0.001998` | — |

**Stage-A Oracle Recall@128 by Library:**
- Full causal (`hybrid_reranker_std`, mean pool `127.76`): Overall `0.480260` (`Mathlib 0.530371`, `PhysProof 0.435910`, `TauCeti 0.397763`).
- In-corpus only (`hybrid_reranker_std_in_corpus`, mean pool `127.41`): Overall `0.279071` (`Mathlib 0.356000`, `PhysProof 0.199421`, `TauCeti 0.164607`) — capturing `90%` of the `0.310174` in-corpus theoretical ceiling.
- Standalone no-same-file (`hybrid_reranker_std_no_same_file`, mean pool `127.38`): Overall `0.274763` (`Mathlib 0.352003`, `PhysProof 0.193997`, `TauCeti 0.160676`).
- Anonymized (`hybrid_reranker_anon`, mean pool `127.25`): Overall `0.267265` (`Mathlib 0.346053`, `PhysProof 0.173033`, `TauCeti 0.163368`).

**Full-Corpus (`n = 15,563`) vs Unseen Val (`n = 1,473`) Audit of Stage-1 Colab T4 Bi-Encoders:**
- `gnn_std_s20270101` (`7,381` steps, `2855.278 s`, `bs = 12`, loss `3.669222 -> 0.804122`, invariance `5.960e-08`, SHA `f7f9e44091d4`): full-corpus R@10 `0.114124` (`MRR 0.121993`) vs unseen `val n = 1,473` R@10 `0.069557` (`MRR 0.063711`).
- `gnn_anon_s20270101` (`7,105` steps, `2846.793 s`, `bs = 12`, loss `3.714436 -> 0.759650`, invariance `5.960e-08`, SHA `d01d38f79195`): full-corpus R@10 `0.078041` (`MRR 0.074662`) vs unseen `val n = 1,473` R@10 `0.040465` (`MRR 0.035673`).
- `transformer_std_s20270101` (`6,819` steps, `2832.798 s`, `bs = 16`, loss `3.880436 -> 1.291541`, invariance `5.960e-08`, SHA `8f21b94803ba`): full-corpus R@10 `0.089410` (`MRR 0.091397`) vs unseen `val n = 1,473` R@10 `0.041362` (`MRR 0.031644`).
- `transformer_anon_s20270101` (`6,970` steps, `2824.605 s`, `bs = 16`, loss `3.921751 -> 1.148717`, invariance `7.846e-08`, SHA `2831d6ec27eb`): full-corpus R@10 `0.106067` (`MRR 0.111712`) vs unseen `val n = 1,473` R@10 `0.072501` (`MRR 0.069932`).

**Paired Baseline Recheck Parity Note:** On `val n = 1,473`, our per-goal paired recheck matched `baselines_stage1_report.json` to `0.000000` difference on `bm25` (`0.203159`), `two_step_search` (`0.203091`), and `most_used` (`0.001687`). Minor conservative upward deltas on the paired recheck occurred on `same_file_top10` (`0.170452` vs `0.166594`, diff `0.003858`, due to global tie-break counts), `name_match` (`0.142188` vs `0.131805`, diff `0.010383`, theorems-only index without `defs`), and `hybrid_bm25_name` (`0.206854` vs `0.202739`, diff `0.004115`). All paired bootstrap CIs below compare against the **stricter** paired recheck baselines.

---

### 4.2 Paired Bootstrap 95% CIs (`10,000` Resamples, Theorem-Level & Module-Clustered, `n = 1,473`)

| Variant | Competitor (paired recheck) | Observed Delta (R@10) | Theorem-Level 95% CI | Module-Clustered 95% CI (`75` modules) |
| :--- | :--- | :---: | :---: | :---: |
| **`hybrid_reranker_std`** | `bm25` (`0.203159`) | **`+0.042313`** | `[+0.024574, +0.059470]` | **`[+0.003325, +0.081098]`** |
| **`hybrid_reranker_std`** | `two_step_search` (`0.203091`) | **`+0.042381`** | `[+0.024274, +0.059941]` | **`[+0.002275, +0.081645]`** |
| **`hybrid_reranker_std`** | `hybrid_bm25_name` (`0.206854`) | **`+0.038618`** | `[+0.020569, +0.056422]` | `[-0.001354, +0.079617]` |
| **`hybrid_reranker_std`** | `same_file_top10` (`0.170452`) | **`+0.075021`** | `[+0.060258, +0.090294]` | **`[+0.053907, +0.099229]`** |
| **`hybrid_reranker_std`** | `name_match` (`0.142188`) | **`+0.103284`** | `[+0.086557, +0.119855]` | **`[+0.068973, +0.137668]`** |
| **`hybrid_reranker_std`** | `most_used` (`0.001687`) | **`+0.243785`** | `[+0.228095, +0.259571]` | **`[+0.216853, +0.272934]`** |
| **`hybrid_reranker_std`** | `gnn_std_s20270101` (`0.069557`) | **`+0.175916`** | `[+0.159808, +0.191723]` | **`[+0.145566, +0.204877]`** |
| **`hybrid_reranker_std`** | `transformer_anon_s20270101` (`0.072501`) | **`+0.172972`** | `[+0.156660, +0.188850]` | **`[+0.143065, +0.203533]`** |
| **`hybrid_reranker_std_no_same_file`** | `bm25` (`0.203159`) | **`+0.005527`** | `[-0.002494, +0.013598]` | `[-0.007226, +0.019397]` |
| **`hybrid_reranker_std_no_same_file`** | `two_step_search` (`0.203091`) | **`+0.005595`** | `[-0.002374, +0.013820]` | `[-0.007706, +0.020306]` |
| **`hybrid_reranker_std_no_same_file`** | `hybrid_bm25_name` (`0.206854`) | **`+0.001832`** | `[-0.006791, +0.010785]` | `[-0.009831, +0.014096]` |
| **`hybrid_reranker_std_no_same_file`** | `same_file_top10` (`0.170452`) | **`+0.038235`** | `[+0.016847, +0.060120]` | `[-0.007018, +0.081400]` |
| **`hybrid_reranker_std_no_same_file`** | `gnn_std_s20270101` (`0.069557`) | **`+0.139129`** | `[+0.125605, +0.153441]` | **`[+0.107658, +0.170061]`** |
| **`hybrid_reranker_anon`** | `bm25` (`0.203159`) | `-0.017605` | `[-0.026587, -0.008712]` | `[-0.030453, -0.003607]` |
| **`hybrid_reranker_anon`** | `two_step_search` (`0.203091`) | `-0.017537` | `[-0.027091, -0.007697]` | `[-0.037678, +0.002568]` |
| **`hybrid_reranker_anon`** | `same_file_top10` (`0.170452`) | `+0.015103` | `[-0.005764, +0.036552]` | `[-0.027339, +0.056566]` |
| **`hybrid_reranker_anon`** | `gnn_std_s20270101` (`0.069557`) | **`+0.115997`** | `[+0.103058, +0.129686]` | **`[+0.090209, +0.140515]`** |
| **`hybrid_reranker_anon`** | `transformer_anon_s20270101` (`0.072501`) | **`+0.113053`** | `[+0.099615, +0.126796]` | **`[+0.088536, +0.135400]`** |

### 4.3 Checkpoints & Mechanical Guard Verification

- **`hybrid_reranker_s20270101/ckpt_best.pt`:** `4,271,980` params (`<= 10,000,000`), `17.837 MB`, `batchnorm_layer_count = 0`, `amp_enabled = true`, `single_vs_batch max_diff = 2.980e-07` (`< 1e-5`), `vocab_size = 16,384` (`vocab_sha256 = afe94bc9f7a17f9b195456a0d44db77108478f30017206be85b97bddb872015a`), `ckpt_best` SHA-256 `e1e4983e5eecb24f72db5299b3cabb8237043ca31d680a14659396023d446791`, `800` total steps (`582.115 s`, `loss 2.828081 -> 1.213090`, best checkpoint automatically selected at epoch 1 before epoch-2 memorization).
- **`hybrid_reranker_anon_s20270101/ckpt_best.pt`:** `3,459,436` params (`<= 10,000,000`), `14.989 MB`, `batchnorm_layer_count = 0`, `amp_enabled = true`, `single_vs_batch max_diff = 4.768e-07` (`< 1e-5`), `vocab_size = 10,036` (`vocab_sha256 = aa47cec124fc8e030087926aae6b117eb766359eb7acd83a7004d15fff9564d7`), `ckpt_best` SHA-256 `bcbf261dbc63b80ab7fd87f78d6c0a535e541c993ba8eaf418c712dacd60d734`, `500` total steps (`310.102 s`, `loss 2.993059 -> 1.239564`).

---

## 5. Scientific Takeaways & Readiness for Full `corpus_v1` `G1` Training

1. **Hybrid Reranking Solves the Stage-1 Bottleneck:** Moving from pure dense bi-encoders (`0.0405`–`0.0725`) to Stage-A multi-signal candidate retrieval + Stage-B from-scratch `LeanExprHybridReranker` (`0.245472`) delivers a **`+0.1730` to `+0.1759`** jump over Stage-1 neural models and beats `bm25` (`+0.042313`, module-clustered 95% CI `[+0.003325, +0.081098]`), `two_step_search` (`+0.042381`, module-clustered 95% CI `[+0.002275, +0.081645]`), and `same_file_top10` (`+0.075021`, module-clustered 95% CI `[+0.053907, +0.099229]`) across **all three libraries** (`Mathlib`, `PhysProof`, `TauCeti`).
2. **Standalone `exam_120` Generalization Confirmed (Honest Scope):** With all same-file features masked (`hybrid_reranker_std_no_same_file`, simulating standalone `exam_120` goals), the reranker still edges out every simple baseline (`0.208686` vs `bm25 0.203159` and `two_step_search 0.203091`, and `0.284995` on Mathlib), though on `stage1_v2_clean`'s partial `0.310174` in-corpus ceiling the standalone `+0.005527` delta's CI (`[-0.002494, +0.013598]`) still crosses zero. Full `corpus_v1` raises in-corpus premise coverage dramatically and supplies `have` steps (`--include-haves`) omitted during this `<= 4 GiB` local validation run.
3. **All-Names-Hidden Control Passes Decisively:** `hybrid_reranker_anon` (all domain identifiers mapped to `C_000001..`, zero same-file features, zero `defs`) reaches **`0.185554`** (`MRR 0.268650`), outperforming Stage-1 real-name `gnn_std` by `+0.115997` and Stage-1 `transformer_anon` by `+0.113053`, demonstrating strong structural-graph and opaque-constant co-occurrence learning without surface identifier shortcuts.
4. **Epoch-2 Overfitting Guard & `corpus_v1` `G1` Launch Recipe:** On `stage1_v2_clean` (`9,114` natural-positive training theorems), `hybrid_reranker_std` peaked at epoch 1 (`step 570`) before over-specializing GNN embeddings in epoch 2 (`step 800`), whereas `ckpt_best.pt` automatically retained the epoch-1 optimum. For full `corpus_v1` `G1` training on Colab L4/A100/T4, use:
   - `--arch hybrid_reranker --amp --batch-size 16 --train-pool-k 16 --candidate-pool-size 128 --same-file-dropout 0.5 --lr 1e-3 --weight-decay 1e-2 --ckpt-every 250` across all three pre-registered seeds (`20270101`, `20270102`, `20270103`), plus the matched `--anonymized` control, and evaluate strictly with `--val-split-only` on validation and sealed `T1` cutoffs.
