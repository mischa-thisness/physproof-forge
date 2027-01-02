# Round 8 Pre-Registered Plan (`ORDER`): Can Neural Networks Recognize Spacetime Orders, Beat MAP-4b, and Distill to a Short Rule?

- **Job / Lane:** Round 8 `ORDER` (`order-1a` training worlds & pre-registered plan; `order-1b` sealed exam & Trap-4 twin generator; `order-2` simple order-invariant baselines; `order-3` permutation-invariant neural architectures; `order-4` adversarial fake search & short-rule distillation)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-order-1a`
- **Date Pre-Registered:** `2027-01-01` (revised after blind plan-critic audit, prior to any model training or sealed-exam evaluation)
- **Training World Generator:** [`campaigns/r8_order_worlds_train.py`](../../campaigns/r8_order_worlds_train.py) (original pre-Stage-1 SHA-256 `332154436b02f40ac5fb8d6ae06100471de438722197c6fc5257a1f491fb5def`; post-Stage-2 `f2` drop-and-resample SHA-256 `4ae67d2553d09ee3beb775de1aea1fba4af477f5d55c4452187093dfb7e958af`, see Section 8 Amendment #7; pure Python `>= 3.10` standard library at module top level, `pyproject.toml` `dependencies = []`, lazy-imported vectorized `numpy`/`torch` fast paths verified against pure-Python reference, on-the-fly seeded generation with zero massive disk dumps)
- **Pre-Training Seal Status:** **SEALED** (original `gemini/r8-order-1b @ 44472e2db885d0e18807c96f39dee0d50563d908`, sealed `2027-01-01T21:20:43Z`, bundle SHA-256 `ea84ff0229bad36cb7238bbc7690cdfc9b23e1203e042ebc48da4a41e1ee6646`; pre-Stage-2 Trap-4 twin skip-edge repair `gemini/r8-order-1b @ 4261cf79db8889d756577dd9d2a0bb274f50130a`, sealed `2027-01-01T23:25:57Z`, `docs/research/2027-01-01_r8_order_exam_sha256.json`, bundle SHA-256 `d5450670685092b496266e7bc085f878369e8bf2be8cc8bae891bfce4b9b2e57`, with `r8_order_exam_worlds.py` and `test_r8_order_exam_worlds.py` byte-for-byte unchanged — see Section 8 Amendment #3). All Section 6.2 hashes are locked prior to Stage-2 training and any sealed-exam evaluation.
- **Compute Policy:** Local GPU / CPU execution under cooperative lock (`0.00 CU` cloud spend unless explicitly authorized by the lead; zero rented machines started by workers; clean-room implementation with zero external copyleft causal-set code).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every numerical result, accuracy curve, dimension error, short-rule score, or adversarial fake produced under this plan is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`). Finite-sample empirical classification or regression on causal orders does **not** constitute a formal Lean 4 proof of the causal-set *Hauptvermutung* or general manifold reconstruction.

---

## 1. Research Questions

Round 8 `ORDER` asks five tightly scoped, falsifiable empirical questions about finite strict partial orders (causal sets) presented solely as unlabeled, uniformly vertex-permuted adjacency matrices:

1. **Recognition (`O1`):** Can permutation-invariant neural networks trained on a fixed set of spacetime and non-spacetime causal-order families recognize **unseen sealed exam families** at $N = 1{,}024$ with strictly lower class-balanced macro-error (`<= 0.7x`) than the best simple order-invariant baseline (given equal motif features and training budget), without degrading on any individual exam family by more than `3` percentage points?
2. **Curvature Discrimination (`O2`):** Under the exact equal-volume 4D flat-slice de Sitter vs. flat Minkowski diamond protocol of `MAP-4b` at $H\tau = 1.00$ (`docs/research/2026-12-31_map4b_single_order_receipt.md`, where the pre-registered $f_2$ ordering-fraction classifier achieved 95% accuracy at **`2,357` events**, 95% CI `[2,049, 2,770]`, grid point `2,560`, Wilson-certified `3,840`), can a permutation-invariant neural network achieve 95% held-out accuracy using **`<= 1,650` events** (with both direct accuracy at `N = 1,650` `>= 0.95` and `N_95` upper 95% CI `< 2,049`)?
3. **Dimension Estimation (`O3`):** At $N = 256$ in **unseen spacetime regions**, can a neural estimator achieve balanced macro-MAE **`<= 0.7x`** both raw and `[2, 5]`-clamped Myrheim–Meyer $d_{\text{MM}}(f_2)$ (while also strictly beating a trained `f2`-only regressor and the constant predictor)?
4. **Short Interpretable Rule (`O4`):** Contingent on `O1` passing with strictly positive gain, can the neural network's gain over the best simple model be distilled **blind to the exam** into an explicit short rule built from **`<= 6` counted poset patterns** and a tiny linear/tree combiner that retains **`>= 80%`** of the neural gain and survives dedicated adversarial fake search (`ORDER-4`)?
5. **No Generator Fingerprint (`O5`):** Do both a dedicated `1a`-vs-`1b` twin-discriminator and the frozen main models remain strictly at chance (`50%`, with 95% CI covering `0.50` AND lying inside `[0.45, 0.55]` for both accuracy and ROC-AUC) on `order-1b`'s independent Trap-4 twin generators, and does full from-scratch shuffled-label retraining stay inside `[0.45, 0.55]`?

---

## 2. Training Worlds (Strictly Separated from the Sealed Exam)

All training, validation, and calibration orders are generated on-the-fly from deterministic SHA-256 seeds across sizes:
$$N \in \{128,\; 256,\; 512,\; 1024,\; 2048\}.$$
This plan specifies **only** the public training families implemented in `campaigns/r8_order_worlds_train.py`. Sealed exam families (`31` total: `18` spacetime + `13` non-spacetime) are developed and held independently by worker `order-1b` and are never inspected, named, or tuned against during training-world design, feature selection, model training, or short-rule distillation.

### 2.1 Spacetime Training Families (`label = 1`)

Each spacetime sample draws $N$ i.i.d. points from the exact normalized $d$-dimensional Lorentzian volume measure $\sqrt{-g}\,d^d x / V(R)$ (equivalent to Poisson sprinkling conditioned on exact dot count $N$) across dimensions $d \in \{2, 3, 4, 5\}$ and four compact region shapes `region ∈ {double_cone, box, ball, slab}` (with slab time-to-space aspect varied across `SLAB_ASPECT_CHOICES = (0.35, 0.45, 0.60, 0.75)` in on-the-fly streaming; default argument `DEFAULT_SLAB_ASPECT = 0.45`):

| Family | Metric & Volume Measure | Causal Relation | Dimensions & Curvatures | Regions |
| :--- | :--- | :--- | :--- | :--- |
| **Flat Minkowski (`flat`)** | $ds^2 = -dt^2 + d\vec{x}^2$, $\sqrt{-g} = 1$ | $\Delta t > \|\Delta \vec{x}\|$ | $d \in \{2, 3, 4, 5\}$, curvature $0$ (incl. exact equal-$d$-volume diamond matching to `dS_d`) | `double_cone`, `box`, `ball`, `slab` |
| **de Sitter (`ds`)** | Flat conformal slicing $ds^2 = (H\eta)^{-2}(-d\eta^2 + d\vec{x}^2)$, $\eta < 0$, $\sqrt{-g} = (-H\eta)^{-d}$ | Conformally flat: $\Delta \eta > \|\Delta \vec{x}\|$ | $d \in \{2, 3, 4, 5\}$, $H\tau \in \{0.5, 1.0, 1.5, 2.0\}$ (exact 4D match to `MAP-4b`) | `double_cone`, `box`, `ball`, `slab` |
| **Anti-de Sitter (`ads`)** | Poincare patch $ds^2 = (L/z)^2(-dt^2 + d\vec{x}_\perp^2 + dz^2)$, $z > 0$ bounded away from $z=0$, $\sqrt{-g} = (L/z)^d$ | Conformally flat: $\Delta t > \sqrt{\|\Delta \vec{x}_\perp\|^2 + \Delta z^2}$ | $d \in \{2, 3, 4, 5\}$, compact scale $\chi \in \{0.5, 1.0, 1.5, 2.0\}$ | `double_cone`, `box`, `ball`, `slab` |

- **Exact 4D MAP-4b Compatibility:** For $d = 4$ `double_cone`, `desitter_diamond_volume(4, h_tau)` and `matched_flat_diamond_length_nd(4, h_tau)` match `campaigns/map4b_single_order_discriminability.py` to $< 10^{-13}$ relative error, with exact equal-volume flat matching $V_{\text{flat}, d}(L_{\text{flat}}) = V_{\text{dS}, d}(H\tau)$ generalized analytically to all $d \in \{2, 3, 4, 5\}$.
- **Finite-Volume Boundary Awareness:** Finite-region Poisson sprinklings exhibit boundary-dominated link statistics in $d \ge 3$ (cf. Boguñá & Krioukov, `arXiv:2610.03247`, abstract-only). Training across four distinct region shapes and varied slab aspect ratios (`0.35..0.75`) and evaluating dimension estimation (`O3`) strictly on unseen regions directly probes whether models learn bulk order structure rather than a single region's boundary signature.
- **Metadata Quarantine:** Coordinates, times, `dim`, `curvature`, `region`, and generator parameters are retained solely as generator-side targets and are stripped before any model sees the input (`to_model_input`).

### 2.2 Non-Spacetime Training Families (`label = 0`)

| Family | Generative Mechanism | Trap-1 `matched=True` Calibration |
| :--- | :--- | :--- |
| **Layered Orders (`layered`)** | Generalized Kleitman–Rothschild random $k$-layered posets ($k \in \{2, 3, 4, 5\}$), adjacent-layer Bernoulli($p$) edges + exact transitive closure | Exact layer-Markov analytical map solving $\mathbb{E}[f_2(N, k, p^*)] = f_2^{\text{target}}$ (fails closed when $f_2^{\text{target}}$ exceeds the Turan/layered ceiling; streaming batch deterministically re-selects from high-$f_2$-capable families when $f_2^{\text{target}} > 0.77125$) |
| **Grown Orders (`transitive_percolation`)** | Rideout–Sorkin sequential growth ($i < j$ linked independently w.p. $p$) + exact transitive closure | Exact pure-birth Markov DP solving $\mathbb{E}[f_2(N, p^*)] = f_2^{\text{target}}$ across the full `(0.002, 0.95)` range |
| **Perturbed + Re-Closed Sprinklings (`perturbed_sprinkling`)** | Start from flat or `dS` sprinkling, randomly delete fraction $q_{\text{del}}$ of Hasse links (`q_del ∈ (0.10, 0.25, 0.40)` varied during streaming) and add fraction $q_{\text{add}}$ of random acyclic shortcuts ($i < j$), then take transitive closure (genuine non-manifold causal defects) | Population-level CRN bisection over `n_cal = 16` fixed calibration seeds quantized to 3 decimal places (`@lru_cache(maxsize=2048)`), asserting post-bisection residual `<= 0.01` |
| **Regular / Lightly Jittered Lattices (`lattice`)** | Integer $\mathbb{Z}^d$ lightcone lattices ($d \in \{2, 3, 4, 5\}$) with temporal aspect ratio $\alpha = \Delta t / \Delta x$ and light uniform jitter (`matched=True` enforces effective jitter `>= 0.02` to break rational-grid ratio ties; deterministic `jitter=0.0` supported for `matched=False`) | Population-level order-statistic calibration of $\alpha^*$ on a fixed reference seed matching $f_2^{\text{target}}$ across `(0.002, 0.95)` |

### 2.3 Known-Bayes-Optimal Synthetic Calibration Tasks (for `ORDER-3`)

Before training on physical causal sets, `ORDER-3` must pass a pre-exam Bayes calibration gate (Section 5.1) on two synthetic strict-poset tasks built into `campaigns/r8_order_worlds_train.py`:

1. **`bayes_2layer_density`:** Balanced 2-layer poset $(N/2, N/2)$ with edge density $p_0$ vs. $p_1$ — exact closed-form Binomial Bayes accuracy (zero Monte Carlo error).
2. **`bayes_2layer_hetero` (matched-$f_2$):** Balanced 2-layer poset $(N/2, N/2)$ where Class 0 has uniform edge probability $\bar{p}$ and Class 1 assigns each bottom vertex an i.i.d. Rademacher latent type $\bar{p} \pm \delta$ (`info["task_label"]` carries integer binary target `0`/`1`). Both classes share the **exact same expected $f_2$** (so an $f_2$-only model sits near 50%), while the exact permutation-invariant Bayes log-likelihood ratio $\Lambda(A)$ achieves $\approx 82\%\text{–}85\%$ across all $N \in \{128, \dots, 2048\}$.

---

## 3. Mandatory Anti-Trap Protections (Fail-Closed)

Every generator, baseline, neural pipeline, and evaluation harness enforces five non-negotiable anti-trap invariants:

1. **Trap 1 — Strict Equal-$N$, Per-Family Matched $f_2$, & Nonlinear Spread Audit (`assert_trap1_matched_comparison`, `audit_f2_distribution_separability`):**
   - Every spacetime-vs.-non-spacetime comparison holds vertex count $N$ strictly identical, with zero artificial lower clamp above `0.002` (originally streaming drew `target_f2 = max(0.002, min(0.95, sp_sample.f2))`; **Pre-Stage-2 Amendment #7 (`2027-01-01`):** replaced with strict drop-and-resample of any spacetime order with `f2 < 0.002` or `f2 > 0.95`, logging rejection count/rate, so `target_f2 == sp_sample.f2` with zero clamping and zero `"almost empty => spacetime"` leak — see Section 8).
   - Tightened per-family AND pooled tolerance: `|mean(f2_space) - mean(f2_fake)| <= 0.008` for `N >= 1,024` (and `<= 0.012` for `N < 1,024`), enforced individually on **every fake family** as well as pooled.
   - Mandatory **`f2`-only nonlinear distribution-separability audit** on every training and exam family pair: out-of-fold 5-fold CV quantile-histogram log-density-ratio ROC-AUC, out-of-fold depth-2 center-distance stump ROC-AUC, linear ROC-AUC, and two-sample KS statistic (`audit_f2_distribution_separability`), so distribution-spread or bimodality leaks are caught even when means match.
2. **Trap 2 — Uniform Label Shuffling, Zero Metadata Leak, & Symmetry/Bandwidth Audit (`to_model_input`, `assert_model_input_stripped`, `validate_no_order_leak`):**
   - Every order passed to any model is uniformly vertex-permuted via Fisher–Yates over $\{0, \dots, N-1\}$ and stripped to a `ModelInputOrder(n_elements, adj)` containing zero coordinates, times, or generator metadata.
   - `validate_no_order_leak` checks **both pooled and per-family** across three independent exact permutation statistics: (a) linear Pearson $r$ between vertex index $i$ and causal rank (`indeg - outdeg`) or topological depth, (b) folded-center Pearson $r$ between $|i - (N-1)/2|$ and causal rank / depth, and (c) exact edge-gap bandwidth $\operatorname{mean}(|i - j| : A_{ij} = 1)$ against the exact uniform-permutation null $(N+1)/3$ with exact 3-term permutation variance — failing closed if any signed $|Z| > 4.0$ or chi-squared excess $> 5.0$.
3. **Trap 3 — No Smooth-Density Fakes (`assert_valid_family_label`):** Uneven smooth sprinkling density in flat Minkowski space is conformally equivalent to a curved spacetime metric and is **never** labeled as a non-spacetime fake (`label = 0`).
4. **Trap 4 — Twin-Generator & Shuffled-Label Fingerprint Controls (Pass Mark `O5`):**
   - **(4a) Dedicated Twin-Discriminator:** Train both `ORDER-3` (same neural architecture class + training recipe) and `ORDER-2` (same feature bank + classifier recipe) directly on binary classification `order-1a` (`label = 0`) vs. `order-1b` independent twin (`trap4_twin_generators.py`, SHA-256 `759c4effda010d9b42a8456e60bf319970cc157e167f5d92a1b842df0d04f0aa`, `label = 1`).
   - **(4b) Main-Model Twin Audit:** Evaluate every frozen main `ORDER-2`/`ORDER-3` model on `1a` vs. `1b` twin using threshold-free **ROC-AUC** and two-sample **KS** shift on output scores.
   - **Sample Size & Dual Equivalence Criterion:** `n_O5 >= 1,000` balanced twin orders **per twin family** (`500` `1a` + `500` `1b` twin) at `N = 1,024` (and `>= 1,000` per twin family at `N = 256` for `O3`). Across all 3 twin families (reporting unadjusted 95% CIs and Holm–Bonferroni family-wise adjusted p-values), **both** accuracy AND ROC-AUC must have 95% CI covering `0.50` **AND** lie within the two-sided equivalence band **`[0.45, 0.55]`**. *(Amended `2027-01-01` before Stage-2 twin/O1 runs — see Section 8 Amendments #1 & #2: drop `"covers 0.50"`, keep entire 95% CI inside `[0.45, 0.55]`, raise twin evaluation size to `4,000` orders = `2,000 + 2,000` per twin family and size, and restrict Trap-4 twin scope explicitly to the 3 twin-implemented families `flat_4d_double_cone`, `ds_4d_double_cone`, and `layered_3` ONLY — not `lattice`, `perturbed_sprinkling`, `transitive_percolation`, or `ads`.)*
   - **Shuffled-Label Control:** Full **from-scratch retraining** (including feature selection, scaler fitting, hyperparameter tuning, and all training epochs on randomly permuted training labels) evaluated on `>= 1,000` balanced held-out orders must have 95% CI covering `0.50` AND lying within **`[0.45, 0.55]`**.
5. **Trap 5 — Strict Partial Order Integrity (`assert_valid_strict_poset`):** Every generated, perturbed, permuted, and adversarially searched matrix is verified to be binary, square, irreflexive ($\operatorname{diag}(A) = 0$), antisymmetric ($A \land A^T = 0$), and transitive ($(A^2 > 0) \le A$).

---

## 4. Model Families, Baselines, Pre-Exam Freeze, and Adversarial Distillation Plan

### 4.1 Simple Order-Invariant Baselines (`ORDER-2` — Full Feature Parity with `ORDER-3`)

To prevent any feature-engineering asymmetry against Pattern-Count neural networks, `ORDER-2` receives the **full order-invariant feature bank** computed strictly from `ModelInputOrder.adj`, trained on the **exact same training/validation budgets** (Section 5.1) with hyperparameters tuned strictly on `val` (zero exam access):

- **Single-invariant references:** Comparable-pair fraction $f_2$ (exact `MAP-4b` threshold rule for `O2`), raw and `[2, 5]`-clamped Myrheim–Meyer dimension $d_{\text{MM}}(f_2)$ (exact benchmark for `O3`), trained `f2`-only nonlinear regressor (secondary `O3` control), 3-chain fraction $f_3$, Hasse link fraction $f_{\text{link}}$, 1-interval fraction $f_{1\text{-int}}$, longest-chain height $h / N$, and cone-root sum $s_{1/4}$.
- **Full multi-invariant feature bank** (incorporating the low-fluctuation graph observables of Eichhorn et al., `arXiv:2605.27514`, abstract-only, PLUS the complete small-motif bank):
  1. Link-degree distribution summary (in/out/total Hasse link degree quantiles & moments),
  2. Symmetrized Hasse-diagram graph Laplacian eigenvalue spectrum summary,
  3. Abundance profile of small $k$-element Alexandrov causal intervals ($N_0, N_1, N_2, N_3, N_4$),
  4. **Full 3-element and 4-element induced sub-poset count bank** (normalized permutation-invariant motif abundances, identical to the base 3-/4-element motif bank available to `ORDER-3` Model #3).
- **Simple model classes:** Regularized Logistic Regression (L1/L2), Decision Tree, and Gradient-Boosted Decision Trees / Stumps (GBDT) for classification; Ridge / GBR for dimension regression.
- **Definition of `best_simple`:** Strictly the **lowest-`val`-error `ORDER-2` model** frozen in the pre-exam manifest (Section 4.3). As an explicit anti-strawman diagnostic, we also report the post-hoc **exam-oracle best `ORDER-2`** model alongside `best_simple`.

### 4.2 Permutation-Invariant Neural Architectures (`ORDER-3`)

`ORDER-3` trains three distinct permutation-invariant neural families, each subject to **four** hard engineering invariants:
- **Parameter budget:** Strictly `<= 10,000,000` (`<= 10M`) trainable parameters per model.
- **Batch-leak ban (`[C10]`):** `BatchNorm` and ALL batch-dependent evaluation-time statistics are **explicitly banned** (only `LayerNorm`, `RMSNorm`, or per-graph normalization permitted). Every model must pass a **single-vs-batched parity test** $\max_i |f(\text{batch})_i - f([x_i])| \le 10^{-5}$ at `N = 1,024`.
- **Verified permutation invariance:** Automated pre-training and post-training unit check confirming $\max_{\pi} |f(P_\pi A P_\pi^T) - f(A)| \le 10^{-5}$ across **`>= 10` orders × `>= 10` random vertex permutations at `N = 1,024`** (strictly zero node-index positional encodings!).
- **Multi-seed replication:** Every architecture is trained from scratch across **3 independent random seeds** (`model_seeds = (20270101, 20270102, 20270103)`).

The three architecture families are grouped cleanly into **pure-adjacency** vs. **pattern-count** models (reported **separately** so any neural gain from raw graph message passing/attention vs. motif features is completely transparent):

1. **Pure-Adjacency Model #1 — Dual-Graph Message Passing Network (MPNN):** Jointly passes directional messages along four edge channels derived solely from `adj` — full causal future (`A`), full causal past (`A^T`), Hasse future links (`H`), and Hasse past links (`H^T`) — initialized from strictly permutation-invariant vertex degrees/depths and aggregated via permutation-invariant multi-stat readout (mean, std, max, and attention pooling).
2. **Pure-Adjacency Model #2 — Relation-Biased Graph Attention Transformer:** Full self-attention over vertices with strictly zero positional embeddings and learned per-head pairwise attention biases indexed by the 6-way causal relation type between $(i, j)$: `{self, future_link, past_link, future_nonlink, past_nonlink, spacelike}`.
3. **Motif Model #3 — Pattern-Count / Subgraph-Statistic Network:** Computes permutation-invariant multi-scale profiles of local interval abundances and small induced sub-poset counts ($k \le 5$) per vertex/graph, processed by a permutation-invariant DeepSets/MLP network (`<= 10M` params) bridging directly into `ORDER-4` short-rule distillation.

### 4.3 Mandatory Pre-Exam Freeze Manifest & 3-Seed Aggregation (`[C5]`)

Before **any** one-shot sealed-exam run is executed, a **pre-exam freeze manifest** (`docs/research/2027-01-01_r8_order_freeze_manifest.json`) MUST be committed to Git recording:
1. The SHA-256 hash of every frozen `ORDER-2` baseline, every `ORDER-3` neural checkpoint (all 3 seeds), and the exam-blind distilled `ORDER-4` short rule;
2. The **single `val`-selected primary architecture** for each task (`O1`, `O2`, `O3`) and the single frozen `best_simple` (`ORDER-2`) model;
3. Fixed decision thresholds calibrated strictly on `val` / `cal`.

**3-Seed Aggregation Rule (Zero Best-of-9 Selection on Exam):** For the single `val`-selected primary architecture on each task, the primary reported metric is the **mean error (or MAE) across all 3 independent seeds**, with the **3-seed probability ensemble** and **all 3 individual seeds** reported transparently alongside. Picking the best seed or best architecture post-hoc on the sealed exam is strictly prohibited. Pure-adjacency neural models (#1 / #2) and Motif Model #3 are reported separately in all `O1` tables.

### 4.4 Exam-Blind Short-Rule Distillation & Adversarial Fake Search (`ORDER-4`)

1. **Exam-Blind Short-Rule Distillation (`O4`):**
   - Distilled **100% blind to the sealed exam** strictly from training/validation worlds and committed inside the pre-exam freeze manifest BEFORE exam evaluation.
   - **Hard Prerequisite:** `O1` MUST PASS with strictly positive neural gain `gain_net = E_best_simple - E_net > 0` (paired 95% bootstrap CI lower bound `> 0`); otherwise `O4` is graded **`FAIL / N/A`**.
   - **Strict Short-Rule Grammar:**
     - **1 counted pattern** = 1 explicitly defined scalar normalized count of an induced sub-poset ($k \le 5$), $k$-element Alexandrov interval ($k \le 5$), or Hasse link-degree statistic (strictly permutation-invariant, computable from `adj` alone). Maximum **`<= 6` patterns**.
     - **Combiner** = EITHER a single linear threshold $w_0 + \sum_{j=1}^{m} w_j \phi_j > 0$ (`<= 7` floating-point constants) OR a single shallow decision tree of depth `<= 3` (`<= 7` internal splits).
2. **Pre-Registered Adversarial Fake Search (`ORDER-4`):**
   - Targets **BOTH** the winning frozen `ORDER-3` neural network **AND** the distilled `<= 6`-pattern short rule **independently**.
   - **Minimum Search Budget per Target at `N = 1,024`:** `>= 3` independent restarts (`adv_seeds = (20270401, 20270402, 20270403)`) × `>= 4` distinct non-spacetime seed families × `>= 1,000` valid strict-poset evaluations per restart (`>= 12,000` valid evaluations per target), every candidate checked by `assert_valid_strict_poset` (Trap 5) and held within Trap-1 matched `f2` tolerance (`<= 0.008` of the target spacetime `f2`).
   - **Positive Calibration Control:** Before attacking `ORDER-3` or the short rule, the identical search engine MUST achieve **`>= 90%` fooling rate** against a naive `f2 + f3` baseline classifier (verifying the adversarial search is genuinely potent).
   - **Explicit Non-Spacetime Preservation Constraint:** Every adversarial trajectory MUST preserve a hard non-manifold invariant strictly incompatible with any continuum $d \in [2, 5]$ sprinkling at $N = 1,024$ (originally illustrated with bounded poset height `h <= 6`, fixed non-manifold layered skeleton, or non-zero certified topological defect invariant; **Pre-Stage-2 Amendment #4 (`2027-01-01`):** bare `h <= 6` is withdrawn as a certified-fake criterion because genuine 4D/5D slabs and 5D boxes at $N = 1,024$ have $h \in [3, 6]$; every certified adversarial fake must instead satisfy an explicit non-spacetime structural certificate strictly separated from genuine spacetime sprinklings at the same `(N, f2)` — see Section 8) so the optimizer cannot trivially morph a fake back into a genuine spacetime sprinkling.
   - **Exact Survival Criterion:** **`0` certified non-spacetime fakes** reaching `p >= 0.50` (positive spacetime prediction) across all restarts and seed families, reporting `max_p`, median `p`, and fooling rate transparently for every seed family and restart.

---

## 5. Pre-Registered Abort Gates & Pass Marks (`O1`–`O5`)

### 5.1 Pre-Exam Abort Gates & Fixed Sample Budgets

Before committing the pre-exam freeze manifest or touching the sealed exam, ALL four pre-exam gates must pass:

1. **Known-Bayes Calibration Gate (`ORDER-3`):** On both `bayes_2layer_density` and matched-`f2` `bayes_2layer_hetero` at `N = 256` (`1,000` held-out orders each), every candidate `ORDER-3` architecture must reach within **`<= 2.0 percentage points`** of the exact analytical/MC Bayes-optimal accuracy (and exceed the ~50% `f2`-only baseline on `bayes_2layer_hetero`). Failure halts physical training until the architecture bug is fixed.
2. **Permutation & Batch-Independence Gate (`[C10]`):** Pre- and post-training verification that $\max_\pi |f(P_\pi A P_\pi^T) - f(A)| \le 10^{-5}$ and $\max_i |f(\text{batch})_i - f([x_i])| \le 10^{-5}$ across `>= 10` orders × `>= 10` permutations at `N = 1,024`.
3. **Trap 1 + Trap 2 + Trap 5 Training-Stream Gate:** `assert_valid_strict_poset`, `validate_no_order_leak` (pooled + per-family, linear + folded + edge-gap), `assert_trap1_matched_comparison` (per-family `<= 0.008` at `N >= 1,024`, `<= 0.012` at `N < 1,024`), and `audit_f2_distribution_separability` verified on validation streams.
4. **Fixed Equal `train` / `val` Sample Budgets (Identical Across `ORDER-2` and `ORDER-3`):**
   - `train` (per balanced pass, on-the-fly): `4,000` orders/size for `N ∈ {128, 256, 512}`, `2,000` orders at `N = 1,024`, `1,000` orders at `N = 2,048` (50/50 spacetime/fake, matched $f_2$).
   - `val` (strictly disjoint seeds, frozen for model selection & threshold calibration): `1,000` balanced orders at `N = 256`, `1,000` balanced orders at `N = 1,024`, `400` balanced orders at `N ∈ {128, 512, 2048}`.

### 5.2 Pre-Registered Pass Marks (`O1`–`O5`)

A pass mark is satisfied **only** if its exact numerical criterion and statistical uncertainty bound are met on the sealed evaluation without post-hoc threshold adjustment:

- **`O1` (Recognition — Class-Balanced Family Macro-Error at `N = 1,024`):**
  - Primary metric across the `31` sealed exam families (`18` spacetime + `13` non-spacetime):
    $$E = \frac{1}{2}\!\left(\frac{1}{18}\sum_{f \in \mathcal{F}_{\text{space}}} \text{err}_f\right) + \frac{1}{2}\!\left(\frac{1}{13}\sum_{f \in \mathcal{F}_{\text{fake}}} \text{err}_f\right)$$
    (unweighted 31-family average reported transparently alongside; `O1` must pass on class-balanced `E` and disclose both).
  - Exact pass criteria (all three required):
    1. `E_net <= 0.7 * E_best_simple` (using 3-seed mean of `val`-selected primary architecture vs. `val`-selected `best_simple` from `ORDER-2`; pure-adjacency vs. motif models reported separately; exam-oracle best `ORDER-2` reported alongside as anti-strawman check),
    2. **Class-stratified paired two-level bootstrap** (`B = 10,000`, `bootstrap_seed = 20270199`: resample `18` spacetime families + `13` fake families with replacement, and paired identical order indices within each drawn family for `net` and `best_simple`): upper 95% CI bound of `E_net / E_best_simple < 1.0` **AND** upper 95% CI bound of `E_net - E_best_simple < 0.0`,
    3. Per-family non-regression: `∀ f ∈ {1..31}, err_net(f) - err_best_simple(f) <= 0.03` (`<= 3` percentage points).
  - **Mandatory `O1` Worst-Family Reporting Rule (Pre-Stage-2 Amendment #6, `2027-01-01`):** Never write `"recognizes"` without printing the worst fake-family false-positive rate right beside the headline score.

- **`O2` (Curvature — 4D, `Hτ = 1.00`, Exact `MAP-4b` Protocol):**
  - Exact pre-registered size grid including `N = 1,650` directly:
    $$N \in \{128,\; 256,\; 512,\; 1024,\; 1280,\; 1500,\; 1650,\; 2048,\; 2560\}.$$
  - Exact `MAP-4b` split & calibration protocol verbatim: `M_cal = 200` orders/class (`400` total) for threshold calibration, `M_test = 500` orders/class (`1,000` total, balanced 50/50) for held-out testing at each $N$, strictly disjoint seeds, thresholds fit strictly on `cal`.
  - Exact pass criterion (ALL required):
    1. Probit-interpolated `N_95_interp <= 1,650` (vs. `MAP-4b`'s `2,357`) with 95% CI upper bound **`N_95_hi < 2,049`** (strictly below `MAP-4b`'s 95% CI lower bound `[2,049, 2,770]`),
    2. Direct held-out test accuracy at `N = 1,650` satisfies **`A_hat(1650) >= 0.95`** (reporting `N_95_wilson_lb` transparently alongside),
    3. Two mandatory `O2` sanity checks on the winning model at `N = 1,650`:
       - **(a) Flat-vs-flat null control (`Hτ = 0.00`):** `500 + 500` held-out orders with accuracy & ROC-AUC 95% CIs covering `0.50` and lying inside `[0.45, 0.55]`;
       - **(b) Cross-generator parity check:** Evaluate the exact frozen `O2` model on `order-1b`'s independent Trap-4 twin `flat` vs. `dS_4(Hτ = 1.00)` at `N = 1,650` (`500 + 500` orders), verifying accuracy agrees with `order-1a` test accuracy (overlapping 95% CIs and `>= 0.95` or within `<= 2.0 pp`).
  - **Mandatory `O2` Simple-Model Comparison Rule (Pre-Stage-2 Amendment #5, `2027-01-01`):** Always report the best `ORDER-2` simple baseline with the exact same confidence interval alongside every neural model; only write `"the network can / adds signal"` if the neural model beats the best simple baseline, otherwise explicitly conclude `"counting small patterns is enough"`.

- **`O3` (Dimension — `N = 256` in Unseen Spacetime Regions):**
  - Evaluation set: Unseen spacetime regions from the sealed exam (`order-1b`) PLUS held-out non-diamond aspect/shape controls, balanced macro-average over all `(region, dim)` cells for `d ∈ {2, 3, 4, 5}` with **`>= 200` orders per `(region, dim)` cell**.
  - Exact pass criteria (ALL required):
    1. `MAE_net <= 0.7 * MAE_MM_raw` (raw unclamped Myrheim–Meyer `d_MM(f2)`),
    2. `MAE_net <= 0.7 * MAE_MM_clamped` (`[2, 5]`-clamped `clip(d_MM(f2), 2.0, 5.0)`; also report rounded discrete parity if discrete predictions are evaluated),
    3. Paired 95% bootstrap CI (`B = 10,000`, `bootstrap_seed = 20270199`) on `MAE_net / MAE_MM` stays strictly `< 1.0` under both raw and clamped `d_MM`,
    4. Strictly beats both a trained `f2`-only nonlinear regressor (`MAE_net < MAE_f2_reg`) AND the constant predictor `d_hat = 3.5` (`MAE_net < 1.00`).
  - **Mandatory `O3` Simple-Model Comparison Rule (Pre-Stage-2 Amendment #5, `2027-01-01`):** Always report the best `ORDER-2` simple baseline with the exact same confidence interval alongside every neural model; only write `"the network can / adds signal"` if the neural model beats the best simple baseline, otherwise explicitly conclude `"counting small patterns is enough"`.

- **`O4` (Short Rule — Exam-Blind Distillation + Adversarial Survival):**
  - Hard prerequisite: **`O1` PASS** with `gain_net = E_best_simple - E_net > 0` (paired 95% CI `> 0`); otherwise `O4 = FAIL / N/A`.
  - Exact pass criteria: Exam-blind frozen rule using `<= 6` scalar normalized counted poset patterns ($k \le 5$) and a single linear threshold (`<= 7` floats) or depth-`<= 3` tree (`<= 7` splits) keeps **`>= 80%`** of neural gain over `best_simple` on the sealed exam AND achieves **`0` surviving certified adversarial fakes** under the pre-registered `ORDER-4` search (Section 4.4).

- **`O5` (No Fingerprint — Fail-Closed Master Prerequisite):**
  - *Original pre-registered mark (kept verbatim for auditability):* Trap 4a (dedicated `1a`-vs-`1b` twin-discriminator across `ORDER-2` and `ORDER-3`), Trap 4b (main-model threshold-free ROC-AUC + KS shift on `1a` vs. `1b` twin), and from-scratch shuffled-label control ALL end at `50%` with 95% CI covering `0.50` AND lying inside `[0.45, 0.55]` (`n_O5 >= 1,000` per twin family at `N = 1,024` and `N = 256`; Holm family-wise disclosure across all 3 twin families). **Fail-closed: if `O5` fails, nothing else counts.**
  - **Pre-Stage-2 Amendment #1 (`2027-01-01`, before Stage-2 twin / `O1` runs):** Keep `"the whole 95% confidence interval lies inside [0.45, 0.55]"` for both accuracy and ROC-AUC, **drop** `"covers 0.50"` (still reported alongside the original v1 verdict as informational `legacy_o5_v1_pass`), and raise the twin evaluation sample size from `1,000` to **`4,000` orders per twin family and size (`2,000` `1a` + `2,000` `1b`)** — see Section 8 Amendment #1 for the full statistical justification.
  - **Explicit Trap-4 Twin Scope (Pre-Stage-2 Amendment #2, `2027-01-01`):** Trap-4 dual twins in `trap4_twin_generators.py` exist for the **3 twin-implemented families ONLY**: `flat_4d_double_cone`, `ds_4d_double_cone`, and `layered_3` (`trap4_twin_families = 3`). They do **NOT** cover `lattice`, `perturbed_sprinkling`, `transitive_percolation`, `ads`, or non-4D / non-`double_cone` geometries; passing `O5` certifies zero detectable generator fingerprint on those 3 twin-implemented families plus from-scratch shuffled-label controls, and must never be overstated as covering untwinned families (`lattice`, `perturbed_sprinkling`, etc.).
  - **Shuffled-Label Control Scope & Amendment #8 (`2027-01-02T01:10Z`):** With jointly shuffled labels, this control finds labels that leak through the pipeline or orders that stand in both halves. It does NOT find traces that a generator leaves in its orders. Only the twins (Trap 4) test that, and only for the three families that have twins (`flat_4d_double_cone`, `ds_4d_double_cone`, `layered_3`). See Section 8 Amendment #8 for the full post-Run-1 disclosure, pre-registered seeds (`20270501`, `20270502`, `20270503`), one-run rule, planted-leak negative control, and `4,000`-order `O2` flat-vs-flat null control.

### 5.3 Explicit `PASS` / `FAIL` / `INCONCLUSIVE` Outcome Definitions

- **`INVALID / FAIL-CLOSED`:** Any `O5` failure (4a, 4b, or shuffled-label control), any Trap 1–5 guard violation, or any violation of the pre-exam freeze manifest voids ALL other pass marks (`O1`–`O4`).
- **Per-Mark Grading (only if `O5 == PASS`):**
  - **`PASS`:** Every numerical threshold, CI bound, and sanity control for that mark is strictly satisfied.
  - **`INCONCLUSIVE`:** Point estimate crosses the target mark (e.g., `E_net <= 0.7 * E_best_simple` or `N_95_interp <= 1,650`) while the corresponding 95% CI spans the boundary (never overrides `O5 == FAIL`, never overrides a sanity-control failure, and never overrides a per-family `> 3 pp` regression).
  - **`FAIL`:** Point estimate misses the target mark, OR a mandatory sanity/calibration control fails, OR (for `O4`) `O1` did not pass with positive gain or `>= 1` certified adversarial fake succeeds.
- Every failed run, architecture, seed, and surviving adversarial fake MUST be reported in full.

---

## 6. Deterministic Seeds & Pre-Training Hash Lock

### 6.1 Explicit Seed Schedule

All data generation uses `derive_world_seed` under domain `ORDER_SEED_DOMAIN = "R8-ORDER-2027-01-01"` with strictly disjoint split tags:

| Role | Split Tag / Seed Specification | Notes |
| :--- | :--- | :--- |
| **Training stream** | `split = "train"`, batch seeds `100001..199999` | On-the-fly balanced Trap-1+2+5 streams |
| **Validation stream** | `split = "val"`, batch seeds `200001..209999` | Model selection, `ORDER-2` tuning & early stopping only |
| **Calibration split (`O2`, baselines)** | `split = "cal"`, batch seeds `300001..399999` | Threshold / scaler fitting strictly disjoint from test |
| **Internal test split (`O2`, Bayes)** | `split = "test"`, batch seeds `400001..499999` | Held-out internal checks |
| **Neural training seeds (`ORDER-3`, 3 runs)** | `model_seeds = (20270101, 20270102, 20270103)` | 3 independent weight initializations & batch shuffles |
| **Bootstrap CI resampling (`O1`, `O3`, `O5`)** | `bootstrap_seed = 20270199`, `B = 10,000` resamples | Class-stratified paired two-level bootstrap |
| **Adversarial search (`ORDER-4`)** | `adv_seeds = (20270401, 20270402, 20270403)` | `>= 3` restarts × `>= 4` seed families × `>= 1,000` evals |

### 6.2 Sealed Generator & Holdout Hash Lock (Locked Prior to Training)

- **Original Worker-B Seal Manifest Commit (Pre-Stage-1):** `gemini/r8-order-1b @ 44472e2db885d0e18807c96f39dee0d50563d908` (`docs/research/2027-01-01_r8_order_exam_sha256.json`, sealed `2027-01-01T21:20:43Z`)
- **Pre-Stage-2 Revised Seal Manifest Commit (`layered_3` Trap-4 Twin Skip-Edge Fix Only):** `gemini/r8-order-1b @ 4261cf79db8889d756577dd9d2a0bb274f50130a` (`docs/research/2027-01-01_r8_order_exam_sha256.json`, sealed `2027-01-01T23:25:57Z`; `r8_order_exam_worlds.py` and `test_r8_order_exam_worlds.py` byte-for-byte unchanged — see Section 8 Amendment #3)

| Artifact | Owner | Original SHA-256 (`44472e2d` / `e8af30c55`) | Active Pre-Stage-2 SHA-256 (`4261cf79` / Stage-2 fix) |
| :--- | :--- | :--- | :--- |
| Training world generator (`campaigns/r8_order_worlds_train.py`) | `order-1a` | `332154436b02f40ac5fb8d6ae06100471de438722197c6fc5257a1f491fb5def` | `4ae67d2553d09ee3beb775de1aea1fba4af477f5d55c4452187093dfb7e958af` *(interim `0db0b12`: `56a0c6ad37b98f0bd0cd864814d9ba949a855d0759a33a8acca48a7672226da0`)* |
| Sealed exam generator (`r8_order_exam_worlds.py`) | `order-1b` | `c834e1dedf14433a78bd4ae2e53a43389d815d30da74c4584297118b869dcdc5` | `c834e1dedf14433a78bd4ae2e53a43389d815d30da74c4584297118b869dcdc5` **(UNTOUCHED)** |
| Independent Trap-4 twin generator (`trap4_twin_generators.py`) | `order-1b` | `759c4effda010d9b42a8456e60bf319970cc157e167f5d92a1b842df0d04f0aa` (`34,650` B) | `2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386` (`34,307` B) |
| Sealed exam test suite (`test_r8_order_exam_worlds.py`) | `order-1b` | `8d1f703d80810af5a3a71634f5e3eae71403f48b95a4357807787d1aa9e36e18` | `8d1f703d80810af5a3a71634f5e3eae71403f48b95a4357807787d1aa9e36e18` **(UNTOUCHED)** |
| Sealed bundle (`bundle_sha256` rollup) | `order-1b` | `ea84ff0229bad36cb7238bbc7690cdfc9b23e1203e042ebc48da4a41e1ee6646` | `d5450670685092b496266e7bc085f878369e8bf2be8cc8bae891bfce4b9b2e57` |

---

## 7. Verified Citations & Provenance

Every external and internal reference cited in this plan was opened directly before inclusion:

1. **MAP-4b Internal Plan & Receipt (full files opened):**
   - `docs/research/2026-12-31_map4b_single_order_plan.md` (commit `c8f297377922a6f5c2baf0d976c2a95a743766f7`).
   - `docs/research/2026-12-31_map4b_single_order_receipt.md` (raw JSON `docs/research/2026-12-31_map4b_single_order_raw_output.json`, SHA-256 `d73bab46a1e05a38e5f6797396f725e25724ce603bdc8c3e5b9f86a2fe1df7a2`; establishes the `MAP-4b` 4D $H\tau = 1.00$ benchmark of `2,357` events, 95% CI `[2,049, 2,770]`).
2. **A. Eichhorn, H. Mack, K. T. Le, and F. Wagner (2026-05-26):** *Charting causal set configuration space with graph observables*, `arXiv:2605.27514` (**abstract-only opened** via `https://arxiv.org/abs/2605.27514`).
3. **M. Boguñá and D. Krioukov (2026-10-02):** *Sampling biases in sprinkled causal sets*, `arXiv:2610.03247` (**abstract-only opened** via `https://arxiv.org/abs/2610.03247`).
4. **S. Surya (2019):** *The causal set approach to quantum gravity*, *Living Reviews in Relativity*, DOI `10.1007/s41114-019-0023-1`, `arXiv:1903.11544` (**abstract-only opened** via `https://arxiv.org/abs/1903.11544`).
5. **D. P. Rideout and R. D. Sorkin (1999):** *A Classical Sequential Growth Dynamics for Causal Sets*, *Phys. Rev. D* 61, 024002, DOI `10.1103/PhysRevD.61.024002`, `arXiv:gr-qc/9904062` (**abstract-only opened** via `https://arxiv.org/abs/gr-qc/9904062`).
6. **D. J. Kleitman and B. L. Rothschild (1975):** *Asymptotic enumeration of partial orders on a finite set*, DOI `10.1090/s0002-9947-1975-0369090-9` (**CrossRef bibliographic record opened**).

---

## 8. Pre-Stage-2 Amendment Log (`2027-01-01`, Before Stage-2 Twin / `O1` Runs)

All seven amendments below were recorded on **`2027-01-01`** after the Stage-1 1/10th-scale pilot (`docs/research/2027-01-01_r8_order_stage1_pilot_receipt.md`, commit `2f2ffc281`) and independent adversarial plan/code review, **strictly prior to starting any Stage-2 twin re-verification, Stage-2 `O1` training, or Stage-3 sealed-exam evaluation**. Original pre-registered text in Sections 1–6 is preserved verbatim above for full auditability.

### Amendment 1 (`2027-01-01`) — `O5` Pass Mark & Twin Sample Size (`4,000` Orders per Twin Family & Size)
- **Original Mark (preserved verbatim in §1, §3 #4, §5.2):** Both accuracy and ROC-AUC 95% CIs must cover `0.50` AND lie inside `[0.45, 0.55]`, with `n_O5 >= 1,000` balanced twin orders (`500 + 500`) per twin family.
- **Amended Mark (active for Stage 2 & Stage 3):**
  1. **Keep** the two-sided equivalence criterion: **the whole 95% confidence interval lies inside `[0.45, 0.55]`** (`ci_low >= 0.45 and ci_high <= 0.55`) for both accuracy and ROC-AUC.
  2. **Drop** the `"covers 0.50"` conjunction requirement from the pass gate (still computed and reported transparently alongside every cell as the informational field `legacy_o5_v1_pass`).
  3. **Raise sample size** from `1,000` to **`4,000` held-out evaluation orders per twin family and size (`2,000` `1a` + `2,000` `1b`)** (with strictly disjoint Trap-4a discriminator training splits of `500 + 500 = 1,000` pairs so every Trap-4a held-out test and every Trap-4b frozen-model check evaluates the full `2,000 + 2,000 = 4,000` orders).
- **Exact Statistical Reason:** At `1,000` balanced orders (`500 + 500`), the 95% ROC-AUC confidence interval half-width at true `AUC = 0.50` is `~0.036` (`SE ≈ 0.0183`, `1.96 × SE ≈ 0.0358`). Even for **identical** generators (`true AUC = 0.50`), a single cell fits its entire 95% CI inside `[0.45, 0.55]` only when $|\widehat{\text{AUC}} - 0.50| \lesssim 0.014$, which happens only `~53–57%` of the time per cell — and across `3` twin families × `2` sizes × `3` models (`18` Trap-4a cells, or `36` combined cells) passes **`< 0.3%`** of the time purely from sampling width, plus combining `"covers 0.50"` multiplies false rejections under large-`N` multiple testing. At **`4,000` orders (`2,000 + 2,000`)**, the 95% ROC-AUC CI half-width tightens to `~0.018` (`SE ≈ 0.0091`): a genuinely identical generator (`true AUC = 0.50`) passes all `36` equivalence cells **`~99%`** of the time, while a leaky generator with `true AUC = 0.55` still fails **`~98%`** of the time (`Φ(-1.96) ≈ 2.5%` false-pass rate).

### Amendment 2 (`2027-01-01`) — Explicit Trap-4 Twin Family Scope
- Stated explicitly beside `O5` in §5.2 and §3 #4: Trap-4 independent dual twins in `trap4_twin_generators.py` exist for the **3 twin-implemented families ONLY**:
  1. `flat_4d_double_cone` (4D flat Minkowski causal diamond),
  2. `ds_4d_double_cone` (4D flat-slice de Sitter causal diamond, $H\tau = 1.0$), and
  3. `layered_3` (3-layer Kleitman–Rothschild random layered poset).
- Trap-4 dual twins do **NOT** cover `lattice`, `perturbed_sprinkling`, `transitive_percolation`, `ads`, or non-4D / non-`double_cone` geometries. Every Stage-2 and Stage-3 report must explicitly state this 3-family twin scope when summarizing `O5`.

### Amendment 3 (`2027-01-01`) — `layered_3` Twin Repair Hash Audit Log
- During Stage-1 pilot verification (`docs/research/2027-01-01_r8_order_stage1_pilot_receipt.md`), `O5` caught a 100% (`AUC = 1.0000`) spec discrepancy on `layered_3`: the independent twin file `trap4_twin_generators.py` drew direct non-adjacent `L0 -> L2` skip edges (`pos02`) in addition to adjacent-layer edges, whereas the pre-registered §2.2 specification and `campaigns/r8_order_worlds_train.py` draw adjacent-layer Bernoulli($p$) edges (`L0 -> L1`, `L1 -> L2`) plus exact transitive closure.
- `trap4_twin_generators.py` (the Trap-4 twin generator repaired to match `order-1a`'s adjacent-layer spec) was fixed in `gemini/r8-order-1b @ 4261cf79db8889d756577dd9d2a0bb274f50130a` (`2027-01-01T23:25:57Z`) to remove the extra `L0 -> L2` skip edges, while the sealed exam generator **`r8_order_exam_worlds.py`** (`1b`) and **`test_r8_order_exam_worlds.py`** were **completely untouched** (byte-for-byte identical hashes):
  - **`trap4_twin_generators.py` SHA-256:**
    - Old (`44472e2db885d0e18807c96f39dee0d50563d908`, `2027-01-01T21:20:43Z`, recorded in plan commit `e8af30c55`): `759c4effda010d9b42a8456e60bf319970cc157e167f5d92a1b842df0d04f0aa` (`34,650` bytes)
    - New (`4261cf79db8889d756577dd9d2a0bb274f50130a`, `2027-01-01T23:25:57Z`): `2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386` (`34,307` bytes)
  - **Seal manifest `bundle_sha256` (`docs/research/2027-01-01_r8_order_exam_sha256.json`):**
    - Old (`44472e2db885d0e18807c96f39dee0d50563d908`): `ea84ff0229bad36cb7238bbc7690cdfc9b23e1203e042ebc48da4a41e1ee6646`
    - New (`4261cf79db8889d756577dd9d2a0bb274f50130a`): `d5450670685092b496266e7bc085f878369e8bf2be8cc8bae891bfce4b9b2e57`
  - **Unchanged sealed exam files (byte-for-byte identical):**
    - `r8_order_exam_worlds.py`: `c834e1dedf14433a78bd4ae2e53a43389d815d30da74c4584297118b869dcdc5` (`93,167` bytes)
    - `test_r8_order_exam_worlds.py`: `8d1f703d80810af5a3a71634f5e3eae71403f48b95a4357807787d1aa9e36e18` (`18,571` bytes)

### Amendment 4 (`2027-01-01`) — `ORDER-4` Certified Non-Spacetime Invariant Fix (Withdraw Bare `h <= 6`)
- Bare longest-chain height `h <= 6` is **invalid** as a standalone `"certified fake"` predicate at `N = 1,024`: genuine 4D/5D slabs and 5D boxes at `N = 1,024` routinely have longest-chain height `h ∈ [3, 6]`.
- Every `ORDER-4` adversarial fake counted as a certified non-spacetime counterexample MUST instead carry an explicit non-spacetime structural certificate whose height/structure is **strictly separated** from genuine spacetime sprinklings at the exact same `(N, f2)` — for example, a bipartite poset (`h <= 2`) at high `f2` where every continuum $d \in [2, 5]$ sprinkling at `(N, f2)` has strictly larger height, or an explicit non-manifold construction provably/structurally outside the genuine spacetime `(N, f2)` height and interval support.

### Amendment 5 (`2027-01-01`) — Mandatory `O2` & `O3` Simple-Model Comparison & Wording Rule
- On both `O2` (curvature discrimination) and `O3` (dimension estimation), every report and table MUST display the **best `ORDER-2` simple baseline with the exact same confidence interval** directly alongside every neural model.
- **Binding Conclusion Rule:** Only write `"the network can / adds signal"` if the neural model beats the best simple `ORDER-2` baseline (not merely raw $f_2$ or $d_{\text{MM}}$); otherwise explicitly conclude **`"counting small patterns is enough"`**.

### Amendment 6 (`2027-01-01`) — Mandatory `O1` Worst-Family Reporting Rule
- On `O1` (spacetime recognition), never write `"recognizes"` without printing the **worst fake-family false-positive rate** directly beside the headline class-balanced score (e.g., if `lattice` or another fake family has a high false-positive rate, that worst-family false-positive rate must appear right beside the headline number).

### Amendment 7 (`2027-01-01`) — Trap-1 `f2 ∈ [0.002, 0.95]` Drop-and-Resample Rule (Zero Floor Clamping)
- **Bug Caught Before Stage 2:** Clamping `target_f2 = max(0.002, min(0.95, sp_sample.f2))` in paired streaming allowed very sparse spacetime orders (notably `N = 256` 5D de Sitter slabs with $H\tau \in \{1.5, 2.0\}$, where $f_2 \in [0, 0.0013]$) to keep `sp_sample.f2 < 0.002` while forcing every paired fake order up to `target_f2 = 0.002`, creating an `"almost empty (f2 < 0.002) => spacetime"` shortcut.
- **Binding Fix (`campaigns/r8_order_worlds_train.py`, SHA-256 `4ae67d2553d09ee3beb775de1aea1fba4af477f5d55c4452187093dfb7e958af`):** Paired generators (`_iter_stratified_pairs`, `generate_stratified_matched_batch`, `iter_balanced_training_batch`) MUST **drop and deterministically resample** any spacetime draw with `f2 < 0.002` or `f2 > 0.95` (retrying deterministically with `extra=f"b{batch_seed}_c{curv}_a{aspect}_r{retry}"`, resampling the spacetime config if an individual slice stays below `0.002`, and raising `RuntimeError` fail-closed if impossible after retries), recording the exact rejection count and rejection rate (`f2_rejection_stats`). Clamping `target_f2` is banned (`target_f2 = sp_sample.f2` identically on every accepted pair).

### Amendment 8 (`2027-01-02T01:10Z`) — Jointly-Shuffled-Label Control, Planted-Leak Negative Control, & `4,000`-Order `O2` Flat-vs-Flat Null Control
- **Full Transparency Disclosure (Post-Run-1 Amendment):** The prior train-only shuffled-label control ran during Stage-2 Local (`campaigns/r8_order_stage2_local.py`, commit `81eb5f03457409a47e89ca0ada8ad60648aedae2`, completed `2027-01-02T00:38:01Z`, `r8_order_stage2_local_raw.json` SHA-256 `ddaba19336c8de3f25f7434172172c817f0ce38825afcc3334335e3141f6c7e3`) and **its result was known when this amendment was written**:
  1. `order2_logistic_l2` (`n_shuffles = 5`, `n_test = 1,000` real validation labels): **PASS** under Student-$t$ `strict=True`, mean accuracy **`0.5164`**, 95% Student-$t$ CI **`[0.4063, 0.6265]`** (`per_shuffle_accuracies = [0.490, 0.628, 0.402, 0.580, 0.482]`, $t_p = 0.7005$);
  2. `order2_boosted_stumps` (`n_shuffles = 5`, `n_test = 1,000` real validation labels): **PASS** under Student-$t$ `strict=True`, mean accuracy **`0.4768`**, 95% Student-$t$ CI **`[0.3873, 0.5663]`** (`per_shuffle_accuracies = [0.373, 0.509, 0.482, 0.568, 0.452]`, $t_p = 0.5114$);
  3. `order3_mpnn` (single shuffle `seed = 20270404`, `n_test = 1,000` real validation labels): **FAIL**, pooled accuracy **`0.5350`**, Wilson 95% CI **`[0.5040, 0.5657]`**, ROC-AUC `0.5403` (`[0.4996, 0.5776]`, `exact_binomial_p = 0.0291`).
- **Statistical Reason for Repair:** An independent code/plan reviewer diagnosed a statistical bug in `campaigns/r8_order_stage2_local.py:1053` (`run_shuffled_label_control(x_tr, tr_y, x_va, val_all_y, ...)`): shuffling only `tr_y` while evaluating against **real** validation labels `val_all_y` lets a classifier trained on noise align randomly with the real family clusters in `val_all_y`. Across `30` clean shuffles with zero leak, the independent reviewer measured clean-pipeline ROC-AUC spread **`0.27–0.67`**, with only `~4/30` clean runs staying inside `[0.45, 0.55]` and `strict=True` with `covers 0.50` failing `~1/10` clean runs — matching our Stage-2 Local per-shuffle spread `0.373–0.628` verbatim.
- **Amended Jointly-Shuffled-Label Control Specification (Committed Before Running; ONE Run Counts):**
  1. **Joint Shuffle Before Split:** Shuffle training and validation labels **together** across the combined pool before splitting into strictly disjoint training (`2,000` orders) and held-out evaluation (`4,000` orders = `2,000 + 2,000` balanced) halves (`assert_disjoint_splits` overlap `== 0`). No early-stopping checkpoint selection on the `4,000` held-out evaluation split (`order3_mpnn` evaluates its final step checkpoint directly).
  2. **Pass Band & One-Run Rule:** Both accuracy Wilson 95% CI and ROC-AUC bootstrap 95% CI on the **`4,000` held-out orders** must lie wholly inside **`[0.45, 0.55]`** (without requiring `covers 0.50`; `legacy_o5_v1_pass` still recorded transparently alongside) across `order2_logistic_l2`, `order2_boosted_stumps`, and `order3_mpnn`. **ONE run counts — no second try or re-seeding after seeing the output.**
  3. **Pre-Registered Fixed Seeds (Locked Prior to Execution in `campaigns/r8_order_stage2_eval.py`):**
     - `JOINT_SHUFFLE_SEED = 20270501` (jointly-shuffled `4,000`-order control),
     - `PLANTED_LEAK_SEED = 20270502` (planted-leak negative control),
     - `O2_NULL_4000_SEED = 20270503` (`4,000`-order `O2` flat-vs-flat null control at `N = 1,650`).
- **Mandatory Negative Controls Proving Both `O5` Gates Catch Real Bugs:**
  1. **Planted-Leak Negative Control (`PLANTED_LEAK_SEED = 20270502`):** Using the exact same jointly-shuffled `4,000`-order pipeline, inject the shuffled label as an extra input feature (`order2_logistic_l2` and `order2_boosted_stumps` via an extra scalar feature column; unmodified `order3_mpnn` via a permutation-invariant, strict-poset-valid global-top-element input bit). Every discriminator **MUST leave `[0.45, 0.55]`** (`amended_o5_pass == False`).
  2. **Pre-Fix Skip-Edge Twin Negative Control (Already Verified):** Running the reconstructed pre-fix skip-edge `layered_3` twin (`759c4eff` bug) under the amended `4,000`-order Trap-4a rule (`o5_old_twin_negative_control.json`, SHA-256 `7e4eb5830a47e9a54ee5d5de84b1b045d044eac51e35228e8c788658a7a68006`) already proved **`4/4` FAIL** at `acc = 1.0000 [0.9990, 1.0000]`, `AUC = 1.0000 [1.0000, 1.0000]` at `N = 256` and `N = 512`.
- **`4,000`-Order `O2` Flat-vs-Flat Null Control (`O2_NULL_4000_SEED = 20270503`):** Upgrade the `N = 1,650` flat-vs-flat (`Hτ = 0.00`) null control from `1,000` (`500 + 500`) to **`4,000` held-out orders (`2,000 + 2,000`)**, evaluated with both the `7` frozen `N = 1,650` `ORDER-2` models and the `9` frozen `ORDER-3` `curvature_o2` checkpoints/ensembles under the `[0.45, 0.55]` equivalence band (`legacy_o5_v1_pass` logged alongside).
- **Explicit Scope Statement (Binding):** With jointly shuffled labels, this control finds labels that leak through the pipeline or orders that stand in both halves. It does NOT find traces that a generator leaves in its orders. Only the twins (Trap 4) test that, and only for the three families that have twins (`flat_4d_double_cone`, `ds_4d_double_cone`, `layered_3`).
- **Immutability & Historical Record Retention:** Nothing from prior Stage-2 runs (`r8_order_stage2_local_raw.json`, `order2_spacetime.json`, `order2_o2.json`, `o5_verification.json`, `dim/dim_summary.json`, `order3_o2_head_to_head_m500.json`, `o5_old_twin_negative_control.json`) is discarded, overwritten, or renamed. The lone `legacy_o5_v1_pass` miss among the `54` Trap-4 cells (`N = 256`, `ds_4d_double_cone`, frozen `order3_dim_transformer`, `AUC = 0.5241`, 95% CI `[0.5063, 0.5424]`) remains preserved verbatim in the O5 table.
