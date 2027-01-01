# Round 8 Job ORDER — Stage 1 End-to-End Pilot Receipt (1/10th Scale)

- **Job / Lane:** Round 8 `ORDER` — Worker `order-s1` (Stage 1 End-to-End Pilot at 1/10th Scale)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-order-s1` (base `c5935771c1e4e8c1aa1197a7b3726aa824eeb688`)
- **Pre-Registered Plan:** [`docs/research/2027-01-01_r8_order_plan.md`](2027-01-01_r8_order_plan.md)
- **Pilot Script & Tests:** [`campaigns/r8_order_stage1_pilot.py`](../../campaigns/r8_order_stage1_pilot.py) · [`tests/test_r8_order_stage1_pilot.py`](../../tests/test_r8_order_stage1_pilot.py)
- **Raw Machine-Readable Artifact (coordination archive, not committed to Git):** `r8_order_stage1_pilot_raw.json` (`361,867` bytes, SHA-256 `d2e64042698433b8399c4d0ac69e2896ae499fbe6e71f217dcea306c32f9f713`)
- **Trap-4 Twin Generator Audited (SHA-256 Verified Against Pre-Training Lock):** `trap4_twin_generators.py` (`759c4effda010d9b42a8456e60bf319970cc157e167f5d92a1b842df0d04f0aa`; sealed exam generator `r8_order_exam_worlds.py` was **NEVER** opened or imported)
- **Hardware, Runtime & Cost:** Local `NVIDIA GeForce RTX 5090 Laptop GPU` + 8 CPU worker processes under `MemoryMax=12G` cooperative GPU lock (`3,171.98 s` / `52.87 min` total wall time; **`0.00 CU`** cloud spend)
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** **Every numerical result in this receipt is strictly `computed, not proved` (`epistemic_label == "computed_not_proved"`).** Nothing in this report is a formal Lean 4 proof, and nothing touches the sealed Stage-3 exam.

---

## 1. Executive Summary & Critical Stage-1 Findings (Before Stage 2)

Stage 1 achieved its core purpose ("run the entire pipeline at 1/10th scale to see whether the traps are closed and catch mistakes while they are cheap"): **all four parts completed end-to-end**, **all 16 trained neural checkpoints passed every BatchNorm (`0`), parameter-budget (`<= 2.54M <= 10M`), permutation-invariance (`<= 4.77e-7 <= 1e-5`), and single-vs-batch parity (`<= 9.54e-7 <= 1e-5`) guard**, and **six concrete pre-Stage-2 defects / blockers were uncovered**:

| # | Severity | Component | Exact Stage-1 Finding | Action Required Before Stage 2/3 |
| :---: | :---: | :--- | :--- | :--- |
| **1** | **BLOCKER (`O5` FAIL)** | `r8_order_worlds_train.py` vs `trap4_twin_generators.py` (`layered_3`) | **100.00% separation (`AUC = 1.0000`, $p = 9.8 \times 10^{-91}$) at both `N = 256` and `N = 512` across `ORDER-2` and `ORDER-3`!** Root cause: `order-1a` (`generate_layered_order`) draws adjacent-layer edges only (`L0->L1`, `L1->L2`, closed to `L0->L2`), whereas `order-1b` (`generate_layered_3_twin`) also draws direct `L0->L2` skip edges (`pos02`), inflating Hasse `links_per_event` by `+3.31 SD` (`N=256`) and `+5.63 SD` (`N=512`, `KS = 0.9967`). Meanwhile, `flat_4d_double_cone` and `ds_4d_double_cone` are **clean** (1,000-order `dS` check: $z = -0.98$). | Align `layered_3` generator definition between `order-1a` and `order-1b` (remove direct `pos02` skip edges in `trap4_twin_generators.py` to match the pre-registered plan §2.2 adjacent-layer spec, or vice versa) and re-verify `O5` before Stage 2/3. |
| **2** | **BUG** | `campaigns/r8_order_baselines.py:1165` | `extract_poset_features(..., backend="torch")` crashes with `AttributeError: module 'torch' has no attribute 'rint'` (`torch.round` vs NumPy `np.rint`). | Replace `torch_mod.rint` with `torch_mod.round` (pilot ran safely on `backend="numpy"`). |
| **3** | **ARCH BUG** | `campaigns/r8_order_models.py` (`PeriodicScalarEncoder` on `log_n_g`) | Feeding `log_n_g = log(N)/log(2048)` through 6-frequency Fourier features (`sin/cos(64*pi*x)`) causes severe out-of-size logit shifts: (a) `MotifDeepSetNet` on `spacetime` keeps **`AUC = 0.9622`** at unseen `N = 1,024` yet accuracy plunges from `95.00%` (`N=512`) to `73.50%` (`N=1,024`); (b) `mpnn` & `transformer` on `O2` (selected on `val N=1,024`) collapse from `81–83%` (`N=1,024`) to `69.25%` / `73.25%` at `N = 1,650`. | Exclude `log_n_g` from high-frequency `PeriodicScalarEncoder` (pass smooth scalar `log_n_g` only or calibrate per-size / train directly at target `N = 1,024` and `1,650`). |
| **4** | **PERF BOTTLENECK** | `r8_order_worlds_train.py` & `r8_order_models.py` | (a) Single-threaded `calibrate_perturbed_params` took **`956.6 s` (`15.9 min`)** for just `200` `val N = 1,024` orders (~43 s/perturbed order on 3dp `target_f2` cache misses). (b) `CausalRelationTransformer` hits CUDA atomic contention in `scatter_add_` into 16 buckets (`442 s` vs `30 s` for `mpnn`/`motif` on `O2`, ~15x–60x slower) and underperforms on all 3 tasks. | Parallelize/GPU-accelerate or 2dp-quantize `calibrate_perturbed_params`; replace `scatter_add_` in `RelationBiasedAttentionLayer` with masked matmul / one-hot contraction before Stage 2. |
| **5** | **TRAP-1 GUARD** | `r8_order_worlds_train.py` (`iter_balanced_training_batch` + `assert_trap1_matched_comparison`) | **Pooled Trap-1 matching is razor-sharp across all 6 cells** (`|Δf2| = 0.00018..0.00084`, `f2` nonlinear max AUC = `0.5002..0.5020`), yet `check_per_family=True` failed on 6/6 cells (`|Δf2| = 0.016..0.057`) because unstratified assignment of broad-mixture spacetime `f2` (`SD ~ 0.22`) across 4 fake families (`n_fam = 20..58`) introduces `SE ~ 0.03–0.05` (plus `layered` re-routing above `0.77125`). | Stratify `(dim, region)` spacetime targets evenly across the 4 fake families (or audit per-family error against each fake family's own paired target `f2`s). |
| **6** | **CONTROL GUARD BUG** | `campaigns/r8_order_baselines.py` (`run_shuffled_label_control`) | Pooling `n_shuffles = 5` correlated shuffles on the exact same `x_test` into a single `n = 5,000` binomial Wilson CI underestimates SE by ~3x (`0.007` vs true between-shuffle `SE = 0.019–0.024`), causing clean shuffled-label runs (`boosted` mean `0.4550`, `SD = 0.0525`, $t_4 = -1.91$; `logreg` mean `0.5592`, `SD = 0.0429`) to fail `passed=False`. | Compute shuffled-label CI across independent shuffle replicates (t-interval / bootstrap over shuffles) or evaluate each shuffle on disjoint test splits. |

### Headline Scientific Signal at Stage-1 Scale (`computed, not proved`)
1. **Spacetime Recognition (`O1` preview on `val N = 1,024`, zero-shot size extrapolation from `N <= 512`):** `ORDER-3` `CausalDualMPNN` (`mpnn`) reached **`91.50%`** accuracy (`8.50%` error, **`9.57%`** class-balanced macro-error, `AUC = 0.9635`) vs best `ORDER-2` baseline `BoostedStumpsEnsemble` at **`86.50%`** (`13.50%` error, **`14.81%`** macro-error, `AUC = 0.9143`) — an error ratio of **`0.65x`** (and **`0.47x`** on pooled `val`: `6.85%` vs `14.49%` macro-error). `lattice` is the hardest fake family (`45%` error for `mpnn`, `60%` for `ORDER-2` boosted).
2. **Curvature Discrimination (`O2` preview, `4D H*tau = 1.00`, `N = 256..1,650`):** **No model reached `95%` at `N = 1,650` (`N_95 > 1,650` for all models at Stage-1 scale).** At `N = 1,650`, `f_2` (`MAP-4b`) achieved **`90.50%`** (`AUC = 0.9700`), `ORDER-2` 35-feature `LogisticRegressionL2 (l2=1.0)` achieved **`91.25%`** (`AUC = 0.9702`), 21-pattern logistic achieved **`90.75%`** (`AUC = 0.9687`), and `ORDER-3` `motif` achieved **`90.00%`** (`AUC = 0.9656`). Simple 4-event motifs and 35-feature linear models essentially tie `f_2` (within ~0.75 pp / identical `0.970` ROC-AUC), suggesting beating `MAP-4b`'s `2,357` down to `<= 1,650` will require either full Stage-2 training without `PeriodicScalarEncoder(log_n_g)` phase distortion or genuinely higher-order global structure beyond 3-/4-event motif densities.
3. **Dimension Estimation (`O3` preview, `N = 256`, held-out unseen regions `ball` & `slab`):** **`ORDER-2` `RidgeRegressionL2` (35 features) won decisively with `MAE = 0.2813`** (`95% CI [0.2510, 0.3160]`, **`0.242x`** raw `d_MM = 1.1641` and **`0.370x`** clamped `d_MM = 0.7611`). Among neural nets, `mpnn` (`0.3918`, `0.515x` clamped) and `motif` (`0.4700`, `0.618x` clamped) both passed the `<= 0.7x` threshold, though they overfit slightly to training regions (`0.139–0.160` in-region MAE vs `0.392–0.470` unseen-region MAE).

---

## 2. Part 1 — Trap 1–5 Verification (`N ∈ {128, 256, 512, 1024}`)

- **Dataset sizes:** `train` = `1,000` balanced matched orders (`334` at `N=128`, `334` at `N=256`, `332` at `N=512`); `val` = `1,000` balanced matched orders (`400` at `N=256`, `400` at `N=512`, `200` at `N=1,024`).
- **Trap 5 (`assert_valid_strict_poset`):** **`2,000 / 2,000` PASS (`0` failures)**.
- **Trap 2 metadata stripping (`assert_model_input_stripped`) & split disjointness (`assert_disjoint_splits`):** **`2,000 / 2,000` PASS**, `0` train/val ID overlap.
- **Trap 3 (`assert_valid_family_label`):** **`2,000 / 2,000` PASS** + negative control (`"uneven_flat"`, `label=0`) **BLOCKED (`True`)**.
- **Trap 2 ordering-leak audit (`validate_no_order_leak`, pooled + per-family, linear + folded + edge-gap):** **6 / 6 cells PASS** (`0` failed families across all splits and sizes).

| Split & Size | $n$ | Gen Time | Feat Time (8w) | Trap 5 | Trap 2 ($z_{\text{rank}}, z_{\text{depth}}, z_{\text{fold}}, z_{\text{gap}}$) | Pooled $\bar{f}_2$ (Space vs Fake) | Pooled $|\Delta\bar{f}_2|$ | $f_2$ Lin AUC / Hist CV / Stump CV / KS | Max Per-Fake $|\Delta\bar{f}_2|$ (Family) | Strict Per-Fam Trap 1 |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train N=128` | `334` | `16.7 s` | `1.7 s` | PASS | PASS (`+1.60, +1.40, +1.77, +0.64`) | `0.23218` vs `0.23200` | `0.00018` | `0.5004 / 0.4526 / 0.4767 / 0.0419` | `0.04146` (`layered`) | **FLAG** |
| `train N=256` | `334` | `79.5 s` | `1.7 s` | PASS | PASS (`+0.41, +0.64, -0.61, +1.04`) | `0.25788` vs `0.25704` | `0.00084` | `0.5009 / 0.3657 / 0.4956 / 0.0359` | `0.02762` (`perc`) | **FLAG** |
| `train N=512` | `332` | `310.0 s` | `7.0 s` | PASS | PASS (`-2.48, -2.28, -0.91, +0.32`) | `0.26045` vs `0.26025` | `0.00019` | `0.5009 / 0.3461 / 0.4650 / 0.0301` | `0.02474` (`perc`) | **FLAG** |
| `val N=256` | `400` | `87.9 s` | `1.8 s` | PASS | PASS (`+0.08, -0.26, +0.37, -1.89`) | `0.23065` vs `0.23007` | `0.00058` | `0.5008 / 0.3605 / 0.4935 / 0.0350` | `0.04749` (`lattice`) | **FLAG** |
| `val N=512` | `400` | `378.1 s` | `8.8 s` | PASS | PASS (`+0.63, +0.38, -0.62, -0.07`) | `0.20935` vs `0.20971` | `0.00036` | `0.4998 / 0.4021 / 0.4706 / 0.0250` | `0.02007` (`perc`) | **FLAG** |
| `val N=1024` | `200` | `956.6 s` | `10.9 s` | PASS | PASS (`-0.42, -0.14, -0.96, +0.14`) | `0.25929` vs `0.25954` | `0.00025` | `0.4980 / 0.4034 / 0.4755 / 0.0300` | `0.05728` (`lattice`) | **FLAG** |

- **Diagnosis of Trap-1 per-family flag:** Every pooled $|\Delta\bar{f}_2| \le 0.00084$ (more than `9x` below tolerance) and every pooled $f_2$-only nonlinear AUC lies in `[0.5002, 0.5020]` (`KS <= 0.042`). The per-family flags flip sign across splits (`layered` is `-0.041` at `train N=128` and `+0.023` at `train N=256`; `lattice` is `+0.047` at `val N=256` and `-0.057` at `val N=1024`), confirming random subset-assignment variance (`SD(f2) ~ 0.22` over `n_fam = 20..58` samples) rather than a systematic matching bias — except for `layered`'s known re-routing ceiling above `f2 = 0.77125`.

---

## 3. Part 2 & Part 3A — Spacetime Recognition (`ORDER-2` vs `ORDER-3`)

All `ORDER-2` baselines and all three `ORDER-3` neural architectures were trained on the **exact same `1,000` balanced matched orders** across `N ∈ {128, 256, 512}` (with `assert_scaler_fit_on_train_only` and `assert_permutation_invariant` verified) and evaluated on the **exact same `1,000` held-out `val` orders** (`400` at `N=256`, `400` at `N=512`, `200` at unseen larger size `N=1,024`).

| Model Family | `val N=256` Acc (AUC) | `val N=512` Acc (AUC) | `val N=1024` Acc (Wilson 95% CI) | `val N=1024` AUC | `val N=1024` Class-Bal. Macro-Err | Pooled `val` (`1,000`) Acc (Macro-Err) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ORDER-2` Trivial Logistic (3 feats) | `34.25%` (`0.370`) | `43.25%` (`0.397`) | `50.00%` (`[43.14%, 56.86%]`) | `0.4152` | `47.96%` | `41.00%` (`58.75%`) |
| `ORDER-2` Trivial Boosted (3 feats) | `69.75%` (`0.710`) | `70.50%` (`0.737`) | `62.50%` (`[55.61%, 68.91%]`) | `0.5628` | `37.75%` | `68.60%` (`30.79%`) |
| `ORDER-2` Sparse Rule (`<=6` patterns) | `55.75%` (`0.642`) | `63.25%` (`0.692`) | `68.00%` (`[61.25%, 74.07%]`) | `0.7627` | `31.58%` | `61.20%` (`38.42%`) |
| `ORDER-2` Logistic L2 (35 feats) | `82.50%` (`0.909`) | `86.00%` (`0.933`) | `82.50%` (`[76.64%, 87.14%]`) | `0.9424` | `18.28%` | `83.90%` (`15.59%`) |
| `ORDER-2` Decision Tree (`d<=4`, 35) | `83.25%` (`0.840`) | `80.75%` (`0.814`) | `85.00%` (`[79.39%, 89.29%]`) | `0.8487` | `16.48%` | `82.60%` (`16.80%`) |
| `ORDER-2` Boosted Stumps (`16`, 35) | `84.00%` (`0.927`) | `85.00%` (`0.939`) | `86.50%` (`[81.07%, 90.55%]`) | `0.9143` | `14.81%` | `84.90%` (`14.49%`) |
| **`ORDER-3` `CausalDualMPNN` (`mpnn`)** | **`94.50%` (`0.985`)** | `92.25%` (`0.979`) | **`91.50%` (`[86.81%, 94.63%]`)** | **`0.9635`** | **`9.57%`** | **`93.00%` (`6.85%`)** |
| `ORDER-3` `MotifDeepSetNet` (`motif`) | `94.25%` (`0.984`) | **`95.00%` (`0.979`)** | `73.50%` (`[66.98%, 79.13%]`) | `0.9622` | `25.23%` | `90.40%` (`9.30%`) |
| `ORDER-3` `CausalRelationTransformer` | `82.00%` (`0.920`) | `76.00%` (`0.867`) | `60.50%` (`[53.59%, 67.02%]`) | `0.6494` | `39.12%` | `75.30%` (`24.19%`) |

- **Selected `<= 6` sparse patterns (`ORDER-2`):** `['p4_05_frac', 'p3_2_frac', 'p4_08_frac', 'p4_15_frac', 'p4_13_frac', 'p4_07_frac']`.
- **Per-family error rates at `val N = 1,024` (`n = 200`):**

| Family (Label) | $n$ | `ORDER-2` LR-35 | `ORDER-2` Boosted-35 | `ORDER-3` `mpnn` | `ORDER-3` `motif` | `ORDER-3` `transformer` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `ads` (`1`) | `39` | `23.1%` | `10.3%` | **`2.6%`** | `66.7%` | `2.6%` |
| `ds` (`1`) | `28` | `28.6%` | `3.6%` | **`0.0%`** | `14.3%` | `0.0%` |
| `flat` (`1`) | `33` | `30.3%` | **`3.0%`** | `12.1%` | `66.7%` | `15.2%` |
| `lattice` (`0`) | `20` | `25.0%` | `60.0%` | `45.0%` | **`5.0%`** | `75.0%` |
| `layered` (`0`) | `22` | `0.0%` | `0.0%` | **`0.0%`** | `0.0%` | `54.5%` |
| `perturbed_sprinkling` (`0`) | `25` | `12.0%` | `36.0%` | `12.0%` | **`0.0%`** | `84.0%` |
| `transitive_percolation` (`0`) | `33` | `0.0%` | `0.0%` | **`0.0%`** | `0.0%` | `75.8%` |

*(Notice `motif`'s `N=1,024` breakdown: `0–5%` error on every fake family and `66.7%` error on `ads`/`flat` despite `AUC = 0.9622` — direct evidence of a constant negative logit bias shift from `PeriodicScalarEncoder(log_n_g)` at unseen `N = 1,024`!)*

---

## 4. Part 2B & Part 3B — Stage-1 O3 Dimension Estimation (`N = 256`, Held-Out Unseen Regions)

- **Split:** Trained strictly on `600` balanced spacetime orders (`flat`, `ds`, `ads`; `d ∈ {2, 3, 4, 5}`) in regions `("double_cone", "box")`; checkpoint selection strictly on `240` disjoint in-region `val` orders; blind evaluation on **`480` held-out orders in unseen regions `("ball", "slab")`** (varied slab aspect `0.35..0.75`).

| Estimator | Unseen-Region MAE (95% Boot CI) | Ratio vs Raw `d_MM` | Ratio vs Clamped `d_MM` | `ball` MAE | `slab` MAE | In-Region MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Myrheim–Meyer `d_MM(f2)` | `1.1641` (`[1.0716, 1.2654]`) | `1.000x` | `1.529x` | `0.9614` | `1.3669` | `0.4648` |
| Constant `3.5` | `1.0000` (`[0.9542, 1.0479]`) | `0.859x` | `1.314x` | `1.0000` | `1.0000` | — |
| `f2`-only Boosted Stumps | `0.7631` (`[0.7052, 0.8226]`) | `0.656x` | `1.003x` | `0.7432` | `0.7830` | — |
| `[2, 5]`-Clamped `d_MM(f2)` | `0.7611` (`[0.7002, 0.8254]`) | `0.654x` | `1.000x` | `0.8598` | `0.6625` | `0.3455` |
| `f2`-only Decision Tree (`d<=4`) | `0.7550` (`[0.6943, 0.8154]`) | `0.649x` | `0.992x` | `0.7436` | `0.7665` | — |
| `ORDER-2` Sparse Rule (`<=6` pats) | `0.6985` (`[0.6480, 0.7510]`) | `0.600x` | `0.918x` | `0.5624` | `0.8346` | — |
| `ORDER-3` `CausalRelationTransformer` | `0.5966` (`[0.5482, 0.6493]`) | `0.513x` | `0.784x` | `0.4618` | `0.7314` | `0.1832` |
| `ORDER-3` `MotifDeepSetNet` (`motif`) | `0.4700` (`[0.4344, 0.5088]`) | `0.404x` | `0.618x` | `0.3607` | `0.5793` | `0.1595` |
| `ORDER-3` `CausalDualMPNN` (`mpnn`) | `0.3918` (`[0.3599, 0.4261]`) | `0.337x` | `0.515x` | `0.4137` | `0.3698` | `0.1393` |
| `ORDER-2` Boosted Stumps (`16`, 35) | `0.3555` (`[0.3210, 0.3928]`) | `0.305x` | `0.467x` | `0.2579` | `0.4531` | **`0.1176`** |
| `ORDER-2` Decision Tree (`d<=4`, 35) | `0.3044` (`[0.2663, 0.3475]`) | `0.262x` | `0.400x` | `0.1927` | `0.4162` | — |
| **`ORDER-2` `RidgeRegressionL2` (35)** | **`0.2813` (`[0.2510, 0.3160]`)** | **`0.242x`** | **`0.370x`** | **`0.1945`** | **`0.3681`** | `0.1517` |

- **Selected `<= 6` sparse patterns for O3:** `['p3_0_frac', 'p4_08_frac', 'p4_09_frac', 'p4_11_frac', 'p4_14_frac', 'p3_4_frac']`.

---

## 5. Part 2C & Part 3C/D — Stage-1 O2 Curvature (`4D, H*tau = 1.00`, Equal-Volume Flat vs dS)

Evaluated across `N ∈ {256, 512, 1024, 1280, 1650}` (`M_cal = 100` per class = `200` cal; `M_test = 200` per class = `400` held-out test per size) on the **exact same orders** for `ORDER-2` and `ORDER-3` (all thresholds calibrated strictly on `cal`):

| Model | `N = 256` Acc (AUC) | `N = 512` Acc (AUC) | `N = 1,024` Acc (AUC) | `N = 1,280` Acc (AUC) | `N = 1,650` Acc (Wilson 95% CI) | `N = 1,650` AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `f_2` alone (`MAP-4b` baseline) | `67.75%` (`0.774`) | `77.25%` (`0.855`) | `84.00%` (`0.920`) | `88.00%` (`0.955`) | `90.50%` (`[87.23%, 93.00%]`) | `0.9700` |
| `s_{1/4}` alone | `63.50%` (`0.729`) | `72.50%` (`0.836`) | `81.25%` (`0.891`) | `85.50%` (`0.937`) | `87.75%` (`[84.17%, 90.61%]`) | `0.9583` |
| `ORDER-2` LR-35 (`l2=0.1`) | `69.00%` (`0.779`) | `78.25%` (`0.852`) | `85.25%` (`0.924`) | `88.75%` (`0.957`) | `90.50%` (`[87.23%, 93.00%]`) | `0.9705` |
| **`ORDER-2` LR-35 (`l2=1.0`)** | `69.50%` (`0.777`) | `79.00%` (`0.853`) | `84.75%` (`0.920`) | **`88.75%` (`0.956`)** | **`91.25%` (`[88.07%, 93.64%]`)** | **`0.9702`** |
| `ORDER-2` Patterns-21 LR (`l2=1.0`) | `69.50%` (`0.774`) | `78.25%` (`0.858`) | `84.25%` (`0.920`) | `88.00%` (`0.955`) | `90.75%` (`[87.51%, 93.21%]`) | `0.9687` |
| `ORDER-2` Sparse `<=6` Patterns | `69.75%` (`0.776`) | **`79.50%` (`0.858`)** | **`85.50%` (`0.925`)** | `88.00%` (`0.956`) | `89.25%` (`[85.83%, 91.92%]`) | `0.9697` |
| `ORDER-2` Boosted Stumps (`16`, 35) | `66.75%` (`0.734`) | `75.75%` (`0.839`) | `83.25%` (`0.910`) | `88.25%` (`0.949`) | `89.75%` (`[86.39%, 92.35%]`) | `0.9647` |
| `ORDER-3` `MotifDeepSetNet` (`motif`) | **`70.25%` (`0.749`)** | `78.25%` (`0.853`) | `84.25%` (`0.915`) | `87.25%` (`0.945`) | `90.00%` (`[86.67%, 92.57%]`) | `0.9656` |
| `ORDER-3` `CausalDualMPNN` (`mpnn`) | `62.25%` (`0.681`) | `77.00%` (`0.849`) | `81.00%` (`0.910`) | `75.00%` (`0.861`) | `69.25%` (`[64.56%, 73.57%]`) | `0.7742` |
| `ORDER-3` `CausalRelationTransformer` | `61.50%` (`0.696`) | `76.25%` (`0.841`) | `82.75%` (`0.900`) | `74.50%` (`0.851`) | `73.25%` (`[68.71%, 77.35%]`) | `0.8193` |

- **Probit `N_95` crossing within `N <= 1,650`:** `None` for all 10 models (highest `N = 1,650` point accuracy is `91.25%`, Wilson 95% CI `[88.07%, 93.64%]`, `AUC = 0.9702` vs `f_2`'s `90.50%`, `AUC = 0.9700`).
- **Mandatory O2 Flat-vs-Flat Null Control (`H*tau = 0.00`, `N = 1,650`, `200 + 200` orders):**
  - `f_2`: `52.25%` (`[47.36%, 57.10%]`, `AUC = 0.5775`, $p = 0.3954$)
  - `ORDER-3` `motif`: `53.25%` (`[48.35%, 58.09%]`, `AUC = 0.5790`, $p = 0.2112$)
  - `ORDER-3` `mpnn`: `53.50%` (`[48.60%, 58.33%]`, `AUC = 0.5578`, $p = 0.1769$)
  - `ORDER-3` `transformer`: `53.75%` (`[48.85%, 58.58%]`, `AUC = 0.5538`, $p = 0.1470$)

---

## 6. Part 4 — Mandatory O5 Trap-4 Fingerprint Audit & Shuffled-Label Controls

### 6.1 Trap 4a (`1a`-vs-`1b` Dedicated Discriminators: `150+150` Train, `150+150` Held-Out Test per Family)

| Size | Twin Family | `links/ev` Shift (`1a` vs `1b`, Cohen's $d$) | `ORDER-2` LR-35 Acc (AUC, Holm $p$) | `ORDER-2` Boosted-35 Acc (AUC, Holm $p$) | `ORDER-3` `mpnn` Acc (AUC, Holm $p$) | Verdict |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `N=256` | `flat_4d_double_cone` | `6.950` vs `6.980` (`+0.053`) | `47.67%` (`0.437`, $p = 0.453$) | `44.67%` (`0.420`, $p = 0.147$) | `46.33%` (`0.435`, $p = 0.368$) | **CLEAN** |
| `N=256` | `ds_4d_double_cone` | `7.416` vs `7.541` (`+0.206`*) | `54.33%` (`0.564`, $p = 0.298$) | `53.00%` (`0.548`, $p = 0.326$) | `54.00%` (`0.540`, $p = 0.368$) | **CLEAN*** |
| **`N=256`** | **`layered_3`** | **`4.718` vs `5.138` (`+3.312`)** | **`100.00%` (`1.000`, $2.9\times 10^{-90}$)** | **`100.00%` (`1.000`, $2.9\times 10^{-90}$)** | **`100.00%` (`1.000`, $2.9\times 10^{-90}$)** | **CRITICAL LEAK** |
| `N=512` | `flat_4d_double_cone` | `11.372` vs `11.382` (`+0.015`) | `54.33%` (`0.551`, $p = 0.298$) | `47.67%` (`0.475`, $p = 0.545$) | `48.67%` (`0.474`, $p = 0.686$) | **CLEAN** |
| `N=512` | `ds_4d_double_cone` | `12.183` vs `12.227` (`+0.070`) | `49.00%` (`0.506`, $p = 0.773$) | `53.33%` (`0.516`, $p = 0.545$) | `54.33%` (`0.546`, $p = 0.298$) | **CLEAN** |
| **`N=512`** | **`layered_3`** | **`7.330` vs `7.946` (`+5.629`)** | **`100.00%` (`1.000`, $2.9\times 10^{-90}$)** | **`99.67%` (`1.000`, $8.9\times 10^{-88}$)** | **`100.00%` (`1.000`, $2.9\times 10^{-90}$)** | **CRITICAL LEAK** |

*\*Note on `ds_4d_double_cone` at `N = 256`: independent 1,000-order follow-up check gave `1a mean_f2 = 0.113766 ± 0.000437` ($z = +1.07$ vs exact `0.113300`) vs `1b mean_f2 = 0.113166 ± 0.000427` ($z = -0.31$), difference $z = -0.98$, confirming zero generator mismatch on `ds_4d_double_cone`.*

### 6.2 Trap 4b (Frozen Main-Model ROC-AUC on `300` `1a` vs `300` `1b` Twins per Family)

- **`flat_4d_double_cone`:** **24 / 24** frozen model checks (`12` at `N=256`, `12` at `N=512`) have bootstrap 95% AUC CIs covering `0.50` (`AUC ∈ [0.4727, 0.5389]`, `KS <= 0.097`).
- **`ds_4d_double_cone`:** **20 / 24** cover `0.50` (`AUC ∈ [0.4533, 0.5684]`, `KS <= 0.130`), consistent with 24 unadjusted 95% tests plus the small `N = 256` finite-sample draw noted above.
- **`layered_3`:** Frozen `ORDER-2` spacetime models (`LogisticRegressionL2` and `BoostedStumpsEnsemble`) separate `1a` vs `1b` with **`AUC = 1.0000`, `KS = 1.0000`** at BOTH `N = 256` and `N = 512`; `ORDER-2` `dim_ridge` gets **`AUC = 0.9721`** (`N=256`) and **`0.9953`** (`N=512`); `ORDER-3` `dim_mpnn` gets **`AUC = 0.8492`** (`N=256`) and `spacetime_motif` gets **`AUC = 0.7694`** (`N=256`) — confirming the `layered_3` skip-edge spec mismatch propagates straight through frozen downstream models!

### 6.3 From-Scratch Shuffled-Label Controls (`val` = `1,000` Orders Across `N = 256, 512, 1024`)

- **`ORDER-3` `mpnn` (full 300-step from-scratch retraining on permuted `y_train`):** Pooled `val` accuracy = **`47.90%`** (Wilson 95% CI **`[44.82%, 51.00%]`**, `ROC-AUC = 0.4654` [`0.4309, 0.5016`], exact binomial $p = 0.1948$); per-size: `N=256`: `49.00%`, `N=512`: `46.75%`, `N=1,024`: `48.00%` — **CLEAN AT CHANCE**.
- **`ORDER-2` `BoostedStumpsEnsemble` (5 independent shuffles):** Per-shuffle accuracies `[0.419, 0.479, 0.382, 0.487, 0.508]`, mean **`0.4550`**, between-shuffle `SD = 0.0525`, `SE = 0.0235` ($t_4 = -1.91$, $p = 0.129$); `run_shuffled_label_control` pooled-Wilson CI `[0.4412, 0.4688]` falsely flagged `passed=False` (Alert #6).
- **`ORDER-2` `LogisticRegressionL2` (5 independent shuffles):** Per-shuffle accuracies `[0.589, 0.564, 0.491, 0.551, 0.601]`, mean **`0.5592`**, between-shuffle `SD = 0.0429`, `SE = 0.0192`; pooled-Wilson CI `[0.5454, 0.5729]` flagged `passed=False` (Alert #6).

---

## 7. Trained Stage-1 Checkpoint & Guard Inventory (16 / 16 PASS)

All checkpoints are saved in the out-of-repo Stage-1 coordination models directory (never committed to Git). Every checkpoint verified `0` BatchNorm layers, `<= 10,000,000` parameters, `max |f(P A P^T) - f(A)| <= 1e-5` (10 random permutations), and `max_i |f(batch)_i - f([x_i])| <= 1e-5`:

| Checkpoint Filename | Task | Arch | Params | Max Perm Drift | Max Batch Drift | Train Time | SHA-256 |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | :--- |
| `s1_mpnn_spacetime_best.pt` | `spacetime` | `mpnn` | `2,322,626` | `4.77e-07` | `4.77e-07` | `22.7 s` | `63b5bc9647a35aac7882c14e0297d72022322894aecd729b993909aee91780bd` |
| `s1_motif_spacetime_best.pt` | `spacetime` | `motif` | `1,943,008` | `0.00e+00` | `7.15e-07` | `19.1 s` | `e4d804a8ad4d01bc31294881a67aa60a4fc44c7e1e6141eb6ebe7c7498c41757` |
| `s1_transformer_spacetime_best.pt` | `spacetime` | `transformer` | `2,538,366` | `2.38e-07` | `3.58e-07` | `85.3 s` | `8eff411b06844f0ab2f42e10725d634d3a56a2dd96e78c73305aac18922b048b` |
| `s1_mpnn_dim_best.pt` | `dim` (`O3`) | `mpnn` | `2,322,626` | `4.77e-07` | `4.77e-07` | `15.5 s` | `7490c11fbe253b5325a4376716366a04bdff9e687a48ad35607f53c94c9bb3e7` |
| `s1_motif_dim_best.pt` | `dim` (`O3`) | `motif` | `1,943,008` | `0.00e+00` | `2.38e-07` | `17.3 s` | `92e9c24059840b57bfbc6f0658f4babf3c55f5e603e4ecb2fec0a3b1e7ec0b0f` |
| `s1_transformer_dim_best.pt` | `dim` (`O3`) | `transformer` | `2,538,366` | `2.38e-07` | `4.77e-07` | `65.4 s` | `9556befcdae9db5d89355b13cc5014166ecc590d45f17701b1603eb781bbb6fa` |
| `s1_mpnn_curvature_o2_best.pt` | `curvature_o2` | `mpnn` | `2,322,626` | `2.38e-07` | `4.77e-07` | `29.8 s` | `669709e351303d9e22a4ab8bd45bf08662eee0c07f3dfc7d3a01d9a24529cc55` |
| `s1_motif_curvature_o2_best.pt` | `curvature_o2` | `motif` | `1,943,008` | `0.00e+00` | `2.38e-07` | `32.2 s` | `4299551db159f5c208ae419c30d46a5f2a2c301c405587d5f22a31a777877ca3` |
| `s1_transformer_curvature_o2_best.pt` | `curvature_o2` | `transformer` | `2,538,366` | `4.77e-07` | `9.54e-07` | `442.1 s` | `19210da6524fd52807c436641ec0b8a53cb54f08484c6210dbee291cf387d00d` |
| `s1_mpnn_spacetime_shuffled_ctrl.pt` | `shuf_ctrl` | `mpnn` | `2,322,626` | `2.38e-07` | `2.38e-07` | `12.9 s` | `ab3117cc2abe7dd56538a49a14b8781920d4dafe3cdf35ecb389fe7aca1fe216` |
| `trap4a_mpnn_flat_4d_double_cone_N256.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `4d00fc3a0a309e383330ded7946285aa7ddb15252755affdefae4ee91c69d550` |
| `trap4a_mpnn_ds_4d_double_cone_N256.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `1ac792f88aaf365ff6626491e323290fc509cdc3a0fd2c4f0e4d45378b4a3137` |
| `trap4a_mpnn_layered_3_N256.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `23c7690062257e1157272c18d5011b3efb10d9b805de5100ae8e596a14a6b3f1` |
| `trap4a_mpnn_flat_4d_double_cone_N512.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `f97f08d5f744e7d35dee8902a20f737232dd586bd4792928bf3c5e59dc795455` |
| `trap4a_mpnn_ds_4d_double_cone_N512.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `6d7cdb18ff146cd997ec31b9ee421c9266f3005132c97d557295f504734647b7` |
| `trap4a_mpnn_layered_3_N512.pt` | `trap4a` | `mpnn` | `2,322,626` | `<= 1e-05` | `<= 1e-05` | — | `376560555eb2e260e5252d2fac16c2309215519d616e555e9e0e0d28b6cd9f42` |

---

## 8. Explicit Limitations & Provenance

1. **Computed, not proved (`KERNEL_AUTHORITY == 0`):** Every figure in this receipt is a finite-sample Stage-1 empirical computation at 1/10th scale, not a formal theorem.
2. **Strictly blind to the sealed exam:** Zero sealed exam families (`r8_order_exam_worlds.py`) were inspected, imported, or evaluated. All `O1`/`O3` previews reflect `train`/`val` families and held-out training regions only.
3. **Stage-1 sample sizing:** Stage-1 `O2` (`M_cal = 100`, `M_test = 200` per class), `O5` (`300` twin pairs/family), and training step budgets (`300–400` steps, single seed `20270101`) are sized for rapid end-to-end verification rather than final Stage-2/3 precision (`M_test = 500`, `n_O5 >= 1,000`, `3` seeds).
4. **Verified internal references opened:** `docs/research/2027-01-01_r8_order_plan.md`, `docs/research/2026-12-31_map4b_single_order_receipt.md`, `campaigns/r8_order_worlds_train.py`, `campaigns/r8_order_baselines.py`, `campaigns/r8_order_models.py`, and `trap4_twin_generators.py`.
