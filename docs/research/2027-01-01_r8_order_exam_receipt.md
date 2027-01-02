# Round 8 `ORDER-7` Blind Sealed-Exam Final Referee Receipt (`O1`–`O5`)

- **Epistemic Status:** **`computed, not proved`** (`epistemic_label == "computed_not_proved"`, `KERNEL_AUTHORITY == 0`).
- **One-Shot Blind Exam Discipline:** Zero models trained, zero thresholds adjusted, zero re-runs after viewing exam scores. Every checkpoint, baseline, short rule, and threshold was frozen prior to opening the sealed exam.
- **Freeze Manifest SHA-256:** `69bf643e30252df84760d0f65af8091e559530a64f5bed2bd999deff7fc32139` (all `27` checkpoints, `11` Stage-2 JSONs, `4` ORDER-4 files, and `3` sealed exam files verified fail-closed).
- **Sealed Exam Bundle SHA-256:** `d5450670685092b496266e7bc085f878369e8bf2be8cc8bae891bfce4b9b2e57` (`r8_order_exam_worlds.py`: `c834e1dedf14433a78bd4ae2e53a43389d815d30da74c4584297118b869dcdc5`, `trap4_twin_generators.py`: `2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386`, `test_r8_order_exam_worlds.py`: `8d1f703d80810af5a3a71634f5e3eae71403f48b95a4357807787d1aa9e36e18`).
- **Pre-Registered Referee Seeds:** `O1_EXAM_BASE_SEED = 20270701`, `O2_EXAM_BASE_SEED = 20270702`, `O3_EXAM_BASE_SEED = 20270703`, `bootstrap_seed = 20270199` (`B = 10000`).
- **What "Fake" Means Here (Explicit Scope Definition):** not an even sprinkling of one connected region without holes, with round light cones (two far-apart regions in one flat spacetime give disconnected pieces, two thin sheets with a gap would also give two layers, and two cones tip-to-tip would give a universal post; the three remaining active ORDER-4 certified families hold strictly relative to one connected region without holes). No theorem stands behind this. Odd shapes are not excluded: two thin sheets joined by a thin bridge are one connected region and would also give two layers. "Certified" means here that the rule gave no false alarm on 1,000 test spacetimes of ordinary shape.

---

## Executive Scoreboard (`O1`–`O5`)

| Pass Mark | Primary Pre-Registered Metric | Result (with Amendment #5 / #6 Context) | Verdict |
| :--- | :--- | :--- | :---: |
| **`O5` (Master Prerequisite)** | Amended `[0.45, 0.55]` equivalence across Trap-4 (`4,000`/fam), `O1`/`O4` Trap-4b, joint-shuffle (`4,000`), `O2` flat null (`4,000`), and negative controls | Stage-2 Trap-4 `54/54` (`53/54` legacy v1), `O1` Trap-4b `78/78`, `O4` Trap-4b `12/12`, joint-shuffle `3/3`, planted-leak `3/3` caught, old-twin `4/4` caught | **PASS** |
| **`O1` Pure-Adjacency (`mpnn`)** | Class-balanced 31-family macro error at `N = 1024` (`<= 0.7x` `best_simple` `logistic_l2_0p01_35` = `0.4872`, worst fake `pnorm_4d_pinf`: `1.0000`) | 3-seed mean `E = 0.3858` (ratio `0.7919` 2L-CI `[0.6003, 0.9891]`, max reg `0.7067`, worst fake `pnorm_4d_p3`: `1.0000`); `mpnn_ens_logit` `E = 0.3890` (worst fake `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]`) | **FAIL** |
| **`O1` Motif (`motif`)** | Class-balanced 31-family macro error at `N = 1024` (`<= 0.7x` `best_simple` = `0.4872`) | 3-seed mean `E = 0.4035` (ratio `0.8281` 2L-CI `[0.6749, 0.9708]`, max reg `0.2067`, worst fake `pnorm_4d_pinf`: `1.0000`); `motif_ens_logit` `E = 0.4081` (worst fake `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]`) | **FAIL** |
| **`O2` (4D Curvature `N=1,650`)** | `A_hat(1650) >= 0.95` on independent `order-1b` twin (`M = 500+500`) vs `ORDER-2` simple (`sparse_patterns_le6` = `0.9120` `[0.8928, 0.9280]`) | `mpnn` 3-seed mean `0.8830` (`mpnn_ens_logit`: `0.8890` `[0.8680, 0.9070]`); Amendment #5: **counting small patterns is enough** | **FAIL** |
| **`O3` (Dim `N=256`, 18 Unseen Regions)** | Dim-balanced macro-MAE `<= 0.7x` `mm_raw` (`0.3837`) and `mm_clamped` (`0.3824`), vs `ridge_l2_0p01_35` = `0.1772` `[0.1745, 0.1801]` | `mpnn` 3-seed mean MAE = `0.1662` `[0.1625, 0.1700]` (vs `mm_clp`: `0.4347` `[0.4250, 0.4449]`; vs `ridge`: `-0.0110` `[-0.0146, -0.0075]`; oracle `ridge_l2_0p01_35`: `0.1772`); Amendment #5: **the network adds signal (beats both val-selected and exam-oracle ORDER-2 simple baselines with 95% CI < 0)** | **PASS** |
| **`O4` (Short Rule `<= 6` Patterns)** | `>= 80%` neural-gain retention on sealed exam AND `0` surviving certified fakes in `ORDER-4` | `o4_strict_k5` `E = 0.4988` (worst fake `quasilattice_4d`: `1.0000`); `o4_plan44_intervals` `E = 0.3619` (worst fake `pnorm_4d_pinf`: `1.0000`); both failed `ORDER-4` adversarial survival | **FAIL** |

---

## 1. Master Prerequisite `O5` (No Generator Fingerprint — Pre-Exam Audit)

- **Verdict:** **`PASS`** (unlocks grading of `O1`–`O4`).
- **Explicit `O5` Scope Statement (Verbatim, Amendment #2 & #8):** With jointly shuffled labels, this control finds labels that leak through the pipeline or orders that stand in both halves. It does NOT find traces that a generator leaves in its orders. Only the twins (Trap 4) test that, and only for the three families that have twins (flat_4d_double_cone, ds_4d_double_cone, layered_3).
- **Stage-2 Trap-4 Twins (`4,000` orders/family/size, `N = 256, 512`):** `54/54` amended `O5` PASS (`53/54` legacy v1; `all_holm_pvals_ge_0p05 = True`).
  - **Retained Lone Legacy v1 Miss:** `N256 ds_4d_double_cone order3_dim_transformer` `AUC = 0.5241`, 95% CI `[0.5063, 0.5424]` (wholly inside amended `[0.45, 0.55]` equivalence band).
- **`O1` Trap-4b (`4,000`/family/size):** `78/78` amended PASS (`78/78` legacy v1).
- **`O4` Trap-4b (`4,000`/family/size):** `12/12` amended PASS (`12/12` legacy v1).
- **Jointly-Shuffled-Label Control (One-Run, `seed = 20270501`, `n_eval = 4000`):**
  - `order2_boosted_stumps`: `acc = 0.4990` `[0.4835, 0.5145]`, `AUC = 0.5086` `[0.4911, 0.5275]`, `amended_o5_pass = True`, `legacy_o5_v1_pass = True`.
  - `order2_logistic_l2`: `acc = 0.5035` `[0.4880, 0.5190]`, `AUC = 0.5088` `[0.4901, 0.5274]`, `amended_o5_pass = True`, `legacy_o5_v1_pass = True`.
  - `order3_mpnn`: `acc = 0.5108` `[0.4953, 0.5262]`, `AUC = 0.5189` `[0.5003, 0.5366]`, `amended_o5_pass = True`, `legacy_o5_v1_pass = False`.
- **Negative Controls (Proving `O5` Catches Real Leaks):** Planted-leak (`seed = 20270502`): `3/3` CAUGHT (`order2_logistic_l2` `acc = 1.0000`, `order2_boosted_stumps` `acc = 1.0000`, `order3_mpnn` `acc = 0.9995`); Pre-fix skip-edge twin negative control: `4/4` CAUGHT (`all_discriminators_caught_bug = True`).
- **`O2` Flat-vs-Flat Null Control (`seed = 20270503`, `n_eval = 4000`): `20/20` amended PASS** (`order2=True`, `order3_default=True`, `order3_cal=True`).

---

## 2. `O1` Blind Sealed Exam: Spacetime Recognition (`31` Families, `N = 1024`, `100` Orders/Family = `3100` Orders)

### 2.1 Sealed Exam Trap-1 / Trap-2 / Trap-5 Hygiene Audit

- **Trap 5 (Strict Partial Order & Dual Checkers):** `3100/3100` valid strict partial orders (`0` failures); curved/product dual checkers: `0 / 60000` mismatches across all `6` curved/product spacetimes (`all_exact_agreement = True`).
- **Trap 2 (Uniform Permutation & Zero Metadata Leak):** Pooled `passed = True` (`max_abs_signed_z = 1.2502`, `max_chi2_z = 1.6702`, `mean_gap_over_null = 1.0002`); per-family failed = `0/31` (`max_family_abs_signed_z = 3.8884`).
- **Trap 1 (`f2` Matching Audit):** Max `|mean(f2_fake) - mean(f2_partner)|` across all `13` fake families vs. canonical 4D partners = **`0.0065`** (`all_fakes_within_0p008_partner = True`); 4D spacetimes mean `f2 = 0.1132` vs. 13 fakes mean `f2 = 0.1132` (`|delta| = 0.0000`, 4D-vs-fakes `f2` linear AUC = `0.5130`, nonlinear max AUC = `0.5494`). Across all 18 spacetimes (`d ∈ {2,3,4,5}`), mean `f2 = 0.1998` (higher because `d=2,3` have larger `f2`; therefore we also report the 4D-restricted 5-vs-13 macro error alongside the primary 31-family metric).

### 2.2 Headline `O1` Scoreboard (Pure-Adjacency vs. Motif Strictly Separated; Amendment #6 Worst Fake FPR Beside Every Score)

| Group | Model | Class-Bal Macro Err (`E`) | Unw. 31-Fam Err | 4D-Only (5v13) Err | Ratio `E/E_simple` (2L 95% CI) | Delta `E-E_simple` (2L 95% CI) | Max Fam Reg (`<=0.03`) | Worst Fake-Family FPR (Amend. #6) | Pooled AUC | `O1` Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: | :---: |
| `ORDER-2` Simple | `logistic_l2_0p01_35 (val best_simple)` | `0.4872` | `0.4310` | `0.4731` | `1.0000` (ref) | `0.0000` (ref) | `0.0000` | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.6526` | ref |
| `ORDER-2` Oracle | `sparse_pattern_le6 (exam-oracle)` | `0.2185` | `0.2394` | `0.3446` | — | — | — | `growth_memory_poset`: `1.0000` `[0.9630, 1.0000]` | `0.7945` | anti-strawman |
| `ORDER-3` Pure-Adj | **`mpnn` (3-seed mean ± SD)** | `0.3858` ± `0.0322` | `0.3348` | `0.3724` | `0.7919` `[0.6003, 0.9891]` | `-0.1014` `[-0.2126, -0.0044]` | `0.7067` (`ds2_cylinder_2d`) | `pnorm_4d_p3`: `1.0000` | `0.7727` | **FAIL** |
| `ORDER-3` Pure-Adj | `mpnn_ens_logit` | `0.3890` | `0.3348` | `0.3623` | `0.7983` `[0.5802, 1.0264]` | `-0.0983` `[-0.2214, 0.0116]` | `0.9200` (`ds2_cylinder_2d`) | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7723` | **FAIL** |
| `ORDER-3` Pure-Adj | **`transformer` (3-seed mean ± SD)** | `0.4365` ± `0.0125` | `0.3740` | `0.4121` | `0.8958` `[0.7293, 1.0860]` | `-0.0507` `[-0.1502, 0.0370]` | `0.7333` (`ds2_cylinder_2d`) | `quasilattice_4d`: `1.0000` | `0.6801` | **FAIL** |
| `ORDER-3` Pure-Adj | `transformer_ens_logit` | `0.4405` | `0.3784` | `0.4127` | `0.9040` `[0.7267, 1.1142]` | `-0.0468` `[-0.1466, 0.0504]` | `0.9900` (`ds2_cylinder_2d`) | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7284` | **FAIL** |
| `ORDER-3` Motif | **`motif` (3-seed mean ± SD)** | `0.4035` ± `0.0387` | `0.3444` | `0.3879` | `0.8281` `[0.6749, 0.9708]` | `-0.0838` `[-0.1723, -0.0120]` | `0.2067` (`growth_memory_poset`) | `pnorm_4d_pinf`: `1.0000` | `0.5862` | **FAIL** |
| `ORDER-3` Motif | `motif_ens_logit` | `0.4081` | `0.3487` | `0.3881` | `0.8375` `[0.6646, 0.9794]` | `-0.0792` `[-0.1707, -0.0094]` | `0.0900` (`ds2_cylinder_2d`) | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.6436` | **FAIL** |
| `ORDER-3` Cross-Arch | `grand9_ens_logit` | `0.4285` | `0.3668` | `0.4058` | `0.8795` `[0.7082, 1.0702]` | `-0.0587` `[-0.1568, 0.0299]` | `0.7900` (`ds2_cylinder_2d`) | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7823` | **FAIL** |
| `ORDER-4` Short Rule | `o4_strict_k5` | `0.4988` | `0.4184` | `0.4988` | — | — | — | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.5408` | **FAIL** |
| `ORDER-4` Short Rule | `o4_plan44_intervals` | `0.3619` | `0.3035` | `0.3619` | — | — | — | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.5475` | **FAIL** |

### 2.3 All 7 Frozen `ORDER-2` Baselines & All 9 Individual `ORDER-3` Seeds on Sealed Exam `O1`

| Model | Class-Bal Macro Err | Unw. 31-Fam Err | Spacetime Mean Err | Fake Mean Err | Worst Fake-Family FPR (Wilson 95% CI) | Pooled AUC |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `ORDER-2/boosted_stumps_16_35` | `0.4612` | `0.3868` | `0.0000` | `0.9223` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7351` |
| `ORDER-2/decision_tree_d4_35` | `0.4615` | `0.3871` | `0.0000` | `0.9231` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.5385` |
| `ORDER-2/logistic_l2_0p01_35` | `0.4872` | `0.4310` | `0.1383` | `0.8362` | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.6526` |
| `ORDER-2/logistic_l2_1p0_35` | `0.5707` | `0.5142` | `0.2206` | `0.9208` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.5366` |
| `ORDER-2/sparse_pattern_le6` | `0.2185` | `0.2394` | `0.3478` | `0.0892` | `growth_memory_poset`: `1.0000` `[0.9630, 1.0000]` | `0.7945` |
| `ORDER-2/trivial_boosted_3` | `0.5057` | `0.4384` | `0.0883` | `0.9231` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.4527` |
| `ORDER-2/trivial_logistic_3` | `0.5154` | `0.5226` | `0.5600` | `0.4708` | `pnorm_3d_p3`: `1.0000` `[0.9630, 1.0000]` | `0.4160` |
| `ORDER-3/mpnn_s20270101` | `0.3518` | `0.3126` | `0.1089` | `0.5946` | `pnorm_4d_p3`: `1.0000` `[0.9630, 1.0000]` | `0.7994` |
| `ORDER-3/mpnn_s20270102` | `0.3900` | `0.3345` | `0.0461` | `0.7338` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7385` |
| `ORDER-3/mpnn_s20270103` | `0.4158` | `0.3574` | `0.0539` | `0.7777` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7802` |
| `ORDER-3/motif_s20270101` | `0.4396` | `0.3719` | `0.0200` | `0.8592` | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.5825` |
| `ORDER-3/motif_s20270102` | `0.4081` | `0.3484` | `0.0378` | `0.7785` | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.6567` |
| `ORDER-3/motif_s20270103` | `0.3627` | `0.3129` | `0.0539` | `0.6715` | `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]` | `0.5195` |
| `ORDER-3/transformer_s20270101` | `0.4400` | `0.3781` | `0.0561` | `0.8238` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.7736` |
| `ORDER-3/transformer_s20270102` | `0.4226` | `0.3565` | `0.0122` | `0.8331` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.6185` |
| `ORDER-3/transformer_s20270103` | `0.4469` | `0.3874` | `0.0783` | `0.8154` | `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]` | `0.6481` |

### 2.4 Anti-Strawman Check vs. Exam-Oracle Best `ORDER-2` (`sparse_pattern_le6`) & Fixed-Family Bootstrap

- **`mpnn` (3-seed mean):** vs `val best_simple` (`logistic_l2_0p01_35`): fixed-family ratio 95% CI `[0.7797, 0.8042]`, delta 95% CI `[-0.1080, -0.0947]`, families regressing `> 0.03`: `3` (`ds2_cylinder_2d, quasilattice_4d, r_x_s2_3d`); vs exam-oracle `sparse_pattern_le6` (`E = 0.2185`): ratio `1.7658` 2L-CI `[0.8843, 4.2699]`, delta `0.1673` 2L-CI `[-0.0389, 0.3478]`.
- **`motif` (3-seed mean):** vs `val best_simple` (`logistic_l2_0p01_35`): fixed-family ratio 95% CI `[0.8174, 0.8392]`, delta 95% CI `[-0.0896, -0.0778]`, families regressing `> 0.03`: `2` (`ds2_cylinder_2d, growth_memory_poset`); vs exam-oracle `sparse_pattern_le6` (`E = 0.2185`): ratio `1.8466` 2L-CI `[0.9808, 4.2367]`, delta `0.1850` 2L-CI `[-0.0072, 0.3443]`.
- **`transformer` (3-seed mean):** vs `val best_simple` (`logistic_l2_0p01_35`): fixed-family ratio 95% CI `[0.8851, 0.9070]`, delta 95% CI `[-0.0564, -0.0449]`, families regressing `> 0.03`: `5` (`ds2_cylinder_2d, glued_seam_4d, orthant_3d, quasilattice_4d, r_x_s2_3d`); vs exam-oracle `sparse_pattern_le6` (`E = 0.2185`): ratio `1.9977` 2L-CI `[1.0256, 4.8657]`, delta `0.2180` 2L-CI `[0.0080, 0.3950]`.

### 2.5 Exact Per-Family Error Rates Across All `31` Sealed Exam Families (`N = 1,024`, `n = 100` / Family)

| Family | Label | `best_simple` (`lr35`) | `oracle_o2` | `mpnn_3s` | `mpnn_ens` | `trf_3s` | `motif_3s` | `motif_ens` | `grand9` | `o4_k5` | `o4_p44` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clustered_thomas_4d` | `0` | `1.0000` | `0.0400` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `ds2_cylinder_2d` | `1` | `0.0000` | `0.0000` | `0.7067` | `0.9200` | `0.7333` | `0.0600` | `0.0900` | `0.7900` | `0.0000` | `0.0000` |
| `ds2_x_s2` | `1` | `0.5500` | `1.0000` | `0.2133` | `0.0000` | `0.0000` | `0.0300` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `ds2_x_s2_x_r_5d` | `1` | `1.0000` | `1.0000` | `0.1133` | `0.0000` | `0.0000` | `0.5567` | `0.6100` | `0.0300` | `0.0000` | `0.0000` |
| `flrw_matter_2d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_matter_3d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_matter_4d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_matter_5d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_radiation_2d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_radiation_3d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_radiation_4d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `flrw_radiation_5d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `glued_seam_4d` | `0` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.1333` | `0.0000` | `0.0000` | `0.0000` | `0.9700` | `1.0000` |
| `growth_memory_poset` | `0` | `0.0500` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.2567` | `0.0000` | `0.0000` | `1.0000` | `0.0000` |
| `orthant_3d` | `0` | `0.9200` | `0.0700` | `0.6600` | `0.7200` | `0.9733` | `0.7467` | `0.9800` | `0.9700` | `1.0000` | `0.0900` |
| `orthant_4d` | `0` | `1.0000` | `0.0500` | `0.8600` | `0.8500` | `1.0000` | `0.8200` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `pnorm_3d_p1` | `0` | `1.0000` | `0.0000` | `0.1200` | `0.0400` | `0.6433` | `1.0000` | `1.0000` | `0.5800` | `1.0000` | `0.0700` |
| `pnorm_3d_p1p5` | `0` | `1.0000` | `0.0000` | `0.8400` | `0.9400` | `0.9733` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9000` |
| `pnorm_3d_p3` | `0` | `1.0000` | `0.0000` | `0.8933` | `0.9500` | `0.9900` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `pnorm_4d_p1` | `0` | `1.0000` | `0.0000` | `0.9500` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `pnorm_4d_p1p5` | `0` | `1.0000` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `pnorm_4d_p3` | `0` | `1.0000` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `pnorm_4d_pinf` | `0` | `1.0000` | `0.0000` | `0.8067` | `0.9200` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `quasilattice_4d` | `0` | `0.9000` | `0.0000` | `0.9967` | `1.0000` | `1.0000` | `0.1833` | `0.1100` | `1.0000` | `1.0000` | `0.3500` |
| `r_x_s2_3d` | `1` | `0.0000` | `0.2200` | `0.2200` | `0.0400` | `0.1433` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `r_x_s2_x_r` | `1` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `r_x_s2_x_r2_5d` | `1` | `0.8900` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0133` | `0.0100` | `0.0000` | `0.0000` | `0.0000` |
| `tilted_box_2d` | `1` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0033` | `0.0100` | `0.0100` | `0.0000` | `0.0000` | `0.0000` |
| `tilted_box_3d` | `1` | `0.0000` | `0.0400` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `tilted_box_4d` | `1` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `tilted_box_5d` | `1` | `0.0500` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |

### 2.6 `clustered_thomas_4d` Trap-3 Conformal-Clumping Caveat & `O1` Sensitivity Table (`18` Spacetimes + `12` Fakes)

- **Trap-3 Conformal-Clumping Caveat:** For a single finite causal order, clustered points are indistinguishable from an even sprinkling of a conformally flat spacetime whose conformal factor bends from clump to clump (Plan Trap 3). In the sealed exam, clustered_thomas_4d counts as a fake only because each clump holds ~8 events, so any matching conformal geometry would have to vary from dot to dot rather than smoothly across the region.
- **Sensitivity Result (`30` Families = `18` Spacetimes + `12` Fakes, Excluding `clustered_thomas_4d`):** Every neural architecture remains well above the `<= 0.70` ratio bar and retains `1.0000` FPR on non-round-cone fakes (`pnorm_4d_*`, `quasilattice_4d`), so **every `O1` verdict stays `FAIL`**.

| Group | Model | 18v12 Class-Bal Macro Err | Unw. 30-Fam Err | 4D-Only (5v12) Err | Ratio vs `best_simple` | Delta vs `best_simple` | Worst Remaining Fake FPR | `O1` Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `ORDER-2` Simple | logistic_l2_0p01_35 (val best_simple) | `0.4804` | `0.4120` | `0.4662` | `1.0000` | `0.0000` | `pnorm_4d_pinf`: `1.0000` | **ref** |
| `ORDER-2` Oracle | sparse_pattern_le6 (exam-oracle) | `0.2206` | `0.2460` | `0.3467` | `0.4591` | `-0.2599` | `growth_memory_poset`: `1.0000` | **anti-strawman** |
| `ORDER-3` Pure-Adj | **`mpnn` (3-seed mean)** | `0.3734` | `0.3127` | `0.3599` | `0.7773` | `-0.1070` | `pnorm_4d_p3`: `1.0000` | **FAIL** |
| `ORDER-3` Pure-Adj | `mpnn_ens_logit` | `0.3775` | `0.3127` | `0.3508` | `0.7858` | `-0.1029` | `quasilattice_4d`: `1.0000` | **FAIL** |
| `ORDER-3` Pure-Adj | **`transformer` (3-seed mean)** | `0.4292` | `0.3531` | `0.4047` | `0.8933` | `-0.0512` | `quasilattice_4d`: `1.0000` | **FAIL** |
| `ORDER-3` Pure-Adj | `transformer_ens_logit` | `0.4332` | `0.3577` | `0.4054` | `0.9017` | `-0.0472` | `quasilattice_4d`: `1.0000` | **FAIL** |
| `ORDER-3` Motif | **`motif` (3-seed mean)** | `0.3939` | `0.3226` | `0.3783` | `0.8199` | `-0.0865` | `pnorm_4d_pinf`: `1.0000` | **FAIL** |
| `ORDER-3` Motif | `motif_ens_logit` | `0.3987` | `0.3270` | `0.3787` | `0.8300` | `-0.0817` | `pnorm_4d_pinf`: `1.0000` | **FAIL** |
| `ORDER-3` Cross-Arch | `grand9_ens_logit` | `0.4207` | `0.3457` | `0.3979` | `0.8757` | `-0.0597` | `quasilattice_4d`: `1.0000` | **FAIL** |
| `ORDER-4` Short Rule | `o4_strict_k5` | `0.4988` | `0.3990` | `0.4988` | `1.0382` | `0.0183` | `quasilattice_4d`: `1.0000` | **FAIL** |
| `ORDER-4` Short Rule | `o4_plan44_intervals` | `0.3504` | `0.2803` | `0.3504` | `0.7294` | `-0.1300` | `pnorm_4d_pinf`: `1.0000` | **FAIL** |

---

## 3. `O2` Curvature (`H*tau = 1.00`, `N = 1650`, Cross-Generator `order-1b` Twin Verification)

- **Verdict:** **`FAIL`** — Amendment #5 binding conclusion: **`"counting small patterns is enough"`**.
- **Dataset & Hygiene:** Independent `trap4_twin_generators.py` (`500` `flat_4d_double_cone` + `500` `ds_4d_double_cone` = `1000` orders, `base_seed = 20270702`), `mean_f2(flat) = 0.1002`, `mean_f2(dS) = 0.1132`, Trap-2 `passed = True` (`max_abs_signed_z = 1.8354`).

| Group | Model (Frozen `cal` Threshold) | `1b` Twin Acc | `1b` Twin Wilson 95% CI | `1b` Twin ROC-AUC | `1a` Ref Acc (`M=500`) | Delta (`1b - 1a`) | CIs Overlap? |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `ORDER-2` Simple | `sparse_patterns_le6` | `0.9120` | `[0.8928, 0.9280]` | `0.9701` | `0.9060` | `0.0060` | `True` |
| `ORDER-2` Simple | `f2_map4b` | `0.8980` | `[0.8777, 0.9153]` | `0.9663` | `0.8940` | `0.0040` | `True` |
| `ORDER-2` Simple | `logistic_l2_0p1_35` | `0.9060` | `[0.8863, 0.9226]` | `0.9671` | `0.8990` | `0.0070` | `True` |
| `ORDER-2` Simple | `logistic_l2_1p0_35` | `0.9020` | `[0.8820, 0.9189]` | `0.9662` | `0.8950` | `0.0070` | `True` |
| `ORDER-2` Simple | `patterns_21_lr_1p0` | `0.8980` | `[0.8777, 0.9153]` | `0.9661` | `0.8920` | `0.0060` | `True` |
| `ORDER-2` Simple | `boosted_stumps_16_35` | `0.9060` | `[0.8863, 0.9226]` | `0.9618` | `0.8890` | `0.0170` | `True` |
| `ORDER-2` Simple | `s_quarter` | `0.8690` | `[0.8467, 0.8885]` | `0.9493` | `0.8690` | `0.0000` | `True` |
| `ORDER-3` 3-Seed | **`mpnn` (3-seed mean ± SD)** | `0.8830` ± `0.0085` | — | `0.9563` | `0.8743` | `0.0087` | — |
| `ORDER-3` Ens | `mpnn_ens_logit` | `0.8890` | `[0.8680, 0.9070]` | `0.9540` | `0.8730` | `0.0160` | `True` |
| `ORDER-3` 3-Seed | **`motif` (3-seed mean ± SD)** | `0.8623` ± `0.0021` | — | `0.9432` | `0.8533` | `0.0090` | — |
| `ORDER-3` Ens | `motif_ens_logit` | `0.8640` | `[0.8414, 0.8839]` | `0.9454` | `0.8530` | `0.0110` | `True` |
| `ORDER-3` 3-Seed | **`transformer` (3-seed mean ± SD)** | `0.8493` ± `0.0235` | — | `0.9399` | `0.8407` | `0.0087` | — |
| `ORDER-3` Ens | `transformer_ens_logit` | `0.8460` | `[0.8223, 0.8670]` | `0.9367` | `0.8390` | `0.0070` | `True` |
| `ORDER-3` Ens | `grand9_ens_logit` | `0.8830` | `[0.8616, 0.9015]` | `0.9521` | `0.8640` | `0.0190` | `True` |

---

## 4. `O3` Blind Sealed Exam: Dimension Estimation (`N = 256`, `18` Unseen Spacetime Regions x `200` = `3600` Orders)

- **Primary `mpnn` Verdict:** **`PASS`** (Amendment #5: **the network adds signal (beats both val-selected and exam-oracle ORDER-2 simple baselines with 95% CI < 0)**).
- **Trap-2 Order-Leak Audit:** `passed = True` (`max_abs_signed_z = 0.8770`, `mean_gap_over_null = 1.0001`).

### 4.1 Headline `O3` Dimension Scoreboard (`ORDER-2` Simple & `d_MM` with Identical 95% CIs Beside Every Neural Model — Amendment #5)

| Group | Model | Dim-Bal Macro MAE (95% CI) | Unw. 18-Cell MAE | Ratio vs `mm_raw` (95% CI) | Ratio vs `mm_clamped` (95% CI) | Delta vs `ridge` (95% CI) | Discrete Acc | `O3` Verdict |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | ---: | :---: |
| Analytical | `constant_3_5` | `1.0000` `[1.0000, 1.0000]` | `1.0000` | `2.6059` `[2.5863, 2.6263]` | `2.6152` `[2.5953, 2.6357]` | `0.8228` `[0.8199, 0.8255]` | `0.2778` | **ref** |
| Analytical | `mm_raw` | `0.3837` `[0.3808, 0.3866]` | `0.4032` | `1.0000` `[1.0000, 1.0000]` | `1.0036` `[1.0029, 1.0042]` | `0.2065` `[0.2025, 0.2105]` | `0.6711` | **ref** |
| Analytical | `mm_clamped_2_5` | `0.3824` `[0.3794, 0.3853]` | `0.4019` | `0.9965` `[0.9958, 0.9971]` | `1.0000` `[1.0000, 1.0000]` | `0.2052` `[0.2011, 0.2092]` | `0.6711` | **ref** |
| `ORDER-2` `f2`-only | `f2_only_tree` | `0.4377` `[0.4328, 0.4426]` | `0.4460` | `1.1406` `[1.1267, 1.1545]` | `1.1447` `[1.1307, 1.1586]` | `0.2605` `[0.2548, 0.2660]` | `0.6806` | **ref** |
| `ORDER-2` `f2`-only | `f2_only_boosted` | `0.4216` `[0.4180, 0.4252]` | `0.4285` | `1.0988` `[1.0887, 1.1089]` | `1.1027` `[1.0926, 1.1128]` | `0.2444` `[0.2398, 0.2491]` | `0.6525` | **ref** |
| `ORDER-2` Simple | `sparse_pattern_le6` | `0.4827` `[0.4785, 0.4871]` | `0.4901` | `1.2578` `[1.2473, 1.2686]` | `1.2623` `[1.2517, 1.2732]` | `0.3055` `[0.3003, 0.3105]` | `0.5922` | **ref** |
| `ORDER-2` Simple | `decision_tree_d4_35` | `0.2806` `[0.2758, 0.2855]` | `0.2908` | `0.7313` `[0.7182, 0.7446]` | `0.7339` `[0.7208, 0.7473]` | `0.1034` `[0.0981, 0.1086]` | `0.6964` | **ref** |
| `ORDER-2` Simple | `boosted_stumps_16_35` | `0.2543` `[0.2510, 0.2575]` | `0.2628` | `0.6626` `[0.6527, 0.6727]` | `0.6650` `[0.6550, 0.6751]` | `0.0771` `[0.0733, 0.0808]` | `0.7597` | **ref** |
| `ORDER-2` Simple | `ridge_l2_0p1_35` | `0.1872` `[0.1850, 0.1894]` | `0.1936` | `0.4877` `[0.4809, 0.4948]` | `0.4895` `[0.4827, 0.4965]` | `0.0100` `[0.0083, 0.0116]` | `0.9347` | **ref** |
| `ORDER-2` Primary | `ridge_l2_0p01_35` | `0.1772` `[0.1745, 0.1801]` | `0.1819` | `0.4618` `[0.4539, 0.4699]` | `0.4634` `[0.4556, 0.4715]` | `0.0000` `[0.0000, 0.0000]` | `0.9600` | **ref** |
| `ORDER-3` Pure-Adj | `mpnn_3seed_mean` | `0.1662` `[0.1625, 0.1700]` | `0.1712` | `0.4331` `[0.4234, 0.4433]` | `0.4347` `[0.4250, 0.4449]` | `-0.0110` `[-0.0146, -0.0075]` | `0.8944` | **PASS** |
| `ORDER-3` Pure-Adj | `mpnn_ens` | `0.1630` `[0.1593, 0.1668]` | `0.1680` | `0.4249` `[0.4152, 0.4351]` | `0.4264` `[0.4166, 0.4367]` | `-0.0142` `[-0.0177, -0.0107]` | `0.8942` | **PASS** |
| `ORDER-3` Pure-Adj | `transformer_3seed_mean` | `0.1870` `[0.1835, 0.1904]` | `0.1926` | `0.4872` `[0.4778, 0.4969]` | `0.4889` `[0.4795, 0.4986]` | `0.0097` `[0.0064, 0.0131]` | `0.8790` | **PASS** |
| `ORDER-3` Pure-Adj | `transformer_ens` | `0.1847` `[0.1812, 0.1882]` | `0.1902` | `0.4813` `[0.4718, 0.4910]` | `0.4830` `[0.4735, 0.4928]` | `0.0075` `[0.0041, 0.0109]` | `0.8814` | **PASS** |
| `ORDER-3` Motif | `motif_3seed_mean` | `0.2110` `[0.2057, 0.2161]` | `0.2199` | `0.5497` `[0.5359, 0.5633]` | `0.5517` `[0.5378, 0.5653]` | `0.0337` `[0.0289, 0.0385]` | `0.7994` | **PASS** |
| `ORDER-3` Motif | `motif_ens` | `0.2103` `[0.2050, 0.2155]` | `0.2193` | `0.5480` `[0.5342, 0.5616]` | `0.5500` `[0.5361, 0.5636]` | `0.0331` `[0.0282, 0.0378]` | `0.8011` | **PASS** |
| `ORDER-3` Cross-Arch | `grand9_ens` | `0.1815` `[0.1779, 0.1852]` | `0.1880` | `0.4730` `[0.4635, 0.4829]` | `0.4747` `[0.4651, 0.4846]` | `0.0043` `[0.0010, 0.0076]` | `0.8567` | **PASS** |

### 4.2 Per-`(region, dim)` Cell MAE Table Across All `18` Sealed-Exam Unseen Regions (`n = 200` / Cell)

| Unseen Exam Region | `d` | Mean `f2` | `mm_raw` | `mm_clp` | `ridge_35` | `oracle_o2` | `mpnn_3s` | `mpnn_ens` | `trf_3s` | `motif_3s` | `grand9` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ds2_cylinder_2d` | `2` | `0.2901` | `0.7029` | `0.7029` | `0.3703` | `0.3703` | `0.2729` | `0.2729` | `0.3862` | `0.3459` | `0.3350` |
| `flrw_matter_2d` | `2` | `0.4076` | `0.2696` | `0.2696` | `0.0476` | `0.0476` | `0.0288` | `0.0237` | `0.0456` | `0.0184` | `0.0193` |
| `flrw_radiation_2d` | `2` | `0.4415` | `0.1652` | `0.1652` | `0.0500` | `0.0500` | `0.0214` | `0.0173` | `0.0426` | `0.0175` | `0.0221` |
| `tilted_box_2d` | `2` | `0.5014` | `0.0405` | `0.0187` | `0.0443` | `0.0443` | `0.0172` | `0.0120` | `0.0217` | `0.0208` | `0.0116` |
| `flrw_matter_3d` | `3` | `0.1968` | `0.1886` | `0.1886` | `0.1886` | `0.1886` | `0.1078` | `0.1054` | `0.1194` | `0.0091` | `0.0764` |
| `flrw_radiation_3d` | `3` | `0.2431` | `0.0932` | `0.0932` | `0.1713` | `0.1713` | `0.0898` | `0.0857` | `0.0929` | `0.0110` | `0.0570` |
| `r_x_s2_3d` | `3` | `0.2109` | `0.1022` | `0.1022` | `0.1205` | `0.1205` | `0.3561` | `0.3561` | `0.2306` | `0.6051` | `0.3972` |
| `tilted_box_3d` | `3` | `0.2485` | `0.1103` | `0.1103` | `0.0874` | `0.0874` | `0.0753` | `0.0723` | `0.1517` | `0.0142` | `0.0668` |
| `ds2_x_s2` | `4` | `0.1170` | `0.1848` | `0.1848` | `0.5099` | `0.5099` | `1.0358` | `1.0358` | `1.0116` | `1.0159` | `1.0211` |
| `flrw_matter_4d` | `4` | `0.1038` | `0.1376` | `0.1376` | `0.0903` | `0.0903` | `0.0442` | `0.0404` | `0.0572` | `0.0213` | `0.0369` |
| `flrw_radiation_4d` | `4` | `0.1124` | `0.1640` | `0.1640` | `0.0787` | `0.0787` | `0.0348` | `0.0310` | `0.0351` | `0.0143` | `0.0238` |
| `r_x_s2_x_r` | `4` | `0.1109` | `0.1270` | `0.1270` | `0.2944` | `0.2944` | `0.5857` | `0.5857` | `0.8683` | `0.9572` | `0.8033` |
| `tilted_box_4d` | `4` | `0.1165` | `0.1861` | `0.1861` | `0.1240` | `0.1240` | `0.0453` | `0.0382` | `0.1169` | `0.1143` | `0.0844` |
| `ds2_x_s2_x_r_5d` | `5` | `0.1109` | `1.1216` | `1.1216` | `0.2419` | `0.2419` | `0.0191` | `0.0127` | `0.0148` | `0.0159` | `0.0059` |
| `flrw_matter_5d` | `5` | `0.0819` | `0.7494` | `0.7494` | `0.3122` | `0.3122` | `0.2306` | `0.2286` | `0.1710` | `0.4520` | `0.2713` |
| `flrw_radiation_5d` | `5` | `0.0926` | `0.8964` | `0.8964` | `0.2761` | `0.2761` | `0.0825` | `0.0810` | `0.0718` | `0.2901` | `0.1278` |
| `r_x_s2_x_r2_5d` | `5` | `0.1121` | `1.1323` | `1.1323` | `0.1281` | `0.1281` | `0.0140` | `0.0079` | `0.0151` | `0.0183` | `0.0128` |
| `tilted_box_5d` | `5` | `0.0912` | `0.8849` | `0.8849` | `0.1386` | `0.1386` | `0.0207` | `0.0180` | `0.0138` | `0.0170` | `0.0113` |

---

## 5. `O4` Short Rule on Sealed Exam (`<= 6` Patterns)

- **Verdict:** **`FAIL`** — Hard prerequisite `O1` failed (`O1 = FAIL`), both frozen exam-blind short rules failed active 3-family `ORDER-4` certified adversarial survival (`6,292/9,216` and `4,021/9,216` active single-region fakes fooled; post-audit withdrawal of `cert_disconnected_high_f2` — which embeds into one flat spacetime with `0 / 1,047,552` mismatches — leaves `0/5` targets surviving across `46,080` active evaluations), and both failed `>= 80%` retention on `val N = 1,024` prior to the exam.
- **`o4_strict_k5` (`1341c0f3...`):** Sealed-exam class-balanced macro error = `0.4988` (worst fake `quasilattice_4d`: `1.0000` `[0.9630, 1.0000]`); sealed-exam gain retention vs `motif` 3-seed mean = `-13.85%`, vs `mpnn` 3-seed mean = `-11.44%`.
- **`o4_plan44_intervals` (`5899a030...`):** Sealed-exam class-balanced macro error = `0.3619` (worst fake `pnorm_4d_pinf`: `1.0000` `[0.9630, 1.0000]`); sealed-exam gain retention vs `motif` 3-seed mean = `149.62%`, vs `mpnn` 3-seed mean = `123.59%` (note: retains >100% of the failed neural gain on the sealed exam, yet still fails `O4` on the `O1` prerequisite, `val` retention, `ORDER-4` adversarial survival, and suffers `1.0000` FPR on seven unseen fake families).

---

## 6. Scientific Post-Mortem (Key Blind-Exam Findings)

1. **`O1` OOD Failure Driven by Geometric Fakes & Closed-Topology Spacetimes:** Every neural architecture missed both the `<= 0.7x` macro-error ratio and the `<= 0.03` max per-family regression bar (`mpnn` 3-seed mean `E = 0.3858`, ratio `0.7919`, max reg `0.7067` on `ds2_cylinder_2d`; `motif` 3-seed mean `E = 0.4035`, ratio `0.8281`; `transformer` 3-seed mean `E = 0.4365`, ratio `0.8958`). Unseen geometric non-spacetimes (`pnorm_4d_p1`, `pnorm_4d_p1p5`, `pnorm_4d_p3`, `pnorm_4d_pinf`, `clustered_thomas_4d`) fooled frozen neural models at `0.8067`–`1.0000` FPR, while genuine closed-spatial-slice `ds2_cylinder_2d` caused `0.7067` (`mpnn_3s`) and `0.7333` (`trf_3s`) false negatives. Excluding `clustered_thomas_4d` (Plan Trap 3 conformal-clumping caveat) yields `best_simple` `0.4804`, `mpnn` 3-seed mean `0.3734` (ratio `0.7773`), and `motif` 3-seed mean `0.3939` (ratio `0.8199`), leaving every `O1` verdict `FAIL`.
2. **`O2` Cross-Generator Parity Confirmed (`"counting small patterns is enough"`):** On independent `order-1b` twins (`N = 1650`, `H*tau = 1.00`), every frozen model overlapped its `order-1a` 95% CI within `<= 0.0190`. Simple `ORDER-2/sparse_patterns_le6` (`0.9120` `[0.8928, 0.9280]`) and `f2_map4b` (`0.8980`) beat every neural architecture (`mpnn` 3-seed mean `0.8830`, `motif` `0.8623`, `transformer` `0.8493`).
3. **`O3` Nuanced `PASS` with Compact-`S^2` Product Blind Spot:** Primary pure-adjacency `mpnn_3seed_mean` achieved dim-balanced macro-MAE `0.1662` `[0.1625, 0.1700]` (`0.4347x` `mm_clamped`, beating `ridge_l2_0p01_35` = `0.1772` by `-0.0110` `[-0.0146, -0.0075]`), whereas `transformer_3seed_mean` (`0.1870`) and `motif_3seed_mean` (`0.2110`) passed against `d_MM` but did NOT beat `ridge_l2_0p01_35` (Amendment #5: counting small patterns is enough for those two architectures). Critically, all three neural families misestimated 4D compact-`S^2` product spacetimes (`ds2_x_s2` MAE `1.0358` for `mpnn_3s`, `1.0159` for `motif_3s`; `r_x_s2_x_r` MAE `0.5857` for `mpnn_3s`), leaving `ridge_l2_0p01_35` higher on discrete rounded accuracy (`0.9600` vs `mpnn_3s` `0.8944`).

