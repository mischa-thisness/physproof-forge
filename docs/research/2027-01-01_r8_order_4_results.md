# Round 8 `ORDER-4` + `O4-DISTILL` Results: Exam-Blind Short-Rule Distillation & Certified Adversarial Fake Search

- **Epistemic Status:** **`computed, not proved`** (`epistemic_label == "computed_not_proved"`, `KERNEL_AUTHORITY == 0`).
- **Scope & Exam Blindness:** 100% blind to the sealed exam (`r8_order_exam_worlds.py` was never opened or imported). All `O4` distillation, `val` model selection, and `ORDER-4` adversarial searches used strictly `campaigns/r8_order_worlds_train.py`, frozen Stage-2 `order-s2` checkpoints, and `trap4_twin_generators.py` (SHA-256 `2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386`) for Trap-4b only.
- **Primary Raw Receipt:** `campaigns/receipts/r8_order_4_raw.json` (byte-identical to coordination artifact `round8/models/order-4/r8_order_4_raw.json`, post-audit SHA-256 `7964249f0b0c6579afeb2a2454d5ecc59775a6c3e7bc624a839fce9eca913a1f`; pre-audit frozen SHA-256 `7ecbf80ce64c23da322ac1d38baf9da8922c989d1b04b176ad2cb8a7b027ae1f`).
- **Frozen Short Rules:** `o4_short_rule_strict_k5.json` (SHA-256 `1341c0f377d9c89423f7c2fa35abb62d6b1295fabcdbaa200697f3c8a6b4280c`) and `o4_short_rule_plan44_intervals.json` (SHA-256 `5899a030cd15065e115a43191d2e7f9bcaff2993404eeb2feee93fd9d151c8eb`).
- **Top Certified Adversarial Fakes Bundle (`LAB-7`):** `order4_top_certified_fakes_adjs.npz` (SHA-256 `20348a78be62286d5a58fdeefdcfe90fda791fe20f0ecf76815c75ca1940eacc`).
- **Implementation & Verification:** `campaigns/r8_order_adversarial.py`, `tests/test_r8_order_adversarial.py` (12/12 bare-stdlib PASS), `guards/guard_mutation.py` (8/8 ORDER-4 fail-closed mutants KILLED), `guards/spdx_audit.py` (PASS, root `dependencies = []`), GPU-vs-CPU `best_simple` scorer parity `max_abs_diff = 5.241e-07`.
- **What "Fake" Means Here (Explicit Scope Definition):** Throughout `ORDER-4` and `ORDER-7`, `"fake"` means **"not an even sprinkling of one connected region without holes, with round light cones."** Note explicitly that two far-apart regions in one flat spacetime produce disconnected pieces (`cert_disconnected_high_f2`, withdrawn below), two thin sheets separated by a gap would also give two layers (`h <= 2`), and two cones placed tip-to-tip would give a universal post; therefore the three remaining active `ORDER-4` certified families (`cert_bipartite_high_f2`, `cert_kr3_high_f2`, `cert_post_bottleneck`) hold strictly relative to **one connected region without holes**. No theorem stands behind this. Odd shapes are not excluded: two thin sheets joined by a thin bridge are one connected region and would also give two layers. "Certified" means here that the rule gave no false alarm on 1,000 test spacetimes of ordinary shape.
- **Post-Audit Physics Correction (`cert_disconnected_high_f2` WITHDRAWN):** Independent verification (`round8/check_two_piece_fake.py`) proved that **`cert_disconnected_high_f2` is NOT a non-spacetime fake**: all `5` stored `cert_disconnected_high_f2` matrices embed with **`0 / 1,047,552`** matrix entries differing into **one flat spacetime with one round light cone** as independent points in spacelike-separated regions (for example, `motif_ens_logit` restart `2`: `dims [5, 5]`, `774 + 250` events in two far-apart 5D double cones -> the models calling it `"spacetime"` were right). The earlier `0 / 1,000` audit missed this because all `1,000` `val` spacetimes were single connected regions. All `cert_disconnected_high_f2` rows remain reported transparently below and are explicitly marked **`WITHDRAWN (valid multi-region flat spacetime)`**; headline totals below use strictly the **3 active single-region certified families (`46,080` valid evaluations = `9,216` per target)**.

---

## Executive Summary & Lean `ORDER-6` Verdict (`PLAN.md §3.6`)

1. **Exam-Blind Short-Rule Distillation (`O4`) — FAIL (Both Strict `$k \le 5$` and Interval-Augmented Grammars Miss `>= 80%` Retention):**
   - **Primary strict `$k \le 5$` random-event short rule (`o4_strict_k5`, 5 patterns, depth-3 tree, 7 splits):** On `val N=1,024` (`n=400`), class-balanced macro error is **`0.2679`** (accuracy `0.7300`, ROC-AUC `0.7636`, **worst fake-family FPR = `lattice`: `0.7000`**), retaining **`-74.25%`** of `motif_ens_logit`'s gain (`0.0325`, worst fake `lattice`: `0.2000`) and **`-89.85%`** of `mpnn_ens_logit`'s gain (`0.0560`, worst fake `lattice`: `0.2600`) over `best_simple` (`0.1676`, worst fake `perturbed_sprinkling`: `0.4400`).
   - **Secondary Plan §4.4 interval-augmented short rule (`o4_plan44_intervals`, 6 patterns incl. `$N_0..N_3$` Alexandrov intervals, depth-3 tree, 7 splits):** On `val N=1,024`, class-balanced macro error drops to **`0.0980`** (accuracy `0.9025`, ROC-AUC `0.9351`, **worst fake-family FPR = `lattice`: `0.3800`**), beating `best_simple` (`0.1676`) and retaining **`51.53%`** vs `motif_ens_logit` and **`62.36%`** vs `mpnn_ens_logit` — still below the pre-registered `80%` threshold (`<= 0.0595` vs `motif_ens_logit`, `<= 0.0783` vs `mpnn_ens_logit`), and degrading to `0.2195` on `val_pooled` and `0.2336` on `val N=2,048` because `$N_k / \binom{N}{2}$` shifts with `$N$`.
   - **Trap-4b (`O5` Hygiene on Frozen `O4` Rules):** Both frozen `O4` rules pass **`12 / 12` amended `O5` and `12 / 12` legacy `O5 v1` cells** across `4,000` orders/family/size at `N = 256` and `N = 512` (scoped strictly to the 3 twin-implemented families `flat_4d_double_cone`, `ds_4d_double_cone`, `layered_3`).
2. **Pre-Registered Adversarial Fake Search (`ORDER-4`, 3 Active Single-Region Certified Families) — ZERO TARGETS SURVIVED (`0 / 5`):**
   - Across **`46,080` active valid strict-poset evaluations** at `N = 1,024` (`5` targets x `3` active single-region certified families x `3` restarts `adv_seeds = (20270401, 20270402, 20270403)` x `1,024` evaluations/cell = `9,216` per target; excluding the withdrawn 4th family `cert_disconnected_high_f2`, whose `15,360` historical evaluations remain logged transparently as `WITHDRAWN`), **every single target was decisively broken** (`survived_order4 == False` for all `5` targets; `O1`, `O4`, and Lean `ORDER-6` verdicts are unchanged):
     - **`motif_ens_logit` (`O1` Motif winner):** broken by **all `3 / 3` active certified families** (`6,517 / 9,216` = `70.71%` fooled, `max_p = 0.9798`), including a **strictly bipartite (`h = 2`, `c3 = 0`) Chung-Lu poset** at `f2 = 0.1446` reaching **`p = 0.9773`**!
     - **`mpnn_ens_logit` (`O1` Pure-Adjacency winner):** broken by **all `3 / 3` active certified families** (`5,482 / 9,216` = `59.48%` fooled, `max_p = 0.9769`), including height-2 bipartite (`p = 0.9711`) and 3-interior-post bottleneck (`p = 0.9758`).
     - **`o4_strict_k5`:** broken by **all `3 / 3` active certified families** (`6,292 / 9,216` = `68.27%` fooled, `max_p = 0.8116`).
     - **`o4_plan44_intervals`:** uniquely **survived `cert_bipartite_high_f2` (`0 / 3,072` fooled, `max_p = 0.0951`)** because its explicit splits require non-zero small Alexandrov intervals (`N_1, N_2, N_3`), but was broken by the other **`2 / 3` active certified families** (`4,021 / 9,216` = `43.63%` fooled, `max_p = 0.8915`).
     - **`best_simple_lr35` (`logistic_l2_0p01_35`):** broken by **all `3 / 3` active certified families** (`6,538 / 9,216` = `70.94%` fooled, `max_p = 1.0000`).
   - **Strong Cross-Architecture Transfer Across Active Certified Fakes:**
     - The top triple-post bottleneck fake (`mpnn_ens_logit__cert_post_bottleneck`, `3` interior universal cut-vertices, `f2 = 0.2912`, `h = 31`) fooled **all `3 / 3` neural ensembles** (`motif = 0.9795`, `mpnn = 0.9758`, `transformer = 0.9750`) plus `o4_plan44_intervals` (`0.8915`), while caught by simple counting (`best_simple = 0.0089`, `o4_strict_k5 = 0.1513`).
     - The top height-2 bipartite fake (`motif_ens_logit__cert_bipartite_high_f2`, `h = 2`, `c3 = 0`, `f2 = 0.1446`) transferred to **all `3 / 3` neural ensembles** (`motif = 0.9773`, `mpnn = 0.9697`, `transformer = 0.9720`) plus `o4_strict_k5` (`0.5976`) and `best_simple` (`0.6676`), caught ONLY by `o4_plan44_intervals` (`0.0951`).
     - *(Withdrawn `cert_disconnected_high_f2` note: `motif_ens_logit__cert_disconnected_high_f2` previously scored high on all `6` evaluators because it is in fact a valid two-region 5D flat spacetime sprinkling — `dims [5, 5]`, `774 + 250` events, `0 / 1,047,552` mismatches in `round8/check_two_piece_fake.py` — so the evaluators calling it spacetime were correct.)*
3. **Explicit Lean `ORDER-6` Recommendation (`PLAN.md §3.6`):**
   - **Route:** **`fallback_f2_flat_vs_desitter_4d_double_cone`**.
   - **Decision:** Because NO `<= 6`-pattern short rule reached `>= 80%` neural-gain retention AND every distilled short rule was broken by certified `ORDER-4` non-spacetime fakes, we explicitly take the pre-registered **`PLAN.md §3.6` fallback** for Lean `ORDER-6`: prove an explicit finite-sample `$N(H\tau, \delta)$` separation bound for the comparable-pair fraction `$f_2$` distinguishing equal-volume 4D flat Minkowski vs. 4D flat-slice de Sitter double cones.

---

## 1. Part 1 — Exam-Blind Short-Rule Distillation (`O4`)

### 1.1 Headline Comparison Across Validation Splits (Amendment #6 Compliant)

| Model / Rule | Grammar / Features | `val N=1,024` Macro Err | `val N=1,024` Acc | `val N=1,024` AUC | Worst Fake FPR (`val N=1,024`, Amend. #6) | Ret. vs `motif` | Ret. vs `mpnn` | `val_pooled` Macro Err | `val N=2,048` Macro Err |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `motif_ens_logit` (Stage-2 ref) | 3-seed MotifDeepSetNet | `0.0325` | `0.9675` | `0.9928` | `lattice`: `0.2000` | `100.0%` | — | — | — |
| `mpnn_ens_logit` (Stage-2 ref) | 3-seed CausalDualMPNN | `0.0560` | `0.9450` | `0.9916` | `lattice`: `0.2600` | — | `100.0%` | — | — |
| `best_simple` (`logistic_l2_0p01_35`) | 35 ORDER-2 features (incl. spectra) | `0.1676` | `0.8350` | `0.9181` | `perturbed_sprinkling`: `0.4400` | `0.0%` | `0.0%` | — | — |
| **Frozen `O4` Primary (`o4_strict_k5`)** | 5 strict `$k \le 5$` patterns, depth-3 tree (7 splits) | `0.2679` | `0.7300` | `0.7636` | `lattice`: `0.7000` | `-74.25%` | `-89.85%` | `0.2699` | `0.2763` |
| **Frozen `O4` Secondary (`o4_plan44_intervals`)** | 6 Plan §4.4 patterns (`$N_0..N_3$`+`c5`+`p4_04`), depth-3 tree | `0.0980` | `0.9025` | `0.9351` | `lattice`: `0.3800` | `+51.53%` | `+62.36%` | `0.2195` | `0.2336` |

### 1.2 Per-Family Error Rates of Frozen `O4` Rules (`val N=1,024`, `val_pooled`, `val N=2,048`)

| Frozen `O4` Rule | Split | `flat` | `ds` | `ads` | `layered` | `transitive_percolation` | `perturbed_sprinkling` | `lattice` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `o4_strict_k5` | `val_N1024` | `0.0357` | `0.0685` | `0.1831` | `0.2000` | `0.2600` | `0.6000` | `0.7000` |
| `o4_strict_k5` | `val_pooled` | `0.0520` | `0.0983` | `0.1688` | `0.2080` | `0.2903` | `0.5794` | `0.6560` |
| `o4_strict_k5` | `val_N2048_preview` | `0.0000` | `0.0000` | `0.0976` | `0.1600` | `0.3200` | `0.8400` | `0.7600` |
| `o4_plan44_intervals` | `val_N1024` | `0.0179` | `0.0000` | `0.0000` | `0.0800` | `0.1600` | `0.1400` | `0.3800` |
| `o4_plan44_intervals` | `val_pooled` | `0.3699` | `0.1965` | `0.2532` | `0.1040` | `0.1210` | `0.2143` | `0.2240` |
| `o4_plan44_intervals` | `val_N2048_preview` | `0.1250` | `0.0857` | `0.1707` | `0.1600` | `0.1200` | `0.6000` | `0.4800` |

### 1.3 Why Strict `$k \le 5$` Random-Event Short Rules Fall Short (Information-Theoretic Ceiling Diagnostics)

- **Linear ceiling on all 29 strict `$k \le 5$` patterns (`l2 = 1e-8`):** `val N=1,024` macro error = `0.2960` (accuracy `0.7100`, ROC-AUC `0.7943`).
- **Unrestricted 128x128 MLP ceiling on all 29 strict `$k \le 5$` patterns (`train N=1,024`):** `val N=1,024` macro error = `0.0987` (accuracy `0.9050`, ROC-AUC `0.9726`, worst fake `perturbed_sprinkling`: `0.2600`) — even an unrestricted neural network over all 29 global `$k \le 5$` sub-poset densities cannot reach the `80%` retention bar (`<= 0.0595`).
- **Unrestricted 128x128 MLP ceiling on all 34 Plan §4.4 patterns (`29` `$k \le 5$` + `5` Alexandrov intervals `$N_0..N_4$`):** `val N=1,024` macro error = **`0.0250`** (accuracy `0.9750`, ROC-AUC `0.9970`, worst fake `lattice`: `0.2000`), matching `motif_ens_logit` (`0.0325`). This explains the gap mechanistically: `O1` neural gains rely on **nonlinear combinations of small Alexandrov interval abundances (`N_0..N_4`)** (empty/tiny intervals quantifying over all `$N-2$` events), not linear or depth-3 combinations of `$\le 6$` global `$k \le 5$` random-event averages.

### 1.4 Exact Formulas of Frozen `O4` Rules

#### Primary Strict `$k \le 5$` Rule (`o4_short_rule_strict_k5.json`, SHA-256 `1341c0f377d9c89423f7c2fa35abb62d6b1295fabcdbaa200697f3c8a6b4280c`)
- **Candidate ID:** `strict_k5__tree3_ml10__train_N1024__distill_mpnn_T1` (depth `3`, `7` splits, `5` strict `$k \le 5$` random-event patterns, zero intervals/spectra/size):
  - `c5_frac`: Exact induced 5-chain C5 (x1 < x2 < x3 < x4 < x5) / comb(N, 5)
  - `p4_04_frac`: C2 + C2 (2+2): two disjoint comparable pairs / comb(N, 4)
  - `p4_07_frac`: N-poset (4-fence): alternating zigzag 0 < 3 > 1 < 2 / comb(N, 4)
  - `p4_08_frac`: 3-claw down (1 (+) A3): one bottom below three incomparable events / comb(N, 4)
  - `p4_11_frac`: 2-crown / bowtie (A2 (+) A2 = K2,2): two below two / comb(N, 4)

- **If** `c5_frac` `<= 7.13446e-08`:
  - **If** `c5_frac` `<= 5.38144e-14`:
    - **If** `p4_04_frac` `<= 0.000578394`:
      - **Leaf:** `p = 0.5976` -> `spacetime (1)` (`n = 52`)
    - **Else** (`p4_04_frac` `> 0.000578394`):
      - **Leaf:** `p = 0.0077` -> `non-spacetime (0)` (`n = 107`)
  - **Else** (`c5_frac` `> 5.38144e-14`):
    - **If** `p4_08_frac` `<= 5.27109e-05`:
      - **Leaf:** `p = 0.0291` -> `non-spacetime (0)` (`n = 23`)
    - **Else** (`p4_08_frac` `> 5.27109e-05`):
      - **Leaf:** `p = 0.6253` -> `spacetime (1)` (`n = 250`)
- **Else** (`c5_frac` `> 7.13446e-08`):
  - **If** `p4_04_frac` `<= 0.0158846`:
    - **If** `p4_07_frac` `<= 0.0207605`:
      - **Leaf:** `p = 0.6683` -> `spacetime (1)` (`n = 49`)
    - **Else** (`p4_07_frac` `> 0.0207605`):
      - **Leaf:** `p = 0.1513` -> `non-spacetime (0)` (`n = 168`)
  - **Else** (`p4_04_frac` `> 0.0158846`):
    - **If** `p4_11_frac` `<= 0.0903839`:
      - **Leaf:** `p = 0.8116` -> `spacetime (1)` (`n = 341`)
    - **Else** (`p4_11_frac` `> 0.0903839`):
      - **Leaf:** `p = 0.0344` -> `non-spacetime (0)` (`n = 10`)

#### Secondary Plan §4.4 Interval-Augmented Rule (`o4_short_rule_plan44_intervals.json`, SHA-256 `5899a030cd15065e115a43191d2e7f9bcaff2993404eeb2feee93fd9d151c8eb`)
- **Candidate ID:** `plan44_intervals__tree3_ml10__train_N1024__hybrid_y_motif_T2` (depth `3`, `7` splits, `6` Plan §4.4 patterns, zero spectra/size):
  - `c5_frac`: Exact induced 5-chain C5 (x1 < x2 < x3 < x4 < x5) / comb(N, 5)
  - `n0_ratio`: Alexandrov interval count N_0 (pairs x < y with |I(x,y)| = 0) / comb(N, 2)
  - `n1_ratio`: Alexandrov interval count N_1 (pairs x < y with |I(x,y)| = 1) / comb(N, 2)
  - `n2_ratio`: Alexandrov interval count N_2 (pairs x < y with |I(x,y)| = 2) / comb(N, 2)
  - `n3_ratio`: Alexandrov interval count N_3 (pairs x < y with |I(x,y)| = 3) / comb(N, 2)
  - `p4_04_frac`: C2 + C2 (2+2): two disjoint comparable pairs / comb(N, 4)

- **If** `n1_ratio` `<= 0.0110906`:
  - **If** `n2_ratio` `<= 0.00833181`:
    - **If** `n3_ratio` `<= 9.54607e-07`:
      - **Leaf:** `p = 0.0951` -> `non-spacetime (0)` (`n = 74`)
    - **Else** (`n3_ratio` `> 9.54607e-07`):
      - **Leaf:** `p = 0.7372` -> `spacetime (1)` (`n = 323`)
  - **Else** (`n2_ratio` `> 0.00833181`):
    - **If** `c5_frac` `<= 0.00230377`:
      - **Leaf:** `p = 0.0339` -> `non-spacetime (0)` (`n = 116`)
    - **Else** (`c5_frac` `> 0.00230377`):
      - **Leaf:** `p = 0.1759` -> `non-spacetime (0)` (`n = 17`)
- **Else** (`n1_ratio` `> 0.0110906`):
  - **If** `n0_ratio` `<= 0.0223617`:
    - **If** `p4_04_frac` `<= 0.0141108`:
      - **Leaf:** `p = 0.0339` -> `non-spacetime (0)` (`n = 167`)
    - **Else** (`p4_04_frac` `> 0.0141108`):
      - **Leaf:** `p = 0.2658` -> `non-spacetime (0)` (`n = 10`)
  - **Else** (`n0_ratio` `> 0.0223617`):
    - **If** `n2_ratio` `<= 0.0183972`:
      - **Leaf:** `p = 0.8915` -> `spacetime (1)` (`n = 261`)
    - **Else** (`n2_ratio` `> 0.0183972`):
      - **Leaf:** `p = 0.0493` -> `non-spacetime (0)` (`n = 32`)

### 1.5 Trap-4b Twin Verification on Frozen `O4` Short Rules (`4,000` Orders / Family / Size)

- **Explicit `O5` Scope Statement (Amendment #2 & #8):** With jointly shuffled labels, this control finds labels that leak through the pipeline or orders that stand in both halves. It does NOT find traces that a generator leaves in its orders. Only the twins (Trap 4) test that, and only for the three families that have twins (flat_4d_double_cone, ds_4d_double_cone, layered_3).
- **Trap-4 Twin Generator SHA-256:** `2c9d334a9535e9c6c4823823898bd2230a25df8e36ca230b21ad74c13bab8386` | **All Amended `O5` Passed:** `True` | **All Legacy `O5 v1` Passed:** `True`.

| Size | Twin Family | Rule | `n_eval` | ROC-AUC | 95% Bootstrap CI | KS Stat | Amended `O5` (`[0.45,0.55]`) | Legacy `O5 v1` |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | :---: | :---: |
| `N256` | `flat_4d_double_cone` | `strict_k5` | `4000` | `0.4994` | `[0.4851, 0.5142]` | `0.0010` | PASS | PASS |
| `N256` | `flat_4d_double_cone` | `plan44_intervals` | `4000` | `0.5025` | `[0.4973, 0.5080]` | `0.0050` | PASS | PASS |
| `N256` | `ds_4d_double_cone` | `strict_k5` | `4000` | `0.4908` | `[0.4774, 0.5035]` | `0.0180` | PASS | PASS |
| `N256` | `ds_4d_double_cone` | `plan44_intervals` | `4000` | `0.5015` | `[0.5000, 0.5032]` | `0.0030` | PASS | PASS |
| `N256` | `layered_3` | `strict_k5` | `4000` | `0.5000` | `[0.5000, 0.5000]` | `0.0000` | PASS | PASS |
| `N256` | `layered_3` | `plan44_intervals` | `4000` | `0.5002` | `[0.4978, 0.5028]` | `0.0005` | PASS | PASS |
| `N512` | `flat_4d_double_cone` | `strict_k5` | `4000` | `0.5065` | `[0.4972, 0.5153]` | `0.0130` | PASS | PASS |
| `N512` | `flat_4d_double_cone` | `plan44_intervals` | `4000` | `0.4990` | `[0.4965, 0.5012]` | `0.0020` | PASS | PASS |
| `N512` | `ds_4d_double_cone` | `strict_k5` | `4000` | `0.5036` | `[0.4972, 0.5103]` | `0.0075` | PASS | PASS |
| `N512` | `ds_4d_double_cone` | `plan44_intervals` | `4000` | `0.5000` | `[0.5000, 0.5000]` | `0.0000` | PASS | PASS |
| `N512` | `layered_3` | `strict_k5` | `4000` | `0.5000` | `[0.5000, 0.5000]` | `0.0000` | PASS | PASS |
| `N512` | `layered_3` | `plan44_intervals` | `4000` | `0.5045` | `[0.4925, 0.5160]` | `0.0090` | PASS | PASS |

---

## 2. Part 2 — Pre-Registered Adversarial Fake Search (`ORDER-4`, Amendment #4)

### 2.1 Amendment #4 Certificate False-Positive Audit on `1,000` Genuine Single-Region `val` Spacetimes (`N = 1,024`)

*(Scope note: all `1,000` audited `val` spacetimes are single connected regions without holes; multi-region flat spacetimes satisfy `cert_disconnected_high_f2` with `0 / 1,047,552` mismatches, so Family C is withdrawn as a general non-spacetime certificate.)*

| Certificate Predicate | Structural Definition (`N = 1,024`, Strict Poset) | Status | FP on `1,000` Single-Region Spacetimes | Empirical Separation Margin / Audit Note |
| :--- | :--- | :---: | ---: | :--- |
| **Withdrawn bare `h <= 6`** (negative control) | Longest chain `h <= 6` alone (withdrawn by Amendment #4) | **WITHDRAWN** | **`199 / 1000`** (`19.90%`) | Invalid: 4D/5D slabs & 5D boxes routinely have `h <= 6` |
| **Family A: `cert_bipartite_high_f2`** | Strict poset, `h <= 2` (`c3 == 0`), `f2 >= 0.08` | **ACTIVE** (1-region) | **`0 / 1000`** | Among `750` single-region spacetimes with `f2 >= 0.08`, min height = `5` (two thin sheets with a gap would also give `h <= 2`) |
| **Family B: `cert_kr3_high_f2`** | Strict poset, `h <= 3` (`c4 == 0`), `f2 >= 0.12` | **ACTIVE** (1-region) | **`0 / 1000`** | Among `634` single-region spacetimes with `f2 >= 0.12`, min height = `6` |
| **Family C: `cert_disconnected_high_f2`** | Strict poset, `>= 2` components each `>= 64`, `f2 >= 0.10` | **WITHDRAWN (valid multi-region flat spacetime)** | **`0 / 1000`** *(1-region only)* | **Invalid as non-spacetime:** all `5` stored matrices embed into one flat spacetime with one round light cone (`0 / 1,047,552` mismatches in `check_two_piece_fake.py`) |
| **Family D: `cert_post_bottleneck`** | Strict poset, `>= 2` interior universal posts (`in+out == N-1`, `in,out >= 32`), `f2 >= 0.10` | **ACTIVE** (1-region) | **`0 / 1000`** | Across all `1,000` single-region spacetimes, max universal posts = `0` (two cones tip-to-tip would give a universal post) |

### 2.2 Positive Calibration Control (`naive f2 + f3`) & Failed Prior Run Disclosure

- **Passing Calibration Control:** Against the naive linear `f2 + f3` baseline (`logit = 0.3686 + (-3.3518)*f2 + (10.3007)*f3`, `val N=1,024` macro error `0.4427`), the identical `(mu + lambda)` evolutionary engine achieved **`10 / 10` (`100.00% >= 90%`)** restart fooling rate across all 4 certified families (pooled candidate fooling rate `76.80%`, `passed = True`).
- **Failed Prior Calibration Run Disclosure:** An earlier calibration attempt (`357.0s`) reached `8/10` (`80.00%`, pooled eval fooling rate `56.87%`) and failed closed because two `cert_kr3_high_f2` calibration runs were placed at `target_f2 = 0.14` and `0.45`, where the 3-layer (`h <= 3`) Turan ceiling bounds `f3` strictly below the linear decision line (`max_p = 0.4955` and `0.4448`). Relocating those two calibration runs to `target_f2 = 0.62` and `0.64` (inside genuine 2D curved `val N=1,024` spacetime support) resolved the infeasibility and achieved `10 / 10` (`100.00%`).

### 2.3 Full `ORDER-4` Adversarial Survival Table (`46,080` Active Evals Across `3` Single-Region Families + `15,360` Withdrawn `cert_disconnected_high_f2` Rows Retained Transparently)

| Target Model | Certified Family | Status | Valid Evals | `max_p` | Median `p` | Fooled (`p >= 0.50`) | Fooling Rate | Restart `max_p` (`20270401 / 02 / 03`) | Survived (`0` Fakes)? |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `motif_ens_logit` | `cert_bipartite_high_f2` | ACTIVE | `3072` | `0.9773` | `0.7523` | `2262` | `73.63%` | `0.9773 / 0.7523 / 0.5948` | NO |
| `motif_ens_logit` | `cert_kr3_high_f2` | ACTIVE | `3072` | `0.9792` | `0.9682` | `1742` | `56.71%` | `0.9787 / 0.9792 / 0.9761` | NO |
| `motif_ens_logit` | `cert_disconnected_high_f2` | **WITHDRAWN (valid multi-region flat spacetime)** | `3072` | `0.9801` | `0.9795` | `3034` | `98.76%` | `0.9799 / 0.9794 / 0.9801` | *withdrawn* |
| `motif_ens_logit` | `cert_post_bottleneck` | ACTIVE | `3072` | `0.9798` | `0.9786` | `2513` | `81.80%` | `0.9785 / 0.9798 / 0.9795` | NO |
| `mpnn_ens_logit` | `cert_bipartite_high_f2` | ACTIVE | `3072` | `0.9711` | `0.6440` | `1647` | `53.61%` | `0.9711 / 0.7102 / 0.2690` | NO |
| `mpnn_ens_logit` | `cert_kr3_high_f2` | ACTIVE | `3072` | `0.9769` | `0.9732` | `1763` | `57.39%` | `0.9745 / 0.9769 / 0.6732` | NO |
| `mpnn_ens_logit` | `cert_disconnected_high_f2` | **WITHDRAWN (valid multi-region flat spacetime)** | `3072` | `0.9767` | `0.9747` | `3059` | `99.58%` | `0.9744 / 0.9749 / 0.9767` | *withdrawn* |
| `mpnn_ens_logit` | `cert_post_bottleneck` | ACTIVE | `3072` | `0.9758` | `0.9700` | `2072` | `67.45%` | `0.9733 / 0.9758 / 0.9723` | NO |
| `o4_strict_k5` | `cert_bipartite_high_f2` | ACTIVE | `3072` | `0.5976` | `0.5976` | `1624` | `52.86%` | `0.5976 / 0.5976 / 0.5976` | NO |
| `o4_strict_k5` | `cert_kr3_high_f2` | ACTIVE | `3072` | `0.5976` | `0.5976` | `1820` | `59.24%` | `0.5976 / 0.5976 / 0.5976` | NO |
| `o4_strict_k5` | `cert_disconnected_high_f2` | **WITHDRAWN (valid multi-region flat spacetime)** | `3072` | `0.8116` | `0.8116` | `2933` | `95.48%` | `0.8116 / 0.8116 / 0.8116` | *withdrawn* |
| `o4_strict_k5` | `cert_post_bottleneck` | ACTIVE | `3072` | `0.8116` | `0.8116` | `2848` | `92.71%` | `0.6683 / 0.8116 / 0.8116` | NO |
| `o4_plan44_intervals` | `cert_bipartite_high_f2` | ACTIVE | `3072` | `0.0951` | `0.0951` | `0` | `0.00%` | `0.0951 / 0.0951 / 0.0951` | **YES** |
| `o4_plan44_intervals` | `cert_kr3_high_f2` | ACTIVE | `3072` | `0.8915` | `0.7372` | `2049` | `66.70%` | `0.8915 / 0.8915 / 0.8915` | NO |
| `o4_plan44_intervals` | `cert_disconnected_high_f2` | **WITHDRAWN (valid multi-region flat spacetime)** | `3072` | `0.8915` | `0.8915` | `3039` | `98.93%` | `0.8915 / 0.8915 / 0.8915` | *withdrawn* |
| `o4_plan44_intervals` | `cert_post_bottleneck` | ACTIVE | `3072` | `0.8915` | `0.8915` | `1972` | `64.19%` | `0.8915 / 0.8915 / 0.8915` | NO |
| `best_simple_lr35` | `cert_bipartite_high_f2` | ACTIVE | `3072` | `0.9698` | `0.9233` | `2774` | `90.30%` | `0.9698 / 0.9562 / 0.9347` | NO |
| `best_simple_lr35` | `cert_kr3_high_f2` | ACTIVE | `3072` | `0.9917` | `0.8776` | `2268` | `73.83%` | `0.9917 / 0.9904 / 0.7010` | NO |
| `best_simple_lr35` | `cert_disconnected_high_f2` | **WITHDRAWN (valid multi-region flat spacetime)** | `3072` | `0.9998` | `0.9888` | `2805` | `91.31%` | `0.9786 / 0.9988 / 0.9998` | *withdrawn* |
| `best_simple_lr35` | `cert_post_bottleneck` | ACTIVE | `3072` | `1.0000` | `0.4570` | `1496` | `48.70%` | `0.8404 / 0.7855 / 1.0000` | NO |

#### Active 3-Family Target-Level Rollup (`9,216` Valid Certified Evaluations per Target; `46,080` Total — Headline)

| Target Model | Active Valid Evals | Active Fooled (`p >= 0.50`) | Active Fooling Rate | Active `max_p` | Active Families Broken | Survived `ORDER-4`? |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `motif_ens_logit` | `9216` | `6517` | `70.71%` | `0.9798` | `3 / 3` | NO |
| `mpnn_ens_logit` | `9216` | `5482` | `59.48%` | `0.9769` | `3 / 3` | NO |
| `o4_strict_k5` | `9216` | `6292` | `68.27%` | `0.8116` | `3 / 3` | NO |
| `o4_plan44_intervals` | `9216` | `4021` | `43.63%` | `0.8915` | `2 / 3` | NO |
| `best_simple_lr35` | `9216` | `6538` | `70.94%` | `1.0000` | `3 / 3` | NO |

*(Historical 4-family rollup including withdrawn `cert_disconnected_high_f2` [`12,288`/target, `61,440` total] is preserved verbatim in `r8_order_4_raw.json`: `motif_ens_logit` `9551/12288` = `77.73%`, `mpnn_ens_logit` `8541/12288` = `69.51%`, `o4_strict_k5` `9225/12288` = `75.07%`, `o4_plan44_intervals` `7060/12288` = `57.45%`, `best_simple_lr35` `9343/12288` = `76.03%`.)*

### 2.4 Full `20 x 6` Cross-Model Transferability Matrix (`15` Active Certified Rows + `5` Withdrawn Disconnected Rows)

Each row is the highest-`p` stored order evolved against `(Source Target, Family)` across all 3 restarts, re-scored independently by all 6 frozen evaluators (including held-out `transformer_ens_logit`). Rows marked `WITHDRAWN` embed into one flat spacetime with `0 / 1,047,552` mismatches in `round8/check_two_piece_fake.py`:

| Source Target x Family | Status | `f2` | `h` | Comp Sizes | Posts | `motif_ens` | `mpnn_ens` | `trf_ens` | `o4_strict_k5` | `o4_plan44` | `best_simple` | `>=0.5` |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `best_simple_lr35__cert_bipartite_high_f2` | ACTIVE | `0.1446` | `2` | `[1024]` | `0` | `0.4628` | `0.5726` | `0.9690` | `0.0077` | `0.0951` | `0.9698` | `3/6` |
| `best_simple_lr35__cert_disconnected_high_f2` | **WITHDRAWN** | `0.2914` | `62` | `[562,462]` | `0` | `0.9757` | `0.1858` | `0.0103` | `0.8116` | `0.7372` | `0.9998` | `4/6` |
| `best_simple_lr35__cert_kr3_high_f2` | ACTIVE | `0.2266` | `3` | `[1024]` | `0` | `0.0121` | `0.8097` | `0.9704` | `0.5976` | `0.8915` | `0.9917` | `5/6` |
| `best_simple_lr35__cert_post_bottleneck` | ACTIVE | `0.4748` | `7` | `[1024]` | `3` | `0.0143` | `0.0055` | `0.0089` | `0.6683` | `0.0339` | `1.0000` | `2/6` |
| `motif_ens_logit__cert_bipartite_high_f2` | ACTIVE | `0.1446` | `2` | `[1024]` | `0` | `0.9773` | `0.9697` | `0.9720` | `0.5976` | `0.0951` | `0.6676` | `5/6` |
| `motif_ens_logit__cert_disconnected_high_f2` | **WITHDRAWN** | `0.2921` | `20` | `[774,163]` | `0` | `0.9801` | `0.9757` | `0.9751` | `0.6683` | `0.8915` | `0.8824` | `6/6` |
| `motif_ens_logit__cert_kr3_high_f2` | ACTIVE | `0.3081` | `3` | `[1024]` | `0` | `0.9792` | `0.1099` | `0.9729` | `0.5976` | `0.0951` | `0.1169` | `3/6` |
| `motif_ens_logit__cert_post_bottleneck` | ACTIVE | `0.2922` | `54` | `[1024]` | `2` | `0.9798` | `0.0085` | `0.9726` | `0.6683` | `0.8915` | `0.0099` | `4/6` |
| `mpnn_ens_logit__cert_bipartite_high_f2` | ACTIVE | `0.1446` | `2` | `[1024]` | `0` | `0.9767` | `0.9711` | `0.9719` | `0.5976` | `0.0951` | `0.8144` | `5/6` |
| `mpnn_ens_logit__cert_disconnected_high_f2` | **WITHDRAWN** | `0.2923` | `12` | `[960,64]` | `0` | `0.9795` | `0.9767` | `0.9752` | `0.1513` | `0.8915` | `0.2434` | `4/6` |
| `mpnn_ens_logit__cert_kr3_high_f2` | ACTIVE | `0.3055` | `3` | `[1011,1]` | `0` | `0.0060` | `0.9769` | `0.9676` | `0.5976` | `0.8915` | `0.6787` | `5/6` |
| `mpnn_ens_logit__cert_post_bottleneck` | ACTIVE | `0.2912` | `31` | `[1024]` | `3` | `0.9795` | `0.9758` | `0.9750` | `0.1513` | `0.8915` | `0.0089` | `4/6` |
| `o4_plan44_intervals__cert_bipartite_high_f2` | ACTIVE | `0.1446` | `2` | `[1024]` | `0` | `0.0054` | `0.0995` | `0.9582` | `0.0077` | `0.0951` | `0.4619` | `1/6` |
| `o4_plan44_intervals__cert_disconnected_high_f2` | **WITHDRAWN** | `0.1832` | `7` | `[941,67]` | `0` | `0.9785` | `0.9727` | `0.9729` | `0.6253` | `0.8915` | `0.5113` | `6/6` |
| `o4_plan44_intervals__cert_kr3_high_f2` | ACTIVE | `0.2294` | `3` | `[1024]` | `0` | `0.0053` | `0.0064` | `0.0090` | `0.0077` | `0.8915` | `0.1365` | `1/6` |
| `o4_plan44_intervals__cert_post_bottleneck` | ACTIVE | `0.2292` | `25` | `[1024]` | `2` | `0.4196` | `0.0062` | `0.1097` | `0.6683` | `0.8915` | `0.0155` | `2/6` |
| `o4_strict_k5__cert_bipartite_high_f2` | ACTIVE | `0.1446` | `2` | `[1019,1]` | `0` | `0.0181` | `0.0511` | `0.0636` | `0.5976` | `0.0951` | `0.3349` | `1/6` |
| `o4_strict_k5__cert_disconnected_high_f2` | **WITHDRAWN** | `0.1821` | `61` | `[483,356]` | `0` | `0.9778` | `0.1406` | `0.1191` | `0.8116` | `0.7372` | `0.0904` | `3/6` |
| `o4_strict_k5__cert_kr3_high_f2` | ACTIVE | `0.2284` | `3` | `[1006,1]` | `0` | `0.0059` | `0.0061` | `0.6369` | `0.5976` | `0.0493` | `0.5582` | `3/6` |
| `o4_strict_k5__cert_post_bottleneck` | ACTIVE | `0.2919` | `39` | `[1024]` | `2` | `0.9149` | `0.0069` | `0.0101` | `0.8116` | `0.7372` | `0.0693` | `3/6` |

### 2.5 Finest Active Certified Fakes (`LAB-7` "The Finest Fake, as a Riddle")

Three standout **active single-region certified fakes** saved in `order4_top_certified_fakes_adjs.npz` illustrate fundamentally different blind spots of neural spacetime recognizers (each certified non-spacetime relative to one connected region without holes):

1. **Triple-Post Causal Bottleneck (`mpnn_ens_logit__cert_post_bottleneck`, `LAB-7` Pair 1):** Contains `3` interior universal cut-vertices (`in_deg + out_deg == 1023`, `in_deg >= 32`, `out_deg >= 32`; `f2 = 0.2912`, `h = 31`), transferring to **all `3 / 3` neural ensembles** (`motif = 0.9795`, `mpnn = 0.9758`, `transformer = 0.9750`) and `o4_plan44_intervals` (`0.8915`), while caught decisively by simple counting (`best_simple = 0.0089`, `o4_strict_k5 = 0.1513`).
2. **Height-2 (`c3 = 0`) Chung-Lu Bipartite Riddle (`motif_ens_logit__cert_bipartite_high_f2`, `LAB-7` Pair 2):** Strictly bipartite poset (`h = 2`, **`c3 = 0` identically**, `n1_ratio = n2_ratio = 0`, `f2 = n0_ratio = 0.1446`) with asymmetric Chung-Lu degree heterogeneity (`85` bottom vs `939` top events). Transfers across **all `3 / 3` neural ensembles** (`motif = 0.9773`, `mpnn = 0.9697`, `transformer = 0.9720`) plus `o4_strict_k5` (`0.5976`) and `best_simple` (`0.6676`), while caught ONLY by `o4_plan44_intervals` (`0.0951`) via its explicit non-zero interval splits.
3. **Height-3 (`c4 = 0`) Three-Layer Fake (`mpnn_ens_logit__cert_kr3_high_f2`):** Strictly `3`-layer poset (`h = 3`, `c4 = 0`, `f2 = 0.3055`) fooling `5 / 6` evaluators (`mpnn = 0.9769`, `transformer = 0.9676`, `o4_plan44_intervals = 0.8915`, `best_simple = 0.6787`, `o4_strict_k5 = 0.5976`), caught by `motif` (`0.0060`).

*(Withdrawn artifact disclosure: `motif_ens_logit__cert_disconnected_high_f2` was removed from the `LAB-7` fake showcase after `round8/check_two_piece_fake.py` verified that all `5` stored `cert_disconnected_high_f2` matrices embed with `0 / 1,047,552` mismatches into one flat spacetime with one round light cone as spacelike-separated regions — e.g. `dims [5, 5]`, `774 + 250` events in two far-apart 5D double cones.)*

---

## 3. Lean `ORDER-6` Decision (`PLAN.md §3.6`)

- **Did any `<= 6`-pattern short rule retain `>= 80%` of neural gain AND survive `ORDER-4` (`0` active certified fakes)?** **NO.**
  - `o4_strict_k5`: gain retention vs `motif_ens_logit` = `-74.25%` (< `80%`), survived `ORDER-4` = `False` (`6,292 / 9,216` active single-region fakes fooled it; `9,225 / 12,288` including the withdrawn disconnected family).
  - `o4_plan44_intervals`: gain retention vs `motif_ens_logit` = `+51.53%` (< `80%`), survived `ORDER-4` = `False` (`4,021 / 9,216` active single-region fakes fooled it; `7,060 / 12,288` including the withdrawn disconnected family).
- **Binding Lean `ORDER-6` Route:** **`fallback_f2_flat_vs_desitter_4d_double_cone`** — No <=6-pattern short rule met both the >=80% neural-gain retention bar and zero-surviving-fake ORDER-4 robustness bar. Per PLAN.md §3.6, Lean ORDER-6 takes the pre-registered fallback: prove an explicit finite-sample N(H*tau, delta) bound for the comparable-pair fraction f2 separating equal-volume 4D flat Minkowski vs. 4D flat-slice de Sitter double cones.
