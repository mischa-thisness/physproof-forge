# Round 9 SWING Pendulum Results — S1, S2 & S5 Dual-Checked Benchmarks (`computed, not proved`)

- **Date:** `2027-01-01`
- **Wave / Repo / Branch:** `r9-swing` / `physproof-forge` (`gemini/r9-swing-forge-all`)
- **Pre-Registered Plan Commit:** `b3af7468f2c9735ab4ab391411a0cf305c60b171` (with Stage 2 CartPole addendum `33b1b8ce3c6ca55c6df919636586aba79a080e7a` in [`2027-01-01_r9_swing_plan.md`](2027-01-01_r9_swing_plan.md))
- **Raw Machine-Checked Receipt:** [`campaigns/receipts/r9_swing_pendulum_raw.json`](../../campaigns/receipts/r9_swing_pendulum_raw.json) (`schema = r9-swing-pendulum-results-raw/v1`)
- **Epistemic Status (`KERNEL_AUTHORITY == 0`):** Every controller benchmark, training run, Checker A evaluation, Checker B (`plan_q30` and `picard_tm40`) verification, and repeatability metric in this report is **`computed, not proved`** (`computed_not_proved`) outside the Lean kernel on an **idealised frictionless, zero-delay mathematical pendulum model** with unbounded Q4.11 integer arithmetic. Only Lean produces formal proofs: general continuous-time real-ODE soundness (`S3a`) landed separately in `PhysProof` as `PP-0609` (`PhysProof.NeuralControl.q30_flow_step_sound`), while concrete `decide +kernel` replay (`S3b`) is tracked separately.

---

## 1. Executive Verdict Table (`S1`, `S2`, `S5`)

All pendulum evaluations run on the pre-registered `(800, 480) = 384,000` grid with decision period `h = 1/5 = 0.2` (`4` substeps of `tau = 0.05`), disturbance bound `|d(t)| <= delta = 1/200 = 0.005`, `9` discrete torques `u in {-0.4, -0.3, ..., +0.4}`, `M_trig = 1,600` Q4.11 trig table (`6,400 B`), sensor rounding `rho_theta = rho_omega = 1/2048`, `StartCells = 140`, `TargetCells = 1,064`, `TargetHitCells = 1,200`, and `StayOuterCells = 4,256`.

| Mark | Pre-Registered Criterion | Outcome | Evidence Grade | Headline Summary |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | Q4.11 2-hidden-layer ReLU MLP (`<= 5,001` weights): `trig_table_ok`, `140/140` `StartCells`, `>= 85.0%` (`>= 326,400 / 384,000`) good cells, `StayInv` covers `1,200/1,200` `TargetHitCells` (with inter-sample hull inside `[-0.3, 0.3]^2`), `100%` Checker A/B parity | **PASS** | Dual-checked outside Lean (`computed, not proved`) | **13 / 20** networks pass S1 (`4/5` primary `mlp_64x64_sym`, `5/5` `mlp_48x48_sym`, `3/5` `mlp_32x32_sym`, `1/5` `mlp_64x64_free`). Best overall: `mlp_32x32_sym_seed404` (`1,481` weights, `2,962 B` payload / `9,362 B` total) hits `361,530 / 384,000` (**`94.1484%`**), matching the `192,000 B` full oracle table's reachability count to the exact cell (`+9.1484` pp over the `85.0%` bar). |
| **S2** | All 4 competitor families evaluated on the identical `(800, 480)` grid, sensor model, Q30 flow boxes, `delta = 0.005`, and fixed `20`-trial logged budget per parameterized class, reporting both `controller_bytes` and `total_bytes_incl_trig` | **PASS** | Dual-checked outside Lean (`computed, not proved`) | Full comparison table published below. The hand-designed energy rule fails S1 (`81.5260%`, `0/140` start cells), fair sensor-rounded full tables fail (`56.6349%`), and decision trees fail (`11.1927%` / `6.4253%`). **Important:** the **`9,600 B` coarse minimax lookup table (`st_11_4c_200x192_minmax`) ALSO cleared S1** at **`90.0099%`** (`345,638` cells, `140/140` start, `0` Picard violations). |
| **S5** | `5` fixed seeds `[101, 202, 303, 404, 505]` across all `4` architectures (`20` runs, deterministic `6,000`-step stop), requiring `>= 3/5` passing in primary cohort `mlp_64x64_sym` | **PASS** | Dual-checked outside Lean (`computed, not proved`) | Primary `mlp_64x64_sym`: **`4 / 5` pass** (`80.0%`, median `91.8490%`, `>= 3/5` bar). All `20/20` networks achieve `100%` bit-exact Checker A/B parity across **`7,680,000` cell checks** (`20 x 384,000`). All `5/5` independent Checker B `picard_tm40` audits pass with `0` violations. |
| **S3a** | Lean `v4.37.0` general continuous-time real-ODE soundness theorem (`0` `sorry`, `0` custom axioms, `0` `native_decide`) | *Tracked in `PhysProof`* | Formal theorem in Lean (`E0`, conditional on list) | Landed separately in `PhysProof` as **`PP-0609`** (`PhysProof.NeuralControl.q30_flow_step_sound` in `PhysProof/Targets/NeuralControl/PendulumCellSoundness.lean`). |
| **S3b** | Lean `v4.37.0` `decide +kernel` replay of concrete winning network's reachable tube & `StayInv` | *In progress separately* | Pending Lean kernel replay | Concrete `S3b` shards are being built and checked in a separate lane; until `S3b` lands, concrete network scores here remain **`computed, not proved`**. |

---

## 2. Fair S2 Competitor Benchmark (`(800, 480)`, `delta = 0.005`, `20` Logged Trials/Class)

Every S2 competitor uses the exact same `(800, 480)` grid, quantized sensor pair `(m, w_q)` (`M_trig = 1,600`, `rho_theta = rho_omega = 1/2048`), Plan Section 2.4 Q30 flow boxes, and reach-plus-stay semantics (all `20` logged trials per parameterized class are stored in [`r9_swing_pendulum_raw.json`](../../campaigns/receipts/r9_swing_pendulum_raw.json)). Controllers that read the `1,600`-entry Q4.11 trig table include its `6,400 B` footprint in `total_bytes_incl_trig`; lookup tables and `(m, w_q)`-only trees incur `+0 B`.

| Controller / Class | Winner Label | Logged Trials | `controller_bytes` | `total_bytes_incl_trig` | Good Cells (`/ 384,000`) | Good `%` | `StartCells` (`/ 140`) | `StayInv` (`1,200/1,200` Hit?) | Tube From Start | Max Rank (Start / All) | Clears S1? | A/B Parity |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **Oracle Ceiling (2b, zero sensor noise)** | `full_table_oracle_2b` | 1 | 192,000 B | 192,000 B | 361,530 | `94.1484%` | 140 / 140 | 3,438 (Yes) | 44,067 | 53 / 53 | Yes (oracle) | Exact (A=B) |
| **Neural Best (`mlp_32x32_sym`, seed 404)** | `mlp_32x32_sym_seed404` | — | **2,962 B** | **9,362 B** | **361,530** | **`94.1484%`** | **140 / 140** | **3,324 (Yes)** | **137,550** | **97 / 102** | **YES** | **Exact (A=B + Picard)** |
| **Neural Primary Median (`mlp_64x64_sym`)** | `mlp_64x64_sym_seed101` | — | 10,002 B | 16,402 B | 352,700 | `91.8490%` | 140 / 140 | 3,296 (Yes) | 137,940 | 96 / 100 | **YES** | Exact (A=B + Picard) |
| **Competitor 4 — Small Coarse Table (4c sym 4-bit)** | `st_11_4c_200x192_minmax` | 20 | **9,600 B** | **9,600 B** | **345,638** | **`90.0099%`** | **140 / 140** | **3,438 (Yes)** | **67,596** | **58 / 67** | **YES** | **Exact (A=B + Picard)** |
| **Competitor 1 — Hand Rule (native scalar)** | `hand_native_02_tight_band` | 20 | 21 B | 6,421 B | 313,060 | `81.5260%` | 0 / 140 | 3,438 (Yes) | 0 | 0 / 79 | NO | Exact (A=B) |
| **Competitor 1 — Hand Rule (Astrom-Furuta variant)** | `hand_af_14_prop_sign_eref_pos` | 20* | 31 B | 6,431 B | 312,925 | `81.4909%` | 0 / 140 | 3,438 (Yes) | 0 | 0 / 76 | NO | Checker A |
| **Competitor 2a — Full Table (fair sensor-rounded)** | `ft_05_nb1_sum_sym` | 20 | 192,000 B | 192,000 B | 217,478 | `56.6349%` | 140 / 140 | 3,438 (Yes) | 71,222 | 62 / 62 | NO | Exact (A=B) |
| **Competitor 3 — Decision Tree (overall, `(m, w_q)`)** | `tree_18_3d_mw_gini_fine_strided` | 20 | 15,534 B | 15,534 B | 42,980 | `11.1927%` | 0 / 140 | 3,419 (Yes) | 0 | 0 / 36 | NO | Checker A |
| **Competitor 3 — Decision Tree (`(s,c,w)`, dual-checked)** | `tree_08_3b_scw_gini_fine_strided` | 20* | 9,150 B | 15,550 B | 24,673 | `6.4253%` | 0 / 140 | 3,369 (Yes) | 0 | 0 / 30 | NO | Exact (A=B) |

*\*Sub-variant shares the `20`-trial budget of its parent competitor class (`hand_native` trials 1–10 + `hand_af` trials 11–20; `tree_scw` trials 1–10 + `tree_mw` trials 11–20).*

### Key Empirical Findings from S2 (Reported Without Spin)

1. **Coarse minimax lookup tables are a genuinely strong non-neural baseline — four variants cleared S1:**
   - `st_11_4c_200x192_minmax` (mirror-symmetric packed 4-bit, `9,600 B`, zero trig table): **`345,638 / 384,000` (`90.0099%`)**, `140/140` `StartCells`, `3,438` `StayInv`, `100%` A/B bit-exact parity, and **`0` violations** under Checker B's independent `picard_tm40` verification (`345,638` cells, `431,532` transitions, `3,438` stay cells, `56.66 s`).
   - Three additional non-symmetric coarse table encodings also cleared S1: `4a_uint8_10k` (`st_01_4a_160x60_minmax`, `9,600 B`, **`88.2253%`**, `338,785` cells), `4b_nibble_10k` (`st_05_4b_200x96_minmax`, `9,600 B`, **`88.8930%`**, `341,349` cells), and `4d_nibble_16k` (`st_17_4d_200x160_minmax`, `16,000 B`, **`89.1078%`**, `342,174` cells).
   - Why minimax coarse tables beat fair fine tables (`90.0099%` vs `56.6349%`): when a single cell spans multiple sensor readings `(m, w_q)`, a fine `800 x 480` LUT whose switching curve oscillates at single-cell scale triggers mixed actions across sensor bins, whereas minimax coarse aggregation enforces smooth locally constant action patches (`ft_06_nb1_max_sym` reached `342,336` = `89.1500%` overall, but missed all `StartCells`, `0/140`, so `ft_05_nb1_sum_sym` was the best `StartCells`-covering fair fine table at `56.6349%`).
2. **Compact mirror-symmetric MLPs exceed the coarse table's verified basin at equal or smaller total memory:**
   - `mlp_32x32_sym_seed404` (`1,481` weights / `741` unique, `2,962 B` controller / **`9,362 B`** total incl. trig table) verified **`361,530 / 384,000` (`94.1484%`)**, surpassing the `9,600 B` coarse table by **`+4.1385` percentage points** (`+15,892` cells) while using `238 B` less total memory (`9,600 / 9,362 = 1.0254x` smaller).
   - `mlp_32x32_sym_seed404` matches the `192,000 B` zero-sensor-noise full oracle table's reachability count to the exact cell (`361,530` vs `361,530`, `0`-cell difference) at **`20.5084x` smaller total memory** (`64.8211x` smaller controller payload), though with a slightly smaller `StayInv` (`3,324` vs `3,438`) and longer worst-case horizon (`max_rank_overall = 102` vs `53`, `tube_from_start_cells = 137,550` vs `44,067`).
   - The primary `mlp_64x64_sym` cohort median (`352,700` cells = `91.8490%`, `16,402 B` total) also exceeds the best coarse table by `+1.8391` pp (`+7,062` cells) at `11.7059x` smaller total memory than the `192,000 B` full table (`19.1962x` smaller payload).
3. **Why hand rules and axis-aligned trees failed S1:**
   - All `20` hand-rule trials missed the `140` `StartCells` around `(pi, 0)` (`0/140` good) and peaked at `81.5260%` (`-3.4740` pp below `85.0%`), because fixed energy-band/kick thresholds suffered sensor-box action ambiguity across the hanging rest boundary.
   - Axis-aligned decision trees (`11.1927%` best `tree_mw`, `6.4253%` best `tree_scw`) cannot represent diagonal homoclinic and sliding-mode switching curves without staircase splits that straddle sensor boxes and produce contradictory actions inside cells.

---

## 3. Full S5 Multi-Seed Repeatability (`4` Architectures x `5` Seeds = `20` Networks)

Every network was trained deterministically for `6,000` steps on the fixed seed schedule `[101, 202, 303, 404, 505]` with zero post-hoc cherry-picking, then evaluated independently by Checker A (`box_ibp`, `plan_q30`) and Checker B (`box_ibp`, `plan_q30`). Five passing networks spanning all four architectures were additionally verified by Checker B's independent `picard_tm40` Taylor-model flow verifier.

### 3.1 Per-Cohort Aggregates (Worst / Median / Best / S1 Pass Count)

| Architecture | Role | Weights (Total / Unique) | `controller_bytes` / `total_bytes` | S1 Pass | Worst (`%` / cells) | Median (`%` / cells) | Best (`%` / cells) | A/B Bit-Exact | `picard_tm40` (0 Viol.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mlp_64x64_sym`** | Primary S1/S5 cohort | 5,001 / 2,501 | 10,002 B / 16,402 B | **4 / 5 (`80.0%`)** | `82.1146%` (315,320) | **`91.8490%`** (352,700) | `91.8958%` (352,880) | 5 / 5 | 2 / 2 |
| **`mlp_48x48_sym`** | Compact S3b candidate | 2,985 / 1,493 | 5,970 B / 12,370 B | **5 / 5 (`100.0%`)** | `91.8500%` (352,704) | **`91.8667%`** (352,768) | `91.9260%` (352,996) | 5 / 5 | 1 / 1 |
| **`mlp_32x32_sym`** | Ultra-compact S3b candidate | 1,481 / 741 | 2,962 B / 9,362 B | **3 / 5 (`60.0%`)** | `82.1042%` (315,280) | **`91.8911%`** (352,862) | **`94.1484%`** (361,530) | 5 / 5 | 1 / 1 |
| **`mlp_64x64_free`** | Mirror-symmetry ablation | 5,001 / 5,001 | 10,002 B / 16,402 B | **1 / 5 (`20.0%`)** | `82.1583%` (315,488) | `86.8628%` (333,553) | `91.8706%` (352,783) | 5 / 5 | 1 / 1 |
| **All 20 Networks** | Complete pre-registered matrix | `1,481..5,001` | `2,962..10,002 B` / `9,362..16,402 B` | **13 / 20 (`65.0%`)** | `82.1042%` (315,280) | — | **`94.1484%`** (361,530) | **20 / 20** | **5 / 5** |

### 3.2 All 20 Individual Seed Records (`7,680,000` Dual-Checked Cell Evaluations)

| Arch | Seed | Good Cells (`/ 384,000`) | Good `%` | `StartCells` (`/ 140`) | `StayInv` (`Hit 1,200/1,200`) | Tube From Start | Rank (Start / All) | S1 | A/B Exact | `picard_tm40` | `cell_mask_sha256` (12 hex) | `network_sha256` (12 hex) |
| :--- | :---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp_64x64_sym` | 101 | 352,700 | `91.8490%` | 140 / 140 | 3,296 (Yes) | 137,940 | 96 / 100 | **PASS** | Exact | **PASS (0 viol)** | `f197e23bda90` | `a9bcc9a29969` |
| `mlp_64x64_sym` | 202 | 352,880 | `91.8958%` | 140 / 140 | 3,320 (Yes) | 136,770 | 98 / 102 | **PASS** | Exact | **PASS (0 viol)** | `ef3f21c39a9c` | `13507943bd02` |
| `mlp_64x64_sym` | 303 | 352,722 | `91.8547%` | 140 / 140 | 3,280 (Yes) | 137,552 | 98 / 102 | **PASS** | Exact | — | `df6a158096dc` | `1881564a3e72` |
| `mlp_64x64_sym` | 404 | 315,320 | `82.1146%` | 0 / 140 | 3,314 (Yes) | 0 | 0 / 99 | FAIL | Exact | — | `870917cf2258` | `660417f70e49` |
| `mlp_64x64_sym` | 505 | 352,602 | `91.8234%` | 140 / 140 | 3,262 (Yes) | 140,728 | 100 / 105 | **PASS** | Exact | — | `e7a7d79d2d8e` | `8395ddae155d` |
| `mlp_48x48_sym` | 101 | 352,768 | `91.8667%` | 140 / 140 | 3,324 (Yes) | 139,318 | 98 / 102 | **PASS** | Exact | — | `d9b2f45c732e` | `8d931995628d` |
| `mlp_48x48_sym` | 202 | 352,996 | `91.9260%` | 140 / 140 | 3,326 (Yes) | 140,912 | 98 / 104 | **PASS** | Exact | **PASS (0 viol)** | `9f58f48c7a38` | `9301e60706b3` |
| `mlp_48x48_sym` | 303 | 352,774 | `91.8682%` | 140 / 140 | 3,320 (Yes) | 138,462 | 98 / 102 | **PASS** | Exact | — | `f775d7fb6107` | `812961248787` |
| `mlp_48x48_sym` | 404 | 352,704 | `91.8500%` | 140 / 140 | 3,320 (Yes) | 137,980 | 99 / 103 | **PASS** | Exact | — | `2dd829b385d5` | `1ab907907072` |
| `mlp_48x48_sym` | 505 | 352,758 | `91.8641%` | 140 / 140 | 3,290 (Yes) | 139,828 | 99 / 104 | **PASS** | Exact | — | `34857326c89d` | `39b3ec8b077e` |
| `mlp_32x32_sym` | 101 | 315,280 | `82.1042%` | 0 / 140 | 3,284 (Yes) | 0 | 0 / 101 | FAIL | Exact | — | `8a8d8d069214` | `bf4fee084903` |
| `mlp_32x32_sym` | 202 | 352,862 | `91.8911%` | 140 / 140 | 3,294 (Yes) | 139,096 | 96 / 102 | **PASS** | Exact | — | `344d562d6bf9` | `6f6e621c5681` |
| `mlp_32x32_sym` | 303 | 315,470 | `82.1536%` | 0 / 140 | 3,308 (Yes) | 0 | 0 / 102 | FAIL | Exact | — | `53da1d1695e1` | `149989079216` |
| `mlp_32x32_sym` | 404 | **361,530** | **`94.1484%`** | **140 / 140** | **3,324 (Yes)** | **137,550** | **97 / 102** | **PASS** | Exact | **PASS (0 viol)** | `42b7c3ab4579` | `76ff72920526` |
| `mlp_32x32_sym` | 505 | 353,048 | `91.9396%` | 140 / 140 | 3,238 (Yes) | 142,914 | 100 / 106 | **PASS** | Exact | — | `1e4444a2a67a` | `d883c173862f` |
| `mlp_64x64_free` | 101 | 333,553 | `86.8628%` | 55 / 140 | 3,349 (Yes) | 0 | 0 / 104 | FAIL | Exact | — | `fbff6996030b` | `204073680e7f` |
| `mlp_64x64_free` | 202 | 315,488 | `82.1583%` | 0 / 140 | 3,307 (Yes) | 0 | 0 / 100 | FAIL | Exact | — | `58d129612702` | `78f5c7c2c16f` |
| `mlp_64x64_free` | 303 | 334,023 | `86.9852%` | 55 / 140 | 3,306 (Yes) | 0 | 0 / 105 | FAIL | Exact | — | `90743f0927c4` | `2199b0b1280f` |
| `mlp_64x64_free` | 404 | 352,783 | `91.8706%` | 140 / 140 | 3,316 (Yes) | 138,719 | 99 / 103 | **PASS** | Exact | **PASS (0 viol)** | `9f9bd8d157d1` | `268b3088c8b6` |
| `mlp_64x64_free` | 505 | 333,471 | `86.8414%` | 55 / 140 | 3,309 (Yes) | 0 | 0 / 111 | FAIL | Exact | — | `8a1a1d802975` | `c509ba35940c` |

*Full 64-hex `cell_mask_sha256`, `allowed_mask_sha256`, `network_sha256`, and raw trained artifact file `artifact_file_sha256` digests are recorded for every seed in [`campaigns/receipts/r9_swing_pendulum_raw.json`](../../campaigns/receipts/r9_swing_pendulum_raw.json).*

### 3.3 Independent Verification Parity & Mirror-Symmetry Ablation

1. **100% Bit-Exact Dual-Checker Parity:** Across all `20` networks (`20 x 384,000 = 7,680,000` cell checks), Checker A (`control/r9_swing/exact_check_a.py`) and independently authored Checker B (`control/r9_swing/exact_check_b.py`) matched bit-for-bit on `good_cells`, `start_box_good_cells`, `stay_inv_cells`, `stay_covers_target_hit`, `tube_from_start_cells`, `max_rank_start_box`, `max_rank_overall`, `cell_mask_sha256`, and `allowed_mask_sha256` (`0` mismatches).
2. **Independent `picard_tm40` Flow Cross-Check:** All `5` S5 networks checked under Checker B's independent order-4 Picard/Taylor-model flow verifier (`mlp_32x32_sym_seed404`, `mlp_48x48_sym_seed202`, `mlp_64x64_free_seed404`, `mlp_64x64_sym_seed101`, `mlp_64x64_sym_seed202`) passed with **`0` violations** across **`1,772,889` checked cells** and **`1,807,628` checked transitions** (plus `st_11_4c_200x192_minmax`: `345,638` cells / `431,532` transitions / `0` violations).
3. **Mirror-Symmetry Ablation (`sym` vs `free`):**
   - Across the three mirror-paired cohorts (`mlp_64x64_sym`, `mlp_48x48_sym`, `mlp_32x32_sym`), **`12 / 15` (`80.0%`)** cleared S1 (`4/5` for `64x64_sym`, `5/5` for `48x48_sym`, `3/5` for `32x32_sym`). All `20/20` networks covered `1,200/1,200` `TargetHitCells` in `StayInv`.
   - In the unconstrained `mlp_64x64_free` ablation, only **`1 / 5` (`20.0%`)** cleared S1 (`seed 404` at `91.8706%`). Notably, **three unconstrained seeds (`101`, `303`, `505`) exceeded `86.8%` overall good cells (`86.8628%`, `86.9852%`, `86.8414%`) yet failed S1 because they stalled at exactly `55 / 140` (`39.2857%`) asymmetric `StartCells`**, leaving one side of the hanging-still saddle uncertified. Enforcing exact mirror pairing eliminates this half-saddle failure mode (`+3` passing seeds in `64x64_sym` vs `64x64_free`, and `5/5` in `48x48_sym`).

---

## 4. Transparent Disclosure of Failed Run 1 (`swing-train-01`) & V2 Fix

Per Section 3 of the pre-registered plan, the initial training run **`swing-train-01`** (halted after two `mlp_64x64_sym` seeds stalled) is preserved and disclosed in full alongside the V2 suite:

| Run 1 Artifact (`swing-train-01`) | Stored `96k` Quick Sim `%` | Stored `96k` Quick Stay Hit `%` | Stored `96k` Quick Sure `%` | Final CE / IBP Loss | `(800, 480)` Exact-Enum Good Cells (`%`) | `(800, 480)` Box-IBP Good Cells (`%`) | `StartCells` (`/ 140`) | `network_sha256` (12 hex) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp_64x64_sym_seed101.json` | `100.0%` | `100.0%` | `0.63%` | `1.9503` / `0.07238` | **`3,280` (`0.8542%`)** | `3,024` (`0.7875%`) | 0 / 140 | `5c4c37c9e62c` |
| `mlp_64x64_sym_seed202.json` | `99.8%` | `0.0%` | `0.65%` | `1.91764` / `0.06857` | `3,472` (`0.9042%`) | `3,120` (`0.8125%`) | 0 / 140 | `8edf9d1da110` |

**Root causes diagnosed from Run 1:**
1. Run 1 supervised on coarse `(400, 240)` float RK4 boxes (`dp_good_pct = 93.4%`) rather than exact Plan Section 2.4 `(800, 480)` Q30 transition boxes and exact Checker-A sensor boxes.
2. Soft 9-class DP targets leaked probability mass into intermediate torques `{1..7}` along switching boundaries, stalling cross-entropy loss near `1.9503` / `1.91764` (vs `0.0689..0.0885` in V2). Thus single-point rollouts swung up (`100.0%` / `99.8%`) and `seed 101` held upright (`100.0%` `TargetHitCells` in `StayInv`), yet cell-level action ambiguity broke worst-case reachability immediately outside `StayInv` (`3,280` cells = `0.8542%` `exact_enum`, `0/140` `StartCells`).

**V2 fix (`control/r9_swing/train_pendulum.py`):**
1. Replaced coarse float supervision with exact Plan Section 2.4 `(800, 480)` Q30 flow boxes and exact LSB-for-LSB sensor boxes matching Checker A.
2. Switched teacher supervision to a saddle-free 2-action bang-bang `{0, 8}` (`u in {-0.4, +0.4}`) analytic policy preserving the exact `361,530 / 384,000` (`94.1484%`) reachability ceiling and `3,438`-cell `StayInv` while suppressing intermediate logits `y_1..y_7` everywhere.
3. Restricted the admissible action set `G(c)` to `{pi_star(c)}` off the 1-cell switching seam (`98.8%` of cells) and `{0, 8}` strictly on the 1-cell seam (`1.2%`), applied unattenuated IBP hinge loss only to `j not in G(c)`, added a soft row-L1 excess cap (`< 15`), and ran `4` fixed frontier-targeted hard-cell emphasis rounds at steps `1,500`, `2,500`, `3,500`, and `4,500`.

---

## 5. Scope, Idealizations & Explicit Epistemic Boundaries

1. **Idealised Mathematical Model Only (No Physical Hardware Claim):** Every result applies strictly to the dimensionless frictionless, rigid, massless-rod, zero-delay zero-order-hold pendulum ODE (`theta'' = sin(theta) + u + d`, `h = 0.2`, `|u| <= 0.4`, `|d(t)| <= 0.005`) with zero actuator lag, zero viscous/dry friction, and sensor rounding bounded solely by `rho_theta = rho_omega = 1/2048`.
2. **Unbounded Q4.11 Integer Arithmetic:** Network evaluation uses unbounded mathematical integers with Q4.11 weights (`q_shift = 11`) and exact floor right-shift (`>> 11`), matching the `PhysProof` `S3a` specification without modelling fixed-width hardware overflow (fixed-width hardware bounds belong to `physproof-system` / `S3b` limb checks).
3. **Computed vs. Proved Boundary:** All numbers in this report and in [`r9_swing_pendulum_raw.json`](../../campaigns/receipts/r9_swing_pendulum_raw.json) are **`computed, not proved`** (`KERNEL_AUTHORITY == 0`), verified by two independent pure-Python exact-integer implementations (`exact_check_a.py` and `exact_check_b.py`) plus `picard_tm40`. They are distinct from Lean `S3a` (`PP-0609`, general implication proved in `PhysProof`) and pending concrete Lean `S3b` (`decide +kernel` replay).
4. **Pure-Stdlib Core Invariant:** All integrated verification and benchmark modules (`control/r9_swing/{__init__,spec,exact_check_a,exact_check_b,rivals_pendulum,train_pendulum,cartpole_stage1}.py`) import cleanly under bare Python standard library (`pyproject.toml` `[project].dependencies = []`), with optional `numpy`/`torch` used only inside training loops.
