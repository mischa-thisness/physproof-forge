# Wave 3 Neural Control Receipt: Lean's Kernel Confirms That the Checker Accepts All 338 Regions of a New, Smaller Experiment

- **Date:** 2026-12-28 UTC
- **Authors:** Mischa (directing architecture, epistemic invariants, and verification contract) with Gemini (`Gemini Neon`) via Google Antigravity — AI strictly outside every formal kernel TCB
- **Relation to the 2026-12-21 experiment:** A new, smaller experiment that avoids the two faults corrected on 2026-12-26 (only `21/249` regions checked in Lean) and 2026-12-27 (no check that the next state stays in the tube, margins tightened afterwards) in [`2026-12-21_wave3_creative_lab_sweep_receipt.md`](2026-12-21_wave3_creative_lab_sweep_receipt.md). It does not extend the old result: controllers, partition and safe set are new
- **Compute Budget & Teardown (`U3` Slot):** `0.1414 CU` total across two Colab `U3` Tesla T4 runs (`exp-eng-wave3-u3`: Run 1 `0.0694 CU`, Run 2 `0.0720 CU`; `<= 140.0 CU` cap; `$0.00` GCP spend). Confirmed via `bitflux-colab --slot u3 sessions` after teardown: `0` owned sessions active (sibling foreign session `exp-sys-irq` untouched)
- **Machine-Readable Artifacts (`docs/research/wave3_certs/`):**
  - Exported GPU `Q4.11` controllers + partition leaves: [`wave3_u3_export_20261228_r2.json`](wave3_certs/wave3_u3_export_20261228_r2.json) (`run_id = wave3-20261228-fwdinv-r2`)
  - Exact Python replay & tamper report: [`wave3_replay_report.json`](wave3_certs/wave3_replay_report.json)
  - Results of all checkers for the 43 shards: [`wave3_verification_receipt.json`](wave3_certs/wave3_verification_receipt.json)
  - Scrubbed `#lab/sweep` Instrument 4 payload snapshot: [`wave3_lab_sweep_ctrl_payload.json`](wave3_certs/wave3_lab_sweep_ctrl_payload.json)
  - Emitted pure-`CIC_0` Lean `v4.37.0` sources (`50` files): [`docs/research/wave3_certs/lean/`](wave3_certs/lean/)
  - Emitted `.ndjson.gz` & `.bdag` v0.1 closures (`43` pairs): [`docs/research/wave3_certs/closures/`](wave3_certs/closures/)

---

## 1. What Is Shown and What Is Not

**In one sentence:** In a new experiment with a smaller safe set, Lean's kernel confirms that the checker accepts all `338` regions. That the checker is right is not proved. Idealized models only.

- **The safe set is smaller.** `r_safe^2` is `0.25`; on 2026-12-21 it was `0.6802`. Of the area of the `(q0, v0)` square, `61%` is now safe set or trap ball (before: about `94%`) and `39%` is "unsafe" (before: about `6%`). For the `78` unsafe regions the checker only tests that they lie outside the safe set. The controller is tested on the other `260`.
- **What the theorems say.** Every leaf theorem has the form `checkLeaf Spec leaf false = true` and is proved by `rfl`: the kernel runs the checker and gets `true`. The rollups say the same for the whole list of regions, and that the partition is complete. No theorem says that `checkLeaf ... = true` implies something about the trajectories of the model. The names `..._forward_invariant_ok` and `..._forward_invariant_cert` therefore say more than the theorems do; they stay because the published closures and their hashes contain them.
- **The models.** Idealized discrete-time `Q20` fixed-point models ($\Delta t = 41943 / 2^{20} \approx 0.04$, exact integer arithmetic, `Q4.11` quantized 2-layer ReLU controllers) of a 12D quadrotor, a 16D magnetic levitation and a 20D orbit, defined in [`Wave3KernelReplayCore.lean`](wave3_certs/lean/Wave3KernelReplayCore.lean) and the three `Wave3<Plant>Spec.lean` modules.
- **What the checker tests on a region** (with $V(x) = x^T P x$ and $h(x) = r_{\mathrm{safe}}^2 - x^T P x$):
  - `safe` (`206` regions): one-step decay ($\Delta V \le -\eta_{\mathrm{clf}}$), barrier margin ($\Delta h \ge \eta_{\mathrm{cbf}}$), next state inside the `(q0, v0)` square, and $V_k(q'_k, v'_k) \le \tau_{\mathrm{trans}} - \eta_{\mathrm{trans}}$ for every transverse coordinate $k = 1, \dots, m - 1$.
  - `ball` (`54` regions): stays in the trap ball ($V(x), V(x') \le V_{\mathrm{ball}}$), positive barrier margin, next state inside the square, same transverse condition.
  - `unsafe` (`78` regions): $h(x) \le -\eta_{\mathrm{cbf}}$, so the region is outside the safe set. Nothing about the controller.
- **Not proved:** that the checker is right, and so that the safe set is forward invariant for the models. The argument in section 2.2 is written out, not formalized.
- **Not claimed:** anything about continuous time, disturbances, sensor noise, actuators beyond the modelled `u_clip = ±4.5`, hardware, or the safety of a real vehicle.

---

## 2. How the Two Faults of the Earlier Experiment Are Avoided

### 2.1 Margins Fixed Before the Run

All margins are constants in `campaigns/wave3_kernel_replay_loop.py` and in `checkPlantValid` of `Wave3KernelReplayCore.lean`. They were **fixed before the run, not pre-registered**: nothing was registered with a third party, and the first commit that contains them is later than both runs. The evidence for the order is the log of the working session: the margins were written at `05:09Z`, run 1 started at `05:32Z`, run 2 at `05:36Z` (2026-12-28). There were **two runs**. After run 1 the training loss was changed and the training repeated; no margin was changed in between. All results below are from run 2. The constants are called `PREREGISTERED_...` in the code; read that as "fixed before the run".

| Constant | Exact `Q20` Value | Real Value | Role |
| :--- | :---: | :---: | :--- |
| `PREREGISTERED_P_QQ_Q20`, `P_QV_Q20`, `P_VV_Q20` | `1048576`, `262144`, `262144` | `1.0`, `0.25`, `0.25` | 2×2 per-DOF SPD quadratic form ($\det P_2 = 0.1875 > 0$) |
| `PREREGISTERED_R_SAFE_SQ_Q20` | `262144` | `0.25` | Safe-set ellipsoid radius squared (contained inside `[-0.95, +0.95]^2`) |
| `PREREGISTERED_V_BALL_MAX_Q20` | `52224` | `0.049805` | Origin trap-ball upper bound |
| `PREREGISTERED_RHO_Q20` | `1032192` | `63/64 = 0.984375` | CLF contraction factor |
| `PREREGISTERED_GAMMA_CBF_Q20` | `131072` | `1/8 = 0.125` | CBF barrier decay rate |
| `PREREGISTERED_ETA_CLF_Q20`, `ETA_CBF_Q20` | `512`, `512` | `2^-11 ≈ 0.000488` | CLF & CBF safety margins |
| `PREREGISTERED_RHO_TRANS_Q20` | `996147` | `≈ 0.95` | Per-DOF transverse ellipsoid contraction factor |
| `PREREGISTERED_TAU_TRANS_Q20` | `44` | `44 / 2^20 ≈ 4.196e-5` | Per-DOF transverse invariant ellipsoid level $V_k(q_k, v_k) \le \tau_{\mathrm{trans}}$ |
| `PREREGISTERED_ETA_TRANS_Q3` | `1099511627776` (`Q^2`) | `1 / 2^20` (in `Q20`) | Strict transverse invariance margin ($V_k(x'_k) \le \tau_{\mathrm{trans}} - 2^{-20}$) |
| `PREREGISTERED_TRANS_RAD_Q_Q20`, `TRANS_RAD_V_Q20` | `7844`, `15729` | `0.00748`, `0.01500` | Schur-complement bounding box containing $\{V_k \le \tau_{\mathrm{trans}}\}$ within `±0.015` |

Because margins are **not** tightened post-hoc to the worst leaf (unlike the Dec 21 run), all Naive IBP ablations and all 15/15 tamper mutants are evaluated at these margins. The headroom is `tightest_dv_ub_q20 = -535 / -736 / -548` against `-512` and `worst_trans_ratio = 0.9527 / 0.9527 / 0.9553` against `0.9773`. The smallest weight or bias changes that the checker rejects are therefore 2-LSB on `quadrotor3d12d` (`b2`, `w1`), 2-LSB (`b2`) / 1-LSB (`w2`) on `maglev3d16d`, and 1-LSB (`b2`, `w2`) on `orbital20d`.

### 2.2 The Next State Stays in the Tube

An axis-aligned transverse box $[-r, r]^2$ cannot be forward-invariant under $q'_k = q_k + \Delta t\, v_k$ because corners $(\pm r, \pm r)$ map to $\pm(1 + \Delta t)r$. Instead, the set tested for every transverse DOF $k \in \{1, \dots, m - 1\}$ is the 2×2 ellipsoid $\mathcal{E}_k = \{(q_k, v_k) : V_k(q_k, v_k) \le \tau_{\mathrm{trans}}\}$:

1. **Exact Schur-Complement Containment (checked in `checkPlantValid`):**
   $p_{vv} \tau_{\mathrm{trans}} Q^2 \le \det(P_2) r_q^2$ and $p_{qq} \tau_{\mathrm{trans}} Q^2 \le \det(P_2) r_v^2$ with $r_q = 7844$, $r_v = 15729 \le \text{TRANS\_RAD\_Q20}$, so every state in $\mathcal{E}_k$ lies inside the CROWN box $[-r_q, r_q] \times [-r_v, r_v] \subseteq [-0.015, +0.015]^2$.
2. **Exact 2×2 NSD Contraction + Cross-Coupling Bound (checked per leaf in `checkTransTube`):**
   For each transverse DOF $k = 1, \dots, m - 1$, the checker tests that the 2×2 diagonal closed-loop Jacobian block $J_{kk}$ satisfies $J_{kk}^T P_2 J_{kk} - \rho_{\mathrm{trans}} Q P_2 \preceq 0$ (exact integer Sylvester minor check), and bounds all cross-DOF + center + CROWN residual perturbations $w_k$ to test $V_k(q'_k, v'_k) \le \tau_{\mathrm{trans}} - \eta_{\mathrm{trans}} < \tau_{\mathrm{trans}}$.
3. **Exact Phase-Slice Containment (checked per leaf in `checkSliceInRegion`):**
   On every `safe` and `ball` leaf the checker tests $q'_0, v'_0 \in [-0.95, +0.95]$ so the next state re-enters the partitioned `(q0, v0)` domain.
4. **Failing Tamper Mutant `mutant_tube_escape` (`m5`):**
   Zeroing the ring-coupling feedforward cancellation weights on transverse DOF `k = cpl_shift` leaves the primary `(q0, v0)` CLF/CBF contraction intact on outer safe leaf `#11`, while driving transverse DOF `k` out of the invariant tube ($V_k(x'_k) \gg \tau_{\mathrm{trans}}$). Across all three plants, the Lean `Audit` shard proves **both** `checkLeafClfCbfOnly <pfx>MutantTubeEscape <pfx>TubeEscapeWitnessLeaf false = true` (the legacy Dec 27 checker falsely accepts it) AND `checkLeaf <pfx>MutantTubeEscape <pfx>TubeEscapeWitnessLeaf false = false` (the upgraded checker rejects it fail-closed).

### 2.3 All Regions Are Checked in Lean

`emit_wave3_sharded_lean4_certs` partitions 100% of all `338` leaves across `40` leaf shards (`12` leaves/shard on 12D Quadrotor, `8` on 16D MagLev, `8` on 20D Orbital) plus `3` per-plant `Audit` shards (`43` browser-verifiable pure-`CIC_0` closures) plus `3` symbolic `Wave3<Plant>Complete.lean` rollups. Each leaf shard has one theorem per leaf and composes them via `listAll_cons`, and `Wave3<Plant>Complete.lean` composes all shard theorems with `flattenShards_eq` (`Eq.subst` + `listAll_append`, zero classical axioms) to prove `listAll (fun lf => checkLeaf Spec lf false) AllLeaves = true`.

---

## 3. GPU Synthesis, Exact Replay & 15/15 Tamper Results (`run_id = wave3-20261228-fwdinv-r2`)

| Plant (`dim`, `ctrl` MLP) | `spec_sha256` (prefix) | 65k GPU Dead-Stick `u=0` Divergence | 65k GPU Active Contraction | Accepted Leaves (`safe / unsafe / ball`) | Safe + Ball Leaves Accepted | Worst Trans. Ratio (`< 0.9773`) | Naive IBP Safe Pass (All Conditions / CLF-CBF Only) | CROWN vs. IBP Mean `u_gap` | `5/5` Mutants Killed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`quadrotor3d12d`** (`12D`, `12->12->6`) | `484a3fb1c9c36078` | `90.85%` | `100.00%` | **`110 / 110`** (`66 / 26 / 18`) | **`84 / 84`** | `0.9527` | `0.0%` / `0.0%` | **`59.90x`** (`0.00276` vs `0.16535`) | `m1` 2-LSB `b2[1]`, `m2` 2-LSB `w1[2][0]`, `m3` `u=0` (`+44,338`), `m4` unsafe (`-152,762`), `m5` tube escape (legacy PASS, new checker FAIL) |
| **`maglev3d16d`** (`16D`, `16->16->8`) | `6f4be2d6ab2d2e6c` | `93.57%` | `100.00%` | **`114 / 114`** (`70 / 26 / 18`) | **`88 / 88`** | `0.9527` | `0.0%` / `0.0%` | **`74.65x`** (`0.00208` vs `0.15492`) | `m1` 2-LSB `b2[1]`, `m2` 1-LSB `w2[1][2]`, `m3` `u=0` (`+42,520`), `m4` unsafe (`-153,115`), `m5` tube escape (legacy PASS, new checker FAIL) |
| **`orbital20d`** (`20D`, `20->20->10`) | `7a528fb95854f21b` | `95.54%` | `100.00%` | **`114 / 114`** (`70 / 26 / 18`) | **`88 / 88`** | `0.9553` | `0.0%` / `2.86%` | **`92.75x`** (`0.00162` vs `0.14975`) | `m1` 1-LSB `b2[2]`, `m2` 1-LSB `w2[2][4]`, `m3` `u=0` (`+42,833`), `m4` unsafe (`-153,468`), `m5` tube escape (legacy PASS, new checker FAIL) |

---

## 4. Which Programs Checked What (`43 / 43` Shards + `3 / 3` Complete Rollups)

Every emitted closure passed `guards/ndjson_pin.py --tier zero_axiom` (`0` axioms, `0` quots, `0` opaques), `guards/kernel_primitives.py` (`0` violations, `0` string literals, `Nat.{add,sub,mul,beq,ble,div,mod}` law-checked). Four programs then type-checked the proofs, and one checked only their packaging:

- **Type check 1:** Stock `Lean v4.37.0` empty-environment `CheckClosure.lean` + primitive-law audit (`43/43` accepted, `axioms = []`, `bool_universe_parameters = 0`), plus direct `#print axioms` on all `3/3` symbolic `Wave3<Plant>Complete` rollups (`axioms = []`)
- **Type check 2:** Hardened `nanoda_lib 0.4.33` `kernel.wasm` (SHA-256 `505a6c82b7a9a227...`, 500 KB Chrome worker stack limit): `43/43` PASS (`proves_target = true`, `zero_axioms = true`, `changed_builtins = []`, `max_raw = 1,000,282 B <= 25 MiB`, `max_peak_ram = 158.53 MB <= 256 MB`, `max_1T_time = 4,137.24 ms <= 5,000 ms`)
- **Packaging only:** `#![no_std]` `noetheron.wasm` checks structure, hashes and flags. It does not check types and is no evidence for the proofs. `noetheron.wasm` (SHA-256 `7237c60df41950a1...`) on `.bdag` v0.1 (`43/43` PASS: `ok = true`, `rc = 0`, `flags = 0`, `pure_cic0 = true`, `max_bdag = 212,943 B <= 2 MiB`, `max_time = 5.80 ms`)
- **Type checks 3 & 4:** `con-ron --verified` (`43/43` PASS) and `con-leche --verified` (`43/43` PASS), both from the Lean toolchain

| Plant | Leaf Shards (`leaves`) | Audit Shard | Complete Rollup Axioms | `raw_bytes` Max | `bdag_bytes` Max | `kernel.wasm` Peak RAM Max | `kernel.wasm` 1T Time Range | `noetheron.wasm` Max | Lean Empty-Env Max | All 5 Programs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`quadrotor3d12d`** (`12D`) | `10` (`110/110`) | `wave3_quad12_audit` | `{}` | `981,869 B` | `208,924 B` | `85.00 MB` | `394.72 – 2,819.96 ms` | `5.43 ms` | `2,428 ms` | **11/11 PASS** |
| **`maglev3d16d`** (`16D`) | `15` (`114/114`) | `wave3_maglev16_audit` | `{}` | `991,541 B` | `211,072 B` | `158.53 MB` | `140.10 – 3,435.83 ms` | `5.80 ms` | `2,113 ms` | **16/16 PASS** |
| **`orbital20d`** (`20D`) | `15` (`114/114`) | `wave3_orbital20_audit` | `{}` | `1,000,282 B` | `212,943 B` | `158.53 MB` | `165.69 – 4,137.24 ms` | `5.70 ms` | `3,645 ms` | **16/16 PASS** |

### Selected Audit & Peak-Cost Leaf Shard Digests (Full 43-Shard Table in [`wave3_verification_receipt.json`](wave3_certs/wave3_verification_receipt.json))

| Closure Key | Kind | Leaves | `gz_sha256` (prefix) | `bdag_sha256` (prefix) | `H_sig` BLAKE3 (prefix) | `kernel.wasm` RAM / Time | `noetheron` Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wave3_quad12_audit` | audit | `110` | `c46680d0b0fe8698` | `6c68ac208e32807b` | `625f4b14f5ad54e1` | `85.00 MB` / `1,225.11 ms` | `5.20 ms` |
| `wave3_quad12_shard_6` *(peak 12D)* | leaf | `12` | `d3d343fea8d5ad30` | `663a8e597bb35e68` | `814dddea5ebf63c4` | `84.28 MB` / `2,819.96 ms` | `5.43 ms` |
| `wave3_maglev16_audit` | audit | `114` | `1279c0c55450d93d` | `a9abdd51c1254884` | `27a53493f91a8633` | `158.53 MB` / `1,685.71 ms` | `5.21 ms` |
| `wave3_maglev16_shard_10` *(peak 16D)* | leaf | `8` | `8b18785968f26c97` | `8af5d48f3b223ac2` | `8384fabd3709cab8` | `157.75 MB` / `3,435.83 ms` | `3.24 ms` |
| `wave3_orbital20_audit` | audit | `114` | `f1b3ffdae36c8439` | `48a1aff6bd26be10` | `c9a16384fb142844` | `158.53 MB` / `2,557.09 ms` | `2.08 ms` |
| `wave3_orbital20_shard_13` *(peak 20D)* | leaf | `8` | `b5d0f12f320c4382` | `5a0ec6d926833327` | `346d4e3c21722999` | `157.75 MB` / `4,137.24 ms` | `3.82 ms` |

---

## 5. Data Needed to Repeat the Run

| Item | Value |
| :--- | :--- |
| Command, run 2 (used) | `python3 -m campaigns.wave3_kernel_replay_loop --mode gpu-export --run-id wave3-20261228-fwdinv-r2 --cegis-steps 2400 --export-json <file> --report-out <file>` |
| Command, run 1 (not used) | same with `--run-id wave3-20261228-fwdinv`, before the change of the training loss |
| Seeds | `torch.manual_seed(20261228)`, `np.random.seed(20261228)`, set in the exported worker script |
| Input data | none |
| Machine | Colab `Tesla T4`; exported `2026-12-28T05:40:16Z` |
| Raw output, run 2 | [`wave3_u3_export_20261228_r2.json`](wave3_certs/wave3_u3_export_20261228_r2.json), SHA-256 `d9098a1358bbf3540c47201257138303b0a72d6fef3c996e3e7c1af25b32ce13` |
| **Missing** | the output of run 1, and the versions of Python, PyTorch, NumPy and CUDA on the Colab machine. A GPU run with the same seed may give slightly different weights. The regions of run 2 can be checked again without a GPU, with the commands below |

---

## 6. Reproduction & Guard Verification

```bash
# Re-verify all 43 shards + 3 complete rollups locally with the same five programs (0 CU):
python3 -m campaigns.wave3_kernel_replay_loop --mode verify-shards \
  --export-json docs/research/wave3_certs/wave3_u3_export_20261228_r2.json \
  --certs-dir docs/research/wave3_certs \
  --report-out docs/research/wave3_certs/wave3_replay_report.json

# Unit tests, SPDX firewall, and Wave 3 guard mutants:
python3 -m unittest tests/test_wave3_kernel_replay_loop.py tests/test_burst_f10_wave3_claims.py tests/test_paid_machine_safety.py
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
python3 -m guards.guard_mutation --repo . --only wave3_partition_area_guard_disabled --only wave3_partition_overlap_guard_disabled
```

Four new single-guard weakening mutant specs (`wave3_preregistered_margin_guard_disabled`, `wave3_transverse_tube_invariance_guard_disabled`, `wave3_slice_containment_guard_disabled`, `wave3_full_leaf_shard_coverage_guard_disabled`) were verified `4/4` killed locally via `guards.guard_mutation._evaluate_single_mutant` and handed off for atomic integration into `guards/guard_mutation.py`.
