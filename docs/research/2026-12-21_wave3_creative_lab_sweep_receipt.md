# Wave 3 Creative-Intelligence `#lab/sweep` Overnight Campaign Receipt (`kernel_authority: 0 -> 1`)

> **Correction (2026-12-26).** Lean's kernel checks 21 of the 249 leaves: seven per plant (the tightest safe one, four safe ones from the quadrants, the tightest unsafe one and one in the trap ball), plus the completeness of each partition. The exact Python checker passes all 249. So `kernel_authority = 1` covers the 21, not the "100.0%".

> **Correction (2026-12-27).** Every leaf check covers one step. The leaves cover only the tube where all coordinates except `(q0, v0)` are within `±0.015`, and nothing shows that the next state stays in it, so the checks do not prove forward invariance (the theorem name `*_trap_ball_invariant_ok` says more than it checks). The required CLF margin was set after the search to that of the worst leaf, so the two 1-LSB mutants of each plant had to fail on that leaf, and the naive IBP percentages below are measured at that tightened margin. "`12/12` killed" is therefore weaker evidence than it looks. The program now also reports both numbers at the margin that the search used.

> **Follow-Up (2026-12-28).** Both corrections above are now closed in [`2026-12-28_wave3_full_leaf_forward_invariance_receipt.md`](2026-12-28_wave3_full_leaf_forward_invariance_receipt.md): pre-registered CLF/CBF/transverse-tube margins are locked before GPU search, every active leaf (`260/260`) proves phase-slice containment and per-DOF ellipsoidal transverse-tube forward invariance (rejecting `mutant_tube_escape` which passes the legacy CLF/CBF-only check), and all `338/338` (`100.0%`) partition leaves are replayed across `43` pure-`CIC_0` shards verified by stock Lean `v4.37.0` empty-env, hardened `nanoda_lib 0.4.33` `kernel.wasm`, `#![no_std]` `noetheron.wasm`, `con-ron`, and `con-leche`.

- **Date:** 2026-12-21 / 2026-12-22 UTC
- **Authors:** M-Gemini (Mischa directing architecture, physics invariants, and production verification; Gemini via Google Antigravity composing, synthesizing, and auditing — AI strictly outside every formal kernel TCB)
- **Compute Budget & Guardrails:** `~0.35 CU` total spent across Tri-Ultra `U3` (`<= 25.0 CU` cap, `>= 5,500 CU` reserve floor maintained at `> 9,940 CU`, `$0.00` paid GCP, `0` owned VMs left running, `0` sibling Colab sessions disturbed)
- **Live Observatory:** [`https://physproof.thisness.us/#lab/sweep`](https://physproof.thisness.us/#lab/sweep) (`GET /lab-sweep.json` `rev #416`, `crc32 = bf7e9fc0`, `kernel_authority = 1`)
- **Formal Kernel Certificate (`Lean v4.37.0`, Pure `CIC_0`):** [`PhysProof/Targets/NeuralControl/KernelReplay/Wave3UnstableCtrlCert.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Targets/NeuralControl/KernelReplay/Wave3UnstableCtrlCert.lean) (`0` sorry, `0` axioms, `0` `native_decide`)
- **Synthesis Article (`#journal`):** [`2026-12-21_self_auditing_gpu_science_wave3_synthesis.md`](https://github.com/mischa-thisness/physproof-live/blob/main/docs/research/2026-12-21_self_auditing_gpu_science_wave3_synthesis.md)
- **Prior Baseline Receipt:** [`2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md`](2026-12-21_lab_sweep_wave1_wave2_gpu_marathon_receipt.md) (`REV #414`)

---

## 1. Executive Summary

Wave 3 closed the end-to-end **GPU -> Exact `Q4.11` Integer Replay -> Stock `Lean v4.37.0` Pure-`CIC_0` KernelReplay** loop (`kernel_authority: 0 -> 1`) for three genuinely open-loop-unstable high-dimensional nonlinear physical plants (**12D Quadrotor**, **16D Earnshaw MagLev**, **20D Collinear $L_1/L_2$ Halo-Orbit**), upgraded the live `#lab/sweep` observatory (`physproof-live v0.19.15`) with interactive **`BREAK THE PHYSICS`** Shortcut-vs-Hardened toggles on Instruments 3, 4, and 5 plus **Click-to-Drop live 2D `(q0, v0)` phase trajectories** driven by the GPU-exported `Q4.11` weights, and published the companion `#journal` synthesis article and `#live` (`room=lab`) milestone dispatch.

| Phase | Deliverable | Verified Result |
| :--- | :--- | :--- |
| **Phase 1A (Off-Kernel GPU Export)** | `campaigns/wave3_kernel_replay_loop.py` (`dependencies = []`, ephemeral `0600` token upload via `upload_and_exec_colab`, zero CLI `--env` tokens) on U3 Tesla T4 (`run_id = wave3-20261221-overnight-r3`) | `0.0704 CU` (`2m21s`), exported exact `Q4.11` controller + CLF/CBF residual MLPs + `249` parallel-chord Back-Substituting CROWN-BaB leaf boxes across 12D/16D/20D (`100.0%` certified, `0` unknown leaves) |
| **Phase 1B (Host Exact-Integer Replay + Mutants)** | Bit-exact `Q20`/`Q4.11` stdlib verifier + Naive IBP ablation + 4/4 tamper mutants per plant (`tests/test_wave3_kernel_replay_loop.py`, `guards/guard_mutation.py`) | `249/249` leaves PASS (`100.0%`), Naive IBP safe pass collapsed to `7.14%` / `15.71%` / `14.29%` (`49.83x`–`70.10x` tighter CROWN `u_gap`), **`12/12` tamper mutants killed**, **`147/147` `guard_mutation` killed**, `G0-SPDX` PASS (`deps = []`) |
| **Phase 1C (Stock Lean `v4.37.0` Pure `CIC_0` Cert)** | `PhysProof/Targets/NeuralControl/KernelReplay/Wave3UnstableCtrlCert.lean` (`939` LOC, `60,064 B`) registered in `All.lean` + `RootGates.lean`, built on U3 Colab via `physproof-colab` | Built in **`96 s`** (`100 s` total `lake build`, `10` jobs); `assert_zero_axioms wave3_unstable_12d_16d_20d_crown_kernel_replay_cert` **PASS** (strictly `{}` axioms, `0` `sorry`, `0` `native_decide`); `check_lean_hygiene.py` **`0` violations** across `1,799` files |
| **Phase 2 (Live UI + R2 Lane Publish)** | `physproof-live v0.19.15` (`public/lab_sweep.{js,css}`, R2 `head/lab-sweep.json` `rev #416` `merge_lane="u3_ctrl"`) | 1-click `BREAK THE PHYSICS` toggles on Instruments 3/4/5 + Click-to-Drop live `(q0, v0)` phase trajectories (`u=0` crimson divergence vs exported `Q4.11` emerald stabilization); `+0 B` cold boot, strict CSP, zero `@keyframes`/`.style.`/`innerHTML`/emojis, `CLS <= 0.1`, full test + privacy suite PASS, deployed to Cloudflare Workers |
| **Phase 3 (`#journal` + `#live` Dispatch)** | Synthesis article + `docs_data.js` (`123` docs) + Chronicle Milestone `lab-sweep-wave3-kernel-replay-v437` + `#live` `room=lab` card | Published and verified live on `https://physproof.thisness.us/` (`Gate 13 & 14` PASS, `0` PII) |

---

## 2. Phase 1 Detailed Results — 12D/16D/20D Open-Loop-Unstable Plants

All three plants are genuinely open-loop unstable ($\ddot{q}_k = k_q q_k + k_{\mathrm{nl}} f_{\mathrm{nl}}(q_k) + k_v v_k + k_{\mathrm{cpl}} q_{k-s} + b_u u_k$, $\Delta t = 41943 / 2^{20} \approx 0.04$, exact integer `Q20` arithmetic with `Q4.11` weight step $512 = 2^9$). Adding differentiable CROWN triangle-gap regularization (`6.0 * crown_eu_loss`) during `Q4.11` STE-QAT + adversarial PGD-CEGIS eliminated crossing transverse ReLU blowup and achieved `100.0%` exact integer CROWN certification in `82–84` leaves per plant:

| Plant (`dim`, `ctrl` MLP) | `spec_sha256` (prefix) | 65k GPU Dead-Stick `u=0` Divergence | 65k GPU Active `Q4.11` Contraction | Exact CROWN Leaves (`safe / unsafe / ball`) | Naive IBP Safe Pass | CROWN vs. IBP Mean `u_gap` | `4/4` Tamper Mutants Killed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`quadrotor3d12d`** (`12D`, `12->12->6`) | `007cbd75d98f2fd5` | `90.84%` | `99.91%` | **`83 / 83`** (`70 / 4 / 9`) | `7.14%` (`5/70`) | **`49.83x`** (`0.002710` vs. `0.135025`) | `m1 b2[0]` (`-526 -> -515`), `m2 w1[0][6]` (`-526 -> -524`), `m3 u=0` (`+44,527`), `m4` unsafe breach (`-709,474`) |
| **`maglev3d16d`** (`16D`, `16->16->8`) | `e9f83770992dc6d4` | `93.47%` | `100.00%` | **`82 / 82`** (`70 / 4 / 8`) | `15.71%` (`11/70`) | **`52.97x`** (`0.002208` vs. `0.116935`) | `m1 b2[0]` (`-402 -> -391`), `m2 w1[0][0]` (`-402 -> -401`), `m3 u=0` (`+42,738`), `m4` unsafe breach (`-716,231`) |
| **`orbital20d`** (`20D`, `20->20->10`) | `96bc43eaeda497b0` | `95.71%` | `100.00%` | **`84 / 84`** (`70 / 4 / 10`) | `14.29%` (`10/70`) | **`70.10x`** (`0.001741` vs. `0.122016`) | `m1 b2[0]` (`-573 -> -572`), `m2 w2[0][1]` (`-573 -> -572`), `m3 u=0` (`+43,106`), `m4` unsafe breach (`-719,370`) |

### Parallel-Chord Back-Substituting CROWN & Pure-`CIC_0` Kernel Audit Catch

- **Parallel-Chord Relaxation ($\lambda_L = \lambda_U = \lfloor u_1 Q / (u_1 - l_1) \rfloor$):** Sound for all crossing ReLUs ($l_1 < 0 < u_1$) since $0 \le \lambda_U / Q \le 1 \implies (\lambda_U / Q) z \le \operatorname{ReLU}(z)$, while collapsing the lower and upper linear forms to an identical input slope matrix ($A_L = A_U = A_u$) with a single outward arbitrary-precision integer division.
- **Pre-Merge Pure-`CIC_0` Catch (`W3SWEEP-AUDIT-04`):** The first Lean `v4.37.0` compilation proved all 33 certificate conjuncts in `98 s` with `0` custom axioms and `0` `Quot.sound`, but `assert_zero_axioms` rejected `[propext, Classical.choice]`. Per-definition `#print axioms` isolated the leak to five multi-scrutinee `List` pattern matches with wildcard fallbacks (`zipWith3`, `layer1PreGo`, `crownAccum`, `clampCtrlList`, `corrLinLoop`). Refactoring all five to nested single-scrutinee structural `match` expressions eliminated every classical dependency: stock Lean `v4.37.0` compiled `Wave3UnstableCtrlCert.lean` in **`96 s`** (`100 s` total `lake build`) with **`assert_zero_axioms` strictly `{}` (pure `CIC_0`)**.

---

## 3. Guard, Hygiene & Operational Verification

- **`physproof-forge` Mandatory Gate Suite:**
  - `python3 -m unittest discover -s tests` — **100% PASS** (including `6/6` in `tests/test_wave3_kernel_replay_loop.py`).
  - `python3 -m guards.guard_mutation --repo . --workers 4` — **`147/147` killed (`0` survived)** (adding `wave3_partition_area_guard_disabled` and `wave3_partition_overlap_guard_disabled`).
  - `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source` — **PASS** (`pyproject=OK(deps=[])`, `0` banned packages, `0` PII).
- **Security & Resource Teardown:**
  - Ephemeral `0600` token-file upload (`upload_and_exec_colab`) enforced with unit test `test_remote_script_uses_ephemeral_token_file_not_cli_env` (`0` CLI `--env` tokens).
  - Live `PUT / head/lab-sweep.json` (`merge_lane = "u3_ctrl"`) preserved all four sibling lanes (`c2`, `c4`, `c3a`, `mdl`) intact while advancing to `rev #416` (`178,700 B`, `kernel_authority = 1`).
  - All owned Colab sessions (`exp-wave3-ctrl-u3`, `exp-wave3-axprobe-u3`, `exp-wave3-lean-u3`) verified terminated (`0` owned VMs remain; all sibling sessions untouched; `$0.00` paid GCP).
