# CHIP-1 Protocol — Top-Level `tt_um_physproof_guard` Yosys Self-Check & 81-Fault RTL Sweep

- **Lane / Repo / Branch:** `CHIP-1` in `physproof-forge` (`gemini/r7-chip-1`, base `5731482`)
- **Date Committed:** `2026-12-31` (committed and pushed ahead of all Yosys 0.72 and CXXRTL executions)
- **Compute Spend:** `$0.00` / `0.00 CU` (local workstation CPU only; zero Colab, zero GCP, zero remote hosts)
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`, `trust_tier == "class_c_empirical_unverified_by_kernel"`):** Off-kernel Yosys equivalence checks, CXXRTL simulations, and SAT witness queries do not mint Lean kernel theorems. Formal proofs over the RTL IR live in `physproof-system/silicon/PhysProofSoC/`.

---

## 1. Question

When `campaigns/metal_smt_silicon_fuzz.py` updates ONLY the `tt_um_physproof_guard` Yosys equivalence recipe to drop submodule black boxes and run `proc; flatten; opt; async2sync; opt` on both sides followed by `equiv_make gold gate equiv; prep -top equiv; equiv_struct; equiv_simple -undef; equiv_induct -undef -seq 4; equiv_status -assert`, does Yosys 0.72 accept the unchanged circuit on all `11/11` mutated RTL modules while refusing to certify equivalence on all `81` planted RTL faults, and do concrete simulation/solver counterexamples distinguish every fault?

---

## 2. Pre-Registered Stop & Verdict Criteria

- **YES:**
  1. All `11/11` unchanged-circuit self-checks (`REQUIRED_YOSYS_SELF_CHECK_MODULES`, including `tt_um_physproof_guard`) return `proved_equiv = true`, `equiv_not_proven = false`, `yosys_verdict = "proved_equiv"`, and `0` unproven `$equiv` cells under Yosys 0.72 (`yowasp-yosys`).
  2. Across all `81` planted faults (`RTL_MUTATION_SPECS`, `0` dropped), `0/81` are wrongly classified `proved_equiv` (every fault is classified as `unproven` or `undecided` on timeout, with `0` build/parse errors).
  3. All `81/81` planted faults exhibit explicit concrete input/output counterexamples (`outputs_gold(x) != outputs_fault(x)`) under local CXXRTL/`g++` simulation of the `1,601` Lean-generated vectors from `tb_vectors.vh` (labeled explicitly as sharing Yosys's `read_verilog` frontend, and cross-referenced by exact SHA-256 to the committed OPEN-5 `Icarus Verilog 12.0` `81/81` kill matrix), and both `tt_um_physproof_guard` faults (`tt_pmp_lock_bypass`, `tt_uio_vault_leak`) also yield concrete SAT counterexamples via Yosys `sat -show-inputs` when feasible.
  4. All three mandatory `physproof-forge` gates pass: `python3 tools/run_tests.py`, `python3 -m guards.guard_mutation --repo . --workers 4` (`100%` killed, `0` survived, including new single-guard mutants for the self-check skip and unproven/timeout guards), and `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`.
- **NO:**
  - Any of the `11` unchanged-circuit self-checks fails (`proved_equiv = false`, `unproven_cells > 0`, timeout, or error); OR
  - Any of the `81` planted faults is accepted as `proved_equiv = true` by Yosys; OR
  - Any of the `81` planted faults produces no concrete counterexample in simulation/solver checking.
- **UNCLEAR:**
  - All `11/11` self-checks pass and `0/81` faults are classified `proved_equiv`, but one or more faults hit the `120 s` per-mutant Yosys timeout (`undecided`, e.g., the 61x61 multiplier in `pp_mac61_unit`), or `iverilog`/`yosys 0.33` cannot be re-executed locally on this host (recorded explicitly under `failed_or_not_run`).

---

## 3. Exact Classification Rules (`unproven` != `caught`, timeout == `undecided`)

Every Yosys invocation is classified strictly into one of four mutually exclusive verdicts (`yosys_verdict`):

| `yosys_verdict` | Exact Condition | Counts as Caught? |
| :--- | :--- | :---: |
| `proved_equiv` | `rc == 0` AND stdout contains `"Equivalence successfully proven"` or `"Found 0 unproven"`. | No |
| `unproven` | `rc != 0`, `rc != 124`, not `proved_equiv`, AND stdout contains explicit unproven `$equiv` output (`"Found ... unproven"` or `"Equivalence check failed"`). | **NO** — Yosys emits no counterexample here; `unproven` is NOT `"different"` and NOT `"caught"`. |
| `undecided` | `rc == 124` (process timeout at `120 s`). | **NO** — timeout is `"undecided"`, NEVER `"caught"` and NEVER `"unproven"`. |
| `error` | Any other non-zero exit, signal crash, or syntax error without explicit `equiv_status` verdict. | **NO** — build/tool errors cannot masquerade as catches. |

A fault counts as **caught (`caught_counterexample = true`)** ONLY when an explicit input/output counterexample from simulation (Icarus Verilog or CXXRTL) or a SAT solver (`sat -show-inputs` / `metal-smt`) demonstrates `outputs_gold(x) != outputs_fault(x)`.

Fail-closed self-check guard:
- Every module in `REQUIRED_YOSYS_SELF_CHECK_MODULES` (`11` modules) MUST be present in `rtl_mutation.yosys_self_equiv_modules` with `proved_equiv is True`, `equiv_not_proven is False`, and (when present) `yosys_verdict == "proved_equiv"` and `skipped is not True`. Omitting, skipping, or failing any of the `11` modules fails validation closed.
- No mutant may be dropped from the `81`-fault catalog (`len(RTL_MUTATION_SPECS) == 81`).

---

## 4. Exact Yosys Recipes

### 4.1 `tt_um_physproof_guard` ONLY (New Recipe — No Black Boxes)

- `BLACKBOXES["tt_um_physproof_guard"] = []` (submodules `pp_vault_gate`, `pp_pmp_lock_byte`, and `pp_mac61_seq` are flattened, not black-boxed).
- Exact Yosys script:
  ```text
  read_verilog <gold.v>; hierarchy -check -top tt_um_physproof_guard; proc; flatten; opt; async2sync; opt; design -stash gold;
  read_verilog <gate.v>; hierarchy -check -top tt_um_physproof_guard; proc; flatten; opt; async2sync; opt; design -stash gate;
  design -copy-from gold -as gold tt_um_physproof_guard;
  design -copy-from gate -as gate tt_um_physproof_guard;
  equiv_make gold gate equiv; prep -top equiv; equiv_struct;
  equiv_simple -undef; equiv_induct -undef -seq 4; equiv_status -assert
  ```
- Timeout: `120 s`.

### 4.2 Other `10` Modules (Existing Recipes Preserved Intact)

- `pp_vault_gate`, `pp_pmp_lock_byte`, `pp_custom0_dec`, `pp_ct_mul_ctrl`, `pp_popcount8`, `pp_pmp_entry`, `pp_mac61_unit`: `BLACKBOXES = []`.
- `pp_landauer_counter`: `BLACKBOXES = ["pp_popcount8"]`.
- `pp_pmp_firewall`, `pp_pmp_firewall8`: `BLACKBOXES = ["pp_pmp_entry"]`.
- Exact Yosys script:
  ```text
  read_verilog <gold.v>; hierarchy -check -top <mod>; <bb_cmd>proc; opt; design -stash gold;
  read_verilog <gate.v>; hierarchy -check -top <mod>; <bb_cmd>proc; opt; design -stash gate;
  design -copy-from gold -as gold <mod>; design -copy-from gate -as gate <mod>; <copy_bb>
  equiv_make gold gate equiv; prep -top equiv; equiv_struct; equiv_simple -undef; equiv_status -assert
  ```
- Timeout: `120 s`.

---

## 5. Exact Scope: All `11` Self-Check Modules & All `81` Planted Faults

| # | Module (`REQUIRED_YOSYS_SELF_CHECK_MODULES`) | Faults | Exact Planted Fault IDs (`RTL_MUTATION_SPECS`) |
| :-: | :--- | :-: | :--- |
| 1 | `pp_vault_gate` | 13 | `vg_mmode_eq_umode`, `vg_mmode_always_true`, `vg_mmode_invert`, `vg_in_vault_base_shift`, `vg_in_vault_top_shrink`, `vg_ce_drop_mmode`, `vg_ce_or_pmp`, `vg_we_drop_ce`, `vg_rdata_unmasked_leak`, `vg_zeroize_drop_mmode`, `vg_we_inv_write`, `vg_zeroize_stuck_0`, `vg_ce_drop_pmp_allow` |
| 2 | `pp_pmp_lock_byte` | 6 | `pmplock_mask_zero`, `pmplock_mask_bit6`, `pmplock_polarity_inv`, `pmplock_mux_bypass`, `pmplock_mux_freeze`, `pmplock_mux_swap` |
| 3 | `pp_custom0_dec` | 10 | `c0_opcode_corrupt`, `c0_mac61_funct3_wrong`, `c0_zeroize_funct3_drop`, `c0_mmode_umode`, `c0_mmode_smode`, `c0_mac61_en_stuck_0`, `c0_zeroize_drop_mmode`, `c0_illegal_suppress`, `c0_illegal_drop_not_zeroize`, `c0_zeroize_drop_rs2_check` |
| 4 | `pp_ct_mul_ctrl` | 16 | `ctmul_op_and_instead_or`, `ctmul_drop_mac61`, `ctmul_drop_rv64m`, `ctmul_drop_rst_n`, `ctmul_busy_or_op`, `ctmul_early_cycle_2`, `ctmul_rs1_zero_timing_leak`, `ctmul_early_exit_rs1_zero`, `ctmul_early_exit_stuck_1`, `ctmul_done_drop_cycle`, `ctmul_done_drop_busy`, `ctmul_stall_stuck_low`, `ctmul_stall_permanent`, `ctmul_next_cnt_rs2_leak`, `ctmul_next_cnt_stride2`, `ctmul_drop_op_valid` |
| 5 | `pp_popcount8` | 2 | `land_pop8_drop_q1`, `land_pop8_s0_zero` |
| 6 | `pp_landauer_counter` | 5 | `land_erased_drop_not`, `land_toggled_or_instead_xor`, `land_es0_drop_e1`, `land_ts0_drop_t1`, `land_es3_drop_high_bytes` |
| 7 | `pp_pmp_entry` | 3 | `pmpe_napot_invert`, `pmpe_napot_force_hit`, `pmpe_tor_disabled` |
| 8 | `pp_pmp_firewall` | 5 | `fw4_locks_zero`, `fw4_a1_vault_bypass`, `fw4_a2_wx_write_bypass`, `fw4_a3_wx_exec_bypass`, `fw4_m2_drop_entry` |
| 9 | `pp_pmp_firewall8` | 8 | `fw8_locks_zero`, `fw8_a1_smode_vault_bypass`, `fw8_a4_domb_wx_write_bypass`, `fw8_a5_domb_wx_exec_bypass`, `fw8_a6_sv39_pt_write_bypass`, `fw8_m4_drop_entry`, `fw8_m6_drop_entry`, `fw8_m5_drop_entry` |
| 10 | `pp_mac61_unit` | 11 | `mac61_k1_mask_trunc`, `mac61_msg_mask_trunc`, `mac61_drop_k2_pad`, `mac61_mul_to_add`, `mac61_hi1_shift_err`, `mac61_s1_xor_corrupt`, `mac61_s2_drop_hi2`, `mac61_verify_always_ok`, `mac61_lo1_zero`, `mac61_verify_invert`, `mac61_ge_p61_disabled` |
| 11 | `tt_um_physproof_guard` | 2 | `tt_pmp_lock_bypass`, `tt_uio_vault_leak` |
| **Total** | **11 modules** | **81** | **All 81 faults retained; 0 dropped** |

---

## 6. Frozen Inputs, Local Tool Status & Honest `failed_or_not_run` Accounting

### 6.1 Read-Only RTL & Testbench Inputs (`physproof-system/silicon/rtl/`)

| File | SHA-256 Digest |
| :--- | :--- |
| `physproof_soc.v` | `dee14c75d1b53356665bebad9905832cbbea4ce63b1ffe2c767e19926e41b958` |
| `tb_physproof_soc.v` | `b2f71f314473998b612e64906967785ecf5e541a5a105f7539c89fe797ef2b58` |
| `tb_vectors.vh` (`1,601` Lean-generated vectors) | `13210dedb637dfd3003e68128e411c8a388d8e61c5767bb3b0e40af15d6d9115` |

### 6.2 Local Workstation Tool Availability

- **Available locally and will be executed:**
  - `uvx --from yowasp-yosys yowasp-yosys`: `Yosys 0.72 (git sha1 fef57373c)` — runs all `11/11` unchanged-circuit self-checks, all `9/9` RTL-vs-synth self-checks, all `81` fault equivalence checks, and bounded `sat -show-inputs` witness checks on `tt_um_physproof_guard`.
  - `g++ (GCC) 16.2.1 20260810` + `yowasp-yosys` `write_cxxrtl` / `cxxrtl.h`: simulates golden RTL and all `81` mutated Verilog modules over all `1,601` Lean vectors parsed directly from `tb_vectors.vh` to extract concrete counterexample traces (`gold != mutant`). **Honest dependency disclosure:** CXXRTL shares Yosys's `read_verilog` frontend, so it is NOT an independent Verilog parser/simulator from Yosys.
  - `Python 3.14.10` (pure standard library).
- **Absent locally and will be recorded honestly under `failed_or_not_run` (zero pretending they ran locally):**
  - `iverilog` / `vvp` (Icarus Verilog): absent on this host. `campaigns/metal_smt_silicon_fuzz.py` retains `iverilog -g2005` + `vvp` intact for remote/CI environments where Icarus Verilog is installed. For independent Icarus Verilog simulation on these exact byte-for-byte files (`physproof_soc.v` `dee14c75...`, `tb_physproof_soc.v` `b2f71f31...`, `tb_vectors.vh` `13210ded...`), this lane cross-references the committed OPEN-5 raw output [`2026-12-31_open5_metal_smt_rtl_1601_raw_output.json`](2026-12-31_open5_metal_smt_rtl_1601_raw_output.json) (SHA-256 `484aa6e16bba44d2fbeead934abdcd0e42af72a27108767d97a716928876eafc`), where `Icarus Verilog 12.0` killed `81/81` mutants (`0` survived, `0` build errors).
  - Native `yosys 0.33`: absent on this host (only `Yosys 0.72` via `yowasp-yosys` runs locally).
  - `verilator`: absent on this host.

---

## 7. Planned Deliverables & Gates

1. **Commit 1 (this file alone):** Push `docs/research/2026-12-31_chip1_tt_um_plan.md` to `origin gemini/r7-chip-1` before running any measurement.
2. **Code, tests & guard mutants (Commit 2):**
   - `campaigns/metal_smt_silicon_fuzz.py`
   - `tests/test_metal_smt_silicon_fuzz.py`
   - `guards/guard_mutation.py` (add-only)
   - `docs/research/2026-12-31_chip1_tt_um_yosys_raw_output.json`
   - `docs/research/2026-12-31_chip1_tt_um_yosys_receipt.md`
3. **Mandatory gates before pushing Commit 2:** `python3 tools/run_tests.py`, `python3 -m guards.guard_mutation --repo . --workers 4`, and `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`.
