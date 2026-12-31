# OPEN-5 Receipt: Four Previously Missed `PhysProof-SoC` RTL Faults (`metal-smt` `4/4 SAT`), Live `1,601`-Vector `81/81` Simulation Repeat & Expanded Yosys Self-Check (`pp_mac61_unit`, `pp_pmp_entry`, and `tt_um_physproof_guard` Finding)

> **Date:** 2026-12-31 · **Compute Pool:** `Colab U1` High-RAM CPU (`8× AMD EPYC 7B12`, `--colab-only --colab-slot u1`, `$0.00` GCP spend, `0.0284` estimated CU, `0.01 CU` measured `U1` drop, `0` GPU VMs, `0` orphan sessions post-teardown) · **Kernel Authority:** `0` (`physproof-forge` pure-stdlib `dependencies = []`, `AUTONOMOUS_FUZZ_DEFAULT_ENABLED = False`) · **Epistemic Tier:** `class_c_empirical_unverified_by_kernel` *(computed and simulated, not proved by the Lean kernel)* · **Certificate Status:** **NO CERTIFICATE ISSUED** (`10/11` unchanged-circuit Yosys self-check: `pp_mac61_unit` and `pp_pmp_entry` both PASS, while sequential `tt_um_physproof_guard` fails unchanged-circuit Yosys self-check because `async2sync;` is absent; fail-closed guard preserved intact and complete raw output archived).

---

## 1. Summary of Outcomes

In the 2026-12-28 re-measurement ([`2026-12-28_empirical_and_metal_remeasurement_receipt.md`](2026-12-28_empirical_and_metal_remeasurement_receipt.md), §4.2), running the `81`-mutant RTL sweep against the older hand-written `tb_physproof_soc.v` killed `77/81` (`95.06%`) in Icarus Verilog and missed four planted faults: `ctmul_drop_op_valid`, `c0_zeroize_drop_rs2_check`, `mac61_ge_p61_disabled`, and `pmpe_tor_disabled`. In addition, the 2026-12-28 baseline Yosys self-check covered only six modules and omitted both `pp_mac61_unit` and `pp_pmp_entry`, while `mac61_drop_k2_pad` hit the `45 s` Yosys timeout (`80/81`).

This follow-up closes each piece and records one new diagnostic catch honestly:

1. **Exact SAT Miter Search (`metal-smt`, `4/4 SAT`, `0 UNSAT`):** Every one of the four previously surviving faults was encoded as an unconstrained full-width bitvector miter (`outputs_gold != outputs_fault`) in the clean-room zero-dependency solver `physproof-system/metal/synth/metal-smt/tests/rtl_fault_miters.rs` (`0.70 s` total across all four miters plus self-equivalence checks). All four are **behaviorally non-equivalent (`SAT`)** — none is redundant or dead logic.
2. **Live Icarus Verilog Verification of All `4/4` SAT Witnesses:** Each unconstrained SAT witness was simulated directly against both unmodified and faulted `silicon/rtl/physproof_soc.v` in `Icarus Verilog 12.0` (`4/4` passed on golden RTL, matched the exact predicted faulted output on faulted RTL, and failed the golden witness testbench on faulted RTL).
3. **Full `81`-Mutant Repeat With the Newer `1,601` Lean-Generated Vectors (`81/81` Simulation Kills):** After disambiguating three mutant anchors against `physproof-system` `1629299` (where `pp_mac61_seq` and the updated `tt_um_physproof_guard` had been added), staging `silicon/rtl/tb_vectors.vh`, passing `-I` to `iverilog`, and raising the per-mutant Yosys cap from `45 s` to `120 s` (still fail-closed on timeout), the live repeat achieved:
   - **`1,000,000 / 1,000,000`** `metal-smt` differential `QF_ABV` queries (`0` soundness disagreements, `537,573/537,573` `stage0-lrat-check` slice and binary LEB128 replays, `6/6` forged-LRAT controls killed);
   - **`1,601 / 1,601`** unmodified baseline Lean-generated vectors passing (`+ 1` mid-flight restart check, `0` failures);
   - **`81 / 81` (`100.00%`, `0` survived, `0` build errors)** planted RTL faults **KILLED in Icarus Verilog simulation** — including all four previously missed faults (`ctmul_drop_op_valid`, `c0_zeroize_drop_rs2_check`, `mac61_ge_p61_disabled`, `pmpe_tor_disabled`) and all `77` others;
   - **`81 / 81` (`100.00%`)** flagged as unproven by `Yosys 0.33` `equiv_status -assert` (`mac61_drop_k2_pad` completed in `67.33 s`).
4. **Expanded Yosys Self-Check (`pp_mac61_unit` & `pp_pmp_entry` PASS; Sequential `tt_um_physproof_guard` False Positive Caught!):**
   - Adding unchanged-circuit miter self-checks (`gold` vs `gold` through `yosys_check_equiv_not_proven`) across all `11` mutated modules (`REQUIRED_YOSYS_SELF_CHECK_MODULES`) confirmed that **`pp_mac61_unit` (`221.46 ms`)**, **`pp_pmp_entry` (`130.97 ms`)**, and all `8` other combinational modules (`10/10` combinational modules) **PASS** (`proved_equiv = true`, `equiv_not_proven = false`).
   - Adding `pp_pmp_entry`, `pp_popcount8`, and `pp_landauer_counter` to the RTL (`proc; opt`) vs synthesized gate (`synth -top`) check confirmed **`9/9` PASS** (`pp_pmp_entry` in `1,482.20 ms`; `pp_mac61_unit` remains outside RTL-vs-synth Yosys equivalence per `SOC-007` because `synth -top` expands its 61×61 multiplier into `25,802` gate cells).
   - **Genuine bug exposed by the new fail-closed self-check:** On sequential `tt_um_physproof_guard` (`always @(posedge clk or posedge rst)` with asynchronous-reset `$adff` registers), the pre-existing `yosys_check_equiv_not_proven` pipeline (`equiv_struct; equiv_induct; equiv_simple -seq 2 -undef; equiv_status -assert`, without `async2sync;`) **failed even on the unchanged circuit** (`rc = 1`, `proved_equiv = false`, `equiv_not_proven = true`, `156.21 ms`). Therefore the Yosys unproven flags on the two `tt_um_physproof_guard` mutants (`tt_pmp_lock_bypass`, `tt_uio_vault_leak`) in the 2026-12-21, 2026-12-28, and present runs are uncalibrated by Yosys self-check (though both mutants are killed in simulation by the `1,601` vectors). `assemble_verified_receipt` refused to issue a certificate (`MetalFuzzGuardError: Yosys baseline synthesis/equivalence verification did not pass`), the guard was not weakened, and the complete raw measurement JSON is archived verbatim in [`2026-12-31_open5_metal_smt_rtl_1601_raw_output.json`](2026-12-31_open5_metal_smt_rtl_1601_raw_output.json).

---

## 2. Clean-Room `metal-smt` SAT Miters & Live Icarus Verilog Witness Checks (`4/4 SAT`)

All four miters were executed locally via `cargo test --release -p metal-smt --test rtl_fault_miters` (`0` external crates, `physproof-system` branch `gemini/r6-open-5`, commit `829cc03`) and cross-checked in live `Icarus Verilog 12.0` during the `U1` run (`sat_witness_verification`: `4/4` passed):

| # | Mutant ID | Module | `metal-smt` Verdict & Time | Unconstrained SAT Distinguishing Input | Golden Output | Faulted Output | Live `iverilog` Witness Check | Killed by `1,601`-Vector TB? |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :-: | :--- |
| 1 | `ctmul_drop_op_valid` | `pp_ct_mul_ctrl` | **SAT** (`0.18 ms`) | `rst_n=1, op_valid=0, op_is_mul=0, op_is_mac61=1, cycle_cnt=0` | `busy=0, stall=0, done=0, early=0, next=0` | `busy=1, stall=1, done=0, early=0, next=1` | **PASS** (`gold_ok`, `fault_diff_ok`, `caught`) | **KILLED** (`FAIL pp_ct_mul_ctrl: rstn=1 val=0 mul=0 mac=1 cyc=0`, `99.64 ms`) |
| 2 | `c0_zeroize_drop_rs2_check` | `pp_custom0_dec` | **SAT** (`0.13 ms`) | `insn=0x0050100B` (`rs2=5`), `priv_mode=3` | `is_pp_zeroize=0, zeroize_en=0, illegal_custom0=1` | `is_pp_zeroize=1, zeroize_en=1, illegal_custom0=0` | **PASS** (`gold_ok`, `fault_diff_ok`, `caught`) | **KILLED** (`FAIL pp_custom0_dec: insn=0013178b priv=0`, `104.49 ms`) |
| 3 | `mac61_ge_p61_disabled` | `pp_mac61_unit` | **SAT** (`227.7 ms`, full 61×61→128-bit multiplier, `39,968` vars / `119,164` clauses) | `k1=0x1B4E73EB3CF3FBE8`, `k2=0x021451E462876AF7`, `msg=0x1EBAAF12A923F9ED`, `expected_tag=0` | `tag_out=0`, `verify_ok=1` | `tag_out=0x1FFFFFFFFFFFFFFF` ($P_{61}$), `verify_ok=0` | **PASS** (`gold_ok`, `fault_diff_ok`, `caught`) | **KILLED** (`FAIL pp_mac61_unit: k1=0 k2=1fffffffffffffff msg=0 got tag=1fffffffffffffff ok=0 exp=0/1`, `106.68 ms`) |
| 4 | `pmpe_tor_disabled` | `pp_pmp_entry` | **SAT** (`1.76 ms`) | `cfg=0x08` (TOR), `prev_addr=0x0C65A646CB7BC94F`, `cur_addr=0x36ADEF4FFDDD77E6`, `pa=0x714D57953DDF6534` | `matched=1` | `matched=0` | **PASS** (`gold_ok`, `fault_diff_ok`, `caught`) | **KILLED** (`FAIL pp_pmp_entry: cfg=08 prev=20000400 cur=20000800 pa=80001000 got=0 exp=1`, `99.06 ms`) |

*Note on `mac61_ge_p61_disabled`:* Exact integer arithmetic confirms `(0x1B4E73EB3CF3FBE8 * 0x1EBAAF12A923F9ED + 0x021451E462876AF7) mod (2^61 - 1) == 0` with nonzero `k1` and `msg`, so `s2 == 2^61 - 1` requires the canonical reduction `s2 >= P61 ? s2 - P61 : s2` to produce `tag_out = 0`. Because all `4/4` faults are genuine behavioral divergences (`SAT`) and all `81/81` mutants are already caught by the `1,601` Lean-generated vectors (`TbVectors.lean`), `TbVectors.lean` was kept at its pinned `1,601` vectors (`totalVectorCount_eq : totalVectorCount = 1601`) and `silicon/rtl/` was left unmodified (preserving the SKY130 sign-off boundary).

---

## 3. Live `U1` Repeat Measurement (`1,000,000`-Query `metal-smt` & `81`-Mutant `1,601`-Vector RTL Sweep)

Executed via [`campaigns/metal_smt_silicon_fuzz.py`](../../campaigns/metal_smt_silicon_fuzz.py) (`--colab-only --colab-slot u1 --session-name exp-open5-rtl-u1 --queries 1000000 --no-stream --execute`) on `8`-vCPU `AMD EPYC 7B12` (`rustc 1.101.0 (4fe83d837 2026-12-22)`, `Icarus Verilog 12.0 (stable)`, `Yosys 0.33 (git sha1 2584903a060)`).

### 3.1 Read-Only Source Provenance & Compute Accounting

| Field | Measured Value |
| :--- | :--- |
| **`physproof_soc.v` SHA-256** | `dee14c75d1b53356665bebad9905832cbbea4ce63b1ffe2c767e19926e41b958` |
| **`tb_physproof_soc.v` SHA-256** | `b2f71f314473998b612e64906967785ecf5e541a5a105f7539c89fe797ef2b58` |
| **`tb_vectors.vh` SHA-256 (`1,601` vectors)** | `13210dedb637dfd3003e68128e411c8a388d8e61c5767bb3b0e40af15d6d9115` |
| **Platform & Pool** | `colab_u1_cpu_highram` (`U1`, `cpu-highram`, `8` vCPU, `$0.00` GCP spend, `0` GPU VMs) |
| **Wall Time & Units** | `393.11 s` total (`176.915 s` `metal-smt` + `154.452 s` RTL/Yosys); `0.0284` est. CU; **`0.01 CU`** measured `U1` balance drop |
| **Post-Teardown Check** | `sessions` verified empty (`0` active sessions) across `u1`, `u2`, and `u3` |

### 3.2 `metal-smt` + `#![no_std]` `stage0-lrat-check` Differential Verification (`0` Disagreements)

- **Queries:** **`1,000,000 / 1,000,000`** (`seed = 0x5eedcafe20261221`, `8` threads, `176.915 s`, `5,652.4 queries/sec`): `462,427` `SAT` (`0` model failures) + `537,573` `UNSAT` (`537,573/537,573` slice-verified AND `537,573/537,573` binary LEB128 verified via `stage0-lrat-check`, `0` LRAT failures, `0` soundness disagreements).
- **Proof Volume:** `56,429,308` LRAT steps (`max = 3,143`), `4,463,518` clause deletions, `3,192,191,270 B` (`3.19 GB`) verified binary LRAT wire bytes, `1,225,126` CEGAR rounds (`225,126` array lemmas).
- **Forged-LRAT Negative Controls:** **`6 / 6` killed** on both slice and binary verifiers.

### 3.3 `81`-Mutant RTL Kill Matrix (`1,601` Lean-Generated Vectors)

- **Unmodified Baseline TB:** `PASS` in `120.94 ms` (`RTL_TB_OK: All 1601 Lean-generated PhysProof-SoC Verilog vectors (+ 1 mid-flight restart check) passed across 15 modules!`, `0` failures).
- **Per-Mutant Timing:** mean `1,838.72 ms`, p95 `6,187.67 ms`, max `67,517.20 ms` (`mac61_drop_k2_pad`, which timed out at `45.05 s` on 2026-12-28 and now finishes cleanly inside the `120 s` cap while also being killed by TB in `108.45 ms`).

| Subsystem | Tested | `1,601`-Vector TB Killed | TB Survived | Flagged by Yosys `0.33` | Unchanged-Circuit Yosys Self-Check |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `vault_gate` (`pp_vault_gate`) | 13 | **13** | 0 | 13 | **PASS** (`90.06 ms`) |
| `pmp_lock` (`pp_pmp_lock_byte`) | 6 | **6** | 0 | 6 | **PASS** (`67.36 ms`) |
| `ct_mul_ctrl` (`pp_ct_mul_ctrl`) | 16 | **16** | 0 | 16 | **PASS** (`72.54 ms`) |
| `custom0_dec` (`pp_custom0_dec`) | 10 | **10** | 0 | 10 | **PASS** (`86.30 ms`) |
| `mac61_alu` (`pp_mac61_unit`) | 11 | **11** | 0 | 11 | **PASS** (`221.46 ms`) |
| `landauer_csr` (`pp_popcount8`, `pp_landauer_counter`) | 7 | **7** | 0 | 7 | **PASS** (`71.93 ms`, `143.06 ms`) |
| `pmp_firewall` (`pp_pmp_entry`, `pp_pmp_firewall`, `pp_pmp_firewall8`) | 16 | **16** | 0 | 16 | **PASS** (`130.97 ms`, `98.88 ms`, `138.32 ms`) |
| `tt_wrapper` (`tt_um_physproof_guard`) | 2 | **2** | 0 | 2* | **FAIL** (`156.21 ms`, missing `async2sync;`) |
| **Total** | **81** | **81 (`100.00%`)** | **0** | **81 (`100.00%`)*** | **`10 / 11` PASS → NO CERTIFICATE ISSUED** |

*\*Note on `tt_um_physproof_guard` (`2/81` mutants):* Because unchanged `tt_um_physproof_guard` failed the Yosys self-check (`equiv_not_proven = true`, `proved_equiv = false`), Yosys's `2/2` flags on `tt_pmp_lock_bypass` and `tt_uio_vault_leak` are **not** evidence of a difference; both faults are however **killed in Icarus Verilog simulation** (`FAIL tt_um_physproof_guard: ui=00 uio=c0 ena=1 gave uo=07 ... exp uo=0f` and `gave uio_out=ff ... exp uio_out=00`). For all `79/79` mutants across the `10` combinational modules (including `pp_mac61_unit` and `pp_pmp_entry`), Yosys passes the unchanged circuit (`10/10` self-check PASS) and flags every mutant as unproven (`79/79`), while Icarus Verilog simulation kills `79/79`.

### 3.4 Complete Yosys `0.33` Baseline Self-Check & Synthesis Table

| Module | `synth -top` Cells | `synth -top` Time | Unchanged RTL-vs-RTL Self-Check (`gold` vs `gold`) | RTL `proc; opt` vs `synth -top` Gate Self-Check |
| :--- | ---: | ---: | :--- | :--- |
| `pp_vault_gate` | `210` | `342.28 ms` | **PASS** (`90.06 ms`) | **PASS** (`530.14 ms`) |
| `pp_pmp_lock_byte` | `8` | `102.24 ms` | **PASS** (`67.36 ms`) | **PASS** (`146.03 ms`) |
| `pp_custom0_dec` | `29` | `101.32 ms` | **PASS** (`86.30 ms`) | **PASS** (`154.49 ms`) |
| `pp_ct_mul_ctrl` | `9` | `120.44 ms` | **PASS** (`72.54 ms`) | **PASS** (`176.67 ms`) |
| `pp_popcount8` | `27` | `113.90 ms` | **PASS** (`71.93 ms`) | **PASS** (`165.68 ms`) |
| `pp_landauer_counter` | `835` | `278.42 ms` | **PASS** (`143.06 ms`) | **PASS** (`57,436.33 ms`) |
| `pp_pmp_entry` *(added)* | `1,051` | `524.89 ms` | **PASS** (`130.97 ms`) | **PASS** (`1,482.20 ms`) |
| `pp_pmp_firewall` | `4,277` | `649.71 ms` | **PASS** (`98.88 ms`) | **PASS** (`417.06 ms`) |
| `pp_pmp_firewall8` | `8,729` | `732.48 ms` | **PASS** (`138.32 ms`) | **PASS** (`4,312.70 ms`) |
| `pp_mac61_unit` *(added)* | `25,802` | `9,153.46 ms` | **PASS** (`221.46 ms`) | *Excluded (61×61 `$mul` vs gate netlist, per `SOC-007`)* |
| `pp_mac61_seq` | `8,014` | `2,936.36 ms` | *Not in 81-mutant catalog* | *Excluded (sequential Horner multiplier, per `SOC-007`)* |
| `tt_um_physproof_guard` *(added)* | `8,301` | `3,501.29 ms` | **FAIL** (`156.21 ms`, `rc=1`, missing `async2sync;`) | *Excluded (sequential wrapper; checked via SKY130 LEC)* |

---

## 4. Epistemic Boundary, Open Limit & Reproducible Verification

- **First Unjustified Step (`Class C` Boundary):** Off-kernel randomized `QF_ABV` differential fuzzing (`1,000,000` finite queries), `metal-smt` bitvector modeling of the Verilog modules, Icarus Verilog simulation over `1,601` finite vectors, and Yosys `0.33` equivalence checks are **computed and simulated, not proved by the Lean kernel** (`kernel_authority == 0`). Formal proofs over the underlying RTL IR ASTs remain strictly inside `physproof-system/silicon/PhysProofSoC/`.
- **Open Limit Exposed by This Run:** `yosys_check_equiv_not_proven` in `campaigns/metal_smt_silicon_fuzz.py` runs `equiv_struct; equiv_induct; equiv_simple -seq 2 -undef` on `tt_um_physproof_guard` without `async2sync;`, causing Yosys `0.33` to leave the unchanged sequential wrapper unproven (`10/11` self-check, no certificate issued). A future repeat should add `async2sync;` before `equiv_struct` (matching `physproof-system/silicon/scripts/sky130_netlist_lec.py`) and re-verify `11/11` unchanged-circuit self-check without loosening `REQUIRED_YOSYS_SELF_CHECK_MODULES`.
- **Reproducible Local Verification Commands:**
  ```bash
  # In physproof-system:
  (cd metal && cargo test --release -p metal-smt --test rtl_fault_miters -- --nocapture)
  python3 silicon/scripts/verify_sat_fault_witnesses.py
  python3 scripts/check.py --quick

  # In physproof-forge:
  python3 -m unittest tests/test_metal_smt_silicon_fuzz.py tests/test_burst_f05_silicon_fuzz_result.py -v
  python3 -m campaigns.metal_smt_silicon_fuzz --colab-only --colab-slot u1 --system-repo ../physproof-system
  python3 -m guards.guard_mutation --repo . --workers 4
  python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
  ```
