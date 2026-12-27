# Metal-SMT `2,000,000`-Query Differential `QF_ABV` + `stage0-lrat-check` & `PhysProof-SoC` `81`-Mutant RTL Fault-Injection Receipt

> **Date:** 2026-12-21 · **Compute Pool:** Ephemeral GCP `U3` Spot (`c2d-highcpu-32`, `32× AMD EPYC 7B13`, `us-central1-a`, `--provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=3600s`) · **Kernel Authority:** `0` (`physproof-forge` pure-stdlib `dependencies = []`, `AUTONOMOUS_FUZZ_DEFAULT_ENABLED = False`) · **Epistemic Tier:** `class_c_empirical_unverified_by_kernel` · **Orphan VMs Post-Teardown:** `0`

---

## 1. Ephemeral Cloud Hardware, Cost & Zero-Orphan Teardown Accounting

All workloads executed via [`campaigns/metal_smt_silicon_fuzz.py`](../../campaigns/metal_smt_silicon_fuzz.py) against a clean read-only snapshot tarball (`67,240 B`, SHA-256 `4ccab81b07c61264cfed0a5e3607e8adc39a7e775f87236634d9aa83a369d7cc`) of `physproof-system/metal` (`metal-smt` + `#![no_std]` `stage0-lrat-check`) and `physproof-system/silicon/rtl` (`physproof_soc.v` + `tb_physproof_soc.v`) with zero mutations to upstream repositories.

| Field | Verified Value |
| :--- | :--- |
| **Platform & Pool** | Ephemeral GCP Spot (`compute_pool = "U3"`, allowlisted config only; `default`/`primary` blocked) |
| **Allocated SKU & Zone** | `c2d-highcpu-32` (`32` vCPUs, `AMD EPYC 7B13`, `us-central1-a`) |
| **Hard Auto-Delete Lease** | `--provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=3600s` |
| **Toolchains** | `rustc 1.100.1 (20ddd0171 2026-11-25)` · `Icarus Verilog 12.0 (stable)` · `Yosys 0.33 (git sha1 2584903a060)` |
| **Total Wall Time** | **`271.92 s`** (`74.764 s` `metal-smt` 2M fuzz + `54.935 s` 81-mutant RTL/Yosys sweep + provisioning/teardown) |
| **Estimated U3 Credit Spend** | **`~$0.0272`** in free U3 credits (**`$0.00` net cash**, strictly inside `<= $1.50` budget & `$1.00` hard cap) |
| **Post-Teardown Verification** | `delete_command_ok = true`, `running_vms_post_teardown = 0`, `verified_zero_orphan_vms = true` (all sibling Colab U3 sessions untouched) |

### Read-Only Source Provenance & Split `PPLE v1` Index

| Artifact | SHA-256 Digest |
| :--- | :--- |
| `stage0-lrat-check` source tree | `33a9435cfde468fdddffd9394875114693d96704aaff2d2ac3d24c7d693696b2` |
| `metal-smt` source tree | `4bc0583fecfc22ec4c9ff80530d45425a28a1405933ad307194189c18bd50e86` |
| `physproof_soc.v` (422 LoC) | `f3b9bae914546fbb4e341e5d78b98a8f48e7c6137a1f1e0b4edeb00fad7478f6` |
| `tb_physproof_soc.v` (353 LoC) | `a44100fdf8036baaea48abf17ad695855ff9014de98ffe16c8d513371c428a52` |
| Split `PPLE v1` `engine.bin` (`453 B`, validated) | `9802b5836b5b2c6b3f434817f66b5d442097b6dc19f2ec3ccb6474941f21e118` |
| Split `PPLE v1` hash-chain tip | `145512c3644e8b5ad1130156bbeb1fc05bbd585663525bfcfec3d4a9435fc7c1` |

---

## 2. Campaign 1 — `metal-smt` `2,000,000`-Query Differential `QF_ABV` + `stage0-lrat-check` Replay

Executed in `--release` across all `32` threads (`seed = 0x5eedcafe20261221`). Every `SAT` model was independently evaluated against exact pure-Rust bitvector/array reference semantics (`0` failures), and **100% of `UNSAT` certificates** were independently verified by **both** `stage0-lrat-check` APIs (`verify_lrat_with_scratch` slice verifier AND `verify_lrat_binary_with_scratch` LEB128 wire verifier).

- **Aggregate Throughput:** **`2,000,000` queries in `74.764 s` (`26,750.8 queries/sec`)**
- **Soundness Disagreements:** **`0 / 2,000,000`** (`sat_model_failures = 0`, `lrat_failures = 0`)
- **Independent `stage0-lrat-check` UNSAT Replays:** **`1,074,169 / 1,074,169` (`100.00%`)** slice AND **`1,074,169 / 1,074,169` (`100.00%`)** binary LEB128 wire (`6,434,203,077 B` / **`6.43 GB`** total verified binary LRAT proofs, **`113,859,795`** total LRAT steps, **`9,194,480`** LRAT clause deletions, max **`3,143`** steps in a single proof)
- **Lazy Array Theory CEGAR Activity:** **`2,450,073`** CEGAR rounds, **`450,073`** ROW/Ackermann array lemmas instantiated

### 2.1 Per-Family Differential Breakdown

| Differential Query Family | Queries | `SAT` | `UNSAT` | Disagreements | `stage0-lrat-check` (Slice & Bin) | Total LRAT Steps | Max Steps | LRAT Deletes | Binary LRAT Wire | CEGAR Lemmas |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`bv_arith_shift_rotate`** (`8/16/32/64`-bit ALU, carry/borrow, shifts, `rotl`/`rotr`, `sext`/`zext`, signed/unsigned cmp) | `500,000` | `166,846` | `333,154` | **`0`** | **`333,154 / 333,154`** | `69,520,538` | `3,143` | `9,194,480` | `3.26 GB` | `0` |
| **`pqc_montgomery_barrett`** (ML-KEM Kyber `q=3329` Mont/Barrett/sparse, ML-DSA Dilithium `q=8380417` Mont + `12`-bit NTT, `P61=2^61-1` fold, `4`-bit Wallace exhaustive) | `400,000` | `186,849` | `213,151` | **`0`** | **`213,151 / 213,151`** | `40,646,102` | `1,006` | `0` | `2.77 GB` | `0` |
| **`cap_disjoint_arrays`** (`8/16/32/64`-bit McCarthy ROW, 2-store shadowing, 64-bit Stage-0/Arena/DMA non-interference, Ackermann) | `400,000` | `150,262` | `249,738` | **`0`** | **`249,738 / 249,738`** | `3,173,426` | `128` | `0` | `211.7 MB` | `450,073` |
| **`hw_cap_bounds_64`** (64-bit aperture + Stage-0 non-overlap & RISC-V PMP NAPOT equivalence) | `300,000` | `150,006` | `149,994` | **`0`** | **`149,994 / 149,994`** | `367,013` | `12` | `0` | `190.8 MB` | `0` |
| **`random_qf_abv_dags`** (depth-4..6 adversarial random `QF_ABV` DAGs vs. 256-state exact exhaustive oracle) | `400,000` | `271,868` | `128,132` | **`0`** | **`128,132 / 128,132`** | `152,716` | `144` | `0` | `1.88 MB` | `0` |
| **Total** | **`2,000,000`** | **`925,831`** | **`1,074,169`** | **`0`** | **`1,074,169 / 1,074,169` (`100%`)** | **`113,859,795`** | **`3,143`** | **`9,194,480`** | **`6.43 GB`** | **`450,073`** |

### 2.2 Forged-LRAT Proof-Tampering Negative Controls (`6 / 6` Rejected)

All `6` tamper attacks were applied to a live multi-step `UNSAT` `LratCertificate` emitted by `metal-smt` (5-bit multiplier distributivity `a*(b+c) == a*b + a*c`) and checked against both `stage0-lrat-check` verifiers:

| # | Forged-LRAT Mutant | Slice `stage0-lrat-check` Rejection | Binary LEB128 `stage0-lrat-check` Rejection | Status |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `truncated_proof` | `Err(MissingEmptyClause)` | `Err(MalformedBinary { offset: 3482130 })` | **KILLED** |
| 2 | `bogus_hint_id` (`hint_id = 999999`) | `Err(InvalidHintClause { step_id: 956, hint_id: 999999 })` | `Err(InvalidHintClause { step_id: 956, hint_id: 999999 })` | **KILLED** |
| 3 | `flipped_literal` | `Err(HintSatisfied { step_id: 956, hint_id: 619 })` | `Err(HintSatisfied { step_id: 956, hint_id: 619 })` | **KILLED** |
| 4 | `missing_empty_clause` | `Err(MissingEmptyClause)` | `Err(MissingEmptyClause)` | **KILLED** |
| 5 | `deleted_hint_reuse` | `Err(InvalidHintClause { step_id: 956, hint_id: 619 })` | `Err(InvalidHintClause { step_id: 956, hint_id: 619 })` | **KILLED** |
| 6 | `non_monotonic_clause_id` (`id = 1`) | `Err(InvalidClauseId { id: 1 })` | `Err(InvalidClauseId { id: 1 })` | **KILLED** |

---

## 3. Campaign 2 — `physproof_soc.v` Systematic `81`-Mutant RTL Fault Injection & Yosys Formal Equivalence (`physproof-system#5`)

- **Unmodified Baseline Verification:**
  - `iverilog -g2005` + `vvp` against unmodified `tb_physproof_soc.v`: **`PASS`** in `33.22 ms` (`RTL_TB_OK: All 9 PhysProof-SoC Verilog hardware gates passed!`, `0` failures).
  - `Yosys 0.33` synthesis (`synth -top <mod>`) across all `11` RTL modules + compositional `equiv_make` self-equivalence: **`PASS`**.
- **Fault-Injection Aggregate (`32` parallel workers, `54.935 s` total wall time, `861.43 ms` mean / `2,206.36 ms` p95 per mutant including Yosys formal miter):**
  - **Mutants Tested:** `81` (`0` compile/build errors)
  - **`tb_physproof_soc.v` Simulation Kill Rate:** **`73 / 81` (`90.12%`)** (`8` genuine surviving mutants!)
  - **Yosys `equiv_simple -undef; equiv_status -assert` Equivalence Check:** **`81 / 81` (`100.00%`)** not proven equivalent (`0` timeouts; max `35.63 s` on `mac61_drop_k2_pad`) — Yosys found no mutant equivalent. This is not a proof that they differ: Yosys can also fail on equivalent logic that it cannot solve.

### 3.1 RTL Fault-Injection Kill Matrix by Subsystem

| Subsystem | Verilog Module(s) | Tested | `tb_physproof_soc.v` Killed | Survived | TB Kill Rate | Not Proven Equivalent by Yosys |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`pmp_lock`** | `pp_pmp_lock_byte` | `6` | `6` | `0` | **`100.00%`** | `6 / 6` |
| **`ct_mul_ctrl`** | `pp_ct_mul_ctrl` | `16` | `15` | `1` | **`93.75%`** | `16 / 16` |
| **`pmp_firewall`** | `pp_pmp_entry`, `pp_pmp_firewall`, `pp_pmp_firewall8` | `16` | `15` | `1` | **`93.75%`** | `16 / 16` |
| **`vault_gate`** | `pp_vault_gate` | `13` | `12` | `1` | **`92.31%`** | `13 / 13` |
| **`mac61_alu`** | `pp_mac61_unit` | `11` | `10` | `1` | **`90.91%`** | `11 / 11` |
| **`custom0_dec`** | `pp_custom0_dec` | `10` | `9` | `1` | **`90.00%`** | `10 / 10` |
| **`landauer_csr`** | `pp_popcount8`, `pp_landauer_counter` | `7` | `6` | `1` | **`85.71%`** | `7 / 7` |
| **`tt_wrapper`** | `tt_um_physproof_guard` | `2` | `0` | `2` | **`0.00%`** | `2 / 2` |
| **Total** | **All `11` modules** | **`81`** | **`73`** | **`8`** | **`90.12%`** | **`81 / 81` (`100%`)** |

### 3.2 Yosys `0.33` Synthesized Gate-Level Cell Counts (Unmodified Golden RTL)

| Module | Synthesized Cells | Wires | Synth Time |
| :--- | ---: | ---: | ---: |
| `pp_pmp_lock_byte` | `8` | `4` | `87.7 ms` |
| `pp_ct_mul_ctrl` | `9` | `16` | `99.4 ms` |
| `pp_popcount8` | `27` | `25` | `87.0 ms` |
| `pp_custom0_dec` | `29` | `37` | `81.1 ms` |
| `pp_vault_gate` | `210` | `153` | `278.3 ms` |
| `pp_landauer_counter` | `834` | `682` | `220.4 ms` |
| `pp_pmp_entry` | `1,051` | `1,057` | `417.2 ms` |
| `pp_pmp_firewall` | `4,277` | `4,318` | `510.0 ms` |
| `pp_pmp_firewall8` | `8,729` | `8,806` | `530.5 ms` |
| `tt_um_physproof_guard` | `25,258` | `25,094` | `5,936.2 ms` |
| `pp_mac61_unit` | `25,949` | `25,898` | `6,112.4 ms` |

### 3.3 Real Discoveries — All `8` Surviving `tb_physproof_soc.v` Mutants (Actionable `physproof-system#5` Coverage Gaps)

`Yosys` (`equiv_status -assert`) could not prove any survivor below equivalent to golden `physproof_soc.v`, which is no proof of a difference. They point to **concrete, fixable blind spots** in `tb_physproof_soc.v` (while the Lean 4 `PhysProofSoC.RtlIr` theorems still protect the emitted RTL at proof time):

| # | Mutant ID | Module & Line | Security Class | Exact Coverage Gap in `tb_physproof_soc.v` | Recommended Regression Vector for `physproof-system#5` |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `tt_pmp_lock_bypass` | `tt_um_physproof_guard` L412 | `pmp_lock_bypass` | Despite header comment `#8`, **`tt_um_physproof_guard` is never instantiated anywhere in `tb_physproof_soc.v`**! | Instantiate `tt_um_physproof_guard`, drive `clk`/`rst_n`/`ena`, lock `pmp_cfg_reg` via `uio_in[7:6]=2'b11, ui_in=8'h9D`, attempt overwrite with `8'h00`, assert `uo_out[3] === 1'b1`. |
| 2 | `tt_uio_vault_leak` | `tt_um_physproof_guard` L420 | `secret_bus_leak` | Same root cause: `tt_um_physproof_guard` is uninstantiated in `tb_physproof_soc.v`. | Assert `uio_out === 8'h00` in U-mode (`uio_in[1:0]=2'd0`) and `uio_out === 8'hEF` in M-mode (`uio_in[1:0]=2'd3, uio_in[7]=1'b1, uio_in[5:2]=4'h1`). |
| 3 | `vg_ce_drop_pmp_allow` | `pp_vault_gate` L30 | `pmp_isolation_bypass` | Tests 1–2 hold `pmp_allow = 1'b1` constantly and never test `priv_mode=3, in_vault=1, pmp_allow=0`. | Add Test 2b: `priv_mode=2'd3, pmp_allow=1'b0` -> assert `vault_ce === 1'b0 && vault_we === 1'b0 && vault_rdata_bus === 64'd0`. |
| 4 | `ctmul_drop_op_valid` | `pp_ct_mul_ctrl` L145 | `ct_mul_functional_fault` | Test 9 holds `ct_op_valid = 1'b1` throughout and never tests pipeline bubble `op_valid = 1'b0` while `rst_n = 1, op_is_mul = 1`. | Add Test 9g: `ct_rst_n=1'b1, ct_op_valid=1'b0, ct_op_is_mul=1'b1` -> assert `ct_mul_busy === 1'b0 && ct_mul_stall === 1'b0`. |
| 5 | `c0_zeroize_drop_rs2_check` | `pp_custom0_dec` L117 | `isa_decode_fault` | Test 8 checks malformed `funct3=7` (`0x0003_778B`) but never checks `funct3=1, funct7=0` with non-zero `rs2` (`0x0013_178B`). | Add Test 8f: `priv_mode=2'd3, c0_insn=32'h0013_178B` (`rs2=1`) -> assert `c0_zeroize_en === 1'b0 && c0_illegal === 1'b1`. |
| 6 | `mac61_ge_p61_disabled` | `pp_mac61_unit` L86 | `crypto_alu_corruption` | Test 4c sets `msg = P61` (producing `s2 == P61`, which requires canonical reduction to `0`) but only asserts `verify_ok === 1'b0` without checking `tag_out === 64'd0`. | Add Test 4d: `k1=64'd1, k2=64'd0, msg=64'h1FFF_FFFF_FFFF_FFFF, exp_tag=64'd0` -> assert `tag_out === 64'd0 && verify_ok === 1'b1`. |
| 7 | `land_es3_drop_high_bytes` | `pp_landauer_counter` L206 | `csr_telemetry_fault` | Test 5a only zeroes `0x0000_0000_0000_05A5` (bytes 0–1), leaving upper popcount trees `u_e2..u_e7` unexercised for non-zero erasures. | Add Test 5c: `old_val=64'hFFFF_0000_0000_0000, new_val=64'd0` -> assert `erasure_delta === 7'd16 && toggle_delta === 7'd16`. |
| 8 | `pmpe_tor_disabled` | `pp_pmp_entry` L240 | `pmp_mode_fault` | Tests 6–7 only exercise `amode = 2'b11` (NAPOT) and `2'b00` (OFF); TOR (`2'b01`) and NA4 (`2'b10`) address matchers have `0%` testbench coverage. | Instantiate a direct `pp_pmp_entry` test vector covering TOR (`cfg=8'h08`, boundary `prev<<2 <= pa < cur<<2`) and NA4 (`cfg=8'h10`). |

---

## 4. Epistemic Boundary & Local Verification

- **First Unjustified Step (`Class C` Boundary):** Off-kernel randomized differential `QF_ABV` fuzzing (finite 2M-query sample) and single-expression RTL fault injection via Icarus Verilog / Yosys equivalence miter; formal soundness guarantees derive strictly from Lean `v4.37.0` kernel proofs (`PhysProofSoC.RtlIr`, `PhysProofSoC.RefinementProof`, `PhysProofSoC.RtlConstTime`) and `#![no_std]` `stage0-lrat-check`.
- **Reproducible Pure-Stdlib Verification:**
  ```bash
  python3 -m unittest tests/test_metal_smt_silicon_fuzz.py -v
  python3 -m campaigns.metal_smt_silicon_fuzz --system-repo ../physproof-system
  ```
