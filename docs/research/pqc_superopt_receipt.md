# Post-Quantum & Modern Constant-Time Cryptographic Superoptimizer — Empirical & Kernel Verification Receipt

- **Date (UTC):** `2026-12-21`
- **Campaign Schema:** `physproof-pqc-superopt-receipt/v1`
- **Epistemic Partition:**
  - **Class C (Off-Kernel Synthesis & Empirical Checking, `kernel_authority = 0`):** `campaigns/pqc_superopt_swarm.py` (`140,000,000` NVIDIA L4 GPU bitvector evaluations + `21/21` Z3 `5.5.0` `QF_BV` `unsat` obligations + Metamath Zero `mm0-c` v1 arithmetic co-anchor + `PPLE v1` binary index).
  - **Class A (Pure Kernel-Verified Formal Certificates):** `physproof-system/os/PhysProofOS/SuperoptPQC.lean` (`3,493` lines), independently built and checked on **stock `leanprover/lean4:v4.37.0` Release** with **`0` `sorry`**, **`0` `bv_decide`**, **`0` `native_decide`**, **`0` `axiom`**, and all 9 `#print axioms` checks strictly `⊆ {propext, Classical.choice, Quot.sound}`.
- **Compute Pool:** `compute_pool = "U2"` (NVIDIA L4 `22.03 GiB` VRAM, PyTorch `2.14.1+cu130`, `~0.45 CU` consumed; session `exp-pqc-superopt-u2` terminated cleanly post-verification with zero sibling-session impact).

---

## 1. Executive Summary

We synthesized, statically constant-time-verified, GPU-tested, SMT-confirmed, and pure-Lean-kernel-proved a 7-primitive Post-Quantum & Modern Constant-Time Cryptographic Superoptimizer spanning **NIST FIPS 203 (`ML-KEM` / Kyber)**, **RFC 7748 (`X25519` over $\mathbb{F}_{2^{255}-19}$)**, and **NIST FIPS 202 (`Keccak-f[1600]` / SHA-3 / SHAKE)** across **`RV64IM`**, **`AArch64`**, and **`x86_64`** (`21` superoptimized kernels vs. `21` baselines):

| Verification Layer | Scope | Verdict | Key Metric |
| :--- | :--- | :--- | :--- |
| **Static CT Taint & ABI Verifier** (`verify_pqc_constant_time`) | 21 superopt + 21 baseline kernels | **42/42 PASS** | `0` branches, `0` memory ops, `0` `DIV`/`REM`, `0` secret shifts, `0` callee-saved clobbers |
| **Colab `U2` GPU Bitvector Campaign** (NVIDIA L4) | `20,000,000 × 7` primitives | **140,000,000 / 140,000,000 PASS** (`0` mismatches) | **`0.7047 s`** total (**`198.67 M evals/s`** agg, **`827.57 M evals/s`** peak) |
| **Independent SMT (`Z3 5.5.0`, `QF_BV`)** | All 7 primitives × 3 ISAs | **21/21 `unsat`** | **`1.884 s`** total (`1.15 ms` – `390.12 ms` per obligation) |
| **Stock `Lean v4.37.0` Pure Kernel (`SuperoptPQC.lean`)** | 7 universal locked-PMP `LeafFuncSysCtEquiv` + `SysFramePreserved` + 5/5 mutant rejections | **BUILD PASS (`rc=0`)** | **`60.649 s`** clean cold build; **9/9 `#print axioms` = `[propext, Classical.choice, Quot.sound]`** |
| **Adversarial PQC Mutant Suite** | 5 constructive PQC bugs (wrong `QINV`, secret `blt`, fold `19→17`, secret `beq`, secret `ld`) | **5/5 KILLED** (Python + Lean kernel) | `0` survived in both off-kernel guards and kernel counterexample theorems |
| **Metamath Zero `mm0-c` v1 Co-Anchor** | 5 PQC arithmetic range invariants | **5/5 VALID (`MM0B` magic OK)** | `3,810 B` `.mm0` / `29,921 B` `.mmb` |
| **`PPLE v1` Proof-Carrying Ledger Index** | 21 episodes, 21 cells | **VALIDATED (`ok=true`)** | `4,303 B` binary index, zero-PII verified |
| **Hermetic Stdlib Unit Tests** (`tests/test_pqc_superopt_swarm.py`) | 14 unit tests (FIPS 203 / RFC 7748 / FIPS 202 / CT / RV64IM parity / mutants / SMT / MM0 / PPLE) | **14/14 PASS** | `~0.12 s`, `0` third-party dependencies (`pyproject.toml` `dependencies = []`) |

---

## 2. Cross-ISA Compression & Register-Pressure Table (`RV64IM` · `AArch64` · `x86_64`)

All instruction counts for `RV64IM` include the terminating `ret` (`0x00008067`) machine word; every `RV64IM` kernel is assembled into exact 32-bit machine words verified bit-for-bit against `Stage3Isa.decodeStage3` and `SuperoptPQC.lean`. All `AArch64` immediates are ARMv8-A 12-bit shifted-immediate encodable (enforced fail-closed in `verify_pqc_constant_time`); `x86_64` counts reflect 3-operand BMI1/BMI2/APX-NDD register-IR schedules (`SuperoptPQC.lean` proves the concrete `RV64IM` machine-word target).

| PQC Primitive (Standard) | `RV64IM` Insns (Δ%) | `RV64IM` Regs | `AArch64` Insns (Δ%) | `AArch64` Regs | `x86_64` Insns (Δ%) | `x86_64` Regs | Key Superoptimization Discovery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `mlkem_montgomery_reduce` (FIPS 203, $q=3329$, $\text{QINV}=3327$) | `14 → 10` (**-28.57%**) | `6 → 3` | `11 → 6` (**-45.45%**) | `6 → 3` | `11 → 5` (**-54.55%**) | `6 → 2` | Shares single `lui a1, 1` (`4096`) to materialize both `3327` (`-769`) & `3329` (`-767`); drops redundant post-shift `sext16` (proved `∈ [-3328, 3328]`); fuses `sxth`+`madd` (`AArch64`) & immediate `imul` (`x86_64`). |
| `mlkem_barrett_reduce` (FIPS 203, $v=20159$, $2^{25}$ round) | `15 → 11` (**-26.67%**) | `6 → 3` | `12 → 7` (**-41.67%**) | `6 → 3` | `10 → 5` (**-50.00%**) | `6 → 2` | Materializes $2^{25}$ in 1 insn (`lui a2, 0x2000` on `RV64IM`) or ARMv8-A `movz x2, #0x200, lsl #16` + `add` (`AArch64`); drops redundant `sext16` (proved `∈ [-1664, 1664]`); fuses `msub` (`AArch64`) & immediate `imul` (`x86_64`). |
| `mlkem_ntt_butterfly` (FIPS 203 Cooley–Tukey) | `18 → 13` (**-27.78%**) | `7 → 4` | `13 → 9` (**-30.77%**) | `7 → 4` | `13 → 8` (**-38.46%**) | `7 → 4` | In-place butterfly writes `a1 = u - t` before `a0 = u + t` with zero final `mov` copies and shared `lui` constant hoisting. |
| `x25519_cswap_limb` (RFC 7748 §5) | `10 → 6` (**-40.00%**) | `8 → 4` | `9 → 5` (**-44.44%**) | `8 → 4` | `9 → 5` (**-44.44%**) | `8 → 4` | Replaces 2-mask `AND`/`OR` mux with minimal 3-`XOR` branchless delta-mask (`d = (a ^ b) & (-swap); a ^= d; b ^= d`). |
| `x25519_carry_fold_25519` (RFC 7748 $\mathbb{F}_{2^{255}-19}$ 5×51-bit) | `68 → 55` (**-19.12%**) | `15 → 10` | `66 → 51` (**-22.73%**) | `15 → 10` | `66 → 53` (**-19.70%**) | `15 → 10` | **Zero-`POW51` carry-bit conditional subtraction:** after 2 carry passes all limbs `< 2^51`, so `c4 = s4 >> 51 ∈ {0,1}` triggers wrap iff $H \ge 2^{255}-19$, `mask = c4 - 1`, and upper limbs `g1..g4` collapse identically to `0` on wrap (13–15 insns & 5 regs eliminated!). |
| `keccak_chi_row` (FIPS 202 §3.2.4, 5 lanes) | `21 → 18` (**-14.29%**) | `11 → 8` | `20 → 12` (**-40.00%**) | `11 → 8` | `20 → 12` (**-40.00%**) | `11 → 8` | Cycles `a2..a4` in-place via minimal 2-temp ring (`a5, a6`) saving 3 register copies on `RV64IM`; exploits fused `BIC` (`AArch64`) and BMI1 `ANDN` (`x86_64`) for exact `-40%` compression (`20 → 12`). |
| `keccak_theta_d_step` (FIPS 202 §3.2.1) | `11 → 9` (**-18.18%**) | `9 → 6` | `10 → 5` (**-50.00%**) | `9 → 6` | `10 → 6` (**-40.00%**) | `9 → 6` | Balanced XOR-tree parity + direct `a0`/`a1` scheduling eliminates final moves; fuses `EOR ..., ROR #63` (`AArch64`, `-50%`) and `ROL 1` (`x86_64`, `-40%`). |
| **Combined 7-Kernel Suite Total** | **`157 → 122`** (**`-22.29%`**, `-35` insns) | — | **`141 → 95`** (**`-32.62%`**, `-46` insns) | — | **`139 → 94`** (**`-32.37%`**, `-45` insns) | — | **100% straight-line constant-time across all 21 kernels (`RV64IM` concrete 32-bit machine words + ARMv8-A encodable `AArch64`).** |

---

## 3. Live Colab `U2` GPU (`140,000,000` Evals) & `Z3 5.5.0` `QF_BV` Results

Executed live on **Colab `U2` NVIDIA L4 (`22.03 GiB` VRAM, PyTorch `2.14.1+cu130`)**:

| PQC Primitive | GPU Evals (L4) | GPU Elapsed (s) | Throughput (`M evals/s`) | GPU Errors (Mismatch / Algebraic) | Z3 `QF_BV` `RV64IM` (ms) | Z3 `QF_BV` `AArch64` (ms) | Z3 `QF_BV` `x86_64` (ms) | Z3 Verdict |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `mlkem_montgomery_reduce` | `20,000,000` | `0.4032` | `49.60` | `0 / 0` | `33.05` | `31.21` | `20.80` | `3/3 unsat` |
| `mlkem_barrett_reduce` *(+ exhaustive all 65,536 `int16_t`)* | `20,000,000` | `0.0242` | **`827.57`** | `0 / 0` | `212.16` | `222.78` | `1.70` | `3/3 unsat` |
| `mlkem_ntt_butterfly` | `20,000,000` | `0.0253` | `790.01` | `0 / 0` | `256.64` | `28.56` | `28.75` | `3/3 unsat` |
| `x25519_cswap_limb` | `20,000,000` | `0.0750` | `266.76` | `0 / 0` | `29.35` | `28.56` | `28.04` | `3/3 unsat` |
| `x25519_carry_fold_25519` *(+ $2^{255}-19$ exact boundaries)* | `20,000,000` | `0.1066` | `187.66` | `0 / 0` | `327.22` | `390.12` | `230.94` | `3/3 unsat` |
| `keccak_chi_row` | `20,000,000` | `0.0444` | `450.56` | `0 / 0` | `1.99` | `1.24` | `1.18` | `3/3 unsat` |
| `keccak_theta_d_step` | `20,000,000` | `0.0259` | `772.89` | `0 / 0` | `1.15` | `1.16` | `1.20` | `3/3 unsat` |
| **Total / Aggregate** | **`140,000,000`** | **`0.7047`** | **`198.67`** | **`0 / 0`** | **`861.56`** | **`703.63`** | **`312.61`** | **`21/21 unsat` (`1.884 s`)** |

---

## 4. Remote Stock `Lean v4.37.0` Pure-Kernel Verification (`PhysProofOS.SuperoptPQC`)

Compiled from scratch on a clean remote staging copy of `physproof-system` (`isa` + `os` + `SuperoptPQC.lean`, no `.lake` cache) using **stock `leanprover/lean4:v4.37.0` Release**:

- **Toolchain:** `Lean (version 4.37.0, x86_64-unknown-linux-gnu, commit 8ace68f13a4e75a6379035dc8cb6366221ca8c1d, Release)`
- **Module:** `os/PhysProofOS/SuperoptPQC.lean` (`3,493` lines, `212,024 B`, SHA-256 `81c576b288b703db8a9ba5af614d5f609e5876d79bce23edaf8e0b14c31c02fa`)
- **Clean Cold Build (`lake build PhysProofOS.SuperoptPQC`):** **`rc = 0`** in **`60.649 s`** (zero warnings, zero errors)
- **Static Forbidden-Token Audit (code-only, comments stripped):**
  - `sorry = 0`, `admit = 0`, `axiom = 0`, `bv_decide = 0`, `native_decide = 0`, `implemented_by = 0`, `extern = 0`
- **Verbatim `#print axioms` Output from Stock `Lean v4.37.0`:**
  ```text
  'PhysProofOS.SuperoptPQC.mlkem_montgomery_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.mlkem_barrett_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.mlkem_ntt_butterfly_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.x25519_cswap_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.x25519_fold51_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.keccak_chi_lane_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.keccak_chi_row_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.keccak_theta_d_rv64_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
  'PhysProofOS.SuperoptPQC.superopt_pqc_headline_bundle' depends on axioms: [propext, Classical.choice, Quot.sound]
  ```
- **Universal Kernel Properties Proved:**
  1. `mlkem_montgomery_congruence_and_bound` & `mlkem_montgomery_rv64_equiv`: universal over all `a ∈ [-3329·2^15 + 1, 3329·2^15]` ($r \cdot 2^{16} \equiv a \pmod{3329}$, $-3328 \le r \le 3328$, locked-PMP `LeafFuncSysCtEquiv` + `SysFramePreserved`).
  2. `mlkem_barrett_congruence_and_bound` & `mlkem_barrett_rv64_equiv`: universal over all `int16_t` `a ∈ [-32768, 32767]` ($r \equiv a \pmod{3329}$, $-1664 \le r \le 1664$, locked-PMP `LeafFuncSysCtEquiv` + `SysFramePreserved`).
  3. `mlkem_ntt_butterfly_rv64_equiv`: universal Cooley–Tukey butterfly across both output registers (`a0`, `a1`) with exact modular twiddle congruence & locked-PMP `LeafFuncSysCtEquiv`.
  4. `x25519_cswap_rv64_equiv`: universal over all 64-bit `(a, b)` and `swap ∈ {0, 1}` across both output registers (`a0`, `a1`) & locked-PMP `LeafFuncSysCtEquiv`.
  5. `x25519_two_pass_and_step3_exact` & `x25519_fold51_rv64_equiv`: universal over all 56-bit unreduced 5-limb inputs ($h_i < 2^{56}$), proving exact $\bmod (2^{255}-19)$ congruence, strict canonical bound `< 2^255 - 19`, all output limbs `< 2^51`, and bit-exact equivalence across all 5 output registers (`a0..a4`) + locked-PMP `LeafFuncSysCtEquiv`.
  6. `keccak_chi_lane_rv64_equiv` & `keccak_chi_row_rv64_equiv`: universal over all `BitVec 64` 5-lane rows (`a0..a4`) + locked-PMP `LeafFuncSysCtEquiv`.
  7. `keccak_theta_d_rv64_equiv`: universal over all 6 `BitVec 64` inputs (`a0..a5`) across both outputs (`a0`, `a1`) + locked-PMP `LeafFuncSysCtEquiv`.

---

## 5. Constructive Adversarial PQC Mutants (`5/5` Killed in Python & Lean Kernel)

| # | Mutant ID | Fault Injected | Python Guard Kill Reason | Lean `v4.37.0` Kernel Counterexample Theorem |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `mlkem_wrong_qinv_3328` | 1-bit LSB flip in `QINV` (`3327 → 3328`, `addi -769 → -768`) | `mlkem_montgomery_congruence_violation:a=20,r=52` | `mutant_mlkem_wrong_qinv_3328_rejected` (`¬ LeafFuncEquiv`, witness `a = 20`: `51 ≠ 52`) |
| 2 | `mlkem_secret_branch_blt` | Secret-dependent branch `blt a0, zero, +8` (`0x00054463`) | `secret_dependent_branch_forbidden:RV64IM:0:BLT` | `mutant_mlkem_secret_branch_blt_rejected` (`checkBlockCtOk = false ∧ ¬ LeafFuncSysCtEquiv`) |
| 3 | `x25519_wrong_fold_const_17` | Wrong prime fold constant (`19 → 17`, breaks $2^{255} \equiv 19$) | `x25519_field_congruence_or_canonical_violation_at_5` | `mutant_x25519_wrong_fold_const_17_rejected` (`¬ LeafFuncEquiv`, witness $2^{255}-19$: `0 ≠ 2^51-19`) |
| 4 | `x25519_secret_cswap_branch` | Secret scalar-bit branch `beq a2, zero, +8` (`0x00060463`) | `secret_dependent_branch_forbidden:RV64IM:0:BEQ` | `mutant_x25519_secret_cswap_branch_rejected` (`checkBlockCtOk = false ∧ ¬ LeafFuncSysCtEquiv`) |
| 5 | `keccak_chi_secret_load_ld` | Secret-indexed load `ld a5, 0(a0)` (`0x00053783`) | `secret_dependent_memory_access_forbidden:RV64IM:0:LD` | `mutant_keccak_chi_secret_load_ld_rejected` (`checkBlockCtOk = false ∧ ¬ LeafFuncSysCtEquiv`) |

---

## 6. Cryptographic Digests, Co-Anchors & Cloud Hygiene Receipt

### Artifact SHA-256 Digests
- `campaigns/pqc_superopt_swarm.py` (`2,633` lines, `111,311 B`): `852ffff1ed8b31e6dac917f8a2bafbae950ad4c5daea5d28063f812166408661`
- `tests/test_pqc_superopt_swarm.py` (`250` lines, `13,057 B`): `e118c7083becc748ab99cc60a10ee837a1c751be8c95cf6f34cc744e5a0c986e`
- `physproof-system/os/PhysProofOS/SuperoptPQC.lean` (`3,493` lines, `212,024 B`): `81c576b288b703db8a9ba5af614d5f609e5876d79bce23edaf8e0b14c31c02fa`

### Metamath Zero (`mm0-c` v1) Arithmetic Co-Anchor (`5` Claims)
- Claims: `mlkem_qinv_product_lt_169_pow16`, `mlkem_169_pow16_lt_q_mul_3328`, `mlkem_barrett_pow26_lt_vq`, `mlkem_barrett_max_centered_bound`, `x25519_pass1_wrap_no_overflow`
- `.mm0` (`3,810 B`) SHA-256: `3b80fb79be3c892a11f7781db99aa9436f3ebd8811e8c32778d0435abf585875`
- `.mmb` (`29,921 B`, `MM0B` magic verified) SHA-256: `ae38dd424e5be1de5320ef19f3509864a7fe0c323496aa53fe0fed9fda010ce5`

### `PPLE v1` Proof-Carrying Ledger Index
- Episodes: `21` · Cells: `21` · Validated: `true` · Binary size: `4,303 B`
- Remote Colab `U2` Run `engine.bin` SHA-256: `dafdbd67c3529b12acddef5a7badf5e79dbd6835bd8803963f6310f8ff924bf9`
- Chain Tip SHA-256: `db8574e7f9c3dd1ea7a61b5e59fa3e39f994c7cfd1be92dad50385d6fae18abd`

### Colab `U2` Session Lifecycle & Sibling-Protection Audit
- **Provisioned:** `exp-pqc-superopt-u2` (`compute_pool="U2"`, NVIDIA L4 Standard GPU, `2.33 CU/hr`, boot-time `85 min` POSIX TTL dead-man watchdog armed).
- **Teardown:** Explicitly stopped via targeted `bitflux-colab --slot u2 stop -s exp-pqc-superopt-u2` (`[colab] Session terminated.`).
- **Post-Teardown Verification:** Confirmed `exp-pqc-superopt-u2` absent from active `U2` sessions and all concurrent sibling sessions untouched. Total CU consumed: `~0.45 CU` (`<= 15.0 CU/run` circuit-breaker).
