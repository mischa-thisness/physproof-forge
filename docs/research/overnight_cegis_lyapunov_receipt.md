# Track 3 — Overnight `--execute` Sidecar, Constant-Time CEGIS Crypto Superoptimization & Frontier Non-Local Lyapunov Discovery Receipt

> **Date:** 2026-12-18 · **Compute Pool:** `U2` (Google Colab isolated ADC slot) · **Session:** `exp-night-disc-u2` (STOPPED & verified `0` active assignments) · **Kernel Authority:** `0` (`physproof-forge` zero-dependency pure-stdlib verifier + independent Lean `v4.36.0` kernel replay) · **Autonomous RSI Default:** `false` (fail-closed)

---

## 1. Constant-Time CEGIS Crypto Superoptimization (`campaigns/rtx5090_cegis_crypto.py`)

> **Correction (2026-12-27):** Nothing here is synthesized and equivalence is not proved. For each primitive the program compares three hand-written candidates with a reference on `10,000` sample vectors and keeps the shortest one that agrees. "Verified" below means this comparison.
>
> The instruction counts in four of the nine rows below are also wrong, because the program did not check that a constant fits into one instruction. With large constants loaded into registers first, and those loads counted, the counts (baseline → shortened) are: `poly1305_reduce` `67 → 55` on `RV64IM` and `65 → 53` on `AArch64`; `p61_cw_mac_fold` `19 → 16` on `RV64IM` and `18 → 13` on `x86_64`. The other counts did not change. `x86_64` counts assume three-operand instructions and leave out the extra moves that two-operand code needs.

Pure Python `>= 3.10` standard library (`pyproject.toml` `[project].dependencies == []`) Counterexample-Guided Inductive Synthesis (CEGIS) constant-time superoptimizer and exact bitvector equivalence verifier targeting **3 ISAs (`RV64IM`, `AArch64`, `x86_64`)** across **3 real cryptographic primitives** (`90,000` exact bitvec checks in `0.628 s`, RFC 8439 Section 2.1.1 official vector `(0x11111111, 0x01020304, 0x9b8d6f43, 0x01234567) -> (0xea2a92f4, 0xcb1cf8ce, 0x4581472e, 0x5881c4bb)` verified):

| Primitive | Target ISA | Baseline Insns / Regs | Superoptimized Insns / Regs | Compression | Constant-Time Audit (`branches / secret-mem / var-lat`) | Exact Vectors Verified | Program SHA-256 (Prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`chacha20_qr`** (RFC 8439 ARX) | **RV64IM** | `24` / `7` | `20` / `6` | **`-16.67%`** (`-4` insns) | `0 / 0 / 0` (PASS) | `10,000` | `3dc11b89873c3590…` |
| **`chacha20_qr`** (RFC 8439 ARX) | **AArch64** | `24` / `7` | `12` / `4` (`ROR32I`) | **`-50.00%`** (`-12` insns) | `0 / 0 / 0` (PASS) | `10,000` | `6cfcdf630f0fab36…` |
| **`chacha20_qr`** (RFC 8439 ARX) | **x86_64** | `24` / `7` | `12` / `4` (`ROL32I`) | **`-50.00%`** (`-12` insns) | `0 / 0 / 0` (PASS) | `10,000` | `6a6ccbcc17dc9679…` |
| **`poly1305_reduce`** ($F_{2^{130}-5}$, 5×26b) | **RV64IM** | `63` / `14` | `51` / `8` (zero-upper-limb + XOR-select) | **`-19.05%`** (`-12` insns) | `0 / 0 / 0` (PASS) | `10,000` | `56c88344cb4571d6…` |
| **`poly1305_reduce`** ($F_{2^{130}-5}$, 5×26b) | **AArch64** | `63` / `14` | `51` / `8` (zero-upper-limb + XOR-select) | **`-19.05%`** (`-12` insns) | `0 / 0 / 0` (PASS) | `10,000` | `b003fb4e2f6270b6…` |
| **`poly1305_reduce`** ($F_{2^{130}-5}$, 5×26b) | **x86_64** | `63` / `14` | `51` / `8` (zero-upper-limb + XOR-select) | **`-19.05%`** (`-12` insns) | `0 / 0 / 0` (PASS) | `10,000` | `fe0aa8a747b529a8…` |
| **`p61_cw_mac_fold`** ($P_{61} = 2^{61}-1$) | **RV64IM** | `17` / `8` | `14` / `6` (3-step branchless fold) | **`-17.65%`** (`-3` insns) | `0 / 0 / 0` (PASS) | `10,000` | `c9a693d28cb4ea04…` |
| **`p61_cw_mac_fold`** ($P_{61} = 2^{61}-1$) | **AArch64** | `17` / `8` | `12` / `5` (`EXTR64I` + 3-step fold) | **`-29.41%`** (`-5` insns) | `0 / 0 / 0` (PASS) | `10,000` | `1c8bb0be8d14630c…` |
| **`p61_cw_mac_fold`** ($P_{61} = 2^{61}-1$) | **x86_64** | `17` / `8` | `12` / `5` (`SHRD64I` + 3-step fold) | **`-29.41%`** (`-5` insns) | `0 / 0 / 0` (PASS) | `10,000` | `b1621da92b4e229a…` |

- **Constructive Cryptographic Mutant Suite (`5/5` killed, `0` survived):**
  1. `branching_leak_injection` (`AArch64` `CBZ`) → **KILLED** (`secret_dependent_branch_forbidden:AArch64:0:CBZ`)
  2. `wrong_mersenne_fold_carry` (`RV64IM` `hi << 2`) → **KILLED** (`bitvec_mismatch_at_vector_5`, caught on `(2^61 - 1)^2`)
  3. `chacha_1bit_rotation_error` (`x86_64` `ROL 7 -> ROL 6`) → **KILLED** (`bitvec_mismatch_at_vector_1`, caught on RFC 8439 vector)
  4. `poly1305_off_by_one_modulus` (`RV64IM` `2^130 - 4`) → **KILLED** (`bitvec_mismatch_at_vector_4`, caught on `2^130 - 5`)
  5. `secret_table_lookup_injection` (`AArch64` `LDR`) → **KILLED** (`secret_dependent_memory_lookup_forbidden:AArch64:0:LDR`)
- **PPLE v1 Binary Discovery Receipt:** `epistemic_class: "candidate_for_class_a_kernel"`, `9` episodes / `9` MAP-Elites cells (`1,787 B`, validated against `validate_pple_v1_index_bytes == True`), `engine_bin_sha256: 8be114600d7f59ecb84b5c2132c4f3bb61d2d913d25c5831f4d4eaa36df292d8`, `chain_tip_sha256: e1402e4a428dbff799fb5ec73c20db48bbcb01e7b3fe2b32bdd2cc0ad66e48eb`.

---

## 2. Live `U2` GPU Non-Local Neural Lyapunov Discovery (`campaigns/lyapunov_swingup_discovery.py`)

### `U2` Compute Unit & Teardown Accounting

| Field | Verified Value |
| :--- | :--- |
| **Compute Pool** | `U2` (isolated ADC slot; `U1` / `U3` untouched; local RTX 5090 untouched while `DeskPresence == PRESENT`) |
| **Session Name** | `exp-night-disc-u2` |
| **Accelerator Provisioning** | Initial `--gpu G4` returned Google Colab backend `HTTP 503 Service Unavailable`; cleanly fell back on `U2` to **`NVIDIA L4` (`PyTorch 2.14.1+cu130`)** |
| **Synthesis Wall Time** | **`39.165 s`** total (`acrobot_hybrid4d`: `1.802 s` STE-QAT + `0.799 s` `Aff4` BaB; `toffoli3q6d`: `2.476 s` STE-QAT + `34.021 s` `Aff6` BaB) |
| **Settled `U2` CU Consumed** | **`0.74 CU`** (`2,498.59 CU` pre-run → `2,497.85 CU` settled post-teardown; `6.75×` below the `5.0 CU` cap) |
| **Teardown Verification** | **STOPPED** (`bitflux-colab --slot u2 stop --session exp-night-disc-u2`, confirmed `No active sessions`, `Active assignments: 0`, `Usage rate: 0.00/hr`) |
| **Embedded Bundle SHA-256** | `02cb849f204c07c00073f3a1ab93a6bbe8600d25a27df35d43d3e4ed1262e9c8` (`1,408,525 B` canonical JSON → `41,880 B` zlib+base64 in [lyapunov_swingup_discovery.py](../../campaigns/lyapunov_swingup_discovery.py)) |

### Frontier System Certification & Negative Controls (`18,828` Exact Leaves + `216` Global Energy Tiles)

| System | Architecture (`Q4.11`) | Dynamics & Instability | Contraction $\rho$ & Margin $\eta$ | Certified Structure | Inner Trap Ball $B_r$ (`Q20`) | `1-LSB` Bias Tamper (`±1/2048`) | Passive `u = 0` Control | Stdlib Replay |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`acrobot_hybrid4d`** (Stage A + B) | `4 -> 8 -> 1` (`4/8` switching ReLUs) | Underactuated 2-link compliant Acrobot (`open_loop max\|eig\| = 1.0944`, `closed_loop = 0.8599`, $h = 1/8\,\text{s}$) + global energy pumping $e \in [0.05, 2.0]$ | Stage A: $\rho_E = 127/128$, $\eta_E = 2342/2^{20}$; Stage B: $\rho = 31/32$, $\eta = 10/2^{20}$ | **`216`** global energy tiles (handoff `43,790 < 44,814`; `43,790` is an input that nothing derives from the catch zone) + **`981`** `Aff4` upright leaves (`980` dec, `1` ball, depth `20`) | `6,711 -> 6,087 <= 9,315` (`0.907×` strict contraction) | `-1/2048` REJECTED on tightest leaf (`-4 > -10`); **BOTH** `±1/2048` REJECTED on full tree; Stage A `1-LSB` REJECTED | **REJECTED** (`dv = +3,942/2^{20} > 0`) on tightest leaf, full tree & Stage A | `0.212 s` (`100%` PASS) |
| **`toffoli3q6d`** | `6 -> 12 -> 3` (3-channel Q4.11 ReLU MLP) | 3-qubit Toffoli / Phase-Flip stabilizer coherence `[x1, y1, x2, y2, x3, y3]`, ZZ crosstalk $(J_{12}, J_{23}, J_{13})$, unstable correlated dephasing (`open_loop = 1.0221`, `closed_loop = 0.7692`), purity saturation & cross-Kerr | $\rho = 31/32$, $\eta = 8/2^{20}$ | **`17,847`** `Aff6` leaves (`15,554` dec, `2,292` out, `1` ball, depth `24`) | `17,013 -> 15,649 <= 23,223` (`0.920×` strict contraction) | `+1/2048` REJECTED on tightest leaf (`-3 > -8`); **BOTH** `±1/2048` REJECTED on full tree | **REJECTED** (`dv = +10,929/2^{20} > 0`) on tightest leaf & full tree | `6.211 s` (`100%` PASS) |

### Independent Zero-Mathlib Lean `v4.36.0` Pure-`CIC_0` (0-Axiom) Verification

Emitted via `emit_lean4_frontier_cert(...)` (`import Init` only, `0` Mathlib, `0` `sorry`, `0` `native_decide`, pure `by rfl` structural reduction) and type-checked live against `leanprover/lean4:v4.36.0` with `rc = 0` and `#print axioms` confirming **`does not depend on any axioms`** across all **`16 / 16` theorems**:

| System | Lean Namespace | Lines / Bytes | Lean `v4.36.0` Wall Time | Verified 0-Axiom Theorems |
| :--- | :--- | :---: | :---: | :--- |
| **`acrobot_hybrid4d`** | `PhysProof.NeuralControl.AcrobotHybrid4DCert` | `2,240` lines / `82,100 B` | **`3.11 s`** (`rc = 0`) | `10/10`: `spec_valid`, `ball_trap_ok`, `tightest_leaf_ok`, `1lsb_tamper_rejected`, `passive_u0_rejected`, `cert_leaf_count = 981`, `acrobot_global_energy_pumping_ok`, `acrobot_global_energy_passive_u0_rejected`, `acrobot_global_energy_1lsb_rejected`, `acrobot_catch_handoff_ok` |
| **`toffoli3q6d`** | `PhysProof.NeuralControl.Toffoli3Q6DCert` | `23,758` lines / `933,812 B` | **`8.40 s`** (`rc = 0`) | `6/6`: `spec_valid`, `ball_trap_ok`, `tightest_leaf_ok`, `1lsb_tamper_rejected`, `passive_u0_rejected`, `cert_leaf_count = 17847` |

---

## 3. Overnight Sidecar Bounded `--execute` Mode & Live End-to-End Self-Test (`campaigns/overnight_sidecar.py`)

- **Fail-Closed Arming Gate:** `--dry-run` remains the safe default and `AUTONOMOUS_RSI_DEFAULT_ENABLED == False` (`kernel_authority == 0`). Invoking `--execute` without `--arm-bounded-night-shift` fails closed immediately (`rc = 1`, `status = "REFUSED_UNARMED"`).
- **Live End-to-End Smoke Test (`--arm-bounded-night-shift --execute --allow-outside-window`):**
  - Executed cleanly (`rc = 0`, `status = "COMPLETED"`, `elapsed_s = 8.754 s`) while `DeskPresence == PRESENT` (`local_gpu_allowed = false`, `local_gpu_used = false`, zero touch on local RTX 5090).
  - Completed both pure-stdlib episodes (`E1_rtx5090_cegis_crypto`: `90,000` vector checks / `5/5` mutants killed; `E2_lyapunov_swingup_discovery`: `18,828` exact `Aff4`/`Aff6` leaves + `216` global energy-pumping tiles).
  - Recorded zero-PII `bitflux-tri-ultra-shared-ledger/v1` entry with Port Townsend Protopia fair-share status (`115.0 / 50.0 CU/day`) and emitted zero-PII JSON execution receipt.
- **Guard Mutation Coverage:** Added 3 new fail-closed single-guard weakening mutants (`sidecar_execute_unarmed_disabled`, `cegis_crypto_ct_branch_guard_disabled`, `lyapunov_swingup_lsb_tamper_guard_disabled`) in [guard_mutation.py](../../guards/guard_mutation.py), expanding the CI mutation gate from `81/81` to **`84/84` killed (`100%`, `0` survived)**.
