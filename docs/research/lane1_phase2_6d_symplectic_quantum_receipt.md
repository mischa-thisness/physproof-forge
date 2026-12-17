# Track 2 (Lane 1 Phase 2) — 6D Quadrotor, 4D Symplectic Verlet & 2-Qubit Lindblad Q4.11 Polytope CROWN, Lean `v4.36.0` & Dual-ISA `.pcbm` Receipt

> **Date:** 2026-12-17 · **Compute Pool:** `U2` (Google Colab AI Ultra isolated ADC slot) · **Session:** `exp-ctrl-p2-u2` (STOPPED & verified `0` active assignments) · **Kernel Authority:** `0` (`physproof-forge` off-kernel synthesis + exact stdlib integer replay)

---

## 1. Live `U2` GPU Execution & Compute Unit Accounting

| Field | Verified Value |
| :--- | :--- |
| **Compute Pool** | `U2` (isolated ADC slot; `U1` / `U3` untouched) |
| **Session Name** | `exp-ctrl-p2-u2` |
| **Accelerator Provisioning** | Initial `--gpu G4` allocation returned Google Colab backend `HTTP 503 Service Unavailable` (`3m13s`); cleanly fell back on `U2` to **`NVIDIA L4` (`22,563 MiB` VRAM, PyTorch `2.14.1+cu130`)** — authorized for `FP32`/`INT` CROWN BaB (`requires_fp64 = False`) |
| **Final 3-System Wall Time** | `248.659 s` total (`quadrotor6d`: `1.157 s` STE-QAT + `229.859 s` 6D BaB; `symplectic4d`: `1.367 s` STE-QAT + `3.988 s` 4D BaB; `lindblad2q4d`: `1.302 s` STE-QAT + `10.923 s` 4D BaB) |
| **Exact CU Consumed** | **`1.13 CU`** (`2,499.72 CU` start -> `2,498.59 CU` settled post-teardown; `13.3×` below the `15.0 CU` track circuit-breaker) |
| **Teardown Status** | **STOPPED** (`Active assignments: 0`, `Usage rate: 0.00/hr`) |
| **Live Telemetry** | Streamed zero-PII 500 ms telemetry (`compute_pool: "U2"`, room `control`) to `https://physproof.thisness.us/` + Bitflux lifecycle events |
| **Embedded Phase-2 Bundle SHA-256** | `2ccb6d1022f2cb98e6be6e732c262cd3449d86958eda412493c1275a99ff5843` (`1,419,858 B` canonical JSON -> `43,080 B` zlib+base64 in [polytope_crown_6d.py](../../control/polytope_crown_6d.py)) |

---

## 2. Generalized `AffN` (`N ∈ {2, 4, 6}`) Architecture & Exact Stdlib Replay

- **Exact Integer `AffN` Core ([polytope_crown_6d.py](../../control/polytope_crown_6d.py)):** 100% Python `>= 3.10` standard library (`0` third-party dependencies, `pyproject.toml` dependencies `= []`). Implements outward-rounded `Q20 = 2^20` affine arithmetic (`Q4.11` weight quantum `512 / 2^20 = 1/2048`), exact `Q^6`-integer Lyapunov contraction difference upper bounds, and fraction-free **Bareiss–Sylvester** $N \times N$ integer SPD verification (`is_spd_nxn_int`) for `N ∈ {2, 4, 6}`.
- **Controller Synthesis Method:** $\gamma$-discounted DARE (`gamma ∈ {0.80, 0.84}`) + upper-triangular Cholesky parallelotope alignment $s = (T / 2^{20}) z$ ($P_z - \lambda_{\min} I \succ 0$ verified exactly) + GPU STE-QAT optimizing outer-annulus $z$-aligned switching ReLU residuals on `65,536`-sample batches, followed by slab-carved exact integer priority-queue BaB and independent pure-stdlib replay of all **`19,159`** certified leaves (`3.73 s` total local wall time).

### System-by-System Certification Summary

| System | Architecture (`Q4.11`) | Dynamics & Physics | Contraction $\rho$ & Margin $\eta$ | Certified Leaves (Kinds / Depth) | Inner Trap Ball $B_r$ (`Q20`) | Stdlib Replay | Spec SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`quadrotor6d`** | `6 -> 12 -> 2` (`8/12` switching ReLUs) | 6D Planar Quadrotor `[x, z, θ, vx, vz, ω]`, dual thrust/torque `[u1, u2]`, nonlinear $\sin\theta, \cos\theta$ thrust coupling & top-heavy pitch gravity, $h = 1/8\,\text{s}$ | $\rho = 31/32 = 0.96875$, $\eta = 8 / 2^{20}$ | **`16,726`** (`15,679` dec, `1,046` out, `1` ball; depth `24`) | `10,067 -> 7,009 <= 11,325` (`0.70×` inner contraction) | `3.368 s` (`100%` PASS) | `409c471555fed777ef58b280d55be7561edfeef6ccb8e7a2a45fa4a2270f6b57` |
| **`symplectic4d`** | `4 -> 8 -> 1` (`6/8` switching ReLUs) | 4D Symplectic Störmer–Verlet KDK coupled anharmonic Duffing oscillator `[q1, q2, p1, p2]`, $h = 3/16\,\text{s}$ (passive $\|J^T \Omega J - \Omega\|_\infty = 2.84 \times 10^{-11}$) | $\rho = 31/32 = 0.96875$, $\eta = 10 / 2^{20}$ | **`763`** (`758` dec, `4` out, `1` ball; depth `16`) | `12,688 -> 11,389 <= 18,874` | `0.113 s` (`100%` PASS) | `fba7967aea50a64c0a0e3d0dbcfed44b96c0566a7ee0511900dcb2137e1f62bf` |
| **`lindblad2q4d`** | `4 -> 8 -> 2` (`4/8` switching ReLUs) | 2-Qubit Bell-manifold (`|Φ+⟩`) Lindblad PTM coherence stabilizer `[q1, q2, q3, q4]`, bilinear commutators $u_m N_m s$, purity curvature $1 - \frac{1}{2}\|s\|^2$, cubic Kerr shift, $h = 1/8\,\text{s}$ | $\rho = 15/16 = 0.93750$, $\eta = 8 / 2^{20}$ | **`1,670`** (`1,504` dec, `165` out, `1` ball; depth `16`) | `12,688 -> 14,809 <= 16,777` | `0.248 s` (`100%` PASS) | `3607b98fbb0ce5b983edd880bc608754d81673cdbc8951c1e9f96bdfe8069568` |

### Mandatory Negative-Control Rejections (All 3 Systems)

| System | Clean Tightest Leaf `dv` | `1-LSB` Bias Tamper (`±1/2048`) | `1-LSB` Weight Tamper (`-1/2048`) | Passive `u = 0` / Uncontrolled Decoherence |
| :--- | :--- | :--- | :--- | :--- |
| **`quadrotor6d`** | `-8 / 2^20` (PASS) | `+1/2048` REJECTED on tightest leaf (`-5 > -8`); **BOTH** `±1/2048` REJECTED on full tree | `1/24` rejected on tightest leaf; **`11/24`** rejected on full tree | **REJECTED** (`dv = +19,116 / 2^20 > 0`) on tightest leaf & full tree |
| **`symplectic4d`** | `-10 / 2^20` (PASS) | `-1/2048` REJECTED on tightest leaf (`-7 > -10`); **BOTH** `±1/2048` REJECTED on full tree | **`2/8`** rejected on tightest leaf & full tree | **REJECTED** (`dv = +9,900 / 2^20 > 0`) on tightest leaf & full tree |
| **`lindblad2q4d`** | `-8 / 2^20` (PASS) | `+1/2048` REJECTED on tightest leaf (`-4 > -8`); **BOTH** `±1/2048` REJECTED on full tree | `1/16` rejected on tightest leaf; **`9/16`** rejected on full tree | **REJECTED** (`dv = +21,897 / 2^20 > 0`) on tightest leaf & full tree |

---

## 3. Zero-Mathlib Lean `v4.36.0` Pure-`CIC_0` (0-Axiom) Certificates

Emitted by `emit_lean4_system_cert(...)` using **`import Init` only** (zero Mathlib, zero `sorry`, zero `native_decide`, zero overlapping match splitters, pure `by rfl` reduction). Independently type-checked live against local **`leanprover/lean4:v4.36.0`** with exit code `0`, zero warnings, and `#print axioms` confirming **`does not depend on any axioms`** (literally `0` axioms — not even `propext`, `Classical.choice`, or `Quot.sound`) across all **18 / 18 theorems**:

| System | Lean Namespace | Emitted Lines / Bytes | Lean `v4.36.0` Wall Time | Theorems Verified (`0` Axioms Each) |
| :--- | :--- | :--- | :--- | :--- |
| **`quadrotor6d`** | `PhysProof.NeuralControl.Quadrotor6DCert` | `22,580` lines / `883,965 B` | `6.47 s` (`rc = 0`) | `spec_valid`, `ball_trap_ok`, `tightest_leaf_ok`, `1lsb_tamper_rejected`, `passive_u0_rejected`, `cert_leaf_count = 16726` |
| **`symplectic4d`** | `PhysProof.NeuralControl.Symplectic4DCert` | `1,627` lines / `60,302 B` | `1.63 s` (`rc = 0`) | `spec_valid`, `ball_trap_ok`, `tightest_leaf_ok`, `1lsb_tamper_rejected`, `passive_u0_rejected`, `cert_leaf_count = 763` |
| **`lindblad2q4d`** | `PhysProof.NeuralControl.Lindblad2Q4DCert` | `2,628` lines / `101,092 B` | `1.86 s` (`rc = 0`) | `spec_valid`, `ball_trap_ok`, `tightest_leaf_ok`, `1lsb_tamper_rejected`, `passive_u0_rejected`, `cert_leaf_count = 1670` |

---

## 4. Verified Metal Dual-ISA `.pcbm` v1 + `VMP1` Lowering (`RV64IM` & `AArch64`)

All three certified `Q4.11` controllers are lowered to **both** `RV64IM` (`ISA_RV64GC = 3`, U-mode Arena `0x8003_0000`, exit `a7 = 93; ECALL`) and `AArch64` (`ISA_AARCH64 = 2`, EL0 Arena `0x4003_0000`, `DSB SY; x8 = 93; SVC #0`) matching `verified-metal/crates/vm-isa-rv64` and `vm-isa-aarch64` encodings and Stage-0 VCG+LRAT invariants (`CAP_WX_STRICT = 0x10`, `0` dynamic branches, `0` backward loops, `0 B` heap, `66 B` `VMP1` proof container, exact `wcet_cycles == instruction_count`):

| System | Target ISA | Insns (`WCET`) | `.text` / `.pcbm` Size | Header / Payload CRC32 | `.text` SHA-256 | Full `.pcbm` SHA-256 | Differential Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`quadrotor6d`** | **RV64IM** | `295` | `1,180 B` / `1,318 B` | `0x51740bd0` / `0x5451efaf` | `0e30b8fbf4d81d8eb5066c1c2c926a080d48b2ef26f67479b05dbcbee49ebe88` | `144f3b61fa93cf53f2c325cc722c2c1e629b93d7df0f41beceb1da24f8207996` | `256/256` bit-exact |
| **`quadrotor6d`** | **AArch64** | `328` | `1,312 B` / `1,450 B` | `0xc6fcb6f1` / `0xee1ad736` | `704d9262c784481a659da851b3843a143307e53d154ab0f193763cf9410e1e11` | `673c5c83676141942a8133148b564865c7cd57f9abcd82296566885ac98193eb` | `256/256` bit-exact |
| **`symplectic4d`** | **RV64IM** | `201` | `804 B` / `942 B` | `0x312bf72a` / `0x87ee035c` | `892a68ef99aa08ef1f4e32b9d40287c58615fe3d7d1f309448785200b3a90552` | `ceeb0e2f17573b7d2309e04ccd8b7bc7cbeccbe07477399784d184a99a229b71` | `256/256` bit-exact |
| **`symplectic4d`** | **AArch64** | `232` | `928 B` / `1,066 B` | `0x0555819c` / `0x033f0474` | `975edf17d397fa4d120999042751b76d3bb5889415b8b870d9572344dc6221bc` | `55ef57db7f295924c2a0ba06176d614ce9c3d6c66f7bf4d7fdef7c5c9c9e4aa2` | `256/256` bit-exact |
| **`lindblad2q4d`** | **RV64IM** | `235` | `940 B` / `1,078 B` | `0x6996b26b` / `0x8b93442f` | `05ca57b3bae60baae1e9e556362a3d06171edf34d64a68bc66b112ae2e9926fe` | `363d03242bf5d6032ada033c23a2164e43ef2c7534c7f26eda711d346e5610f1` | `256/256` bit-exact |
| **`lindblad2q4d`** | **AArch64** | `262` | `1,048 B` / `1,186 B` | `0x650a7d66` / `0x75672531` | `4ddbe707504a25e04d65fe1aada7648a21384c651f3c4ae67056aa18e0667982` | `07a408b2b6e6156272da81cccda6a742320ab72719671cb94d985b2cdd915b32` | `256/256` bit-exact |

- **Adversarial Binary Mutants:** 1-bit `.text` flips and privileged `MRET` (`0x3020_0073` on RV64IM) / `ERET` (`0xD69F_03E0` on AArch64) injections (even with recomputed CRCs) are deterministically rejected fail-closed across all 6 lowered `.pcbm` artifacts in [test_polytope_crown_6d.py](../../tests/test_polytope_crown_6d.py).
