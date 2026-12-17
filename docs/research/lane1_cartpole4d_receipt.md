# Track 2 (Lane 1) — 4D Nonlinear CartPole Q4.11 Polytope CROWN & Verified Metal `.pcbm` Receipt

> **Date:** 2026-12-17 · **Compute Pool:** `U2` (Google Colab AI Ultra isolated ADC slot) · **Session:** `exp-cartpole-u2` (STOPPED & verified `0` active assignments) · **Kernel Authority:** `0` (`physproof-forge` off-kernel synthesis + exact stdlib integer replay)

---

## 1. Live `U2` GPU Execution & Compute Unit Accounting

| Field | Verified Value |
| :--- | :--- |
| **Compute Pool** | `U2` (isolated ADC slot; `U1`/`U3` untouched) |
| **Session Name** | `exp-cartpole-u2` |
| **Accelerator Provisioning** | Initial `--gpu G4` allocation returned Google Colab backend `HTTP 503 Service Unavailable` (`4/4` retries over `3m13s`); cleanly fell back on `U2` to **`NVIDIA L4` (`23,034 MiB` VRAM, CUDA `13.0`, driver `580.82.07`)** — authorized for `FP32`/`INT` CROWN BaB (`requires_fp64 = False`) |
| **Synthesis Wall Time** | `20.80 s` total (`6.872 s` STE-QAT on `131,072`-sample batches + `0.266 s` GPU-parallel 4D BaB + `0.607 s` in-VM exact integer verification) |
| **Exact CU Consumed** | **`0.28 CU`** (`2,500.00 CU` start -> `2,499.72 CU` post-teardown; `42.8×` below the `12.0 CU` track ceiling) |
| **Teardown Status** | **STOPPED** (`Active assignments: 0`, `Usage rate: 0.00/hr`) |
| **Certified Artifact SHA-256** | `d475a47a4d9ebb263b642fa5a89513582097df78c3329a970e8821b9cb28f21f` |

---

## 2. 4D Nonlinear CartPole Physics, Polytope `Aff4` Certification & Negative Controls

### Physical System & Polytope Basis
- **State:** $s = (x, \dot{x}, \theta, \dot{\theta}) \in \mathbb{R}^4$ around the unstable upright equilibrium $(0, 0, 0, 0)$.
- **Damped Nonlinear ZOH Dynamics (`h = 1/32 s = 0.03125 s`, `Q20 = 2^20`):**
  - Textbook CartPole physical constants ($M = 1.0\,\text{kg}$, $m = 0.1\,\text{kg}$, $\ell = 0.5\,\text{m}$, $g = 9.8\,\text{m/s}^2$, $b_x = 0.1$, $b_\theta = 0.05$, actuator gain $G_u = 10.0\,\text{N}$, clamp $|u| \le 4.0$ = $40\,\text{N}$).
  - Exact nonlinear cubic $\sin\theta = \theta - \frac{1}{6}\theta^3$, quadratic $\cos\theta = 1 - \frac{1}{2}\theta^2$, centrifugal coupling $\sin\theta\,\dot{\theta}^2$, cosine actuator attenuation $\cos\theta\cdot u$, and inertial cart-pole reaction $-\frac{m\ell}{M+m}\cos\theta\,a_\theta$ integrated via symplectic semi-implicit Euler ZOH.
- **Controller:** `4 -> 8 -> 1` quantized `Q4.11` (`1/2048 = 512/2^20`) ReLU MLP with **`4/8` actively switching nonlinear ReLU neurons** in $\Omega_c \setminus B_r$ (residual outer-annulus gain compensation for $\cos\theta$ authority dropoff).
- **Cholesky Parallelotope Basis:** Upper-triangular positive-diagonal `4x4` matrix `T` (`s = (T / 2^20) z`) aligning the tilted 4D DARE Lyapunov ellipsoid $\Omega_c = \{ s : s^T P s \le c \}$ (`c = 107,374 / 2^20 ≈ 0.1024`; physical extent $|x| \le 0.205\,\text{m}$, $|\dot{x}| \le 0.878\,\text{m/s}$, $|\theta| \le 0.204\,\text{rad} \approx 11.7^\circ$, $|\dot{\theta}| \le 1.301\,\text{rad/s}$) to a near-spherical polytope frame (`P_z - 0.95 I > 0` verified by exact zero-division 4x4 integer Sylvester minors).

### Exact Zero-Float-Trust Stdlib Replay Metrics ([polytope_crown_nd.py](../../control/polytope_crown_nd.py))

| Metric | Verified Result |
| :--- | :--- |
| **Total Certified Leaves** | **`2,199`** (`2,036` `decrease`, `162` `outsideSublevel`, `1` `insideBall`), tree depth `26` |
| **GPU-Parallel BaB Effort** | `27` CUDA batches, `4,396` 4D boxes evaluated in `0.266 s` (`0` exact integer polish splits needed) |
| **Independent Stdlib Replay** | **`2,199 / 2,199` PASS (`100%`)** in `0.317 s` pure Python stdlib (`0` floats, `0` third-party imports) |
| **Contraction Rate & Margin** | $\rho = 31/32 = 0.96875$ (`983040 + 32768 = 1015808` in `Q20`), tightest additive margin $\eta = 64 / 2^{20} \approx 6.10 \times 10^{-5}$ |
| **Inner Trap Ball $B_r$** | `check_ball_trap = True`: $V_{\text{cur,up}} = 14{,}885 / 2^{20}$ (`0.01420`) $\to$ $V_{\text{nxt,up}} = 14{,}184 / 2^{20}$ (`0.01353`) $\le c_{\text{trap}} = 25{,}166 / 2^{20}$ (`0.02400`) |
| **Negative Control (a): 1-LSB (`-1/2048`) Tamper** | **REJECTED** on tightest leaf (`dv = -52 > -64`) AND full tree (`bias_1lsb_minus_tree_rejected = True`); `5/8` `-1/2048` output-weight probes rejected on both tightest leaf and full tree |
| **Negative Control (b): Passive `u = 0`** | **REJECTED** on tightest leaf (`dv = +57,030 / 2^20 = +0.05439 > 0`) AND full tree (`worst_dv = +385,382 / 2^20 = +0.36753 > 0`), confirming the neural controller is essential |

---

## 3. Zero-Mathlib Lean 4 Certificate & Verified Metal `.pcbm` RV64IM Lowering

### Standalone Lean 4 (`import Init` Only)
- Emitted by `emit_lean4_cartpole_cert(...)` (`3,171` lines, `140,286` bytes, zero `Mathlib` imports).
- Independently type-checked live against **`Lean v4.36.0`** (`PhysProof` pinned toolchain) with exit code `0` and zero warnings, discharging all 6 pure-kernel theorems:
  1. `cartpole_spec_valid` (`by decide`)
  2. `cartpole_ball_trap_ok` (`by decide`)
  3. `cartpole_tightest_leaf_ok` (`by decide`)
  4. `cartpole_1lsb_tamper_rejected` (`by decide`)
  5. `cartpole_passive_u0_rejected` (`by decide`)
  6. `cartpole_cert_leaf_count` (`cartpoleCertTree.leafCount = 2199`, `by rfl`)

### Verified Metal `.pcbm` v1 + `VMP1` RV64IM Fixed-Point ZOH Controller
- Emitted by `emit_verified_metal_pcbm_zoh(...)` targeting `verified-metal` Stage-0 `VCG+LRAT` admission (`ISA_RV64GC = 3`, `CAP_WX_STRICT = 0x10`, static Arena `[0x8003_0000, 0x8004_0000)`):

| Field | Verified Value |
| :--- | :--- |
| **RV64IM Instructions** | **`242`** 32-bit fixed-unroll instructions (`968` bytes `.text`) |
| **Control-Flow & Memory Profile** | `0` dynamic branches (branchless `SRAI 63; XORI -1; AND` ReLU + clamp), `0` backward loops, `0 B` heap, `5` Arena-bounded 64-bit `LD`/`SD` ops, authorized `a7 = 93 ECALL` exit |
| **Exact Proved WCET** | `242` cycles (`wcet_cycles == instruction_count`) |
| **`VMP1` Proof Container** | `66` bytes (canonical 19-byte Stage-0 VCG packed CNF + 11-byte binary `LRAT` proof + IEEE 802.3 CRC32 bindings) |
| **Total `.pcbm` Size** | `1,106` bytes (`72 B` header + `968 B` `.text` + `66 B` `VMP1` `.proof`) |
| **Header / Payload CRC32** | `0x09fa9090` / `0xdb87c7af` |
| **`.text` SHA-256** | `48798a63a017ab0d302a454fbc1ca0d008e9a7ebccd4bfc012b4a11ce7060b2d` |
| **`.proof` SHA-256** | `d1db3ba5e93634a6b1b7bb124472419b1b4ccbe61c5cb09f40509776d15a80bf` |
| **Full `.pcbm` SHA-256** | `9daaef7f519c263fc6c2c8e3a47ea8b7d05a4d604c7ac19ed032533b9a690b8e` |
| **Bit-Exact RV64IM Parity** | `256 / 256` random + saturating 4D states match `eval_mlp4_exact_q20` bit-for-bit; 1-bit `.text` flip and privileged `MRET` injection mutants rejected fail-closed |
