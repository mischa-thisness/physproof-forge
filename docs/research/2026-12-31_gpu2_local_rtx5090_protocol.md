# GPU-2 Local RTX 5090 Protocol — Pure-Stdlib PTX 8.0 FP64 Batched Lifted-SDP Search, Harder Conditions & `32+`-ReLU Browser Cliff

- **Lane / Repo / Branch:** `GPU-2` in `physproof-forge` (`gemini/r6-gpu-2-local`, base `297e4c2`, continuing from landed CPU handover `39172a1`)
- **Date Committed:** `2026-12-31` (committed ahead of all local RTX 5090 campaign runs)
- **Compute Spend:** **`0.00 CU`** (local workstation NVIDIA RTX 5090 GPU via pure-stdlib CUDA Driver API `libcuda.so.1` PTX 8.0 JIT in strict IEEE-754 `f64` [`fma.rn.f64`, zero `.f32`/`.f16`/`.bf16`/`.tf32`, zero `torch`, zero `nvcc`, zero cloud rental], serialized with sibling local GPU jobs via `flock`).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every floating-point SDP solve, LMI solve, neural training run, sampled worst-case contraction ratio, nonlinearity fraction, and spectral radius is strictly outside the formal trust base (`computed_not_proved`). Only rounded exact integer certificates verified by `Lifted.safe_of_check` with **zero axioms (`[]`)** in **both** empty-environment Lean `v4.37.0` and a second independent kernel (unmodified `nanoda_lib 0.4.33` `kernel.wasm`) are reported as kernel-verified theorems of the idealised discrete-time lifted models.

---

## 1. Questions

1. **Zero-Dependency PTX 8.0 FP64 GPU Speedup & Calibration Parity:** Does a pure-stdlib CUDA Driver API (`libcuda.so.1` PTX 8.0 strict `f64`) sparse rank-2 Gram-matrix Schur-complement + blocked FP64 Cholesky solver (`control/lifted_sdp_cuda.py`) reproduce CPU `control/lifted_sdp.py` across all `6/6` existing plants to relative error `<= 1e-4` in margin `t`, round to exact `0`-axiom dual-kernel certificates, and accelerate `32`-ReLU CartPole SDPs (`m >= 1,500` facts) by `>= 10x` over measured CPU `lifted_sdp.py` 1-iteration extrapolation?
2. **Remaining Harder Conditions (Priorities 2 & 3):**
   - **Priority 2A (Deferred `dim > 36` Measurement Error):** On `plaquette4q8d` (shipped `dim = 42`, linear `dim = 37`) and `quadrotor3d12d` (shipped `dim = 38`), what maximum controller measurement error `|e_y| <= delta` certifies, and how do the shipped ReLU networks compare against the best linear controller?
   - **Priority 2B (1-Step Delay + Delay-Aware Neural vs Linear):** Across all 6 plants (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`), which plants certify under 1-step delay (and combined 1-step delay + measurement error, incl. deferred `plaquette4q8d` `dim = 37`), and do delay-aware neural controllers outperform delay-aware linear controllers?
   - **Priority 3 (Unknown Mass & Length Within a Range):** On CartPole (`(m_pole, l)` up to `±30%` and all-3 `(M_cart, m_pole, l)` up to `±10%`) and Quadrotor6D (`(m, L)` `±5%..±20%`), what parameter uncertainty boxes certify, and how do **robustly trained neural controllers on the exact same common Lyapunov matrix `P_robust`** compare apples-to-apples against the best robust linear controller?
3. **Larger Regions, `32+` ReLU Width Scaling & Browser 3-Axis Kernel Cliff (Priority 4):**
   - **Width Scaling (`H = 8, 16, 24, 32, 48, 64` ReLU on CartPole):** Do equilibrium-preserving (`b1 = 0, b2 = 0`) LQR-warm-started + nonlinear-Lyapunov-tuned neural networks up to `32`–`64` ReLU units certify on CartPole (`rho = 31/32, c = 107374, eps = 1073, |d_u| <= 1/1024`), do any outperform the best linear controller, and at what width `H` / lifted dimension `D` do monolithic AND per-identity split (`forge/lifted_split.py`) `.ndjson` proofs cross the single-threaded browser limits (`<= 25 MiB` raw, `<= 256 MB` Wasm RAM, `<= 5,000 ms` verify)?
   - **Larger Nonlinear Regions:** On `cartpole4d` (`1x..4x`), `symplectic4d` (`1x..16x`), `lindblad2q4d` (`1x..2x`), and `quadrotor6d` (`1x..2x`), do equilibrium-preserving `16/32`-ReLU networks outperform the best linear controller in certified region size or contraction rate?

---

## 2. Pre-Registered Pilot Gate (`4/4` Checks Required Before P2–P4)

Before running the full P2–P4 local RTX 5090 campaign, the pilot MUST pass all four quantitative checks (`pilot_go_checks_passed == 4`):

1. **`check1_fp64_ptx_lock`:** `assert_strict_fp64_ptx_source` passes (`0` `.f32`/`.f16`/`.bf16`/`.tf32`/`mma.sync` ops in PTX source), RTX 5090 PTX JIT compiles and initializes cleanly, and fail-closed self-tests reject `.f32`/`.tf32` PTX sources and out-of-tolerance parity.
2. **`check2_calibration_parity`:** All `6/6` calibration loops (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`) match CPU `control/lifted_sdp.py` within `|t_gpu - t_cpu| / max(1, |t_cpu|) <= 1e-4` AND round to exact integer certificates accepted by `control/lifted_certificate.py::check`, `nanoda_lib 0.4.33`, and empty-environment Lean `v4.37.0` (`0` axioms).
3. **`check3_relu32_cartpole`:** A `32`-ReLU CartPole controller (`H = 32`, explicit 2-ReLU `±4` clamp, `|d_u| <= 1/1024`, `rho = 31/32, c = 107374, eps = 1073`) completes its main-decrease SDP on RTX 5090 FP64 PTX with measured speedup `>= 10x` over measured 1-iteration CPU `control/lifted_sdp.py` extrapolation AND rounds to an exact integer certificate passing `Lifted.safe_of_check` in BOTH Lean `v4.37.0` and `nanoda_lib 0.4.33` (`0` axioms).
4. **`check4_batch24`:** `B = 24` simultaneous `quadrotor3d12d` safety SDPs solve on RTX 5090 FP64 PTX with `24/24` positive margins and wall time `<= 10.0 s`.

## 3. STOP & Honest-Reporting Criteria

- **STOP before P2–P4** if any of the 4 pilot checks fails (`pilot_go_checks_passed < 4`), if any calibration parity error exceeds `1e-4`, or if any dual-kernel verification fails.
- **Honest Comparison & Counting Rule:** Record every pairwise neural-vs-linear comparison separately from the total count of dual-kernel verified certificates (`pairwise_comparison_count` vs `verified_certificate_count`). If no tested neural network outperforms the best linear controller on a given plant and condition, state that explicitly alongside the exact architectures, training procedure, and budgets tested.
