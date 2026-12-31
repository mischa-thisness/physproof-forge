# GPU-2 Pilot Plan — Batched FP64 `lifted_sdp.py` Search for Larger Controllers & Harder Conditions

- **Lane:** `GPU-2` (`physproof-forge`, branch `gemini/r6-gpu-2`)
- **Date Committed:** `2026-12-30` (committed before any Colab GPU session launch)
- **Epistemic Boundary:** `kernel_authority == 0`. Every GPU computation runs strictly outside the formal trust base and only proposes floating-point SDP multipliers or candidate neural controller weights (`computed_not_proved`). No safety claim is accepted until rounded to exact integers and independently verified by `Lifted.safe_of_check` in unmodified `nanoda_lib 0.4.33` (`kernel.wasm`, `0` axioms) and Lean `v4.37.0` (`0` axioms).

## 1. Questions

1. **Batched FP64 GPU Speedup & Exact Parity:** Does our batched IEEE-754 `float64` HKM primal-dual SDP solver (`control/lifted_sdp_batch.py`, `allow_tf32=False`, symmetric packed `svec` Schur complement) on Colab H100/A100 match CPU `control/lifted_sdp.py` across all six existing plants (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`) to relative error `<= 1e-4` in margin `t`, round to exact integer certificates accepted by `Lifted.safe_of_check`, and achieve `>= 10x` speedup on a `32`-ReLU SDP (`m >= 2,000` facts)?
2. **Large-Width (`32+` ReLU) & High-Dimension Harder Conditions:** Beyond the `41` certificates already verified on CPU at `0.00 CU` (`dim <= 33`), where do `32/48/64`-ReLU controllers and `dim > 36` deferred sensor-noise / combined-delay loops (`plaquette4q8d` linear `dim = 37`, shipped `dim = 42`, delay+noise `dim = 37`; `quadrotor3d12d` shipped `dim = 38`) certify, how do they compare against the best linear controller, and at what width `H` / lifted dimension `D` does even the single per-identity `main` decrease proof cross the `5,000 ms` / `256 MB` single-threaded browser `kernel.wasm` limit?

## 2. Quantitative Pilot Gate (`PilotRegistration`)

- **Queue & Account Order:** Executed strictly through `campaigns/r6_gpu_queue.py::R6GpuQueue` (`PaidSession`-only rental, `U1` first, `H100 -> A100` strictly — `T4`, `L4`, `G4`, `TPU`, `RTX` rejected fail-closed by `assert_fp64_gpu_allowed`).
- **Planned Pilot Budget Cap:** `<= 9.0 CU` (single trial session; reserves untouched).
- **Queue-Enforced Metric & Threshold:**
  - `metric_name`: `"pilot_go_checks_passed"`
  - `comparison_op`: `">="`
  - `threshold`: `4.0` (all four checks below must pass simultaneously)
- **The Four Quantitative Checks:**
  1. `check1_fp64_lock`: Allocated GPU is `A100` or `H100`, `torch.float64` with `allow_tf32=False`, and runtime self-tests reject banned GPUs (`T4`, `L4`, `RTX PRO 6000`, `RTX 5090`) and non-FP64 dtypes (`float32`, `bfloat16`, `float16`).
  2. `check2_calibration_parity`: `6/6` calibration loops (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`) match CPU `control/lifted_sdp.py` within `|t_gpu - t_cpu| / max(1, |t_cpu|) <= 1e-4` AND round to exact integer certificates passing `control/lifted_certificate.py::check` (followed locally by `0`-axiom `nanoda_lib 0.4.33` + Lean `v4.37.0` verification).
  3. `check3_relu32`: A `32`-ReLU controller on `cartpole4d` (`m >= 2,000` facts) completes its `60`-iteration main-decrease SDP in `<= 30 s` (`>= 10x` speedup over measured 1-iteration CPU `lifted_sdp.py` extrapolation) AND rounds to an exact integer certificate passing `control/lifted_certificate.py::check`.
  4. `check4_batch24`: A batch of `B = 24` simultaneous `quadrotor3d12d` safety SDPs finishes in `<= 10.0 s` with `24/24` positive margins.

## 3. STOP Criterion

Stop immediately and do not run full GPU sweeps (`p2_p3`, `p4`) if:
- `pilot_go_checks_passed < 4`, OR
- Any calibration loop fails local dual-kernel verification (`nanoda_lib 0.4.33` or Lean `v4.37.0`), OR
- `relu32_speedup_x < 3.0`, OR
- Pilot spend approaches `9.0 CU` before completing all four checks, or any unconfirmed VM stop occurs.
