# GPU-2 Research Receipt — Larger Controllers, Harder Conditions, Linear Baselines & Per-Identity Split Browser Verification (CPU `0.00 CU` Handover)

- **Date:** `2026-12-30`
- **Lane / Repo:** `GPU-2` in `physproof-forge` (branch `gemini/r6-gpu-2-cpu`, base `c900f4cb`)
- **Compute Spend Recorded Here:** **`0.00 CU`** (all `41 / 41` dual-kernel-verified certificates in this receipt were searched and verified strictly on CPU with zero rented Colab compute; the staged Colab A100/H100 FP64 pilot questions, metric, and thresholds are committed separately in `docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md` and returned `NOT_RUN` with `0.00 CU` real balance drop when Colab H100/A100 capacity was unavailable).
- **Machine-Readable Raw Data Receipt:** `docs/research/2026-12-30_gpu2_local_cpu_p1_p4a_receipt.json` (SHA-256 `f6f00e9329205b019f42f2f43c9ed74f18b4219e417f623a138a18bb2dbd0f22`, `69,248` bytes, zero PII, containing all `41` claim pins, search timings, monolithic and split `nanoda_lib 0.4.33` 3-axis metrics, and Lean `v4.37.0` timings).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every SDP search, linear gain fit, and neural network training step runs strictly outside the formal trust base. Only the rounded exact integer certificates verified by `Lifted.safe_of_check` in **both** empty-environment Lean `v4.37.0` (`0` axioms `[]`) and a second independent kernel (unmodified `nanoda_lib 0.4.33` `kernel.wasm`, `0` axioms `[]`) are reported as kernel-verified theorems of the idealised discrete-time lifted models. Sampled worst-case ratios (`worst_ratio`), nonlinearity fractions (`max_nonlin_frac`), and linearized spectral radii (`shipped_delayed_spectral_radius`) are floating-point diagnostics (`computed_not_proved`).

---

## 1. Executive Summary & Honest Neural-vs-Linear Verdict

We implemented four pure-stdlib modules (`pyproject.toml` `[project].dependencies = []`, PyTorch strictly optional inside `[gpu]`):
1. **`control/lifted_sdp_batch.py`** — Pure-stdlib core + optional `[gpu]` strict IEEE-754 `torch.float64` (`allow_tf32=False`) batched HKM primal-dual SDP solver with symmetric packed `svec` Schur complements, isolated heterogeneous batch padding, fail-closed `A100`/`H100` & `float64` guards, and unchanged exact integer rounding (`control/lifted_search.py`).
2. **`control/lifted_harder.py`** — Unified circuit builders across all six plants (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`) for: (1) CartPole (`FORGE-2` exact spec, matching claim pin `cdd808848d92c6a6aae5bdc2499b01d19f96ef0cda55ecf0bc3e6f16a1a9a08d` bit-for-bit), (2) adversarial controller measurement error `|e_y| <= delta`, (3) exact 1-step state-augmented delay `(s_k, u_buf_k)`, (4) unknown mass and length within a box via correlated exact dyadic outer enclosures `(\alpha, \beta, \gamma)` + simultaneous quadratic stability convex LMI (`solve_robust_lmi`), and (5) larger nonlinear regions, paired with an exact generalized-eigenvalue + LQR linear controller synthesizer (`fit_best_linear_controller`, plus shipped local Jacobian `shipped_local_linear_k`).
3. **`forge/lifted_split.py`** — Per-identity split pure-`CIC_0` proof exporter leaving `forge/cic0/theory/` (`THEORY_PIN`) completely unchanged: each polynomial identity gets its own standalone zero-axiom `.ndjson` proving `Exists (fun p : Lifted.Prf => Lifted.proves ... p = Bool.true)`, and a small schematic `assembly.ndjson` proves `(h_0 : ...) -> ... -> Lifted.Claim S` from `Lifted.safe_of_check` with zero axioms and zero `Prf` ASTs (taking each identity's existence statement as an explicit hypothesis), guarded by a fail-closed statement-cone consistency checker (`verify_split_bundle_consistency`) confirming every hypothesis in `assembly.ndjson` matches its standalone identity file and `S` bit-for-bit, plus a 3-axis browser limit meter (`<= 25 MiB` raw, `<= 256 MB` Wasm RAM, `<= 5,000 ms` 1T verify).
4. **`campaigns/gpu2_controller_sweep.py`** — Reproducible local CPU dual-kernel CLI (`python3 -m campaigns.gpu2_controller_sweep local-cpu`) and self-contained Colab A100/H100 FP64 worker generators.

### Honest Comparison Against the Best Linear Controller

**Across every plant, disturbance regime, delay regime, mass/length uncertainty box, and enlarged nonlinear region certified in this `0.00 CU` campaign (`41 / 41` dual-kernel verified, `0` axioms in both `nanoda_lib 0.4.33` and Lean `v4.37.0`), no tested neural network outperformed the best linear controller:**

- **Priority (1) CartPole (nominal region, `|th| <= 0.204 rad` [exact `0.2039 rad`], `1.97%` sampled nonlinearity):** Both the shipped 8-ReLU controller (`dim = 23`, claim pin `cdd808848d92c6a6...`) and the best linear Q20 controller (`K = [6.0811, 5.2098, 22.9807, 5.5535]`, `dim = 13`) certify down to the exact same sharpest decay rate `rho = 30/32 (0.9375)` and fail at `29/32`. The linear controller achieves a lower sampled worst-case ratio (`0.9069` vs `0.9138`), `7.3x` faster monolithic Wasm verification (`326 ms` vs `2,385 ms`), and `4.4x` lower Wasm RAM (`51.1 MB` vs `225.1 MB`). **Verdict: on the nominal CartPole region, the 8-ReLU network is no better than the best linear controller.**
- **Priority (2A) Measurement error (`|e_y| <= delta` on controller input only):** Linear ties the shipped ReLU network on `cartpole4d` (`1/512` vs `1/512`), `symplectic4d` (`1/512` vs `1/512`), and `lindblad2q4d` (`1/512` vs `1/512`); beats the shipped 12-ReLU network by `2x` on `quadrotor6d` (`1/2048` vs `1/4096` at `rho = 127/128, eps = c/8`); and certifies `quadrotor3d12d` at `1/512` (`dim = 33`; `quadrotor3d12d` `shipped` at `dim = 38`, `plaquette4q8d` `linear` at `dim = 37`, and `plaquette4q8d` `shipped` at `dim = 42` exceed the CPU `dim <= 36` cap and remain deferred to the held GPU FP64 sweep). **Verdict: on every plant tested on CPU under measurement error, no shipped ReLU network beat the best linear controller.**
- **Priority (2B) 1-step delay:** Under a 1-step delay, **5 of 6 shipped delay-unaware ReLU controllers become linearly unstable** (`spectral radius > 1`: `cartpole4d` `1.074`, `symplectic4d` `1.798`, `lindblad2q4d` `2.372`, `quadrotor6d` `1.598`, `quadrotor3d12d` `1.086`; no quadratic `P` exists), and the 6th (`plaquette4q8d`, `0.952`) fails certification (negative SDP margin `-7.91e-02`). State-augmented delay-aware linear controllers certify `cartpole4d` (`dim = 13`), `symplectic4d` (`dim = 14`, plus combined 1-step delay and `1/1024` sensor error at `dim = 18`), and `plaquette4q8d` (`dim = 29`; its combined delay + sensor-error loop at `dim = 37 > 36` is deferred to GPU FP64).
- **Priority (3) Unknown mass and length within a range (`CartPole`):** The shipped 8-ReLU controller on nominal `P` fails all five boxes (`±5%..±25%`, negative SDP margins across all `5/5` boxes). A common Lyapunov matrix `P_robust` and robust linear gain `K_robust` from `solve_robust_lmi` certify CartPole across all `(m_pole, l)` simultaneously up to **`±25%`** (`m_pole in [0.075, 0.125] kg`, `l in [0.375, 0.625] m`, `dim = 21`, `5/5` boxes `±5%..±25%` dual-kernel verified). Simultaneous `±10%` on all three `(M_cart, m_pole, l)` and Quadrotor6D `±5%..±20%` did not certify at the tested LMI scale on CPU (`0/1` and `0/4`).
- **Priority (4A) Larger nonlinear regions:** On `cartpole4d`, linear (unclamped and 2-ReLU clamped) certifies up to **`3x` ellipsoid level** (`6.0%` sampled nonlinearity, `|th| <= 0.354 rad` [exact `0.3532 rad`], `worst_ratio = 0.908`), whereas the CPU-trained 8-ReLU network fails `1x..4x`. On `symplectic4d`, linear unclamped certifies all the way to **`16x` ellipsoid level** (`4x` state amplitude, **`40.1%` sampled cubic nonlinearity**, `worst_ratio = 0.822`, `dim = 13`), whereas 8-ReLU only certifies up to `8x` (`21.2%` sampled nonlinearity for 8-ReLU, `worst_ratio = 0.825` vs linear's `22.8%` nonlinearity and `worst_ratio = 0.823`). **Verdict: even at `40.1%` sampled cubic nonlinearity on `symplectic4d`, linear control beat 8-ReLU on both sampled contraction ratio and certified region size.** (Wider `16/32/48/64`-ReLU GPU-trained networks remain deferred until Colab A100/H100 capacity is available.)

---

## 2. Browser 3-Axis Kernel Cliff & Split-Per-Identity Verification (`forge/lifted_split.py`)

Single-threaded browser verification in `nanoda_lib 0.4.33` (`kernel.wasm`) must fit inside three hard ceilings: **`<= 25 MiB` raw `.ndjson`**, **`<= 256 MB` Wasm linear memory**, and **`<= 5,000 ms` verify time**. Because `Lifted.isZero` evaluates dense integer polynomials `fval q B C` whose quadratic term count scales as `O(D^2)` in lifted dimension `D` (with bit-width `b` per coefficient, `O(b D^2)` work per identity), **Wasm RAM and verify time bind far before raw file size (`<= 3.82 MiB` everywhere)**:

| Certificate (all `0` axioms in `nanoda_lib 0.4.33` & Lean `v4.37.0`) | `dim` | Monolithic raw / RAM / time (`3-axis`) | Split files (`#id`) | Split max raw / RAM / time (`main`, `asm`) (`3-axis`) | Lean `v4.37.0` |
|---|---:|---|---:|---|---:|
| `cartpole4d` (pin `cdd808848d92c6a6...`) | 23 | `2.43 MiB` / `225.1 MB` / `2,385 ms` (**PASS**) | 33 | `1.72 MiB` / `95.9 MB` / `404 ms` (`404`, `206 ms`) (**PASS**) | `1,158 ms` |
| `p1_cartpole4d_linear_31_32` | 13 | `1.77 MiB` / `51.1 MB` / `326 ms` (**PASS**) | 25 | `1.70 MiB` / `21.6 MB` / `145 ms` (`82`, `145 ms`) (**PASS**) | `186 ms` |
| `p2_me_cartpole4d_shipped` (`1/512`) | 25 | `2.35 MiB` / `248.6 MB` / **`6,193 ms` (FAIL time)** | 29 | `1.72 MiB` / `111.1 MB` / `1,049 ms` (`490`, `1,049 ms`) (**PASS**) | `1,388 ms` |
| `p2_me_symplectic4d_shipped` (`1/512`) | 25 | `2.98 MiB` / **`373.9 MB` (FAIL RAM)** / `3,587 ms` | 29 | `1.72 MiB` / `95.9 MB` / `531 ms` (`531`, `233 ms`) (**PASS**) | `2,982 ms` |
| `p2_me_quadrotor6d_shipped` (`1/4096`) | 29 | `2.81 MiB` / **`513.8 MB` (FAIL RAM)** / `2,122 ms` | 29 | `1.72 MiB` / `150.6 MB` / `589 ms` (`589`, `219 ms`) (**PASS**) | `1,489 ms` |
| `p2_me_lindblad2q4d_shipped` (`1/512`) | 31 | `2.87 MiB` / **`326.1 MB` (FAIL RAM)** / `3,825 ms` | 45 | `1.75 MiB` / `98.3 MB` / `689 ms` (`689`, `295 ms`) (**PASS**) | `3,068 ms` |
| `p2_delay1_plaquette4q8d_linear` | 29 | `3.82 MiB` / **`686.9 MB` (FAIL RAM)** / `4,841 ms` | 73 | `1.81 MiB` / `65.9 MB` / `288 ms` (`288`, `181 ms`) (**PASS**) | `4,447 ms` |
| `p2_me_quadrotor3d12d_linear` (`1/512`) | 33 | `2.42 MiB` / `207.3 MB` / `1,815 ms` (**PASS**) | 41 | `1.76 MiB` / `95.4 MB` / `390 ms` (`390`, `170 ms`) (**PASS**) | `1,130 ms` |

**Result:** **5 of 8** higher-dimension proofs **exceeded** the single-threaded browser `256 MB` RAM or `5,000 ms` time limit as monolithic `.ndjson` files (up to `686.9 MB` and `6,193 ms`). Splitting into one pure-`CIC_0` file per identity plus schematic `assembly.ndjson` brought **all 8 / 8** comfortably inside every browser limit (up to **`16.8x` faster** and **`10.4x` lower Wasm RAM** on `p2_delay1_plaquette4q8d_linear`), while keeping `forge/cic0/theory/` (`THEORY_PIN`) completely unchanged and `0` axioms on every file.

---

## 3. Complete Summary of Priorities (1)–(4A) (`41 / 41` Dual-Kernel Certified)

### Priority (1) — CartPole (`FORGE-2` Exact Spec)
- Canonical loop `cartpole4d` (`rho = 31/32, c = 107374, eps = 1073, |d_u| <= 1/1024`, explicit 2-ReLU `±4` clamp, `dim = 23`, `18` ops, `12` safe rows): claim pin **`cdd808848d92c6a6aae5bdc2499b01d19f96ef0cda55ecf0bc3e6f16a1a9a08d`** (bit-for-bit identical to `control/lifted_systems.py::cartpole_loop`).
- Sharpest certified rate: `30/32 (0.9375)` for both shipped 8-ReLU (`dim = 23`, `1,749 ms` nanoda / `1,261 ms` Lean) and best linear Q20 (`dim = 13`, `336 ms` nanoda / `149 ms` Lean). Both fail at `29/32`.

### Priority (2A) — Adversarial Controller Measurement Error (`|e_y| <= delta`, `eps_ratio = 1/16`, except `quadrotor6d` at `rho = 127/128, eps_ratio = 1/8`)
| Plant | Shipped ReLU max certified `delta` (`dim`) | Best Linear max certified `delta` (`dim`) | Verdict |
|---|---:|---:|---|
| `cartpole4d` (`|d_u|<=1/1024`) | `1/512` (`25`, pin `ec2b4ff9cc7dff34...`) | `1/512` (`17`, pin `876c745d863d972e...`) | Tie (linear smaller/faster) |
| `symplectic4d` | `1/512` (`25`) | `1/512` (`17`) | Tie (linear smaller/faster) |
| `lindblad2q4d` | `1/512` (`31`) | `1/512` (`23`) | Tie (linear smaller/faster) |
| `quadrotor6d` (`127/128`, `eps=c/8`) | `1/4096` (`29`, pin `a7d6b4782cc3a1ea...`) | **`1/2048`** (`17`, pin `e573c31069451a65...`) | **Linear (`2x` larger noise)** |
| `plaquette4q8d` (`|d_u|<=1/1024`) | Deferred to GPU FP64 (`dim = 42 > 36`) | Deferred to GPU FP64 (`dim = 37 > 36`) | Both deferred (`dim > 36`) |
| `quadrotor3d12d` (`|d_u|<=1/1024`) | Deferred to GPU FP64 (`dim = 38 > 36`) | **`1/512`** (`33`, pin `9466a5a43bcef94c...`) | Linear certified; ReLU deferred |

### Priority (2B) — 1-Step Delay (`s_{k+1} = f(s_k, u_buf_k), u_buf_{k+1} = pi(s_k, u_buf_k)`)
| Plant | Shipped delay-unaware `rho_lin` | Shipped certified? | Delay-aware Linear certified? (`dim`) | Delay-aware Linear + `1/1024` sensor error? (`dim`) |
|---|---:|---|---|---|
| `cartpole4d` | `1.074` (unstable) | No | **Yes** (`13`, pin `2a7bb8865626b162...`) | No |
| `symplectic4d` | `1.798` (unstable) | No | **Yes** (`14`) | **Yes** (`18`, pin `d195c24989d97bbc...`) |
| `lindblad2q4d` | `2.372` (unstable) | No | No | No |
| `quadrotor6d` | `1.598` (unstable) | No | No | No |
| `plaquette4q8d` | `0.952` (stable) | No (`-7.91e-02`) | **Yes** (`29`, pin `2688443616baf148...`) | Deferred (`dim = 37 > 36`) |
| `quadrotor3d12d` | `1.086` (unstable) | No | No | No |

### Priority (3) — Unknown Mass & Length Within a Range (Exact Dyadic Outer Enclosure)
- **CartPole (`M_cart = 1.0 kg`, unknown `(m_pole, l)` box around `(0.1 kg, 0.5 m)`):**
  - `±5%` (`rho = 31/32`), `±10%` (`rho = 31/32`), `±15%` (`rho = 63/64`), `±20%` (`rho = 63/64`), and **`±25%`** (`m_pole in [0.075, 0.125] kg`, `l in [0.375, 0.625] m`, `rho = 127/128`, `dim = 21`, pin `f985031893b45859...`): **ALL 5 dual-kernel certified** (`nanoda_lib` `822–1,391 ms / 92–94 MB`, Lean `602–833 ms`, `0` axioms) using `solve_robust_lmi` + robust linear gain.
  - Shipped 8-ReLU on nominal `P`: fails all 5 boxes (`0/5`).
  - Simultaneous `±10%` on all 3 `(M_cart, m_pole, l)` and Quadrotor6D `±5%..±20%`: LMI feasible, but lifted SDP relaxation did not certify at the fixed CPU ellipsoid scale (`0/1` and `0/4`).

### Priority (4A) — Larger Nonlinear Regions (`0.00 CU`)
- **`cartpole4d`:** Linear unclamped & 2-ReLU clamped both certify at `1x` (`2.0%` nl), `2x` (`4.0%` nl), and **`3x`** (`6.0%` nl, pin `9ba258ea1e567eee...`, `dim = 12`, `553 ms` nanoda / `287 ms` Lean); fail at `4x` (`8.1%` nl). CPU-trained 8-ReLU fails `1x..4x`.
- **`symplectic4d`:** Linear unclamped certifies at `1x`, `2x`, `4x`, `8x`, and **`16x`** (`40.1%` sampled cubic nonlinearity, `worst_ratio = 0.822`, pin `7cd71efddf2f967c...`, `dim = 13`, `789 ms / 48.5 MB` nanoda, `395 ms` Lean); linear clamped certifies `1x..8x`; 8-ReLU certifies `4x` (`10.7%` sampled nl, `worst_ratio = 0.826`) and **`8x`** (`21.2%` sampled nl, `worst_ratio = 0.825`, pin `2ab32338d2663e74...`, `dim = 21`, `1,484 ms / 221.6 MB` nanoda, `1,074 ms` Lean) and fails `16x`.
- **`lindblad2q4d`:** Linear unclamped & clamped certify `1x` (`7.9%` nl); all fail at `2x` (`15.5%` nl).
- **`quadrotor6d`:** Neither `fit_best_linear_controller` (`lin_u`/`lin_c`) nor CPU-trained 8-ReLU certified at `1x` under `rho = 31/32, eps_ratio = 1/64` (as noted in Priority 2A, the gentler `shipped_local_linear_k` does certify `quadrotor6d` at `1x` under `rho = 127/128, eps_ratio = 1/8` up to `delta = 1/2048`).

---

## 4. Assumptions, Scope Limits & What Remains Deferred to GPU FP64

- **Kernel axioms vs. physical/model assumptions:** All `41` standalone `.ndjson` closures (and all split per-identity + `assembly.ndjson` closures) use **strictly zero axioms (`[]`)** in both `nanoda_lib 0.4.33` and empty-environment Lean `v4.37.0`. What is assumed in the models (not proved about physical hardware): idealised discrete-time ZOH polynomial plant equations (cubic `sin`, quadratic `cos`, viscous damping, constant upright CartPole inertia denominator), bounded disturbances strictly inside their declared dyadic intervals (`Op.inp`), ideal execution without unmodelled continuous inter-sample motion, dry/unmodelled friction, rail stops, unmodelled delays beyond the explicit 1-step state buffer, or hardware faults.
- **Deferred to Colab A100/H100 FP64 (zero GPU spend in this handover):**
  1. Pilot (`<= 9.0 CU`, `docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md`): `6/6` GPU/CPU SDP parity + `32`-ReLU CartPole speedup + `B = 24` batched throughput.
  2. Priority (4B) width scaling (`H = 8, 16, 24, 32, 48, 64` ReLU) and `dim > 36` deferred sensor-noise / combined-delay loops (`plaquette4q8d` linear `dim = 37`, shipped `dim = 42`, and delay+noise `dim = 37`; `quadrotor3d12d` shipped `dim = 38`), plus measuring the exact `H` where even a single split `main` identity crosses `5,000 ms` in `kernel.wasm`.

## 5. Reproduction Commands

```bash
python3 -m unittest tests/test_lifted_sdp_batch.py tests/test_lifted_harder.py tests/test_lifted_split.py tests/test_gpu2_controller_sweep.py -v
python3 -m campaigns.gpu2_controller_sweep local-cpu --out /tmp/gpu2_local_cpu_summary.json
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```
