# GPU-3 Pre-Registered Pilot Specification — Numerical Counterexample Attacks on Round-6 Statements & Open Conjectures

- **Lane:** `GPU-3` (`physproof-forge`)
- **Pre-Registered At:** `2026-12-30T23:35Z` (written strictly prior to any Colab GPU rental)
- **Pilot Compute Ceiling:** `<= 10.0 CU` (hard session abort at `<= 10.0 CU`, `<= 45 min` TTL; routed through `campaigns/r6_gpu_queue.py::R6GpuQueue` and `campaigns/paid_session.py::PaidSession`)
- **Account & Hardware Policy:** `U1` first (`A100` or `H100` only for FP64 `JAX_ENABLE_X64=1`; `T4`/`L4`/`G4`/`TPU` forbidden for FP64). Reserves (`5,500 CU`: `3,500 U1 + 1,000 U2 + 1,000 U3`) stay untouched in every case. Strictly at most one telemetry stream per run, labelled `U1`/`U2`/`U3` only (zero PII, zero balances).
- **Lane Ceiling (Post-Pilot, Contingent on GO):** `800.0 CU` upper limit (not a target; unused ceiling returns to the Round-6 pool).
- **Kernel Authority:** `0` (`KERNEL_AUTHORITY == 0`). A GPU never proves anything; every output is an exact rational witness independently checked in stock Lean `v4.37.0`, or a receipt line explicitly labelled `"NO_COUNTEREXAMPLE_FOUND (computed, not proved — never evidence for a proof)"`.

---

## 1. Question

Does the Round-6 numerical counterexample attack engine (`campaigns/r6_statement_falsifier.py`, extending `campaigns/conjecture_falsifier.py` and `forge/falsifier_sim_hook.py`) reliably:
1. Discover numerical counterexamples in small/finite dimensions across the four numerically testable Round-6 statement domains (`CHAIN-1` finite-dimensional convex ball/GPT correlation tables, `CHAIN-2` finite-dimensional Gleason frame functions, `CHAIN-6` 4D de Sitter causal-diamond volume and Benincasa–Dowker curvature limit, and `FORGE-2` 4D discrete CartPole ZOH trajectories and safety regions);
2. Snap continuous FP64 hits into exact rational witnesses (`Fraction` / LLL);
3. Obtain independent exact kernel confirmation in stock Lean `v4.37.0` (`0 sorry`, standard axioms only, zero `native_decide`); and
4. Deliver genuine FP64 GPU acceleration (`>= 10x`) over local CPU sufficient to justify Colab GPU rentals?

---

## 2. Pre-Registered Pilot Benchmark Battery

### A. Four Planted-Bug Negative Controls (Must Break & Verify in Stock Lean `v4.37.0`)
| Control ID | Domain | Planted Defect | Exact Attack & Lean Confirmation Target |
|---|---|---|---|
| `PILOT-NEG-1` | `CHAIN-1` (Ball/GPT tables) | Claim every bipartite 3-ball product-positive correlation table lies in the 2-qubit PSD cone | Search `[-1, 1]^3` diagonal tables minimizing Bell eigenvalues; snap exact rational `t` with product-effect positivity and `min_eig < 0`, confirmed in Lean `v4.37.0`. |
| `PILOT-NEG-2` | `CHAIN-2` (Gleason frames) | Drop `d >= 3` to `d = 2` | Search non-quadratic `pi/2`-antiperiodic frame perturbations `1/2 + c_1 cos(2 theta) + c_3 cos(6 theta)`; prove non-quadraticity on exact rational Pythagorean rays `(1,0), (0,1), (3/5,4/5), (5/13,12/13)` in Lean `v4.37.0`. |
| `PILOT-NEG-3` | `CHAIN-6` (4D de Sitter BD limit) | Plant wrong curvature sign (`+6 H^2` instead of `-6 H^2`) on constant-field BD4D limit | Check exact Taylor volume expansion `c_2 = -1/6` and Gauss–Legendre quadrature approaching `-6 H^2`; confirm `-6 H^2 != +6 H^2` in Lean `v4.37.0`. |
| `PILOT-NEG-4` | `FORGE-2` (4D CartPole ZOH) | Detune controller (`u = 0`) while claiming invariance of certified ellipsoid `{V(s) <= c}` | Roll out exact discrete 4D CartPole ZOH trajectories from states inside `{V <= c}`, snap exact `Q20` initial state `s_0` escaping `{V <= c}`, confirm exact rational replay in Lean `v4.37.0`. |

### B. Four True Positive Controls (Must Yield `0 / 4` False-Positive Refutations)
| Control ID | Domain | Valid Statement Under Attack | Required Outcome |
|---|---|---|---|
| `PILOT-POS-1` | `CHAIN-1` | Genuine 2-qubit density matrix table (`nTableMatrix >= 0`) | `NO_COUNTEREXAMPLE_FOUND` (`0` breaches) |
| `PILOT-POS-2` | `CHAIN-2` | `d = 3` quadratic frame `f(u) = <u, rho u>` on rational 3D rays | `NO_COUNTEREXAMPLE_FOUND` (`0` breaches) |
| `PILOT-POS-3` | `CHAIN-6` | Exact 4D de Sitter constant-field limit `-6 H^2` | `NO_COUNTEREXAMPLE_FOUND` (`0` breaches) |
| `PILOT-POS-4` | `FORGE-2` | Certified safe CartPole Q4.11 controller inside `{V(s) <= c}` | `NO_COUNTEREXAMPLE_FOUND` (`0` breaches) |

---

## 3. Pre-Registered GO / STOP Rules

- **GO Threshold (all criteria required to unlock post-pilot Colab GPU spend):**
  1. Total pilot spend `<= 10.0 CU` on `U1` (`A100`/`H100`, `JAX_ENABLE_X64=1`) with confirmed clean `PaidSession` teardown and `0` PII/balance leaks;
  2. `4 / 4` (`100%`) of `PILOT-NEG-1..4` discovered numerically, snapped to exact rationals, and independently verified in stock Lean `v4.37.0` (`0 sorry`, standard axioms only);
  3. `0 / 4` false-positive refutations on `PILOT-POS-1..4`;
  4. Measured FP64 GPU throughput `>= 10x` local CPU baseline.
- **STOP Threshold (any single trigger halts Colab GPU spend for GPU-3):**
  1. Planted-bug recall `< 4 / 4`, or any false-positive refutation on `PILOT-POS-1..4`;
  2. FP64 Colab GPU speedup `< 5x` local CPU baseline (keep attacks on local CPU/GPU at `0.00 CU`);
  3. Pilot cost exceeds `10.0 CU` or encounters any unconfirmed teardown;
  4. **Phase-2 Open-Conjecture Gate:** After Phase-1 attacks finish, if a literature pre-check finds `0` genuinely open, finite-dimensional numerically falsifiable conjectures named in `PhysProof`, stop Colab GPU spending at `0.00 CU` and release the remaining ceiling (`800.0 CU`) back to the Round-6 pool.
