# GPU-2 Local RTX 5090 Receipt — Pure-Stdlib PTX 8.0 FP64 Batched Lifted-SDP Search, Harder Plant Conditions, `32`–`48` ReLU CartPole, Browser 3-Axis Cliff & Linear-Projection Honesty Control (`0.00 CU`)

- **Date:** `2026-12-31`
- **Lane / Repo / Branch:** `GPU-2` in `physproof-forge` (`gemini/r6-gpu-2-local`, merged with `origin/main` `1bee717`, building on landed CPU handover `39172a1`)
- **Pre-Registered Protocol:** `docs/research/2026-12-31_gpu2_local_rtx5090_protocol.md` (committed ahead of all local GPU runs at `585304f3228f272c6fb47f1b0846059fdc1f4296`)
- **Compute Spend & Hardware:** **`0.00 CU`** cloud spend — executed on a local workstation NVIDIA GeForce RTX 5090 Laptop GPU (`sm_120`, `23.46 GiB` VRAM) via pure-stdlib CUDA Driver API (`libcuda.so.1` PTX 8.0 JIT, strict IEEE-754 `f64` [`fma.rn.f64`, zero `.f32`/`.f16`/`.bf16`/`.tf32`/`mma.sync`, zero `torch`, zero `nvcc`]). Executed once on this machine; every exact certificate was independently checked by both formal kernels.
- **Machine-Readable Raw Receipts (Zero PII, All Validated by `assert_local_gpu_receipt_valid`):**
  1. Pilot (`4/4` `GO`, `7/7` dual-kernel zero-axiom verified): `docs/research/2026-12-31_gpu2_local_rtx5090_pilot_receipt.json` (`15,004` bytes, SHA-256 `4e49befdb2fa0ff5f3d7b2816466e450a800cb6e645fd5f2b3538b95db1d06d0`)
  2. Full P2–P4 Campaign (`39/40` dual-kernel zero-axiom verified + `1` Lean-only zero-axiom `H = 48` ReLU CartPole, `36` pairwise comparisons): `docs/research/2026-12-31_gpu2_local_rtx5090_campaign_receipt.json` (`90,920` bytes, SHA-256 `ed739bc7504946c5e4618c6b4fa0aa10c6588551c816b34b47c8016070619212`)
  3. Linear-Projection Honesty Control + Pilot `H = 32` `30/32` Rate Check (`6/6` dual-kernel zero-axiom verified): `docs/research/2026-12-31_gpu2_local_rtx5090_linear_control_receipt.json` (`9,460` bytes, SHA-256 `6c8a923552a4446f221cfef662ab68448512a7c9d0ccf9658e9a21a3ab4f24fb`)
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every GPU SDP solve, LMI solve, neural training step, linear projection, sampled worst-case contraction ratio (`worst_ratio`), nonlinearity fraction (`nonlin_frac`), and linearized spectral radius is strictly outside the formal trust base (`computed_not_proved`). Only rounded exact integer certificates checked by `Lifted.safe_of_check` with **zero axioms (`[]`)** in empty-environment Lean `v4.37.0` and a second independent kernel (unmodified `nanoda_lib 0.4.33` `kernel.wasm`) are reported as kernel-verified theorems of the idealised discrete-time lifted models.

---

## 1. Executive Summary & Honest Neural-vs-Linear Verdict

We added two pure-stdlib modules (`pyproject.toml` `[project].dependencies = []`):
- **`control/lifted_sdp_cuda.py`** — Zero-dependency `libcuda.so.1` PTX 8.0 strict IEEE-754 `f64` sparse rank-2 Gram-matrix Schur-complement + blocked lower-triangular Cholesky (`potrf` + `trsm` + tiled `32x32` `syrk`) + triangular solver, wired cleanly as `backend="cuda_ptx"` in `control/lifted_sdp_batch.py` (leaving `assert_fp64_gpu_allowed` for Colab A100/H100 completely unchanged), with fail-closed PTX precision, parity, and receipt guards (`+5` killed guard mutants).
- **`campaigns/gpu2_local_rtx5090_sweep.py`** (plus equilibrium-preserving paired-ReLU warm-start trainer `train_warmstart_mlp_controller` in `control/lifted_harder.py`) — Reproducible `pilot` and `campaign` CLI covering all remaining Charter §4.2 items across all six plants (`cartpole4d`, `symplectic4d`, `lindblad2q4d`, `quadrotor6d`, `plaquette4q8d`, `quadrotor3d12d`).

### Counts (Certificate Count Strictly Separated from Pairwise Comparison Count)
- **Kernel-verified certificates produced in this local RTX 5090 run (`0.00 CU`):** **`52` dual-kernel zero-axiom verified certificates** (`7` pilot + `39` campaign + `6` linear-projection control / pilot `30/32`, all `0` axioms `[]` in both empty-environment Lean `v4.37.0` and unmodified `nanoda_lib 0.4.33`) plus **`1` Lean-only zero-axiom verified certificate** (`H = 48` ReLU CartPole, `dim = 63`, `73,255 ms` in Lean `v4.37.0`, `0` axioms, where both monolithic and split `kernel.wasm` hit the 32-bit Wasm 4 GiB memory ceiling).
- **Distinct neural-vs-linear pairwise comparisons recorded:** **`36` pairwise comparisons** across Priorities `P2A`, `P2B`, `P3`, `P4A`, and `P4B` (not `52` comparisons).

### Honest Comparison Against the Best Linear Controller (Including the `5/5` Linear-Projection Catch)
**None of the tested 1-hidden-layer ReLU networks (shipped `5`–`12` ReLU or warm-started `8`–`64` ReLU trained as described below) outperformed the best linear controller found for the same plant and condition once linear gains were tuned equally:**

1. **Initial campaign tally (`36` pairwise comparisons against default LQR/LMI linear gains):** `17` linear wins, `6` ties, `8` both failed, and **`5` apparent neural wins** (`4` in `P2B` 1-step delay: `cartpole4d`, `symplectic4d`, `plaquette4q8d`, `quadrotor3d12d`; and `1` in `P3`: `quadrotor6d` `±10%` mass & arm length).
2. **Linear-projection honesty control (`2026-12-31_gpu2_local_rtx5090_linear_control_receipt.json`):** For all `5` apparent neural wins, we extracted the pure linear least-squares fit `K_lsq` (`0` ReLUs) of the winning `8`-ReLU network on `2,000` ellipsoid samples (`relative nonlinear deviation 0.12%–4.01%`) and tested `K_lsq` on the **exact same Lyapunov matrix** (`P_delay` / `P_robust`):
   - **All `4/4` `P2B` 1-step delay apparent wins collapsed:** `K_lsq` matched or beat `mlp8`'s sampled worst ratio on every plant (`cartpole4d` `0.9099` vs `0.9099`; `symplectic4d` `0.9186` vs `0.9186`; `plaquette4q8d` `0.7528` vs `0.7529`; `quadrotor3d12d` `0.8283` vs `0.8288`) and **dual-kernel certified `31/32` on all `4/4` plants** (including `12D` `quadrotor3d12d` at `dim = 21` vs `mlp8`'s `dim = 29`).
   - **The `1/1` `P3` `quadrotor6d ±10%` apparent win collapsed:** `K_lsq` (`nl_dev = 2.17%`) **dual-kernel certified `quadrotor6d ±10%` at `dim = 18`** (vs `mlp8`'s `dim = 26`), with `0` axioms in both kernels (`1,984 ms / 93.6 MB` monolithic Wasm, `998 ms` Lean).
   - **Pilot `32`-ReLU CartPole (`seed = 2058`, `dim = 47`) sharpest rate:** certified down to `rho = 30/32 (0.9375)` (dual-kernel verified, `0` axioms) and failed at `29/32` (`-6.94e-04`) — the exact same sharpest rate as the best linear controller (`dim = 13`), with higher sampled worst ratio (`0.9118` vs `0.9069`).
3. **Verdict:** After the linear-projection control, **genuine nonlinear neural wins drop from `5/36` to `0/36`**. Adam's minimax optimization on the `8`-ReLU networks had simply improved the *linear* feedback gain relative to the initial LQR/LMI heuristic; discarding the ReLUs kept 100% of the gain with smaller dimension and faster, lower-memory proofs. Deeper, differently trained, or non-polynomial/saturated regimes outside this sweep were not tested.

---

## 2. Pre-Registered Pilot Results (`4 / 4` `GO`, `0.00 CU`)

All four pre-registered checks in `docs/research/2026-12-31_gpu2_local_rtx5090_protocol.md` passed (`pilot_go_checks_passed == 4`, `wall_s = 714.54 s`):

1. **`check1_fp64_ptx_lock` (PASS):** `assert_strict_fp64_ptx_source` passed (`0` `.f32`/`.f16`/`.bf16`/`.tf32`/`mma.sync` ops), RTX 5090 (`sm_120`, `23.46 GiB`) PTX JIT compiled cleanly, and negative self-tests rejected forbidden `.f32`/`.tf32`/`mma.sync` PTX and `NaN` parity.
2. **`check2_calibration_parity` (PASS):** All `6/6` existing plants matched pure-stdlib `control/lifted_sdp.py` with **max relative error `6.83e-09 <= 1e-4`** (`cartpole4d` `4.08e-09`, `symplectic4d` `1.22e-10`, `lindblad2q4d` `6.83e-09`, `quadrotor6d` `6.20e-09`, `plaquette4q8d` `9.64e-10`, `quadrotor3d12d` `4.15e-09`), and all `6/6` rounded certificates passed dual-kernel zero-axiom verification (`nanoda_lib 0.4.33` + Lean `v4.37.0`).
3. **`check3_relu32_cartpole` (PASS):** On `32`-ReLU CartPole (`dim = 47`, `|d_u| <= 1/1024`, explicit `±4` clamp, claim pin `7e18761b49237b09...`):
   - Main SDP timing benchmark (`m = 2,357` base unsectored facts, `35` iterations, `gpu_margin_t = -6.28e-03`): **`1.215 s` on RTX 5090 FP64 PTX** vs `79.933 s` measured 1-iteration CPU `lifted_sdp.py` (`2,797.66 s` extrapolated) = **`2,303.49x` speedup** (`>= 10x` gate).
   - Full sectored `find_certificate_fast` (`full_cert_s = 159.192 s`, `2,366` facts) found a positive-margin solution and rounded to an exact integer certificate (`main_terms = 3,537`, `max_b = 320`, `max_w = 47`) accepted with **`0` axioms** by both empty-environment Lean `v4.37.0` (`32,965 ms`) and `nanoda_lib 0.4.33` (monolithic `5.98 MiB / 3,644.1 MB / 34,148 ms`; `29`-file split `1.74 MiB / 1,511.7 MB / 8,511 ms`).
4. **`check4_batch24` (PASS):** `B = 24` simultaneous `quadrotor3d12d` safety SDPs completed in **`0.30 s`** (`<= 10.0 s` gate) with **`24/24` positive margins** (`min_margin = 5.29e-04`).

---

## 3. CartPole Width Scaling (`H = 0..64` ReLU) & Exact Browser 3-Axis Kernel Cliff

Single-threaded browser verification in `nanoda_lib 0.4.33` (`kernel.wasm`) must satisfy **`<= 25 MiB` raw**, **`<= 256 MB` Wasm linear memory**, and **`<= 5,000 ms` verify time**. Across CartPole (`rho = 31/32, c = 107374, eps = 1073, |d_u| <= 1/1024`, explicit 2-ReLU `±4` clamp, `max_b = 313..321` bits), raw file size stays `<= 6 MiB` everywhere while **Wasm RAM binds first, followed by verify time, and finally the 32-bit Wasm 4 GiB linear-memory ceiling**:

| CartPole Controller (`rho = 31/32`) | `dim` | `main_terms` (`max_b`) | Claim Pin (16 hex) | Monolithic `kernel.wasm` raw / RAM / time (`3-axis`) | Split (`29` ids) max raw / RAM / time (`main`, `asm`) (`3-axis`) | Lean `v4.37.0` (`0` ax) |
|---|---:|---:|---|---|---|---:|
| Linear (`H = 0`) | 15 | `161` (`313`) | `88d9a643ad29c88f` | `1.89 MiB` / `92.1 MB` / `980 ms` (**PASS**) | `1.71 MiB` / `26.1 MB` / `307 ms` (`265`, `307 ms`) (**PASS**) | `490 ms` |
| `H = 8` ReLU | 23 | `525` (`318`) | `db76eed4f01ef244` | `2.40 MiB` / `223.8 MB` / `2,016 ms` (**PASS**) | `1.72 MiB` / `93.3 MB` / `543 ms` (`543`, `193 ms`) (**PASS**) | `2,384 ms` |
| `H = 16` ReLU | 31 | `1,209` (`319`) | `f59529d727dd3f50` | `3.24 MiB` / **`696.8 MB`** / **`7,637 ms`** (FAIL) | `1.72 MiB` / **`294.2 MB`** / `1,767 ms` (`1,767`, `171 ms`) (FAIL RAM) | `7,150 ms` |
| `H = 24` ReLU | 39 | `2,213` (`321`) | `c5fd1364b5988303` | `4.40 MiB` / **`1,764.1 MB`** / **`19,547 ms`** (FAIL) | `1.73 MiB` / **`725.6 MB`** / `2,757 ms` (`2,757`, `303 ms`) (FAIL RAM) | `14,846 ms` |
| `H = 32` ReLU (pilot `seed=2058`) | 47 | `3,537` (`320`) | `7e18761b49237b09` | `5.98 MiB` / **`3,644.1 MB`** / **`34,148 ms`** (FAIL) | `1.74 MiB` / **`1,511.7 MB`** / **`8,511 ms`** (`8,511`, `206 ms`) (FAIL both) | `32,965 ms` |
| `H = 48` ReLU | 63 | `7,145` (`321`) | `4f55b61fa237e6ab` | **Wasm32 4 GiB trap** (`RuntimeError: unreachable`) | **Wasm32 4 GiB trap** on `id_main` (`RuntimeError: unreachable`) | **`73,255 ms` (PASS)** |

- **Uncertified campaign seeds:** In `P4A`, `H = 32` (`seed = 5032`, `dim = 47`) hit iteration limit at `-4.30e-05` (`40.5 s`; pilot `seed = 2058` certified at both `31/32` and `30/32`), and `H = 64` (`seed = 5064`, `dim = 79`, `8,798` terms) hit iteration limit at `-2.23e-03` (`419.1 s`).
- **Two-parameter cliff mechanism (`O(b * dim^2)`):** Because CartPole integer identities carry `max_b ~ 320` bits, split verification crosses the `256 MB` browser RAM wall between `dim = 29` (`P3` `8`-ReLU CartPole, `151.3–156.6 MB`) and `dim = 31` (`H = 16`, `294.2 MB`), and crosses `5,000 ms` between `H = 24` (`2,757 ms`) and `H = 32` (`8,511 ms`), before both monolithic and split hit the hard 32-bit Wasm 4 GiB limit at `H = 48` (`dim = 63`, while native 64-bit Lean `v4.37.0` verifies `H = 48` in `73.3 s` with `0` axioms). Across the campaign, per-identity splitting rescued **`13` of `18` split-tested monolithic-failing certificates** (`20` monolithic-failing total; `2` were not split-tested) back inside **all 3 browser ceilings** — `4` on `317–320`-bit CartPole `P3` (`dim = 29`) plus `9` on smaller-bit-width plants (`max_b = 73..252`), including `plaquette4q8d` at `dim = 42` (`116.6 MB / 1,049 ms`), `quadrotor3d12d` at `dim = 38` (`119.1 MB / 1,428 ms`), and `symplectic4d` `16x` `16`-ReLU at `dim = 29` (`196.3 MB / 1,288 ms`). It also rescued `symplectic4d` `16x` `32`-ReLU (`dim = 45`, `max_b = 244`) from a Wasm32 monolithic crash to a verified `0`-axiom split proof (`1,017.8 MB / 3,757 ms`, Lean `18,658 ms`).

---

## 4. Complete Priorities `P2A`, `P2B`, `P3`, and `P4B` Results

### Priority `P2A` — Previously Deferred `dim > 36` Measurement Error Loops (`|e_y| <= delta`, `|d_u| <= 1/1024`, `eps = c/16`)
| Plant | Shipped ReLU max `delta` (`dim`, pin) | Best Linear max `delta` (`dim`, pin) | Monolithic -> Split `kernel.wasm` (`ok3`) | Verdict |
|---|---|---|---|---|
| `plaquette4q8d` | `1/256` (`42`, `c7f1f0a7ea3f3eb6`) | `1/256` (`37`, `a2b39b8560b73516`) | Shipped: `778.9 MB / 9,495 ms` -> **`116.6 MB / 1,049 ms` (PASS)**; Linear: `411.4 MB / 5,041 ms` -> **`98.6 MB / 789 ms` (PASS)** | **Tie** (linear smaller/faster) |
| `quadrotor3d12d` | `1/1024` (`38`, `d1387dc26b206109`) | **`1/512`** (`33`, `78d0b3f25e5a8b0a`) | Shipped: `425.4 MB / 8,826 ms` -> **`119.1 MB / 1,428 ms` (PASS)**; Linear: mono PASS (`206.1 MB / 2,933 ms`) | **Linear (`2x` larger noise)** |

### Priority `P2B` — 1-Step Delay (All 6 Plants: Initial Linear vs Delay-Aware `8`-ReLU vs Linear Projection `K_lsq` on Same `P_delay`)
| Plant | Initial Linear `rho` (`wr`, `dim`) | Delay-Aware `8`-ReLU `rho` (`wr`, `dim`) | Pure Linear `K_lsq` `rho` (`wr`, `dim`, `nl_dev`) | Verdict After `K_lsq` Control |
|---|---|---|---|---|
| `cartpole4d` | `31/32` (`0.9192`, `13`) | `31/32` (`0.9099`, `21`) | **`31/32` (`0.9099`, `13`, `0.15%`, pin `02163d052360c2fa`)** | **Linear ties/beats (smaller `dim`)** |
| `symplectic4d` | `31/32` (`0.9271`, `14`) | `31/32` (`0.9186`, `22`) | **`31/32` (`0.9186`, `14`, `0.12%`, pin `2d1615289cf28f7e`)** | **Linear ties/beats (smaller `dim`)** |
| `plaquette4q8d` | `31/32` (`0.7632`, `29`) | `31/32` (`0.7529`, `37`) | **`31/32` (`0.7528`, `29`, `3.37%`, pin `ff4a0aeece10435a`)** | **Linear beats (`0.7528 < 0.7529`, split `66.3 MB / 513 ms`)** |
| `quadrotor3d12d` | `63/64` (`0.8832`, `21`) | `31/32` (`0.8288`, `29`) | **`31/32` (`0.8283`, `21`, `4.01%`, pin `e05bbc03ae8a8ba7`)** | **Linear beats (`31/32`, `0.8283 < 0.8288`, `dim=21`)** |
| `lindblad2q4d` | Failed (`wr=0.887`) | Failed (`wr=0.883`) | — | Both failed |
| `quadrotor6d` | Failed (`wr=0.903`) | Failed (`wr=0.841`) | — | Both failed |

- **Previously deferred `plaquette4q8d` combined 1-step delay + `1/1024` sensor error (`dim = 37`, pin `f7e37e1c221ee3c3`):** **Dual-kernel certified (`0` axioms)** — monolithic failed (`771.6 MB / 11,105 ms`), split (`73` ids) **PASSED all 3 browser axes (`106.1 MB / 1,120 ms`)**, Lean `7,360 ms`.

### Priority `P3` — Unknown Mass & Length Within a Range (Exact Same Common Lyapunov Matrix `P_robust`)
- **CartPole `(m_pole, l)`:**
  - `±10%`, `±20%`, `±25%`: Both robust linear (`dim = 21`) and robust `8`-ReLU on `P_robust` (`dim = 29`; all `3` rescued to browser-safe by split: `151.3–155.0 MB / 786–1,871 ms`) dual-kernel certified (`tie`).
  - **`±30%`** (`m_pole in [0.07, 0.13] kg`, `l in [0.35, 0.65] m`, `rho = 127/128, eps = c/32`, pin `7b7ad3a1a2c2482c`): **Robust linear dual-kernel certified (`dim = 21`, `92.3 MB / 864 ms` mono, `521 ms` Lean)**; `8`-ReLU failed (**Linear wins**).
- **CartPole all three `(M_cart, m_pole, l)` simultaneously:**
  - **`all3_pm05` (`±5%`, pin `b2d23b4be78fc28a`):** Both linear (`dim = 21`) and `8`-ReLU on `P_robust` (`dim = 29`, split `156.6 MB / 1,020 ms`) dual-kernel certified (`tie`).
  - **`all3_pm10` (`±10%`, `rho = 127/128, eps = c/16`, pin `6b0b4e40dc9c5c25`):** **Robust linear dual-kernel certified (`dim = 21`, `92.8 MB / 1,260 ms` mono, `983 ms` Lean)**; `8`-ReLU failed (**Linear wins**).
- **Quadrotor6D unknown mass & arm length `(m, L)`:**
  - **`pm05` (`±5%`, `rho = 63/64, eps = c/16`, pin `d2940bdb19ab63df`):** Both robust linear (`dim = 18`, `88.7 MB / 550 ms`) and `8`-ReLU on `P_robust` (`dim = 26`, split `90.1 MB / 756 ms`) dual-kernel certified (`tie`).
  - **`pm10` (`±10%`, `rho = 127/128, eps = c/16`):** Initial LMI linear failed while `8`-ReLU on `P_robust` certified (`dim = 26`, pin `fc73ce909772eee6`, split `92.4 MB / 363 ms`), **but linear-projection control `K_lsq` (`nl_dev = 2.17%`) immediately dual-kernel certified `pm10` at `dim = 18` (pin `ed07c926beea6136`, `93.6 MB / 1,984 ms` mono, `998 ms` Lean)**.
  - **`pm15` & `pm20`:** Both linear and `8`-ReLU failed at `level = 1/2`.

### Priority `P4B` — Larger Nonlinear Regions (Warm-Started `16`-ReLU & `32`-ReLU vs Best Linear)
- **`cartpole4d` `3x` (`6.0%` nl) & `4x` (`8.1%` nl):** Linear certified `3x` (`dim = 12`, `wr = 0.908`), while both `16`-ReLU and `32`-ReLU failed `3x` and all failed `4x`.
- **`symplectic4d` `8x` (`22.8%` cubic nl) & `16x` (`40.1%` cubic nl):** Linear (`dim = 13/15`, `wr = 0.823 / 0.822`), **`16`-ReLU (`dim = 29`, `wr = 0.825 / 0.823`, BOTH split browser-PASS at `199.1 MB / 1,827 ms` and `196.3 MB / 1,288 ms`)**, and **`32`-ReLU (`dim = 45`, `wr = 0.825 / 0.824`, `x16` pin `18de19ab223c3a92` rescued from Wasm32 monolithic crash by split at `1,017.8 MB / 3,757 ms`, Lean `18,658 ms`)** ALL dual-kernel certified — and linear beat both `16`-ReLU and `32`-ReLU on sampled contraction ratio, dimension, and verification cost at every level.
- **`lindblad2q4d` `1x`/`2x` & `quadrotor6d` `1x`/`2x`:** Linear certified `1x` on both (`lindblad2q4d` `wr = 0.757`; `quadrotor6d` at `127/128, eps = c/8`, `wr = 0.745`), while `16`-ReLU failed `1x` and all failed `2x`.

---

## 5. Assumptions, Scope Limits & Reproduction

- **Kernel axioms vs. physical/model assumptions:** All `52` dual-kernel closures (and the `1` Lean-only `H = 48` CartPole closure) use **strictly zero axioms (`[]`)**. Every model assumption remains identical to the lifted framework: idealised discrete-time ZOH polynomial equations (cubic `sin`, quadratic `cos`, viscous damping, constant upright CartPole inertia denominator), bounded dyadic disturbances inside declared intervals, and no unmodelled inter-sample dynamics, dry friction, rail stops, or hardware faults. Nothing is proved about physical hardware.
- **Split-proof statement semantics:** Each standalone per-identity `.ndjson` proves `Exists (fun p : Lifted.Prf => Lifted.proves ... p = Bool.true)` with `0` axioms; `assembly.ndjson` proves the closed `0`-axiom implication `(h_0 : ...) -> ... -> Lifted.Claim S` from `Lifted.safe_of_check` only conditionally on all identity files, checked bit-for-bit by `forge/lifted_split.py::verify_split_bundle_consistency`.
- **Reproduction commands (use a fresh `tempfile.mkdtemp()` output directory; serialize local GPU runs with `flock` if sharing a workstation GPU):**

```bash
python3 -m unittest tests.test_lifted_sdp_cuda tests.test_lifted_sdp_batch tests.test_lifted_harder tests.test_lifted_split tests.test_gpu2_controller_sweep -v
python3 -m campaigns.gpu2_local_rtx5090_sweep pilot --out <pilot_out.json>
python3 -m campaigns.gpu2_local_rtx5090_sweep campaign --out <campaign_out.json>
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```
