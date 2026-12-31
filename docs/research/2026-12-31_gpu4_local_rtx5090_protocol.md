# GPU-4 Local RTX 5090 Pre-Registered Protocol — Exact Sums Over Layered Orders (`(6, 12, 6)` at `\theta = \pi` and Full `n <= 20` at 33 Couplings)

- **Lane:** `GPU-4` (Exact Sums Over Layered Orders — for `CHAIN-7`)
- **Repository / Branch:** `physproof-forge` (`gemini/r6-gpu-4-local`, based on `297e4c2`)
- **Hardware & Cloud Cost:** Local NVIDIA GeForce RTX 5090 GPU (`24 GiB` VRAM, compute capability `12.0`), zero external Python dependencies (`dependencies = []`, pure Python stdlib `ctypes` calling `libcuda.so.1` PTX 8.0 JIT, serialized via local GPU flock), **`0.00 CU` cloud spend**.
- **Epistemic Boundary:** Every output is strictly **`computed, not proved`** (`kernel_authority == 0`, `epistemic_label == "computed_not_proved"`). Finite-size exact integer computations do not prove or disprove asymptotic `n -> \infty` scaling theorems.

## 1. Exact Mathematical Targets (Matching `PhysProof` Lean Definitions)

Using the exact 4D Benincasa–Dowker integer action from `PhysProof/Foundations/Pregeometry/ThreeLayerOscillatingSum4D.lean` and `FullThreeLayerOscillatingSum4D.lean`,

$$M(R, S) = (a + b + c) - |R| - |S| + \sum_{x \in A, y \in C} w\!\left(\sum_{v \in B} R_{x,v} S_{v,y}\right), \qquad w = (0 \mapsto -1,\; 1 \mapsto 9,\; 2 \mapsto -16,\; 3 \mapsto 8,\; \ge 4 \mapsto 0),$$

this run completes the two exact integer targets left open in [`2026-12-30_gpu4_layered_order_sums_cpu_receipt.md`](2026-12-30_gpu4_layered_order_sums_cpu_receipt.md):

1. **Balanced `k = 6` layered sum `Z_{\text{layered}}(6, 12, 6; \pi)` (`n = 24`, `2^{144}` fixed-layer orders, `787,586` canonical `S_4 \times S_{12}` orbits, `689,143,002` expanded rows):**
   - Exact integer arithmetic modulo `7` distinct 30-bit primes `p < 2^{30}` (`5` reconstruction primes with product `1.427 \times 10^{45} > 2 \cdot 2^{144}` plus `2` independent 30-bit check primes).
   - Primary engine: pure-integer 1-bit binary Tensor Core (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc`) with fused exact 2-limb `int64` (`hi \cdot 2^{33} + lo`, 18-bit headroom) split-sign reduction in registers.
   - Independent cross-check engine: pure-integer 8-bit Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) with explicit `sign` vector and per-prime LUT (zero shared bit-packing or 2-limb code).
2. **Remaining `7` unique triples of `a + b + c <= 20` across all `33` couplings `\theta_j = j\pi/32` (`j = 0..32`):**
   - `(4, 11, 4)`, `(4, 11, 5)`, `(4, 12, 4)`, `(5, 9, 5)`, `(5, 9, 6)`, `(5, 10, 5)`, `(6, 8, 6)` — completing all `615 / 615` unique (`1,140 / 1,140` ordered) layer sizes for `n = 3..20` when merged with the already-verified `608`-triple CPU checkpoint (`100%` of `n = 3..18`).
   - Exact integer arithmetic modulo `7` distinct 20-bit NTT primes `p \equiv 1 \pmod{64}` (`p < 2^{20}`, `6` reconstruction primes product `1.320 \times 10^{36} > 10^6 \cdot 2^{100}` plus `1` independent check prime) using exact centered 3-limb base-128 `int8` (`[-64, 63]`) `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` integer Tensor Cores (zero floating-point arithmetic; every intermediate `int32` dot product `<= 16,777,216 << 2^{31}` and combined `int64` sum `<= 2^{52} << 2^{63}`).
   - Followed by exact `\mathbb{Z}[x]/(x^{64}-1)` binomial inversion (`layeredOrdersFinset -> fullThreeLayerFinset`) and `80`-digit `Decimal` evaluation of all `33` couplings and multinomial totals with exact multiplicities for `n = 3..20`.

## 2. Pre-Registered Pilot Gate (Executed BEFORE Any Full Production Run)

- **Pilot Question:** Does our zero-dependency PTX 8.0 exact integer GPU engine reproduce all `k = 1..5` calibration sums at `\theta = \pi` (including `(5, 10, 5) = -170,411,638,975,967,135,232`) to the last digit, match independent engines bit-for-bit across all primes, validate exact 3-limb NTT reconstruction on `(5, 10, 5)`, and project full `(6, 12, 6)` to finish in `<= 7,200` seconds?
- **GO Criteria (ALL mandatory):**
  1. `0`-bit discrepancy on all five `k = 1..5` calibration values at `\theta = \pi` (`+2`, `+408`, `-7,759,520`, `-2,768,240,504,960`, `-170,411,638,975,967,135,232`) with `2/2` independent 30-bit check primes verified;
  2. Exact bit-for-bit agreement across all `7` 30-bit primes between the `b1.xor.popc` 2-limb engine and the independent `s8.s8.s32` per-prime LUT engine on `(5, 10, 5)` AND on a stratified `200`-orbit slice of `(6, 12, 6)`;
  3. Exact 3-limb `s8.s8.s32` 64-root NTT reconstruction of `(5, 10, 5)` passes check-prime verification, `c_r >= 0`, `\sum_{r=0}^{63} c_r = 2^{100}`, and exact `\theta = \pi` equality (`-170,411,638,975,967,135,232`);
  4. Projected full `(6, 12, 6)` wall-clock runtime `projected_k6_full_s <= 7200.0` seconds.
- **STOP Criteria (ANY triggers immediate STOP):**
  1. Any calibration mismatch, check-prime failure, cross-engine discrepancy, or invalid histogram;
  2. `projected_k6_full_s > 7200.0` seconds.

## 3. Research Questions to Answer Honestly Upon Completion

1. **Does the log-scale share keep rising at `k = 6` (`(6, 12, 6)` at `\theta = \pi`) and across `n = 19, 20` at all `33` couplings?**
2. **Do different layer sizes `(a, b, c)` cancel each other across `n = 3..20` and all `33` couplings, and what is the exact `fullThreeLayerFinset` vs `layeredOrdersFinset` multinomial total at `n = 19, 20`?**
