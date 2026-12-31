# GPU-4 Pre-Registered FP64 Pilot Plan — Exact Sums Over Layered Orders

- **Lane:** `GPU-4` (Exact Sums Over Layered Orders — for `CHAIN-7`)
- **Repository / Module:** `physproof-forge` (`campaigns/layered_order_sums.py`, to be routed through the Round-6 GPU queue once cleared)
- **Epistemic Boundary:** `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`. No GPU output is claimed as a formal proof; every integer output is verified against independent check primes, exact total-order checksums, and independent precision/CPU cross-checks.
- **Hardware & Precision Lock:** `fp64` (`H100 -> A100` ONLY; `T4`, `L4`, `G4`, and `TPU` strictly forbidden).
- **Account Priority & Reserve Protection:** Single account `U1` first (`U1 -> U2 -> U3`), reserving all `5,500.0 CU` protected floors (`U1 >= 3,500`, `U2 >= 1,000`, `U3 >= 1,000`), single canonical external spend ledger, single telemetry stream labelled `U1`/`U2`/`U3` only.
- **Planned Pilot Budget:** `4.0 CU` planned (`<= 9.0 CU` single-account trial ceiling; `<= 10.0 CU` lane pilot cap; `<= 60` minutes watchdog TTL; `<= 600.0 CU` total `GPU-4` ceiling).

## 1. Mathematical Target (Matching Lean Definitions)

Let `layeredOrdersFinset(a, b, c)` denote all `2^{b(a+c)}` fixed-layer 3-layer partial orders `(R, S)` with bottom layer `|A| = a`, middle layer `|B| = b`, top layer `|C| = c`, and all bottom-to-top pairs ordered (`a < c`), weighted by the exact 4D Benincasa–Dowker integer action

$$M(R, S) = (a + b + c) - |R| - |S| + \sum_{x \in A, y \in C} w\!\left(\sum_{v \in B} R_{x,v} S_{v,y}\right), \qquad w(0)=-1,\; w(1)=9,\; w(2)=-16,\; w(3)=8,\; w(\ge 4)=0,$$

matching `PhysProof/Foundations/Pregeometry/ThreeLayerOscillatingSum4D.lean` and `FullThreeLayerOscillatingSum4D.lean` (`S_4(P) = (4 / \sqrt{6}) M(P)`, coupling angle `\theta = 4\beta / \sqrt{6}`).

## 2. Pre-Registered Question

Does exact orbit-compressed multi-prime CRT matrix-product evaluation on one Colab `H100` or `A100` GPU:
1. Reproduce every exact calibration value `Z_{\text{layered}}(k, 2k, k; \pi)` for `k = 1..5` (`+2`, `+408`, `-7,759,520`, `-2,768,240,504,960`, `-170,411,638,975,967,135,232`) with `0`-bit discrepancy, `2/2` independent 30-bit check primes verified, and bit-exact agreement between exact `int8 -> int32` (2-limb `int64` split-sign) and independent `float64` (per-prime LUT) paths?
2. Reproduce exact non-negative mod-64 action histograms via 7-prime 20-bit NTT (`p \equiv 1 \pmod{64}`, `p < 2^{20}`) for `k \in \{1, 2, 3, 5\}` with `sum(c_r) == 2^{4k^2}`, `c_r >= 0`, check-prime match, and exact `\theta = \pi` parity?
3. Cross-check `100` stratified orbits of `(6, 12, 6)` bit-for-bit (`int8` vs `float64`) across all `7` 30-bit primes, and project full `(6, 12, 6)` (`787,586` orbits, `689,143,002` expanded rows) to complete within `<= 7,200.0` seconds (`<= 2` hours)?

## 3. Quantitative GO / STOP Thresholds (Enforced by the Round-6 GPU Queue)

- **Queue-Checked Metric Name:** `projected_k6_full_int8_s` (emitted at top level of worker result JSON ONLY after all fail-closed assertions below succeed).
- **Comparison Operator & Threshold:** `projected_k6_full_int8_s <= 7200.0` (seconds).
- **GO Criterion (ALL required):**
  1. `0`-bit match on all five `k = 1..5` calibration sums at `\theta = \pi`, with `2/2` 30-bit check primes verified;
  2. Exact `int8` vs `float64` agreement across all `7` 30-bit primes on `(5, 10, 5)` and on the `100`-orbit `(6, 12, 6)` cross-check slice;
  3. Exact mod-64 NTT histogram reconstruction (`c_r >= 0`, `sum(c_r) == 2^{4k^2}`, check-prime match, `\theta = \pi` match) on `k \in \{1, 2, 3, 5\}`;
  4. `projected_k6_full_int8_s <= 7200.0`;
  5. Pilot cost `<= 10.0 CU` (`<= 9.0 CU` planned) and confirmed clean VM teardown (`0` remaining sessions across `U1`/`U2`/`U3`).
- **STOP Criterion (ANY triggers STOP / no follow-on long run):**
  1. Any calibration mismatch, check-prime mismatch, `int8`-vs-`float64` discrepancy, or invalid mod-64 histogram (worker aborts non-zero -> `FAILED` / `STOP`);
  2. `projected_k6_full_int8_s > 7200.0` (or projected full `(6, 12, 6)` cost `> 450.0 CU`);
  3. Pilot cost `> 10.0 CU` or unconfirmed VM stop.

## 4. Follow-On Runs Unlocked Strictly After Pilot `GO` (and `GPU-0 V3` Clearance)

1. **`gpu4-k6-pi` (`(6, 12, 6)` at `\theta = \pi`):** Full `787,586`-orbit exact 7-prime 30-bit CRT computation (`5` reconstruction primes product `1.427 \times 10^{45} > 2 \cdot 2^{144}` + `2` check primes), answering whether `log2|Z(6, 12, 6; \pi)| / 144` continues to rise past `k = 5` (`0.67207586`).
2. **`gpu4-sweep-n20` (Final `7` Unique Triples of `a + b + c <= 20` at 33 Couplings):** Seeded from the already-verified `608/615`-triple CPU checkpoint (`100%` of `n <= 18` verified), computing the final `5` `(a, b)` pairs `(4, 11)`, `(4, 12)`, `(5, 9)`, `(5, 10)`, `(6, 8)` via exact 7-prime 20-bit NTT (`< 2` min on `H100`/`A100`), followed by exact `\mathbb{Z}[x]/(x^{64}-1)` binomial inversion and 80-digit `Decimal` evaluation across all `33` couplings `\theta_j = j\pi/32` (`j = 0..32`) for `n = 3..20`.
