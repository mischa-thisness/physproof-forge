# MAP-6 Pre-Registered Plan: Exact 4D Benincasa–Dowker Layered-Order Sums Beyond `n = 20` (`n = 21..24`) and Cross-Size Cancellation

- **Lane:** `MAP-6` (supports link `B6` — *"Do layers of different sizes cancel in the 4D Benincasa–Dowker oscillating sum?"*)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-6` (base `2abe638`)
- **Date Pre-Registered:** `2026-12-31` (committed and pushed standalone BEFORE creating campaign code or running any `n > 20` GPU computation)
- **Hardware & Compute Policy:** Local NVIDIA RTX 5090 Laptop GPU (`24 GiB` VRAM, compute capability `12.0`), serialized via cooperative `/tmp/physproof-r7-gpu.lock` (`fcntl.flock`), host free RAM check `>= 8 GiB`, wall-clock budget **`<= 45 min` (`2,700 s`)**, **`0.00 CU`** cloud spend (zero Colab, zero rented machines, zero Google Cloud). Zero third-party Python dependencies (`pyproject.toml` `dependencies = []`; pure Python `>= 3.10` stdlib + `libcuda.so.1` PTX 8.0 JIT via `ctypes` + stdlib `gcc -O3` host helper staged under `tempfile.mkdtemp()`).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every number produced by this campaign is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`). Exact finite-size sums for $n \le 24$ do not prove or disprove an asymptotic $n \to \infty$ suppression theorem, and link `B6` remains `missing` regardless of the finite-$n$ numerical trend.

---

## 1. Exact Research Question & Pre-Registered Decision Rules

### 1.1 Primary Question

Using the exact reduced 4D Benincasa–Dowker integer action matching `PhysProof/Foundations/Pregeometry/FullThreeLayerOscillatingSum4D.lean` and Round 6's `docs/research/2026-12-31_gpu4_local_rtx5090_k6_and_n20_receipt.md`,
$$M(P) = N_0(P) - N_1(P) + 9 N_2(P) - 16 N_3(P) + 8 N_4(P), \qquad Z(\mathcal{F}; \theta) = \sum_{P \in \mathcal{F}} e^{i \theta M(P)},$$
we extend the complete multinomial sums over all three-layer sizes $(a, b, c)$ with $a, b, c \ge 1$ and $a + b + c = n$ — for both non-overlapping `fullThreeLayerFinset(n)` and multinomial-weighted `layeredOrdersFinset(a, b, c)` — from Round 6's $n = 20$ up to $n = 21 \dots N_{\max}$ ($N_{\max} \le 24$, targeting the largest $N_{\max} \le 24$ that fits cleanly inside the `<= 45 min` RTX 5090 budget) at the three pre-registered couplings $\theta \in \{\pi, \pi/2, \pi/4\}$ (plus exact counts at $\theta = 0$ and free conjugate coupling $\theta = 3\pi/4$ from the complete mod-8 action histogram).

**One-sentence question:** Across $n = 21 \dots N_{\max}$ ($N_{\max} \le 24$) at each coupling $\theta \in \{\pi, \pi/2, \pi/4\}$, does the `fullThreeLayerFinset(n)` log-scale share
$$s(n; \theta) = \frac{\log_2 |Z_{\text{full}}(n; \theta)|}{\log_2 |\text{Full}_3(n)|}$$
continue to fall as cross-size cancellation
$$R_{\text{cancel}}(n; \theta) = \frac{\left|\sum_{a+b+c=n} \binom{n}{a,b,c} Z_{\text{full}}(a,b,c;\theta)\right|}{\sum_{a+b+c=n} \binom{n}{a,b,c} |Z_{\text{full}}(a,b,c;\theta)|} \in [0, 1]$$
strengthens, or does $s(n; \theta)$ level off or keep rising?

### 1.2 Round-6 Baseline Anchor (`n = 12..20`, `docs/research/2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json`)

| Coupling $\theta$ | `s(12)` | `s(18)` | `s(19)` | `s(20)` | `R_cancel(18)` | `R_cancel(19)` | `R_cancel(20)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi$ (`j = 32`) | `0.799356` | `0.747391` | `0.745091` | `0.715701` | `0.19127` | `0.21270` | `0.02417` |
| $\pi/2$ (`j = 16`) | `0.749098` | `0.761032` | `0.757650` | `0.766416` | `0.23621` | `0.14433` | `0.23427` |
| $\pi/4$ (`j = 8`) | `0.863707` | `0.870103` | `0.877214` | `0.883153` | `0.72479` | `0.75399` | `0.75377` |

### 1.3 Pre-Registered Numeric Outcome Thresholds (Fixed Before Running)

For each coupling $\theta \in \{\pi, \pi/2, \pi/4\}$ that reaches $N_{\max} \ge 22$, define:
- Net log-share change beyond Round 6: $\Delta s(\theta) = s(N_{\max}; \theta) - s(20; \theta)$.
- OLS slope $\hat\beta(\theta)$ of $s(n; \theta)$ against $n$ across $n \in \{18, 19, 20, \dots, N_{\max}\}$ (log-share change per added element).
- Geometric mean cross-size cancellation over the new range:
  $$\bar{R}_{\text{geom}}(\theta) = \left(\prod_{n=21}^{N_{\max}} R_{\text{cancel}}(n; \theta)\right)^{1/(N_{\max} - 20)}.$$

Each coupling receives an exact pre-registered verdict:

1. **`KEEPS_FALLING` (YES — continued downward trend):**
   $$\Delta s(\theta) \le -0.020 \quad\land\quad \hat\beta(\theta) \le -0.005 \quad\land\quad s(N_{\max}; \theta) < \min_{18 \le n \le 20} s(n; \theta) - 0.015.$$
   We additionally record **`STRONG_CROSS_SIZE_CANCELLATION = True`** iff $R_{\text{cancel}}(n; \theta) < 0.10$ for at least half of $n \in \{21, \dots, N_{\max}\}$ AND $\bar{R}_{\text{geom}}(\theta) < 0.10$.
2. **`LEVELS_OFF` or `RISING` (NO — plateau or upward trend):**
   $$\Delta s(\theta) \ge -0.005 \quad\land\quad \hat\beta(\theta) \ge -0.002,$$
   sub-classified as **`RISING`** if $\Delta s(\theta) \ge +0.010 \land \hat\beta(\theta) \ge +0.002$, and **`LEVELS_OFF`** otherwise.
3. **`UNCLEAR` (ambiguous / oscillatory):**
   Any outcome falling between the `KEEPS_FALLING` and `LEVELS_OFF` regions (e.g. $-0.020 < \Delta s(\theta) < -0.005$, large sign-reversing oscillations across $21 \dots N_{\max}$, or disagreement between $\Delta s(\theta)$ and $\hat\beta(\theta)$).

Additionally, to test whether an exact algebraic proof target exists for bounded outer layers (per `PLAN.md` §3.3), we record the exact partial totals restricted to outer layers $a, c \le 3$ summed over all middle sizes $b = n - a - c$ across $n = 3 \dots N_{\max}$ at $\theta \in \{\pi, \pi/2, \pi/4\}$.

### 1.4 Secondary Exact Combinatorial Context (`L3` vs `Q_4, Q_5, Q_6` & `P_n`)

Alongside the primary oscillating sums, we compute exact arbitrary-precision integer combinatorial counts across $n = 1 \dots 24$:
- `L3_full(n)` $= |\text{fullThreeLayerFinset}(n)| = \sum_{a+b+c=n,\; a,b,c\ge 1} \binom{n}{a,b,c}(2^a - 1)^b (2^c - 1)^b$.
- Exact canonical $k$-quasi-layer (adjacent-layer) order counts for $k \in \{2, 3, 4, 5, 6\}$ (matching the canonical layer structure of `PhysProof/Foundations/Pregeometry/CanonicalKQuasiLayerLinkSum.lean`, where every vertex in layer $r+1$ has at least one predecessor in layer $r$ and Hasse links occur only between consecutive layers):
  $$Q_k(n) = \sum_{\substack{n_1 + \dots + n_k = n \\ n_i \ge 1}} \binom{n}{n_1, \dots, n_k} \prod_{r=1}^{k-1} (2^{n_r} - 1)^{n_{r+1}},$$
  recording exact ratios $Q_4/Q_3$, $Q_5/Q_3$, $Q_6/Q_3$, $L_3^{\text{full}}/Q_3$, and $Q_k/L_3^{\text{full}}$ for $n = 1 \dots 24$ to identify the finite-$n$ crossover where canonical 3-layer counts overtake canonical 4-, 5-, and 6-layer counts.
- Exact parity cross-check against our committed all-labelled-poset census $P_n$ and height splits (`height_1`, `height_2`, `height_3`, `height_3_full`, `height_ge_4`) at $n = 1 \dots 11$ (`docs/research/2026-12-30_gpu4_layered_order_sums_cpu_summary.json`). Canonical $Q_k(n)$ counts are explicitly distinguished from general height-$k$ posets $H_k(n)$ (since general posets with non-adjacent skip relations are not enumerated past $n = 11$ here).

---

## 2. Exact Integer & Cyclotomic Arithmetic Architecture (Zero Silent Overflow)

### 2.1 Exact Modulo-8 Structure of the 4D Benincasa–Dowker Action

Because the 4D interval weights satisfy
$$w(0) = -1 \equiv -1,\qquad w(1) = 9 \equiv +1,\qquad w(2) = -16 \equiv 0,\qquad w(3) = 8 \equiv 0,\qquad w(\ge 4) = 0 \pmod{8},$$
for every coupling $\theta \in \{0, \pi/4, \pi/2, \pi\}$ (all 8th roots of unity $q = e^{i\theta}$ with $q^8 = 1$) the interaction kernel $W_q(r, s) = q^{w(|r \cap s|)}$ depends only on $\min(|r \cap s|, 2) \in \{0, 1, 2\}$:
$$W_q(r, s) = 1 + (q^{-1} - 1)\,\mathbf{1}_{|r \cap s| = 0} + (q - 1)\,\mathbf{1}_{|r \cap s| = 1}.$$

### 2.2 Exact $O(b \cdot 2^b)$ Cyclotomic `int32` Sum-Over-Subsets (SOS) Transform

For any vector $f : \{0, 1\}^b \to \mathbb{Z}[\zeta_8]$, let $\bar{r} = (2^b - 1) \oplus r$. Using the exact identity
$$\sum_{s : |r \cap s| = 1} f(s) = \operatorname{SOS}\!\left(t \mapsto \sum_{j \notin t} f(t \cup \{j\}) - |t|\,f(t)\right)[\bar{r}],$$
the full matrix-vector product $(W_q f)[r] = \sum_{s \in \{0,1\}^b} f(s) W_q(r, s)$ reduces identically to ONE Sum-Over-Subsets (zeta) transform in $O(b \cdot 2^b)$ integer additions:
$$(W_q f)[r] = \left(\sum_{s=0}^{2^b - 1} f(s)\right) + \operatorname{SOS}(g_q)[\bar{r}], \qquad g_q(t) = \big((q^{-1}-1) - (q-1)|t|\big) f(t) + (q-1)\sum_{j \notin t} f(t \cup \{j\}).$$

- **Exact prime-free `int32` overflow proof (`b <= 16`):**
  Every entry of $f(s) = q^{-|s|} \prod_{i=1}^{a-1} W_q(r_i, s)$ is a single monomial $\pm \zeta_8^e$ ($e \in \{0,1,2,3\}$), so in the exact cyclotomic basis — 1 channel ($\mathbb{Z}$) for $\theta = \pi$, 2 channels ($\mathbb{Z}[i]$) for $\theta = \pi/2$, and 4 channels ($\mathbb{Z}[\zeta_8] = \mathbb{Z}[t]/(t^4 + 1)$) for $\theta = \pi/4$ — every entry satisfies $\sum_m |f_m(s)| = 1$. Multiplication by $q = \zeta_8$ or $q^{-1} = -\zeta_8^3$ is a signed cyclic permutation (zero integer multiplications). Each component of $g_q(t)$ has magnitude $\le 2(b + 1) \le 34$, so every intermediate value across all $b$ SOS butterfly stages has magnitude
  $$\le 34 \cdot 2^b \le 34 \cdot 65{,}536 = 2{,}228{,}224 \ll 2^{31} - 1 = 2{,}147{,}483{,}647 \quad (\text{> 960}\times \text{ headroom}).$$
  Therefore the SOS transform runs **once per orbit in exact `int32`** (zero modulo operations inside SOS) before projecting $(W_q f)[r]$ into all 7 CRT primes simultaneously inside GPU registers.

### 2.3 Exact 7-Prime 30-Bit CRT & Exact Mod-8 Histogram Reconstruction

We use 7 distinct 30-bit primes $p_m < 2^{30}$ satisfying $p_m \equiv 1 \pmod 8$, each with an explicit verified primitive 8th root $\omega_8 \in \mathbb{F}_{p_m}$ ($\omega_8^4 \equiv -1 \pmod{p_m}$):

| Index | Role | Prime $p_m$ | Primitive $\omega_8 \bmod p_m$ | $I = \omega_8^2 \bmod p_m$ |
| :---: | :---: | ---: | ---: | ---: |
| `0` | Reconstruction | `1073741689` | `377067221` | `867640711` |
| `1` | Reconstruction | `1073741561` | `626556479` | `585783875` |
| `2` | Reconstruction | `1073741441` | `818984496` | `67419063` |
| `3` | Reconstruction | `1073741329` | `256570293` | `326779353` |
| `4` | Reconstruction | `1073740793` | `579047785` | `1036034054` |
| `5` | Independent Check | `1073740697` | `664475739` | `553730017` |
| `6` | Independent Check | `1073740649` | `733941623` | `228813244` |

- **Bit-width headroom for all $a + b + c \le 24$:** The maximum order count of any triple $(a, b, c)$ with $a + b + c \le 24$ is $2^{b(a+c)} \le 2^{144} \approx 2.230 \times 10^{43}$ (at $b = 12$). The product of the first `5` primes is
  $$M_5 = \prod_{m=0}^4 p_m = 1.427245 \times 10^{45} > 31.9999 \times (2 \cdot 2^{144}),$$
  providing `> 31.9×` signed headroom (and `> 63.9×` unsigned headroom) for every individual triple coordinate, plus **`2` independent 30-bit check primes** (`p_5`, `p_6`). Since $(p_m - 1)^2 < 2^{60} < 2^{64}$, all modular multiplications fit strictly inside unsigned 64-bit arithmetic without overflow.
- **Exact mod-8 histogram & binomial inversion:** From the CRT-reconstructed exact integers $Z(0) = 2^{b(a+c)}$, $Z(\pi)$, $Z(\pi/2) = X + iY$, and $Z(\pi/4) = Z_0 + Z_1 \zeta_8 + Z_2 \zeta_8^2 + Z_3 \zeta_8^3$, the 8 exact mod-8 bin counts $(c_0, \dots, c_7)$ follow uniquely by solving the exact integer system ($S_{\text{even}} = (Z(0) + Z(\pi))/2$, $S_{\text{odd}} = (Z(0) - Z(\pi))/2$):
  $$c_0, c_4 = \frac{S_{\text{even}} + X \pm 2 Z_0}{4},\quad c_2, c_6 = \frac{S_{\text{even}} - X \pm 2 Z_2}{4},\quad c_1, c_5 = \frac{S_{\text{odd}} + Y \pm 2 Z_1}{4},\quad c_3, c_7 = \frac{S_{\text{odd}} - Y \pm 2 Z_3}{4}.$$
  Every bin must be an exact non-negative integer divisible by 4 summing to $2^{b(a+c)}$. Exact polynomial binomial inversion in $\mathbb{Z}[x]/(x^8 - 1)$ then maps `layeredOrdersFinset(a, b, c)` histograms to `fullThreeLayerFinset(a, b, c)` histograms, verified to be non-negative and summing to $(2^a - 1)^b (2^c - 1)^b$. All magnitudes, log-shares, and cancellation ratios are evaluated in `80`-digit `Decimal` precision (exact integers for $\theta = 0, \pi$, exact Gaussian norm $\sqrt{X^2 + Y^2}$ for $\theta = \pi/2$, and exact $\mathbb{Z}[\zeta_8]$ norm using 80-digit $\sqrt{2}$ for $\theta = \pi/4$).

### 2.4 Symmetry Reduction & Exact Orbit-Weight Checksum

- For $a = 1$: exact $O(b^2)$ closed form.
- For $a \in \{2, 3, 4\}$ with large $b$: exact capped-count DP over $3^a \in \{9, 27, 81\}$ states (using the mod-8 cap $\min(m, 2) \in \{0, 1, 2\}$) and/or SOS engine.
- For $a \ge 4$: recursive $S_b$-stabilizer expansion with $S_b$-invariant row-signature maximum weighting
  $$\text{sig}(i) = \Big(|r_i|,\; \sum_{j \neq i} |r_i \cap r_j|,\; \sum_{j \neq i} |r_i \cap r_j|^2\Big), \qquad w_{\text{sym}} = \frac{k + 1}{k_{\max}} \bmod p_m,$$
  reducing row counts nearly to the Burnside $S_{a-1} \times S_b$ minimum (with transpose duality when $b < a - 1$). Every `(a, b)` group must pass the fail-closed exact weight checksum $\sum w \equiv 2^{(a-1)b} \pmod{p_m}$ across all 7 primes before its results are accepted.

---

## 3. GPU Memory, Timing Pilot & Adaptive Wall-Clock Budget (`<= 45 min`, `0.00 CU`)

- **VRAM target:** `< 4 GiB` peak out of `24 GiB` available on the local RTX 5090 Laptop GPU (streaming orbit chunks so VRAM stays constant regardless of orbit count).
- **Host RAM guard:** Require `>= 8 GiB` available host RAM prior to launch.
- **Cooperative GPU lock:** Acquire `/tmp/physproof-r7-gpu.lock` (`fcntl.flock`) around every GPU call.
- **Pre-registered Timing Pilot & Tiered Execution Ladder:**
  1. **Pilot & Parity Stage (mandatory first):**
     - Run complete `n = 3..20` (`615` unique triples) at $\theta \in \{\pi, \pi/2, \pi/4\}$ and verify bit-exact parity on all `18` sizes (`n = 3..20`) against Round 6's `2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json` AND against the independent pure-Python CPU oracle on `n = 3..12`.
     - Run dual-engine bit-exact parity (fast SOS + signature weighting vs independent direct-matrix reference with zero SOS/signature code) on `(5, 10, 5)`, `(6, 8, 6)`, `(4, 12, 4)`, and stratified slices of `(6, 9, 6)` (`n = 21`) and `(6, 10, 6)` (`n = 22`).
     - Measure wall-clock time on `n = 18..20` and on stratified pilot slices of the heaviest `(a, b)` groups for `n = 21, 22, 23, 24` (`(6,9)`, `(6,10)`, `(6,11)`, `(7,9)`, `(6,12)`, `(7,10)`, `(8,8)`) to compute written runtime projections before scaling up.
  2. **Production Execution Ladder (`<= 2,700 s` = `45 min` hard total GPU ceiling):**
     - **Tier 2 (`n = 21` and `n = 22`, all 3 couplings $\pi, \pi/2, \pi/4$):** Execute if projected total time `<= 2,700 s`.
     - **Tier 3 (`n = 23`, all 3 couplings $\pi, \pi/2, \pi/4$):** Execute if cumulative projected time `<= 2,700 s`.
     - **Tier 4 (`n = 24`):**
       - Execute all 3 couplings ($\pi, \pi/2, \pi/4$) if cumulative projected time `<= 2,700 s`;
       - Otherwise, if `n = 24` at $\theta = \pi$ alone fits within the remaining `<= 2,700 s` budget, complete `n = 24` at $\theta = \pi$ (cross-checking `(6, 12, 6)` bit-for-bit against Round 6's `-23,996,650,312,442,801,767,162,718,208`) and record `n = 24` at $\pi/2, \pi/4$ honestly as `not_run_budget_cap` with measured pilot projections;
       - Otherwise stop cleanly at the highest completed $N_{\max} \in \{21, 22, 23\}$ and record higher $n$ as `not_run_budget_cap` with measured pilot projections.
     - Save atomic JSON checkpoints after every `(a, b)` group (and at least every `5 min` inside long groups).

---

## 4. Pre-Registered Fail-Closed Verification Gates (7/7 Mandatory)

1. **Gate 1 — 7-Prime 30-Bit CRT Check-Prime Gate:** Every reconstructed integer coordinate across all computed triples passes `2/2` independent 30-bit check primes (`p_5`, `p_6`) and exact magnitude bound $|v| \le 2^{b(a+c)}$.
2. **Gate 2 — Orbit Weight Checksum Gate:** Every symmetry-reduced `(a, b)` group satisfies $\sum w \equiv 2^{(a-1)b} \pmod{p_m}$ across all `7/7` primes.
3. **Gate 3 — Mod-8 Histogram & Binomial Inversion Gate:** Every triple's mod-8 histogram has exact divisibility by 4, $c_r \ge 0$, $\sum_{r=0}^7 c_r = 2^{b(a+c)}$, and its $\mathbb{Z}[x]/(x^8-1)$ binomial inversion satisfies $c_r^{\text{full}} \ge 0$ and $\sum_{r=0}^7 c_r^{\text{full}} = (2^a - 1)^b (2^c - 1)^b$.
4. **Gate 4 — Independent Pure-Python CPU Oracle Gate (`n = 3..12`):** `0` integer mismatches against an independent pure-Python CPU oracle (zero shared GPU/C/SOS code) across all triples and all 8 mod-8 histogram bins for `n = 3..12` (including brute-force enumeration over all $2^{b(a+c)}$ orders on small triples).
5. **Gate 5 — Round-6 `n = 3..20` Exact Parity Gate:** `0` discrepancies on all `18` sizes (`n = 3..20`) × `4` couplings ($0, \pi/4, \pi/2, \pi$) × both families (`fullThreeLayerFinset`, `layeredOrdersFinset`) against `docs/research/2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json` (plus exact parity for `(6, 12, 6)` at $\theta = \pi$ if `n = 24` $\theta = \pi$ runs, and exact parity on `n = 1..11` `P_n` / `height_3_full` against `2026-12-30_gpu4_layered_order_sums_cpu_summary.json`).
6. **Gate 6 — Dual-Engine GPU Parity Gate (SOS vs Direct-Matrix Reference):** `0` residue discrepancies across all `7/7` primes and all `8` algebraic coordinates between the fast SOS + row-signature engine and an independent direct-matrix reference engine on `(5, 10, 5)`, `(6, 8, 6)`, `(4, 12, 4)`, and stratified `n = 21..22` slices.
7. **Gate 7 — Epistemic, Budget & Zero-PII Receipt Gate:** `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`, `cloud_cu_spent == 0.0`, non-empty `plan_commit`, `wall_time_s <= 2700.0`, `assert_zero_pii` PASS, plus passing unit tests (`tests/test_map6_layered_order_sums_n24.py`), add-only `GuardMutant` kills in `guards/guard_mutation.py`, and `guards.spdx_audit` PASS.
