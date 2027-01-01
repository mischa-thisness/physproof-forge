# MAP-6 Research Receipt: Exact 4D Benincasa–Dowker Layered-Order Sums Through `n = 23` (All 3 Couplings) and `n = 24` (`theta = pi`)

- **Lane:** `MAP-6` (supports link `B6` — *"Do layers of different sizes cancel in the 4D Benincasa–Dowker oscillating sum?"*)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-6` (base `2abe638`)
- **Pre-Registered Plan:** [`docs/research/2026-12-31_map6_layered_order_sums_plan.md`](2026-12-31_map6_layered_order_sums_plan.md) (committed and pushed standalone at **`b22fa7ff76006b5bd91688871a363c60941c16b6`** prior to writing campaign code or running any `n > 20` GPU computation)
- **Implementation:** [`campaigns/map6_layered_order_sums_n24.py`](../../campaigns/map6_layered_order_sums_n24.py) (pure Python `>= 3.10` stdlib top level, `pyproject.toml` `dependencies = []`, `libcuda.so.1` PTX 8.0 JIT via `ctypes` with exact `int32` cyclotomic Sum-Over-Subsets kernels + 7-prime 30-bit Barrett modular arithmetic, zero floating-point operations in modular sums, zero `nvcc`, zero `torch`, `gcc -O3` host orbit helper staged inside `tempfile.mkdtemp()`)
- **Raw Machine-Readable Output:** [`docs/research/2026-12-31_map6_layered_order_sums_raw_output.json`](2026-12-31_map6_layered_order_sums_raw_output.json) (`301,210` bytes, SHA-256 `48bee0265c0ba8e9eded943905b27da6afbbd805e50d8a5ac5df3af80a0a4002`)
- **Hardware, Runtime & Cloud Cost:** Local `NVIDIA GeForce RTX 5090 Laptop GPU` (`compute_cap = 12.0`, `24 GiB` VRAM, `40.46 GiB` host RAM free at final-run launch, cooperative `/tmp/physproof-r7-gpu.lock` flock), **`0.00 CU`** cloud spend (zero Colab, zero rented machines, zero Google Cloud)
  - Stage 1 baseline (`n = 3..20`, all `615` unique triples at $\pi, \pi/2, \pi/4$): `4.65 s`
  - Tier `n = 21` (all 3 couplings, `100` new unique triples): `10.52 s`
  - Tier `n = 22` (all 3 couplings, `110` new unique triples): `44.83 s`
  - Tier `n = 23` (all 3 couplings, `121` new unique triples): `282.24 s` (`4.70 min`)
  - Tier `n = 24` ($\theta = \pi$ only, all `132` new unique triples, incl. `(6, 12, 6)` in `69.04 s` vs Round 6's `413.69 s`): `1,161.91 s` (`19.37 min`)
  - Tier `n = 24` ($\theta = \pi/2, \pi/4$): **`not_run_budget_cap`** (saturated pilot projected `2,694.34 s` vs `2,319.73 s` remaining inside the `2,700 s` / `45 min` ceiling)
  - **Total cumulative wall-clock time:** **`1,542.83 s`** (`25.71 min` $\le 45.00\text{ min}$)
- **Pre-Registered Coupling Verdicts:**
  - **$\theta = \pi$ (`n = 3..24`):** **`LEVELS_OFF`** (`strong_cross_size_cancellation = False`)
  - **$\theta = \pi/2$ (`n = 3..23`):** **`LEVELS_OFF`** (`strong_cross_size_cancellation = False`)
  - **$\theta = \pi/4$ (`n = 3..23`):** **`RISING`** (`strong_cross_size_cancellation = False`)
  - **Link `B6` Status:** Remains **`missing`** (no cross-size cancellation law found; no Lean cancellation theorem claimed)
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** **Every number in this receipt is strictly *computed, not proved*.** Nothing here is a formal Lean 4 proof, and exact finite-size totals up to $n = 24$ do not prove asymptotic $n \to \infty$ behavior.

---

## 1. Executive Summary & Direct Answers (Computed, Not Proved)

Using exact $O(b \cdot 2^b)$ cyclotomic `int32` Sum-Over-Subsets (SOS) kernels on the local RTX 5090 — exploiting the exact modulo-8 collapse of the 4D Benincasa–Dowker weights ($w(0) = -1$, $w(1) = 9 \equiv +1$, $w(\ge 2) \equiv 0 \pmod 8$) with `5` reconstruction + `2` independent 30-bit check primes ($p_m \equiv 1 \pmod 8$) — we extended the exact 4D Benincasa–Dowker oscillating sums over all three-layer sizes $(a, b, c)$ summing to $n$ from Round 6's $n = 20$ to **`n = 23` across all three pre-registered couplings ($\theta \in \{\pi, \pi/2, \pi/4\}$, all `946` unique triples)** and to **`n = 24` at $\theta = \pi$ (all `1,078` unique triples)**.

1. **The Round-6 `n = 20` dip at $\theta = \pi$ was a transient sign-crossing cancellation, NOT a sustained collapse (`LEVELS_OFF`):**
   - In Round 6, `fullThreeLayerFinset(n)` at $\theta = \pi$ fell from log-share `0.799356` ($n = 12$) to `0.715701` ($n = 20$) with `97.6%` cross-size cancellation ($R_{\text{cancel}} = 0.02417$), coinciding with a sign change between $n = 19$ (`-1.14 × 10^{26}`) and $n = 20$ (`+2.97 × 10^{27}`).
   - Beyond $n = 20$, the log-share **rebounds and settles in the `0.724–0.744` band**: `0.724380` ($n = 21$), `0.729291` ($n = 22$), `0.744475` ($n = 23$), and **`0.731587` ($n = 24$)**, with $\Delta s = s(24) - s(20) = \mathbf{+0.015886}$ and OLS slope `-0.001252/elem` over $n = 18 \dots 24$.
   - Cross-size cancellation rebounds sharply from `97.6%` ($R_{\text{cancel}} = 0.02417$ at $n = 20$) to `93.0%` ($n = 21$), `87.7%` ($n = 22$), **`26.2%` ($R_{\text{cancel}} = 0.73819$ at $n = 23$)**, and **`75.2%` ($R_{\text{cancel}} = 0.24839$ at $n = 24$)** (geometric mean over $n = 21 \dots 24$: `0.199635`).
   - Exact $n = 24$ integer totals at $\theta = \pi$:
     $$Z_{\text{full}}(24; \pi) = +1{,}430{,}070{,}156{,}233{,}433{,}118{,}386{,}476{,}371{,}323{,}144{,}377{,}700, \qquad \frac{|Z_{\text{full}}(24; \pi)|}{24!} = 2.3049 \times 10^{15},$$
     $$Z_{\text{layered}}(24; \pi) = +1{,}605{,}411{,}413{,}453{,}807{,}165{,}325{,}523{,}727{,}516{,}823{,}095{,}088 \qquad (\text{log-share } 0.729211,\; R_{\text{cancel}} = 0.27241).$$
   - Throughout $n = 20 \dots 24$ at $\theta = \pi$, the dominant weighted contribution comes from **asymmetric profiles with middle layer slightly below $n/2$**: `(5,8,7)x2` ($n=20$), `(5,10,6)x2` ($n=21$), `(5,10,7)x2` ($n=22$), `(6,10,7)x2` ($n=23$), and `(6,10,8)x2` ($n=24$).
2. **$\theta = \pi/2$ stays flat near `0.77` (`LEVELS_OFF`):**
   - `fullThreeLayerFinset(n)` log-share moves from `0.766416` ($n = 20$) to `0.759017` ($n = 21$), `0.770137` ($n = 22$), and `0.770063` ($n = 23$) ($\Delta s = +0.003647$, OLS slope `+0.002149/elem`, $R_{\text{cancel}} \in [0.08987, 0.20899]$, geometric mean `0.145101`).
3. **$\theta = \pi/4$ climbs monotonically toward `0.90` with almost no cross-size cancellation (`RISING`):**
   - `fullThreeLayerFinset(n)` log-share rises at every step from $n = 15$ (`0.836832`) through $n = 23$: `0.883153` ($n = 20$), `0.888194` ($n = 21$), `0.892399` ($n = 22$), and `0.895974` ($n = 23$) ($\Delta s = +0.012820$, OLS slope `+0.005141/elem`), while $R_{\text{cancel}}$ locks onto a stable plateau near `0.753` (`0.75377, 0.75467, 0.75255, 0.75327`).
4. **Bounded outer layers (`a, c <= 3`, summed over all middle sizes `b`) do not point to a vanishing law:**
   - Across $n = 10 \dots 23$, the restricted `a, c <= 3` `fullThreeLayerFinset` totals remain exponentially large at all three couplings: at $n = 23$, log-share is `0.58702` ($|Z| = 3.70 \times 10^{20}$) at $\theta = \pi$, `0.76628` at $\theta = \pi/2$, and `0.93518` at $\theta = \pi/4$. Per `PLAN.md` §3.3, no Lean cross-size cancellation theorem is attempted and link `B6` stays `missing`.

---

## 2. Mandatory Pre-Registered Verification Gates (7/7 PASS)

| Gate | Description | Result |
| :--- | :--- | :--- |
| **Gate 1 (7-Prime 30-Bit CRT)** | `5` reconstruction primes ($M_5 = 1.427245 \times 10^{45} > 31.9999 \cdot 2 \cdot 2^{144}$) + `2` independent check primes (`1073740697`, `1073740649`) on all `1,078` unique triples | **PASS** — `0` check-prime or magnitude-bound violations |
| **Gate 2 (Orbit-Weight Checksums)** | Exact modular weight checksum $\sum w \equiv 2^{(a-1)b} \pmod{p_m}$ across all `7/7` primes on every GPU `(a, b)` group (up to `1,110,232,084` orbits for `(7, 10, 7)`) | **PASS** — `100%` exact across all groups & primes |
| **Gate 3 (Mod-8 & Binomial Inversion)** | Divisibility by 4, $c_r \ge 0$, $\sum c_r = 2^{b(a+c)}$, and $\mathbb{Z}[x]/(x^8-1)$ binomial inversion $c_r^{\text{full}} \ge 0$, $\sum c_r^{\text{full}} = (2^a-1)^b(2^c-1)^b$ for all `946` triples (`n <= 23`) + scalar $\pi$ inversion for `n = 24` | **PASS** — `0` violations |
| **Gate 4 (CPU Oracle `n = 3..12`)** | Independent pure-Python CPU oracle (zero shared C/PTX/SOS/CRT code) across all `125` unique triples (`n = 3..12`, all 8 mod-8 bins) | **PASS** — `max_cpu_oracle_diff = 0` |
| **Gate 5 (Round-6 Parity `n = 3..20` + `k=6`)** | Bit-exact parity on all `18` sizes (`288` mod-8 bins, `180` coupling values across `full` & `layered`) vs `2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json`, PLUS exact `(6, 12, 6)` $\theta = \pi$ match (`-23,996,650,312,442,801,767,162,718,208`), PLUS exact `n = 1..11` `L3_full` parity vs `2026-12-30_gpu4_layered_order_sums_cpu_summary.json` | **PASS** — `max_r6_parity_diff = 0`, `k6_r6_parity_verified = True` |
| **Gate 6 (Dual-Engine GPU Parity)** | Fast cyclotomic SOS + row-signature weighting vs independent direct $O(2^{2b})$ matrix GPU kernel (zero SOS) across `7` primes × `7` roots on `(4,12,4)` (`9,473` orbs: `0.025 s` vs `33.765 s`, **`1,329×`** speedup), `(5,10,5)` (`2,000` orbs), `(6,8,6)` (`2,000` orbs), `(6,9,6)` (`500` orbs), `(6,10,6)` (`500` orbs) | **PASS** — `max_dual_engine_diff = 0` |
| **Gate 7 (Receipt, Tests, Mutants & SPDX)** | `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`, `cloud_cu_spent == 0.0`, `wall_time_s = 1542.83 <= 2700.0`, `assert_zero_pii`, `23/23` MAP-6 unit tests, `14/14` `map6_*` guard mutants + `576/576` full guard mutation suite (`survived=0, errors=0`), `spdx_audit` (`deps=[]`) | **PASS** |

---

## 3. Exact Multinomial Totals Through `n = 24` (`fullThreeLayerFinset` & `layeredOrdersFinset`)

### 3.1 `fullThreeLayerFinset(n)` Log-Share & Cross-Size Cancellation (`n = 12..24`)

| $n$ | Ordered triples | $\theta = \pi$ share | $\theta = \pi$ $R_{\text{cancel}}$ | Dominant at $\pi$ | $|Z_{\text{full}}(n;\pi)| / n!$ | $\theta = \pi/2$ share | $\theta = \pi/2$ $R_{\text{cancel}}$ | $\theta = \pi/4$ share | $\theta = \pi/4$ $R_{\text{cancel}}$ |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|
| `12` | `55` | `0.799356` | `0.71305` | `(3,5,4)x2` | `3.17e+03` | `0.749098` | `0.34784` | `0.863707` | `0.32068` |
| `13` | `66` | `0.788634` | `0.53242` | `(3,5,5)x2` | `1.24e+04` | `0.747366` | `0.30036` | `0.856315` | `0.25099` |
| `14` | `78` | `0.787494` | `0.53520` | `(3,6,5)x2` | `8.17e+04` | `0.733756` | `0.13668` | `0.846748` | `0.17527` |
| `15` | `91` | `0.786664` | `0.74221` | `(4,6,5)x2` | `6.61e+05` | `0.754316` | `0.28631` | `0.836832` | `0.11573` |
| `16` | `105` | `0.765292` | `0.31322` | `(4,6,6)x2` | `1.94e+06` | `0.755101` | `0.24725` | `0.849093` | `0.24992` |
| `17` | `120` | `0.765464` | `0.47173` | `(5,6,6)x2` | `2.15e+07` | `0.757693` | `0.22791` | `0.861397` | `0.54837` |
| `18` | `136` | `0.747391` | `0.19127` | `(5,7,6)x2` | `7.77e+07` | `0.761032` | `0.23621` | `0.870103` | `0.72479` |
| `19` | `153` | `0.745091` | `0.21270` | `(5,8,6)x2` | `9.37e+08` | `0.757650` | `0.14433` | `0.877214` | `0.75399` |
| `20` | `171` | `0.715701` | `0.02417` | `(5,8,7)x2` | `1.22e+09` | `0.766416` | `0.23427` | `0.883153` | `0.75377` |
| **`21`** | **`190`** | **`0.724380`** | **`0.07014`** | **`(5,10,6)x2`** | **`4.75e+10`** | **`0.759017`** | **`0.08987`** | **`0.888194`** | **`0.75467`** |
| **`22`** | **`210`** | **`0.729291`** | **`0.12350`** | **`(5,10,7)x2`** | **`1.76e+12`** | **`0.770137`** | **`0.20899`** | **`0.892399`** | **`0.75255`** |
| **`23`** | **`231`** | **`0.744475`** | **`0.73819`** | **`(6,10,7)x2`** | **`2.82e+14`** | **`0.770063`** | **`0.16265`** | **`0.895974`** | **`0.75327`** |
| **`24`** | **`253`** | **`0.731587`** | **`0.24839`** | **`(6,10,8)x2`** | **`2.30e+15`** | *not run (budget cap)* | — | *not run (budget cap)* | — |

### 3.2 Exact `fullThreeLayerFinset(n)` Integer Values at $\theta = \pi$ (`n = 20..24`)

| $n$ | Exact $|\text{Full}_3(n)|$ (`L3_full`) | Exact $Z_{\text{full}}(n; \pi)$ | `layered` $\pi$ share ($R_{\text{cancel}}$) |
|---:|---:|---:|---:|
| `20` | `242,579,792,216,709,156,484,504,276,810,522,373,124` | `+2,965,302,518,603,238,360,235,718,100` | `0.691114` (`0.00504`) |
| `21` | `884,016,780,741,139,048,980,927,781,649,525,573,845,110` | `-2,427,595,995,975,685,572,284,137,103,814` | `0.718607` (`0.07110`) |
| `22` | `4,532,111,417,371,060,294,933,231,983,908,996,688,996,475,860` | `+1,980,380,468,872,800,581,565,147,497,499,996` | `0.724321` (`0.12042`) |
| `23` | `32,696,175,965,692,620,738,191,305,447,746,919,877,702,165,604,606` | `+7,283,314,961,090,896,452,320,255,217,282,645,050` | `0.740507` (`0.75067`) |
| `24` | `331,987,118,469,728,867,768,615,933,911,432,978,123,645,154,466,558,084` | `+1,430,070,156,233,433,118,386,476,371,323,144,377,700` | `0.729211` (`0.27241`) |

### 3.3 Pre-Registered Trend Classification Summary (Plan Section 1.3)

| Coupling $\theta$ | Completed $N_{\max}$ | $s(20)$ | $s(N_{\max})$ | $\Delta s$ from `20` | OLS slope (`18..N_max`) | $\min R_{\text{cancel}}$ (`21..N_max`) | $\bar{R}_{\text{geom}}$ (`21..N_max`) | Strong Cancel? | Pre-Registered Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi$ | `24` | `0.715701` | `0.731587` | `+0.015886` | `-0.001252` | `0.070141` | `0.199635` | `False` | **`LEVELS_OFF`** |
| $\pi/2$ | `23` | `0.766416` | `0.770063` | `+0.003647` | `+0.002149` | `0.089871` | `0.145101` | `False` | **`LEVELS_OFF`** |
| $\pi/4$ | `23` | `0.883153` | `0.895974` | `+0.012820` | `+0.005141` | `0.752548` | `0.753493` | `False` | **`RISING`** |

---

## 4. Exact Combinatorial `k`-Layer Context (`L3_full` vs Canonical `Q_3..Q_6`, `n = 1..24`, & `P_n` Census `n = 1..11`)

To contextualize the finite-$n$ Kleitman–Rothschild layer crossover, we report exact arbitrary-precision counts of `L3_full(n) = |fullThreeLayerFinset(n)|` alongside canonical adjacent-layer $k$-quasi-layer counts $Q_k(n) = \sum_{n_1+\dots+n_k=n, n_i \ge 1} \binom{n}{n_1,\dots,n_k}\prod_{r=1}^{k-1}(2^{n_r}-1)^{n_{r+1}}$ ($k = 2 \dots 6$, matching `CanonicalKQuasiLayerLinkSum.lean`, explicitly distinct from general height-$k$ posets that allow skip relations):

| $n$ | `Q4 / Q3` | `Q5 / Q3` | `Q6 / Q3` | `L3_full / Q3` | `Q4 / L3_full` | Exact `height_3 / P_n` (`n <= 11`) | Exact `height_>=4 / P_n` (`n <= 11`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `6` | `0.497317` | `0.139535` | `0.021467` | `0.592129` | `0.839879` | `0.50530` | `0.40516` |
| `10` | `0.680716` | `0.181843` | `0.039927` | `0.418432` | `1.626827` | `0.18099` | `0.81700` |
| `11` | `0.690435` | `0.162498` | `0.031178` | `0.422576` | `1.633873` | `0.13019` | `0.86908` |
| `16` | `0.579293` | `0.051472` | `0.003364` | `0.523362` | `1.106869` | — *(not computed past n=11)* | — |
| `17` | `0.540042` | `0.037582` | `0.001884` | `0.550929` | **`0.980238`** | — | — |
| `20` | `0.420379` | `0.013161` | `0.000284` | `0.635655` | `0.661331` | — | — |
| `22` | `0.347927` | `0.006130` | `0.000073` | `0.689652` | `0.504497` | — | — |
| `23` | `0.315191` | `0.004125` | `0.000037` | `0.715058` | `0.440792` | — | — |
| `24` | `0.284948` | `0.002755` | `0.000018` | `0.739170` | `0.385497` | — | — |

- Among canonical adjacent-layer orders `Q_k(n)`, `Q_4 / Q_3` peaks at $n = 11$ (`0.6904`) and falls to `0.2849` at $n = 24$, while `L3_full` permanently overtakes `Q_4` at **`n = 17`** (`Q_4 / L3_full = 0.9802`, falling to `0.3855` at $n = 24$).
- For unrestricted labelled posets $P_n$ (allowing non-adjacent skip links, exact census verified through $n = 11$), `height >= 4` posets still account for `86.91%` of $P_{11}$ (`height_3_full / P_11 = 0.00752`), reflecting the much slower onset of the full Kleitman–Rothschild regime when skip links are included.

---

## 5. What Was Not Run & Explicit Limitations

1. **Computed, not proved (`kernel_authority == 0`):** Every total, ratio, and verdict here is a finite-size computation outside the Lean kernel.
2. **Not run (`not_run_budget_cap`):** `n = 24` at $\theta = \pi/2$ and $\theta = \pi/4$ was intentionally skipped under the pre-registered `<= 45 min` wall-clock cap because its saturated pilot projected `2,694.34 s` (`44.91 min`) on top of the `380.27 s` already spent on `n = 3..23` (`> 90%` threshold `2,087.76 s`, exceeding the entire `2,319.73 s` remaining budget). `n = 24` at $\theta = \pi$ completed in full (`1,161.91 s`).
3. **Couplings restricted to $\theta \in \{0, \pi/4, \pi/2, 3\pi/4, \pi\}$:** Our mod-8 cyclotomic SOS reduction covers 8th roots of unity only (unlike Round 6's 33-coupling 64-point NTT for $n \le 20$).
4. **Canonical `Q_k(n)` vs general height-$k$ posets:** The $n = 12 \dots 24$ combinatorial table counts canonical adjacent-layer orders $Q_k(n)$ and `fullThreeLayerFinset(n)` (`L3_full`), not all labelled height-$k$ posets with skip relations (whose full enumeration stops at $n = 11$ in our local census).
5. **No external critique:** All definitions match `PhysProof/Foundations/Pregeometry/FullThreeLayerOscillatingSum4D.lean` and `CanonicalKQuasiLayerLinkSum.lean`; no external paper or calculation is critiqued.

---

## 6. Reproduction & Gate Commands

```bash
python3 -m campaigns.map6_layered_order_sums_n24 run \
  --repo . \
  --out docs/research/2026-12-31_map6_layered_order_sums_raw_output.json \
  --checkpoint /tmp/physproof_map6_ckpt.json \
  --max-wall-s 2700 --max-n 24
python3 -m campaigns.map6_layered_order_sums_n24 validate-receipt \
  --receipt docs/research/2026-12-31_map6_layered_order_sums_raw_output.json
python3 -m unittest tests.test_map6_layered_order_sums_n24 -v
python3 -m guards.guard_mutation --repo . --workers 4 \
  --only map6_crt_check_prime_mismatch_disabled \
  --only map6_crt_abs_bound_disabled \
  --only map6_mod4_divisibility_disabled \
  --only map6_hist_total_checksum_disabled \
  --only map6_binomial_nonneg_disabled \
  --only map6_pilot_cpu_oracle_disabled \
  --only map6_pilot_r6_parity_disabled \
  --only map6_pilot_dual_engine_disabled \
  --only map6_receipt_kernel_authority_disabled \
  --only map6_receipt_epistemic_label_disabled \
  --only map6_receipt_zero_cloud_cu_disabled \
  --only map6_receipt_wall_time_cap_disabled \
  --only map6_receipt_plan_commit_disabled \
  --only map6_receipt_pii_scrub_disabled
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```
