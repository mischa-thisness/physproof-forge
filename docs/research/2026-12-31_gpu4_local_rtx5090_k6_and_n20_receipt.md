# GPU-4 Local RTX 5090 Exact Receipt: `(6, 12, 6)` at $\theta = \pi$ and Complete $n \le 20$ 33-Coupling 4D Benincasa–Dowker Sums

- **Date:** `2026-12-31`
- **Lane:** `GPU-4` (Exact Sums Over Layered Orders, supporting `CHAIN-7`)
- **Epistemic Status:** **`computed, not proved`** (`kernel_authority == 0`; exact modular integer arithmetic and 80-digit `Decimal` evaluations performed outside the Lean kernel — none of these numerical totals are Lean-proved theorems, and finite-size behavior up to $n = 24$ does not prove asymptotic behavior as $n \to \infty$)
- **Pre-Registered Protocol:** [`docs/research/2026-12-31_gpu4_local_rtx5090_protocol.md`](2026-12-31_gpu4_local_rtx5090_protocol.md) (committed standalone at `78d3a90` prior to executing any GPU physics computation)
- **Companion CPU Receipt:** [`docs/research/2026-12-30_gpu4_layered_order_sums_cpu_receipt.md`](2026-12-30_gpu4_layered_order_sums_cpu_receipt.md) (exact $n \le 11$ all-posets census, $n \le 20$ at $\theta = \pi$, and $n \le 18$ at 33 couplings)
- **Machine-Readable Summary:** [`docs/research/2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json`](2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json)
- **Execution Engine:** [`campaigns/layered_order_sums_local_gpu.py`](../../campaigns/layered_order_sums_local_gpu.py) (pure Python stdlib top level, `dependencies = []`, PTX 8.0 exact integer Tensor-Core kernels compiled at runtime via `libcuda.so.1`; zero floating-point arithmetic in modular sums)
- **Hardware & Cloud Spend:** Local `NVIDIA GeForce RTX 5090 Laptop GPU` · **`0.00 CU` cloud spend** (`0` Colab rentals)

---

## 1. Executive Summary & Direct Answers to Both Questions

Using zero-dependency PTX 8.0 exact integer Tensor-Core kernels (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc` with fused 2-limb exact `int64` reduction for $\theta = \pi$, cross-checked against an independent `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` engine, plus exact centered 3-limb base-128 `s8.s8.s32` 64-root NTT for general couplings), we completed both targets that had remained beyond the `2026-12-30` CPU sweep:

1. **Exact `Z_layered(6, 12, 6; pi)` over all $2^{144}$ orders in `layeredOrdersFinset (6, 12, 6)` (`413.69 s`, `787,586` symmetry orbits, `689,143,002` expanded rows, 7-prime 30-bit CRT with `5` reconstruction + `2` independent check primes verified):**
   $$Z_{\text{layered}}(6, 12, 6; \pi) = -23{,}996{,}650{,}312{,}442{,}801{,}767{,}162{,}718{,}208 = -2^{11} \times 11{,}717{,}114{,}410{,}372{,}461{,}800{,}372{,}421$$
   - $\log_2 |Z_{\text{layered}}(6, 12, 6; \pi)| = 94.27681969$
   - Log-share $\log_2 |Z_{\text{layered}}(6, 12, 6; \pi)| / 144 = \mathbf{0.65470014}$
   - Ratio $|Z_{\text{layered}}(6, 12, 6; \pi)| / 24! = \mathbf{38{,}676.30}$ (compared with $70.04$ at $k = 5$ for $20!$, and $\log_2(24!) = 79.037657$)
   - Exact 2-adic valuation $v_2(Z_{\text{layered}}(k, 2k, k; \pi))$ follows $1, 3, 5, 7, 9, 11 = 2k - 1$ for $k = 1, \dots, 6$.

2. **Complete `100%` of all `615` unique (`1,140` ordered) layer triples $(a, b, c)$ with $a + b + c \le 20$ across all `33` couplings $\theta_j = j\pi / 32$ ($j = 0, \dots, 32$):**
   - Computed the final `7` unique triples of $n = 19, 20$ (`(4,11,4)`, `(4,11,5)`, `(4,12,4)`, `(5,9,5)`, `(5,9,6)`, `(5,10,5)`, `(6,8,6)`) via 7-prime 20-bit 64-root NTT (`6` reconstruction + `1` independent check prime) in `332.84 s` wall time (`332.66 s` GPU batch sum), matching our independent 61-bit CRT $\theta = \pi$ values bit-for-bit on all `615 / 615` triples, followed by exact $\mathbb{Z}[x]/(x^{64} - 1)$ binomial inversion (`layeredOrdersFinset -> fullThreeLayerFinset`) and 80-digit `Decimal` evaluation (matching the independent `n = 3..11` all-posets census across all `297` complex values to $< 10^{-18}$).

### Direct Answers (Computed, Not Proved)

- **Question 1: Does the log-share keep rising?**
  - **On the fixed symmetric diagonal `(k, 2k, k)` at $\theta = \pi$ (`layeredOrdersFinset`, $k = 1 \dots 6$): No — it does not rise monotonically past $k = 5$.** The log-share rises from `0.25000000` ($k = 1$) to `0.67207586` ($k = 5$), then **dips at $k = 6$ to `0.65470014`** (`-0.01737572` below $k = 5$). However, it stays in the `~0.65` band rather than collapsing toward $2^{-n^2/4}$ suppression, and $|Z_{\text{layered}}(k, 2k, k; \pi)| / (4k)!$ grows sharply from `70.04` ($k = 5$) to `38,676.30` ($k = 6$).
  - **On multinomial totals over all $(a, b, c)$ with $a + b + c = n$ (`fullThreeLayerFinset`, $n = 3 \dots 20$, all 33 couplings): Coupling-dependent, with no uniform collapse.** At $\theta = \pi$ ($j = 32$), the log-share peaks at $n = 12$ (`0.799356`) and falls to `0.715701` at $n = 20$. Across all `32` non-zero couplings ($j = 1 \dots 32$), however, the `fullThreeLayerFinset` multinomial log-share **increased from $n = 18$ to $n = 20$ at `25` of `32` couplings** and decreased at only `7` ($j \in \{17, 22, 24, 25, 28, 29, 32\}$). At $n = 20$, every non-zero coupling remains strictly within **`[0.715701, 0.909472]`** (`fullThreeLayerFinset`, minimum at $\theta = \pi$, maximum at $\theta = \pi/32$) and **`[0.691114, 0.917526]`** (`layeredOrdersFinset`).

- **Question 2: Do different layer sizes $(a, b, c)$ cancel each other?**
  - **Yes — strongly at isolated $(n, \theta)$ combinations, but not uniformly across couplings and not strongly enough up to $n = 20$ to suppress the $O(n^2)$ exponent.** Using the cross-size cancellation ratio
    $$R_{\text{cancel}}(n, \theta) = \frac{\left|\sum_{a+b+c=n} \binom{n}{a,b,c} Z(a,b,c;\theta)\right|}{\sum_{a+b+c=n} \binom{n}{a,b,c} |Z(a,b,c;\theta)|} \in [0, 1],$$
    at $n = 20, \theta = \pi$, cross-size cancellation reaches `97.6%` (`R_cancel = 0.02417`) for `fullThreeLayerFinset` and `99.5%` (`R_cancel = 0.00504`) for `layeredOrdersFinset`. Yet at $n = 19, \theta = \pi$, cancellation is only `78.7%` (`R_cancel = 0.21270` for `full3`), and across all `32` non-zero couplings at $n = 20$, `fullThreeLayerFinset` `R_cancel` ranges from `0.02417` ($j = 32$) and `0.08017` ($j = 17$) up to `0.75377` ($\theta = \pi/4$), `0.78121` ($j = 18$), and `0.95956` ($\theta = \pi/32$). Even `97.6%` cancellation removes only `5.37` bits out of `127.51` bits of $\log_2|\text{full}_3(20)|$.

---

## 2. Pre-Registered Pilot Gate (`GO`, `78d3a90`)

Before launching the full `(6, 12, 6)` computation or the remaining 7-triple sweep, the pre-registered pilot (`campaigns.layered_order_sums_local_gpu pilot`) executed under an exclusive local GPU file lock (`0.00 CU`, `102.60 s` wall time) and satisfied all four pre-registered GO criteria (`validate_local_pilot_gate` + `validate_local_gpu_receipt` PASS):

| Pre-Registered Criterion (`78d3a90`) | Measured Result | Verdict |
| :--- | :--- | :---: |
| 1. Exact reproduction of `k = 1..5` at $\theta = \pi$ (`2`, `408`, `-7,759,520`, `-2,768,240,504,960`, `-170,411,638,975,967,135,232`) with `2/2` independent 30-bit check primes | `5/5` exact (`k=3`: `0.0004 s`, `k=4`: `0.0010 s`, `k=5`: `0.1304 s`); all `7/7` 30-bit residues verified | **PASS** |
| 2. Bit-exact dual-engine cross-check (`pi_b1_twolimb_fused` vs independent `pi_s8_perprime_ref`) across all `7` 30-bit primes on `(5, 10, 5)` and on `200` stratified orbits of `(6, 12, 6)` | `100%` bit-exact match on both `(5, 10, 5)` (`0.130 s` vs `0.384 s`) and `200` orbits / `174,574` rows of `(6, 12, 6)` (`0.103 s` vs `1.470 s`, `14.3×` speedup) | **PASS** |
| 3. Exact 3-limb base-128 `s8.s8.s32` 64-root NTT check on `(5, 10, 5)` across `7` 20-bit primes (`6` recon + `1` check, $c_r \ge 0$, $\sum c_r = 2^{100}$, $\theta = \pi$ match) | Exact match to `-170,411,638,975,967,135,232` in `97.825 s`, check prime verified | **PASS** |
| 4. Projected full `(6, 12, 6)` runtime $\le 7{,}200\text{ s}$ (`2 h`) from `2,000`-orbit stratified benchmark (`1,735,476` rows in `1.076 s`) | Projected `427.44 s` (`7.1 min` $\ll 7{,}200\text{ s}$; actual full run took `413.69 s`) | **PASS (`GO`)** |

---

## 3. Exact Symmetric Diagonal `(k, 2k, k)` at $\theta = \pi$ (`k = 1..6`)

All values below are exact sums over `layeredOrdersFinset (k, 2k, k)` (fixed layers of sizes $k, 2k, k$, cardinality $2^{4k^2}$, matching the `FullThreeLayerOscillatingSum4D.lean` definition at $\theta = \pi$). Note that for $k = 6$, only `layeredOrdersFinset (6, 12, 6)` at $\theta = \pi$ was computed; `fullThreeLayerFinset (6, 12, 6)` would require additional $(6, b, 6)$ sums for $b = 1 \dots 11$ and was not part of this run.

| $k$ | Layers $(k,2k,k)$ | $n=4k$ | $|\text{layered}|$ | Exact $Z_{\text{layered}}(k,2k,k;\pi)$ | $\log_2|Z| / (4k^2)$ | $|Z| / (4k)!$ | $v_2(Z)$ | Compute time |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `(1,2,1)` | `4` | `2^4` | `2` | `0.25000000` | `8.333333e-02` | `1` | stdlib CPU |
| `2` | `(2,4,2)` | `8` | `2^16` | `408` | `0.54202658` | `1.011905e-02` | `3` | stdlib CPU |
| `3` | `(3,6,3)` | `12` | `2^36` | `-7,759,520` | `0.63576489` | `1.619936e-02` | `5` | `0.000 s` |
| `4` | `(4,8,4)` | `16` | `2^64` | `-2,768,240,504,960` | `0.64581416` | `1.323074e-01` | `7` | `0.001 s` |
| `5` | `(5,10,5)` | `20` | `2^100` | `-170,411,638,975,967,135,232` | `0.67207586` | `7.004460e+01` | `9` | `0.130 s` |
| `6` | `(6,12,6)` | `24` | `2^144` | `-23,996,650,312,442,801,767,162,718,208` | `0.65470014` | `3.867630e+04` | `11` | `413.690 s` |

**7-Prime 30-Bit CRT Verification Certificate for `(6, 12, 6)` at $\theta = \pi$:**
- Primes (`5` reconstruction + `2` check): `[1073741789, 1073741783, 1073741741, 1073741723, 1073741719, 1073741717, 1073741689]` (product of first `5` primes $= 1.427247 \times 10^{45} > 2 \cdot 2^{144} = 4.460149 \times 10^{43}$).
- Exact residues mod $p_i$: `[891600710, 181288550, 755275970, 596435697, 274661821, 530231176, 1047337446]`.
- Both independent check primes (`1073741717`, `1073741689`) match the reconstructed signed integer exactly.

---

## 4. Exact Symmetric Diagonal `(k, 2k, k)` Across All 33 Couplings (`k = 1..5`)

With `(5, 10, 5)` now complete across all `64` mod-64 action bins (and all `(5, b, 5)` for $b \le 10$ available for exact binomial inversion), both `layeredOrdersFinset` and `fullThreeLayerFinset` on `(k, 2k, k)` are known at all `33` couplings $\theta_j = j\pi/32$ for $k = 1 \dots 5$. At $k = 1$, `|fullThreeLayerFinset (1, 2, 1)| = 1` so $\log_2(1) = 0$ and the normalized log-share is undefined (`— (count=1)`).

| $k$ | Family | $\theta=\pi$ share | $\theta=\pi/2$ share | $\theta=\pi/4$ share | $\max_{j>0, Z\neq 0}$ share ($j$) | $\min_{j>0, Z\neq 0}$ share ($j$) | Zero couplings ($j>0$) |
|---:|:---|---:|---:|---:|---:|---:|:---|
| `1` | `layeredOrdersFinset` | `0.250000` | `0.705482` | `0.926820` | `0.963523` (`j=7`) | `-0.122900` (`j=31`) | `none` |
| `1` | `fullThreeLayerFinset` | `— (count=1)` | `— (count=1)` | `— (count=1)` | `— (count=1)` | `— (count=1)` | `none` |
| `2` | `layeredOrdersFinset` | `0.542027` | `0.569486` | `0.880978` | `0.920669` (`j=7`) | `0.380885` (`j=26`) | `none` |
| `2` | `fullThreeLayerFinset` | `0.731021` | `0.606554` | `0.870986` | `0.895583` (`j=27`) | `0.457972` (`j=18`) | `none` |
| `3` | `layeredOrdersFinset` | `0.635765` | `0.614489` | `0.839328` | `0.872314` (`j=5`) | `0.523734` (`j=18`) | `none` |
| `3` | `fullThreeLayerFinset` | `0.708443` | `0.678676` | `0.852465` | `0.875293` (`j=5`) | `0.533183` (`j=18`) | `none` |
| `4` | `layeredOrdersFinset` | `0.645814` | `0.688131` | `0.797257` | `0.878521` (`j=5`) | `0.611917` (`j=18`) | `none` |
| `4` | `fullThreeLayerFinset` | `0.660626` | `0.711641` | `0.826764` | `0.868601` (`j=5`) | `0.649717` (`j=24`) | `none` |
| `5` | `layeredOrdersFinset` | `0.672076` | `0.718681` | `0.846329` | `0.857417` (`j=1`) | `0.651494` (`j=24`) | `none` |
| `5` | `fullThreeLayerFinset` | `0.678711` | `0.729888` | `0.853919` | `0.864297` (`j=1`) | `0.655753` (`j=24`) | `none` |

At $k = 5$ ($n = 20$), across all `32` non-zero couplings ($j = 1 \dots 32$), $|Z_{\text{layered}}(5, 10, 5; \theta_j)| / 20!$ ranges from **`16.82`** ($j = 24$, $\theta = 3\pi/4$) up to **`2.659 × 10^7`** ($j = 1$, $\theta = \pi/32$), and $|Z_{\text{full}}(5, 10, 5; \theta_j)| / 20!$ ranges from **`14.90`** ($j = 24$) up to **`2.474 × 10^7`** ($j = 1$). Exact $\theta = \pi$ `fullThreeLayerFinset` values on $(k, 2k, k)$ for $k = 1 \dots 5$ are `+1`, `+617`, `-15,291,329`, `-2,699,599,273,855`, and `-175,420,131,790,670,322,689`.

---

## 5. Complete `n = 3..20` Multinomial Totals Across All 33 Couplings (`615 / 615` Triples)

The final `7` unique triples of $n = 19, 20$ were computed on the local RTX 5090 in `332.84 s` wall time (`332.66 s` GPU batch sum: `(4,11,4..5)`: `14.181 s`, `(4,12,4)`: `95.588 s`, `(5,9,5..6)`: `19.224 s`, `(5,10,5)`: `97.323 s`, `(6,8,6)`: `106.342 s`), completing all `615` unique (`1,140` ordered) layer triples for $n = 3 \dots 20$. In the dominant-profile column, `x2` denotes the symmetric pair $(a, b, c) + (c, b, a)$ when $a \neq c$ (which carry identical histograms by time-reversal symmetry of the 4D Benincasa–Dowker action).

### 5.1 Full Three-Layer Multinomial Totals (`fullThreeLayerFinset`, Exact Binomial Inversion)

| $n$ | Ordered triples | $\theta=\pi$ share | $\theta=\pi$ cancel | $\theta=\pi/2$ share | $\theta=\pi/2$ cancel | $\theta=\pi/4$ share | $\theta=\pi/4$ cancel | $\max_{j>0, Z\neq 0}$ share ($j$) | $\min_{j>0, Z\neq 0}$ share ($j$) | Dominant at $\pi$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `3` | `1` | `1.000000` | `1.00000` | `1.000000` | `1.00000` | `1.000000` | `1.00000` | `1.000000` (`j=32`) | `1.000000` (`j=1`) | `(1,1,1)` |
| `4` | `3` | `0.808772` | `1.00000` | `0.850268` | `0.65889` | `0.942682` | `0.82325` | `0.991929` (`j=22`) | `0.628611` (`j=11`) | `(1,1,2)x2` |
| `5` | `6` | `0.818094` | `0.79487` | `0.665460` | `0.21673` | `0.916878` | `0.79444` | `0.954374` (`j=7`) | `0.611948` (`j=26`) | `(1,2,2)x2` |
| `6` | `10` | `0.413718` | `0.02941` | `0.726987` | `0.40722` | `0.899840` | `0.72412` | `0.925825` (`j=7`) | `0.413718` (`j=32`) | `(1,2,3)x2` |
| `7` | `15` | `0.675471` | `0.22685` | `0.721037` | `0.37273` | `0.890014` | `0.63689` | `0.904872` (`j=7`) | `0.675471` (`j=32`) | `(1,3,3)x2` |
| `8` | `21` | `0.673867` | `0.12435` | `0.689479` | `0.23066` | `0.886978` | `0.60400` | `0.896171` (`j=7`) | `0.655494` (`j=18`) | `(2,4,2)` |
| `9` | `28` | `0.776563` | `0.58492` | `0.739031` | `0.46005` | `0.880286` | `0.51724` | `0.884468` (`j=7`) | `0.678026` (`j=18`) | `(2,4,3)x2` |
| `10` | `36` | `0.734382` | `0.15509` | `0.751322` | `0.46539` | `0.875693` | `0.45850` | `0.875693` (`j=8`) | `0.662998` (`j=18`) | `(2,4,4)x2` |
| `11` | `45` | `0.794452` | `0.69823` | `0.760392` | `0.62417` | `0.869722` | `0.38575` | `0.888797` (`j=22`) | `0.697259` (`j=18`) | `(3,5,3)` |
| `12` | `55` | `0.799356` | `0.71305` | `0.749098` | `0.34784` | `0.863707` | `0.32068` | `0.885191` (`j=5`) | `0.704394` (`j=11`) | `(3,5,4)x2` |
| `13` | `66` | `0.788634` | `0.53242` | `0.747366` | `0.30036` | `0.856315` | `0.25099` | `0.887584` (`j=5`) | `0.727013` (`j=12`) | `(3,5,5)x2` |
| `14` | `78` | `0.787494` | `0.53521` | `0.733756` | `0.13668` | `0.846748` | `0.17527` | `0.892445` (`j=5`) | `0.728597` (`j=18`) | `(3,6,5)x2` |
| `15` | `91` | `0.786664` | `0.74221` | `0.754316` | `0.28631` | `0.836832` | `0.11574` | `0.890115` (`j=5`) | `0.754316` (`j=16`) | `(4,6,5)x2` |
| `16` | `105` | `0.765292` | `0.31322` | `0.755101` | `0.24725` | `0.849093` | `0.24992` | `0.880041` (`j=5`) | `0.755101` (`j=16`) | `(4,6,6)x2` |
| `17` | `120` | `0.765464` | `0.47173` | `0.757693` | `0.22791` | `0.861397` | `0.54837` | `0.884913` (`j=1`) | `0.741729` (`j=10`) | `(5,6,6)x2` |
| `18` | `136` | `0.747391` | `0.19127` | `0.761032` | `0.23621` | `0.870103` | `0.72479` | `0.893872` (`j=1`) | `0.747391` (`j=32`) | `(5,7,6)x2` |
| `19` | `153` | `0.745091` | `0.21270` | `0.757650` | `0.14433` | `0.877214` | `0.75399` | `0.902050` (`j=1`) | `0.745091` (`j=32`) | `(5,8,6)x2` |
| `20` | `171` | `0.715701` | `0.02417` | `0.766416` | `0.23427` | `0.883153` | `0.75377` | `0.909472` (`j=1`) | `0.715701` (`j=32`) | `(5,8,7)x2` |

### 5.2 Complete 33-Coupling Profile at `n = 19` and `n = 20` (`fullThreeLayerFinset`)

- At `n = 19` (`153` ordered triples, `|full_3(19)| = 93,642,992,770,868,615,931,774,393,661,626,126`, `Z_full(19; pi) = -114,009,435,539,175,130,567,755,014`):
  - `full3` log-share across $j = 1 \dots 32$: min **`0.745091`** ($j = 32$), max **`0.902050`** ($j = 1$); `R_cancel` min **`0.07965`** ($j = 19$), max **`0.95586`** ($j = 1$).
  - `layered` log-share across $j = 1 \dots 32$: min **`0.735532`** ($j = 16$), max **`0.910280`** ($j = 1$); `R_cancel` min **`0.05628`** ($j = 9$), max **`0.91476`** ($j = 1$).
- At `n = 20` (`171` ordered triples, `|full_3(20)| = 242,579,792,216,709,156,484,504,276,810,522,373,124`, `Z_full(20; pi) = +2,965,302,518,603,238,360,235,718,100`):
  - `full3` log-share across $j = 1 \dots 32$: min **`0.715701`** ($j = 32$), max **`0.909472`** ($j = 1$); `R_cancel` min **`0.02417`** ($j = 32$), max **`0.95956`** ($j = 1$).
  - `layered` log-share across $j = 1 \dots 32$: min **`0.691114`** ($j = 32$), max **`0.917526`** ($j = 1$); `R_cancel` min **`0.00504`** ($j = 32$), max **`0.94335`** ($j = 1$).
- The complete `64`-bin exact integer histograms and all `33`-coupling evaluations for every $n = 3 \dots 20$ and every diagonal $k = 1 \dots 5$ are committed in [`2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json`](2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json).

---

## 6. Cross-Checks, Verification Gates & Honest Limits

1. **Multi-Layer Exact Cross-Checks (all `0` discrepancies):**
   - `2/2` independent 30-bit check primes verified on `(3,6,3)`, `(4,8,4)`, `(5,10,5)`, and `(6,12,6)`.
   - Independent dual-engine PTX parity (`pi_b1_twolimb_fused` vs `pi_s8_perprime_ref`) bit-exact across all `7` 30-bit primes on `(5,10,5)` and on `200` stratified orbits (`174,574` expanded rows) of `(6,12,6)`.
   - `1/1` independent 20-bit NTT check prime (`6` reconstruction + `1` check prime on GPU; minimal sufficient reconstruction count + at least `1` check prime on CPU) + $c_r \ge 0$ + $\sum c_r = 2^{b(a+c)}$ + exact $\theta = \pi$ parity against independent 61-bit CRT verified across all `615 / 615` unique triples for $a + b + c \le 20$.
   - Exact parity against the independent `n = 1..11` CPU all-posets census (`297 / 297` complex values across $n = 3 \dots 11 \times 33$ couplings agree to $< 10^{-18}$) and bit-exact parity against the committed `2026-12-30` CPU summary for $n = 3 \dots 20$ at $\theta = \pi$ and $n = 3 \dots 18$ across all `33` couplings.
2. **Honest Limits:**
   - Every number in this receipt is **`computed, not proved`** (`kernel_authority == 0`).
   - Results cover finite sizes only (`n <= 24` on `(k, 2k, k)` at $\theta = \pi$, `n <= 20` for all 3-layer profiles at 33 couplings, `n <= 11` for all labelled posets in the companion CPU receipt) and do not establish an asymptotic theorem as $n \to \infty$.
   - For `(6, 12, 6)` at $\theta = \pi$, the sum is over `layeredOrdersFinset (6, 12, 6)` only (not `fullThreeLayerFinset (6, 12, 6)` and not non-$\pi$ couplings).
   - No external publications or third-party calculations are referenced or critiqued in this receipt; all definitions match our own `PhysProof/Foundations/Pregeometry/FullThreeLayerOscillatingSum4D.lean`.
