# GPU-4 Exact CPU Receipt — Exact Sums Over Layered and General Finite Partial Orders (4D Benincasa–Dowker Action)

- **Lane:** `GPU-4` (Exact Sums Over Layered Orders — for `CHAIN-7`)
- **Epistemic Status:** **`computed, not proved`** (`kernel_authority == 0`, `epistemic_label == "computed_not_proved"`). Finite-size exact integer computations do not prove or disprove asymptotic `n -> \infty` scaling theorems.
- **Colab GPU Units Spent:** `0.00 CU` (100% local CPU exact integer CRT/NTT & canonical poset enumeration; Colab `H100`/`A100` follow-on for `(6, 12, 6)` and the final `7` triples of `n = 19, 20` at non-`\pi` couplings is pre-registered in [`2026-12-30_gpu4_fp64_pilot_prereg.md`](2026-12-30_gpu4_fp64_pilot_prereg.md)).
- **Code & Machine-Readable Data:** [`campaigns/layered_order_sums.py`](../../campaigns/layered_order_sums.py) (pure stdlib core, `dependencies = []`), [`tests/test_layered_order_sums.py`](../../tests/test_layered_order_sums.py), [`2026-12-30_gpu4_layered_order_sums_cpu_summary.json`](2026-12-30_gpu4_layered_order_sums_cpu_summary.json).

## 1. Exact Definitions (Matching `PhysProof` Lean Definitions)

Every sum in this receipt uses the exact reduced 4D Benincasa–Dowker integer action from `PhysProof/Foundations/Pregeometry/BenincasaDowkerAction.lean`, `ThreeLayerOscillatingSum4D.lean`, and `FullThreeLayerOscillatingSum4D.lean`:

$$M(P) = N_0(P) - N_1(P) + 9 N_2(P) - 16 N_3(P) + 8 N_4(P), \qquad S_4(P) = \frac{4}{\sqrt{6}} M(P), \qquad Z(\mathcal{F}; \theta) = \sum_{P \in \mathcal{F}} e^{i \theta M(P)},$$

where `N_0 = |P|`, `N_1` counts links (empty open intervals), `N_2` counts cardinality-1 open intervals, `N_3` cardinality-2, and `N_4` cardinality-3, evaluated on the 33-point coupling grid `\theta_j = j \pi / 32` (`j = 0..32`; note `e^{i\theta_j M(P)}` depends only on `M(P) \bmod 64`).

We evaluate three finite-order families (all strictly our own finite partial orders defined in `PhysProof`):
1. **Fixed-layer orders `layeredOrdersFinset(a, b, c)`:** all `2^{b(a+c)}` pairs `(R, S)` of bipartite relations between bottom layer `A` (`|A|=a`), middle layer `B` (`|B|=b`), and top layer `C` (`|C|=c`), with all `a < c` ordered.
2. **Non-overlapping full three-layer orders `fullThreeLayerFinset(n)`:** the subset of `layeredOrdersFinset` where every middle vertex has at least one bottom predecessor and one top successor (`(2^a-1)^b (2^c-1)^b` per `(a, b, c)`), obtained from `layeredOrdersFinset` by exact polynomial binomial inversion in `\mathbb{Z}[x]/(x^{64}-1)` and weighted by multinomial coefficients `n! / (a! b! c!)`.
3. **All labelled finite partial orders on `n = 1..11` elements:** split by height (`height_1`, `height_2`, `height_3`, `height_3_full`, `height_3_nonfull`, `height_ge_4`) and order dimension (`dim_le_2` = `EmbedsInMinkowskiTwo` vs `dim_gt_2`).

Log-scale share for any non-empty family `\mathcal{F}` is defined as `\log_2 |Z(\mathcal{F}; \theta)| / \log_2 |\mathcal{F}|`. Cross-size cancellation ratio across ordered layer sizes `(a, b, c)` summing to `n` is defined as `|Z_{\text{tot}}(n; \theta)| / \sum_{a+b+c=n} \binom{n}{a,b,c} |Z(a,b,c;\theta)| \in [0, 1]` (smaller means stronger cancellation).

## 2. Exact Verification & Cross-Checks (All Passed)

- **Multi-prime CRT check primes:**
  - All `615` unique (`1,140` ordered) layer triples `a + b + c <= 20` at `\theta = \pi` were computed via 4-prime 61-bit CRT (`2` reconstruction primes + `2` independent 61-bit check primes) and passed `2/2` check primes on every triple.
  - `608 / 615` unique triples (`100%` of `n = 3..18` plus `608/615` of `n <= 20`) were computed at all `64` NTT roots modulo `3..7` distinct 20-bit primes `p \equiv 1 \pmod{64}` (`p < 2^{20}`, guaranteeing bit-exact `float64` matrix products up to `b = 12`). All `608/608` triples passed check-prime verification, `c_r >= 0`, `\sum_{r=0}^{63} c_r = 2^{b(a+c)}`, AND exact integer agreement at `\theta = \pi` against the independent 61-bit CRT run.
- **Exact binomial inversion & all-poset parity:**
  - All `444/444` unique triples with `a + b + c <= 18` inverted cleanly in `\mathbb{Z}[x]/(x^{64}-1)` with non-negative bins summing to `(2^a-1)^b (2^c-1)^b`.
  - All-posets canonical enumeration (`n = 1..11`) matched OEIS A000112 (`1..46,749,427` unlabelled), OEIS A001035 (`1..1,396,281,677,105,899` labelled), `ThreeLayer.threeLayerCount` (`6..10,494,132,844,206`), and brute-force `dim <= 2` (`129,183` at `n = 6`).
  - Binomial-inverted `fullThreeLayerFinset(n)` matched the independent all-posets `height_3_full` sum across ALL `9 \times 33 = 297` complex values (`n = 3..11`, `j = 0..32`) to relative error `< 10^{-18}` (and exact integer equality at `\theta = 0, \pi`).

## 3. Exact Calibration: Fixed Layers `(k, 2k, k)` at `\theta = \pi` (`k = 1..5`)

| `k` | `(a, b, c)` | `n` | `|layeredOrdersFinset|` | Exact `Z_layered(k, 2k, k; \pi)` | `\log_2|Z| / (4k^2)` | `|Z| / n!` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `(1, 2, 1)` | 4 | `2^4 = 16` | `+2` | `0.25000000` | `0.083333` |
| 2 | `(2, 4, 2)` | 8 | `2^16 = 65,536` | `+408` | `0.54202658` | `0.010119` |
| 3 | `(3, 6, 3)` | 12 | `2^36` | `-7,759,520` | `0.63576489` | `0.016199` |
| 4 | `(4, 8, 4)` | 16 | `2^64` | `-2,768,240,504,960` | `0.64581416` | `0.132307` |
| 5 | `(5, 10, 5)` | 20 | `2^100` | `-170,411,638,975,967,135,232` | `0.67207586` | `70.044596` |

## 4. Exact Multinomial Totals Across All `(a, b, c)` (`n = 3..20` at `\theta = \pi`; `n = 3..18` at 33 Couplings)

### 4.1 Exact `\theta = \pi` Totals (`n = 3..20`, All `615` Unique / `1,140` Ordered Triples)

| `n` | Exact `Z_full3(n; \pi)` | `full3` log-share | `full3` cancel ratio | Dominant `(a,b,c)` | `layered` log-share | `layered` cancel ratio |
|---:|---:|---:|---:|---|---:|---:|
| 3 | `+6` | `1.000000` | `1.00000` | `(1,1,1)` | — (`Z=0`) | `0.00000` |
| 4 | `+36` | `0.808772` | `1.00000` | `(1,1,2)` | `0.534069` | `1.00000` |
| 5 | `-310` | `0.818094` | `0.79487` | `(1,2,2)` | `0.580768` | `0.50000` |
| 6 | `+60` | `0.413718` | `0.02941` | `(2,2,2)` | `0.621620` | `0.39683` |
| 7 | `-7,238` | `0.675471` | `0.22685` | `(2,3,2)` | `0.626772` | `0.25993` |
| 8 | `-82,908` | `0.673867` | `0.12435` | `(2,4,2)` | `0.638357` | `0.19614` |
| 9 | `+10,622,586` | `0.776563` | `0.58492` | `(2,4,3)` | `0.707431` | `0.51256` |
| 10 | `-111,209,940` | `0.734382` | `0.15509` | `(3,4,3)` | `0.594778` | `0.01620` |
| 11 | `+22,106,570,618` | `0.794452` | `0.69823` | `(3,5,3)` | `0.750334` | `0.76893` |
| 12 | `-1,519,050,726,732` | `0.799356` | `0.71305` | `(3,5,4)` | `0.758958` | `0.69946` |
| 13 | `+77,169,374,760,634` | `0.788634` | `0.53242` | `(4,5,4)` | `0.753938` | `0.47401` |
| 14 | `-7,121,195,882,168,004` | `0.787494` | `0.53520` | `(4,6,4)` | `0.761343` | `0.53610` |
| 15 | `+864,498,808,652,502,714` | `0.786664` | `0.74221` | `(4,6,5)` | `0.765429` | `0.75165` |
| 16 | `-40,497,745,798,270,575,036` | `0.765292` | `0.31322` | `(5,6,5)` | `0.743676` | `0.24442` |
| 17 | `+7,658,040,678,159,817,998,074` | `0.765464` | `0.47173` | `(5,6,6)` | `0.751782` | `0.48409` |
| 18 | `-497,710,413,098,996,956,499,892` | `0.747391` | `0.19127` | `(5,8,5)` | `0.733112` | `0.15023` |
| 19 | `-114,009,435,539,175,130,567,755,014` | `0.745091` | `0.21270` | `(5,8,6)` | `0.737595` | `0.22891` |
| 20 | `+2,965,302,518,603,238,360,235,718,100` | `0.715701` | `0.02417` | `(5,8,7)` | `0.691114` | `0.00504` |

### 4.2 Coupling Sweep Summary (`n = 18` Across Representative Couplings `\theta_j = j\pi/32`)

At `n = 18`, across all `32` non-zero couplings `j = 1..32`, the `fullThreeLayerFinset` multinomial total stays above log-share **`0.747391`** (the minimum over all `32` non-zero couplings occurs at `\theta = \pi`, `j = 32`). In the dominant-profile columns below, `x2` denotes the combined symmetric ordered pair `(a,b,c)+(c,b,a)` (which is why Section 4.1's single ordered triple at `n = 18, \pi` is `(5,8,5)` while the combined symmetric pair here is `(5,7,6)x2`):

| `j` | `\theta / \pi` | `full3` log-share | `full3` cancel ratio | Dominant `full3` profile | `layered` log-share | `layered` cancel ratio |
|---:|---:|---:|---:|---|---:|---:|
| 1 | `1/32` | `0.893872` | `0.94532` | `(3,10,5)x2` | `0.901453` | `0.83882` |
| 4 | `4/32` | `0.867938` | `0.69868` | `(5,7,6)x2` | `0.881155` | `0.74686` |
| 8 | `8/32` (`\pi/4`) | `0.870103` | `0.72479` | `(4,9,5)x2` | `0.860170` | `0.47211` |
| 12 | `12/32` | `0.785507` | `0.32101` | `(5,7,6)x2` | `0.781090` | `0.27047` |
| 16 | `16/32` (`\pi/2`) | `0.761032` | `0.23621` | `(4,9,5)x2` | `0.747751` | `0.23186` |
| 20 | `20/32` | `0.825513` | `0.15481` | `(2,9,7)x2` | `0.813339` | `0.13198` |
| 24 | `24/32` | `0.785751` | `0.50880` | `(5,7,6)x2` | `0.775790` | `0.51273` |
| 31 | `31/32` | `0.830249` | `0.42012` | `(5,7,6)x2` | `0.819278` | `0.41727` |
| 32 | `32/32` (`\pi`) | `0.747391` | `0.19127` | `(5,7,6)x2` | `0.733112` | `0.15023` |

*(Full 33-coupling arrays for `n = 3..18` and diagonal `(k, 2k, k)` for `k = 1..4` are recorded in [`2026-12-30_gpu4_layered_order_sums_cpu_summary.json`](2026-12-30_gpu4_layered_order_sums_cpu_summary.json).)*

## 5. Exact Census of All Finite Partial Orders (`n = 1..11`), Split by Type

At `n = 11` (`46,749,427` unlabelled / `1,396,281,677,105,899` labelled partial orders):

| Type (`n = 11`) | Labelled count | Exact `Z(\pi)` | `\pi` log-share | `\pi/2` log-share | `\pi/4` log-share | `\min_{j>0,\, Z\neq 0}` log-share (`j`) |
|---|---:|---:|---:|---:|---:|---:|
| `all` | `1,396,281,677,105,899` | `-40,491,236,963` | `0.70039` | `0.75189` | `0.91202` | `0.69408` (`j=31`) |
| `height_2` | `1,014,466,283,292` | `0` | — (`Z=0`) | `0.65146` | `0.92195` | `0.08999` (`j=31`) |
| `height_3` | `181,782,466,114,326` | `+559,984,238` | `0.61350` | `0.68882` | `0.91169` | `0.61350` (`j=32`) |
| `height_3_full` | `10,494,132,844,206` | `+22,106,570,618` | `0.79445` | `0.76039` | `0.86972` | `0.69726` (`j=18`) |
| `height_3_nonfull` | `171,288,333,270,120` | `-21,546,586,380` | `0.72598` | `0.70228` | `0.91395` | `0.68633` (`j=18`) |
| `height_ge_4` | `1,213,484,744,708,280` | `-41,051,221,200` | `0.70361` | `0.75426` | `0.91914` | `0.70109` (`j=31`) |
| `dim_le_2` | `379,451,269,294,219` | `-143,557,745,123` | `0.76527` | `0.78987` | `0.91874` | `0.72646` (`j=24`) |
| `dim_gt_2` | `1,016,830,407,811,680` | `+103,066,508,160` | `0.73385` | `0.73176` | `0.91660` | `0.70546` (`j=19`) |

Key structural observations across `n = 1..11`:
- **`height_2` cancels nearly completely at `\theta = \pi`:** `Z_{h=2}(n; \pi) = 0` for every odd `n <= 11` and `-2` for every even `n <= 10`.
- **Strong cancellation between full and non-full height-3 orders:** at `n = 11, \theta = \pi`, `height_3_full` (`+22.11B`) and `height_3_nonfull` (`-21.55B`) have opposite signs and cancel by **`97.5%`**, leaving `height_3 = +560M`.
- **Opposite signs between `dim <= 2` (`EmbedsInMinkowskiTwo`) and `dim > 2`:** at `n = 11, \theta = \pi`, `dim_le_2` (`-143.56B`) and `dim_gt_2` (`+103.07B`) partially cancel to `all = -40.49B`; even though `dim_le_2` outnumbers `height_3_full` by `36\times` at `n = 11`, `height_3_full` already has a slightly higher log-share at `\theta = \pi` (`0.79445` vs `0.76527`).

## 6. Honest Answers to the Two Research Questions & Open Limits

1. **Does the log-scale share keep rising?** *(computed, not proved)*
   - Along the single balanced diagonal `(k, 2k, k)` at `\theta = \pi`, the share rises from `0.2500` (`k=1`) to `0.6721` (`k=5`); whether `(6, 12, 6)` continues to rise is **not yet computed** (pending Colab `H100`/`A100` capacity).
   - For the **multinomial-weighted total over all layer sizes `(a, b, c)`** at `\theta = \pi`, the share does **not** keep rising through `n = 20`: `fullThreeLayerFinset` peaks at `n = 12` (`0.799356`) and falls to `0.715701` at `n = 20` (still `1.22 \times 10^9 \cdot 20!`), while `layeredOrdersFinset` peaks at `n = 15` (`0.765429`) and falls to `0.691114` at `n = 20`. At `\theta = \pi/2`, by contrast, `fullThreeLayerFinset` rises gently from `0.7338` (`n = 14`) to `0.7610` (`n = 18`), and across all `32` non-zero couplings at `n = 18` the log-share stays `\ge 0.7474`.
2. **Do different layer sizes cancel each other?** *(computed, not proved)*
   - **Yes, strongly at `\theta = \pi` and `\theta = \pi/2`, and much less near small couplings such as `\theta = \pi/4` or `\pi/32`.** At `n = 20, \theta = \pi`, cross-size cancellation removes **`97.6%`** of the `fullThreeLayerFinset` sum of absolute weighted terms (`|tot|/\sum = 0.02417`) and **`99.5%`** of the `layeredOrdersFinset` sum (`0.00504`). Moreover, the largest individual weighted term at `n = 20, \theta = \pi` comes from asymmetric smaller-middle profiles such as `(5, 8, 7)` rather than the balanced `(5, 10, 5)` diagonal.
3. **Explicit scope limits (not computed in this CPU receipt):**
   - `(6, 12, 6)` at `\theta = \pi` (`n = 24`) and the final `7` unique triples of `n = 19, 20` at non-`\pi` couplings (`(4,11,4..5)`, `(4,12,4)`, `(5,9,5..6)`, `(5,10,5)`, `(6,8,6)`) await Colab `H100`/`A100` capacity.
   - All results are exact finite-size integers (`n <= 20`) and high-precision evaluations (`80`-digit `Decimal`) labelled **`computed, not proved`** (`kernel_authority == 0`).

## 7. Reproduction Command (Pure Stdlib Calibration + Unit Tests + Guards)

```bash
python3 -m campaigns.layered_order_sums calibrate-stdlib --max-k 3
python3 -m unittest tests.test_layered_order_sums -v
python3 -m guards.guard_mutation --repo . --workers 4
python3 -m guards.spdx_audit --repo . --check-pyproject --check-source
```
