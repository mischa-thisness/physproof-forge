# GPU-5 Research Receipt: Single-Set Variance & Smearing Scaling of the 4D Benincasa–Dowker Operator and Action in Flat-Slice de Sitter Spacetime

- **Lane:** `GPU-5` (companion empirical guidance for `CHAIN-6`, `PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalCurvatureLimit.lean`)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r6-gpu-5-local` (base `c900f4c`)
- **Pre-Registered Protocol:** [`docs/research/2026-12-30_gpu5_desitter4d_local_protocol.md`](2026-12-30_gpu5_desitter4d_local_protocol.md) (committed & pushed at **`fe77c55`** before running any GPU measurement)
- **Implementation:** [`campaigns/desitter4d_sprinkling_variance.py`](../../campaigns/desitter4d_sprinkling_variance.py) (pure Python stdlib core, `pyproject.toml` `dependencies = []`, PTX 8.0 bit-parallel `and.b64` + `popc.b64` GPU engine via `ctypes` + `libcuda.so.1`, zero `nvcc`, zero `torch`)
- **Machine-Readable Summary Receipt:** [`docs/research/2026-12-30_gpu5_desitter4d_variance_summary.json`](2026-12-30_gpu5_desitter4d_variance_summary.json) (`236,533` bytes, SHA-256 `b067651a8415ec3b58c4c1dc5a0ea55fdac1b7160b5441b0f031aea825009dcd`)
- **Hardware & Cost:** Local NVIDIA GeForce RTX 5090 Laptop GPU (`compute_cap = 12.0`, `23.46 GiB` VRAM), **`0.00 CU`** (zero cloud rental), seed `20261230`
  - Primary 7-level joint sweep (`run-local`): `2,131.81 s` (`35.5 min`), raw receipt `1,565,687` bytes, SHA-256 `660e109ebecf7b353672358d01432c397aad7abd6adb40ea2640a826a4c0b536`
  - High-$M$ $N = 10^6$ single-tip companion (`run-n1e6-tip`, $M = 64$, same base seed): `175.75 s` (`2.9 min`), raw receipt `100,851` bytes, SHA-256 `9912d6a4c908ad1d5fdff56170ed845157ba43f742adcdeb1ac3e02546060718`
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** **Every numerical result in this receipt is strictly *computed, not proved*.** Nothing in this document constitutes a Lean kernel proof. All measurements cover **one** spacetime — the flat-slice conformal half-space $\{t < 0\}$ of 4D de Sitter space with $H = 1$ ($R = 12$) — inside **one** causal diamond $D = I^+((-2,\vec{0})) \cap I^-((-1,\vec{0}))$ ($V_D \approx 0.027947292182$), at **one** tip $x_{\text{tip}} = (-1,\vec{0})$ for the operator (three test fields) and **one** compact interior cylinder $K = \{t \in [-1.45, -1.25], \|\vec{x}\| \le 0.12\} \subset D$ ($V_K \approx 0.000443904379$; note that the untouched pre-registered protocol prose printed `0.000444061576` while the code and `summary.json` evaluated the exact closed-form integral `0.0004439043786380507`) plus the full diamond $D$ for the action.

---

## 1. Executive Summary (Computed, Not Proved)

1. **Exact Calibration on `CHAIN-6`:** All four pre-registered verification gates passed (`0` integer bit-count discrepancies against an independent pure-Python `int.bit_count()` oracle on $N = 280$ and $N = 1{,}000$; `0` discrepancies vs pure IEEE-754 FP64 PTX at $N = 27{,}948$; `0` discrepancies for Chernoff-safe $\mathbb{P} < 10^{-24}$ volume pre-filtering; all `16` layer-count means, `4` unsmeared means, and `17` smeared fixed-$\rho_k$ anchors within $|z| \le 2.30 \le 3.5$). At $N = 1{,}000{,}000$ dots ($M = 64$, $\rho_k = 10^3$, $\epsilon = 2.795 \times 10^{-5}$), the smeared sample mean is **$-4.099 \pm 0.148$** vs exact `CHAIN-6` expectation **$-4.0578$** ($z = -0.28$, `1.00%` relative error, `64/64 = 100%` negative single sprinklings).
2. **Unsmeared Single Sets Diverge Severely (Both Operator and Action):**
   - At $N = 1{,}000{,}000$ dots ($\rho = 3.578 \times 10^7$), the unsmeared ($\epsilon = 1$) single-tip operator $B_\rho^{(4)}(1)(x_{\text{tip}})$ has sample SD **$9.79 \times 10^6$** ($M = 64$) — over **$1.6 \times 10^6$ times** larger than the continuum signal $-R/2 = -6.0$ — growing empirically as $\operatorname{SD} \propto \rho^{+0.808 \pm 0.013}$ ($R^2 = 0.9988$; steeper than asymptotic $\rho^{3/4}$ due to the 4D logarithmic lightcone factor).
   - Even after volume-averaging over $N_K \approx 15{,}884$ ($E[N_K] = 15{,}883.6$) interior points in $K$, the unsmeared curvature-density estimator $\hat{R}_K(C) = \hat{I}_{\text{EH}}(C; K) / V_K$ has sample SD **$1.06 \times 10^5$** at $N = 1{,}000{,}000$ (vs continuum $R = +12.0$), growing as $\operatorname{SD} \propto \rho^{+0.410 \pm 0.037}$ ($R^2 = 0.9618$). The unsmeared full-diamond action $\hat{I}_{\text{EH}}(C; D)$ grows similarly as $\rho^{+0.422 \pm 0.029}$ ($R^2 = 0.9817$, SD $= 190.6$ at $N = 3 \times 10^5$).
   - **Takeaway:** Our measurements speak against attempting an *unsmeared* ($\epsilon = 1$) single-set concentration theorem in Lean for either $B_\rho^{(4)}$ or the 4D Benincasa–Dowker action: up to a million points the spread grows empirically as a positive power of $\rho$.
3. **Three Distinct Critical Smearing Exponents $\alpha_c$ (for $\epsilon(\rho) \propto \rho^{-\alpha}$, $\ell_k = \ell\,\epsilon^{-1/4} \propto \rho^{-(1-\alpha)/4}$; all `±` values below are nominal 2D grid-OLS standard errors treating $(\rho, \epsilon)$ cells as independent — see Section 3.2 note on within-$\rho$ sprinkling reuse):**
   - **Single-tip operator $B_{\rho,\epsilon}^{(4)}(1)(x_{\text{tip}})$** ($110$ grid points, $N$ up to $10^6$ with $M = 64$, $R^2 = 0.9985$):
     $$\operatorname{SD} \propto \rho^{\,0.7940 \pm 0.0050}\,\epsilon^{\,1.3246 \pm 0.0050}, \qquad \alpha_c^{\text{tip}} = \frac{\gamma}{\beta} = \mathbf{0.5994 \pm 0.0032}$$
     (close to the Sorkin / Belenchia–Benincasa–Dowker scaling $\gamma = 3/4$, $\beta = 5/4$, $\alpha_c = 3/5 = 0.600$, `arXiv:gr-qc/0703099`, `arXiv:1510.04656`; true sprinkling-level error is larger than the nominal OLS `± 0.0032`). Numerically similar for $\phi_{\text{nz}} = 1 + x_1^2$ ($\alpha_c = 0.5992 \pm 0.0032$, $R^2 = 0.9985$) and $\phi_{\text{w}} = t + 1 + x_1^2$ ($\alpha_c = 0.5849 \pm 0.0030$, $R^2 = 0.9987$).
   - **Compact-interior bulk action $\hat{I}_{\text{EH},\epsilon}(C; K)$ and $\hat{R}_{K,\epsilon}(C)$** ($110$ grid points up to $N = 10^6$, $R^2 = 0.9713$):
     $$\operatorname{SD} \propto \rho^{\,0.2628 \pm 0.0160}\,\epsilon^{\,0.9410 \pm 0.0162}, \qquad \alpha_c^{\text{bulk}\,K} = \mathbf{0.2793 \pm 0.0151}$$
     (excluding `N_1e6`, where `26` of the `110` cells rest on `M = 6` sprinklings, gives $\alpha_c = 0.2972$ on `84` cells with $M \ge 64$).
     Volume averaging over $N_K = \rho V_K$ interior points opens a **much wider** concentration window $\alpha \in (0.28, 1)$ than at a single tip $\alpha \in (0.60, 1)$. At $N = 10^6$ and $\alpha = 0.70$, $\hat{R}_{K,\epsilon}$ achieves sample mean **$+12.13$** (vs exact $R = +12.0$) with SD **$4.66$** — a **$22{,}800\times$** SD reduction relative to unsmeared ($106{,}290 \to 4.66$).
   - **Full-diamond continuum action $\hat{I}_{\text{EH},\epsilon}(C; D)$ vs dimensionless quantum action $S_{\text{BD},\epsilon}^{(4)}(C)$** ($58$ grid points up to $N = 10^5$, $R^2 = 0.9638$; high-$\rho$ $\rho \ge 10^5$, $n = 40$, $R^2 = 0.9816$):
     - Classical continuum action $\hat{I}_{\text{EH},\epsilon}(C; D)$: $\alpha_c = \mathbf{0.2698 \pm 0.0208}$ (high-$\rho$: $0.2588 \pm 0.0209$), concentrating tightly around $\approx 2.6$–$2.9$ (rising toward bulk $12 V_D = 0.3354$ plus the codimension-2 waist joint area contribution $2 A_{\text{waist}} = 8\pi/9 \approx 2.7925$, sum $3.128$; not pure bulk).
     - Dimensionless quantum action $S_{\text{BD},\epsilon}^{(4)}(C) = \frac{\sqrt{\rho}}{2}\hat{I}_{\text{EH},\epsilon}(C; D)$: $\operatorname{SD} \propto \rho^{0.800 \pm 0.027}\epsilon^{1.112 \pm 0.030}$, requiring $\alpha > \mathbf{0.720 \pm 0.021}$ (high-$\rho$: $0.684 \pm 0.021$) for $O(1)$ phase stability (consistent with `arXiv:1001.2725`). At fixed $\rho_k = 10^3$ ($\alpha = 1$), $\operatorname{SD}(S_{\text{BD},\epsilon})$ saturates at a constant $O(1)$ value ($4.23 \to 4.12 \to 4.28$ across $\rho = 10^5 \to 3.58 \times 10^6$).
4. **Finite-Variance Tails (Chebyshev + Borel–Cantelli Viable in Lean):** Across all high-$M$ unsmeared observables ($\rho \ge 10^4$, $M \ge 64$), sample excess kurtosis stays near Gaussian in **$[-0.59, +0.88]$** (peaking at `+0.88` on `rho_1e4` `act_k_rest`, $M = 600$). Across all `689` unsmeared and smeared cells ($\rho \ge 10^4$, $M \ge 64$), sample excess kurtosis spans **$[-0.82, +5.46]$** (`61/689` cells $> 1.0$, `29/689` $> 2.0$, peaking at `+5.46` on `N_3e5` `tip_op_nz`/`tip_op1` at $\epsilon = 0.0932$, $M = 100$), showing moderate finite-sample leptokurtosis in some smeared cells rather than uniform Gaussianity, while remaining well-behaved and finite-variance throughout. An explicit $L^2$ second-moment bound + Chebyshev's inequality (plus Borel–Cantelli along a geometric density ladder $\rho_m = 2^m$) is therefore sufficient in Lean without needing sub-Gaussian concentration machinery.

---

## 2. Pre-Registered Verification Gates & `CHAIN-6` Calibration (Computed, Not Proved)

### 2.1 Bit-Exactness & Precision Gates (All 4 PASS)

| Gate | Description | Result |
| :--- | :--- | :--- |
| **Gate 1 (Oracle Parity)** | GPU PTX `and.b64` + `popc.b64` vs independent pure-Python `int.bit_count()` on $N = 280$ & $N = 1{,}000$ (out-degrees, full hist, $K$ hist, targeted $K$ hist) | **PASS** — `max_int_diff = 0`, `max_rel_fp64_diff = 5.35e-14 <= 1e-12` |
| **Gate 2 (FP64 Parity)** | Fast FP32-screen + exact FP64 lightcone tie-break vs pure IEEE-754 FP64 PTX at $\rho = 10^6$ ($N = 27{,}948$) | **PASS** — `max_int_diff = 0` |
| **Gate 3 (Pre-Filter Parity)** | Unfiltered bit-parallel vs Chernoff-safe ($\mathbb{P} < 10^{-24}$) monotone-$\sigma$ pre-filtered early-exit at $\rho = 10^6$ ($N = 27{,}948$) | **PASS** — `unsmeared_int_diff = 0`, `cut500_int_diff = 0`, `rel_diff(eps=0.1) = 1.20e-14` |
| **Gate 4 (`CHAIN-6` Calibration)** | All 16 layer counts ($\rho = 10^3..10^6$), 4 unsmeared means, 17 smeared $\rho_k$ anchors, and $\rho = 10^6, \rho_k = 10^3$ anchor | **PASS** — `max|z|_layers = 2.30`, `max|z|_unsmeared = 1.77`, `max|z|_smeared = 2.15` (all $\le 3.5$); anchor rel err `8.80% <= 10%` (`1.00%` at $N=10^6, M=64$) |

### 2.2 Exact Layer Counts & High-SNR Smeared Calibration Against `CHAIN-6`

Exact Gauss–Legendre expectations match `DeSitterFourDimensionalCurvatureLimit.lean` (`-4.058, -5.191, -5.668, -5.869 -> -6.0`).

| Level | $\rho$ | $E[N]$ | $M_{\text{tip}}$ | $\bar{N}_0$ (Exact, $z$) | $\bar{N}_1$ (Exact, $z$) | $\bar{N}_2$ (Exact, $z$) | $\bar{N}_3$ (Exact, $z$) | Smeared $\rho_k = 10^3$ Mean $\pm$ SE (Exact $-4.0578$, $z$) |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| `rho_1e3` | $1.00\times 10^3$ | $27.95$ | $4{,}000$ | $15.59$ ($15.52$, $+1.09$) | $4.53$ ($4.58$, $-1.34$) | $2.42$ ($2.42$, $+0.18$) | $1.50$ ($1.51$, $-0.66$) | $+33.86 \pm 29.28$ ($+1.29$, $\epsilon=1$) |
| `rho_1e4` | $1.00\times 10^4$ | $279.5$ | $2{,}000$ | $67.73$ ($67.74$, $-0.04$) | $27.70$ ($27.80$, $-0.69$) | $18.39$ ($18.49$, $-0.88$) | $13.83$ ($14.04$, $-2.30$) | $-3.691 \pm 2.297$ ($+0.16$, $\epsilon=10^{-1}$) |
| `rho_1e5` | $1.00\times 10^5$ | $2{,}795$ | $800$ | $244.82$ ($246.00$, $-1.18$) | $114.09$ ($113.73$, $+0.74$) | $81.24$ ($81.38$, $-0.38$) | $66.12$ ($65.44$, $+2.11$) | $-4.301 \pm 0.966$ ($-0.25$, $\epsilon=10^{-2}$) |
| `rho_1e6` | $1.00\times 10^6$ | $27{,}947$ | $400$ | $821.28$ ($823.86$, $-0.86$) | $400.37$ ($399.31$, $+0.74$) | $294.76$ ($293.91$, $+0.78$) | $241.62$ ($241.45$, $+0.19$) | $-3.701 \pm 0.460$ ($+0.78$, $\epsilon=10^{-3}$) |
| `N_1e5` | $3.58\times 10^6$ | $100{,}000$ | $160$ | $1589.1$ ($1582.4$, $+1.08$) | $772.4$ ($776.7$, $-1.28$) | $572.3$ ($576.0$, $-1.61$) | $474.7$ ($475.9$, $-0.60$) | $-3.866 \pm 0.368$ ($+0.52$, $\epsilon=2.79\times 10^{-4}$) |
| `N_3e5` | $1.07\times 10^7$ | $300{,}000$ | $100$ | $2752.8$ ($2763.1$, $-0.75$) | $1366.3$ ($1365.4$, $+0.15$) | $1012.4$ ($1016.8$, $-1.07$) | $842.65$ ($842.66$, $-0.00$) | $-4.139 \pm 0.295$ ($-0.27$, $\epsilon=9.32\times 10^{-5}$) |
| `N_1e6` (joint) | $3.58\times 10^7$ | $1{,}000{,}000$ | $6$ | $4991.8$ ($5072.8$, $-1.14$) | $2515.2$ ($2518.5$, $-0.09$) | $1894.0$ ($1880.6$, $+0.45$) | $1545.8$ ($1562.0$, $-0.53$) | $-3.729 \pm 0.351$ ($+0.94$, $\epsilon=2.79\times 10^{-5}$) |
| `N_1e6` (tip64) | $3.58\times 10^7$ | $1{,}000{,}000$ | $64$ | $5071.9$ ($5072.8$, $-0.05$) | $2534.6$ ($2518.5$, $+1.69$) | $1884.2$ ($1880.6$, $+0.49$) | $1563.9$ ($1562.0$, $+0.29$) | **$-4.099 \pm 0.148$ ($-0.28$, `1.00%` rel err)** |

---

## 3. Realization-to-Realization Scatter: Unsmeared vs Smeared (Computed, Not Proved)

### 3.1 Unsmeared ($\epsilon = 1$) Scatter Across Density Levels

| Level | $E[N]$ | `tip_op1` SD / IQR ($M$, kurt) | `tip_op_w` SD ($M$) | `act_k_rest` $\hat{R}_K$ SD / IQR ($M_K$, kurt) | `act_full_ieh` SD / IQR ($M_{\text{full}}$, kurt) | `act_full_sbd` SD ($M_{\text{full}}$) |
| :--- | ---: | :--- | ---: | :--- | :--- | ---: |
| `rho_1e3` | $28$ | $1{,}852$ / $2{,}375$ ($4{,}000$, $+0.33$) | $862$ ($4{,}000$) | $1{,}068$ / $0$ ($1{,}000$, $+25.2$*) | $3.303$ / $3.305$ ($1{,}000$, $+3.59$) | $52.23$ ($1{,}000$) |
| `rho_1e4` | $279$ | $15{,}728$ / $20{,}739$ ($2{,}000$, $+0.15$) | $5{,}659$ ($2{,}000$) | $5{,}919$ / $6{,}566$ ($600$, $+0.88$) | $14.01$ / $19.51$ ($600$, $-0.25$) | $700.4$ ($600$) |
| `rho_1e5` | $2{,}795$ | $1.001 \times 10^5$ / $1.392 \times 10^5$ ($800$, $+0.11$) | $3.169 \times 10^4$ ($800$) | $1.685 \times 10^4$ / $2.341 \times 10^4$ ($300$, $-0.52$) | $38.54$ / $52.66$ ($300$, $-0.28$) | $6{,}094$ ($300$) |
| `rho_1e6` | $27{,}947$ | $6.098 \times 10^5$ / $8.132 \times 10^5$ ($400$, $+0.12$) | $1.775 \times 10^5$ ($400$) | $3.674 \times 10^4$ / $4.425 \times 10^4$ ($200$, $+0.01$) | $88.37$ / $133.1$ ($200$, $-0.59$) | $4.418 \times 10^4$ ($200$) |
| `N_1e5` | $100{,}000$ | $1.719 \times 10^6$ / $2.029 \times 10^6$ ($160$, $+0.66$) | $4.964 \times 10^5$ ($160$) | $4.993 \times 10^4$ / $7.054 \times 10^4$ ($160$, $-0.21$) | $122.5$ / $139.9$ ($50$, $-0.23$) | $1.159 \times 10^5$ ($50$) |
| `N_3e5` | $300{,}000$ | $3.563 \times 10^6$ / $4.516 \times 10^6$ ($100$, $+0.68$) | $9.525 \times 10^5$ ($100$) | $6.338 \times 10^4$ / $7.533 \times 10^4$ ($64$, $-0.14$) | $190.6$ / $64.68$ ($10$, $+1.21$) | $3.123 \times 10^5$ ($10$) |
| `N_1e6` | $1{,}000{,}000$ | **$9.793 \times 10^6$ / $1.128 \times 10^7$** ($64$, $-0.35$)** | **$2.709 \times 10^6$** ($64$)** | **$1.063 \times 10^5$ / $1.395 \times 10^5$** ($6$, $-1.39$) | *(not run at $10^6$)* | *(not run at $10^6$)* |

\* At `rho_1e3`, $E[N_K] = 0.444 < 1$, so most sprinklings have $N_K = 0$ (zero IQR, discrete spike kurtosis). \*\* From the `M = 64` `run-n1e6-tip` companion (the $M = 6$ primary run gave `tip_op1` SD $= 1.103 \times 10^7$, `tip_op_w` SD $= 3.377 \times 10^6$).

### 3.2 Power-Law Scaling Fits: $\operatorname{SD}(\rho, \epsilon) = A\,\rho^\gamma \epsilon^\beta$ and $\alpha_c = \gamma / \beta$

Fitted by 2D OLS on the asymptotic smeared grid ($\rho \ge 10^4$, $\epsilon \le 0.2$, $\rho_k = \epsilon\rho \ge 10^3$; sensitivity checks on $\rho \ge 10^5$, $\epsilon \le 0.1$, $\rho_k \ge 3\times 10^3$ and on bulk $K$ excluding $N = 10^6$ shown alongside):

> **Important note on error bars and within-$\rho$ correlation:** Every `±` uncertainty in the table below is a **nominal OLS standard error treating all $n$ grid cells $(\rho, \epsilon)$ as independent**. Within each density level $\rho$, the same $M$ sprinklings are evaluated across all $\epsilon$ values (only different $\rho$ levels use independent sprinklings), so cells sharing a density level are correlated and the **true sprinkling-level uncertainties are larger** than these nominal OLS values (no sprinkling-level bootstrap was computed because per-sprinkling arrays were not saved). The same within-$\rho$ reuse holds for `act_k_ieh` / `act_k_rest` ($\alpha_c = 0.2793$) and `act_full_*`; in particular, for `act_k_rest` the top density `N_1e6` contributes `26` of the `110` cells from only `M_k = 6` sprinklings, and dropping `N_1e6` (`84` cells, $M_k \ge 64$ everywhere) shifts the fit from `0.2793` to `0.2972`.

| Observable | Fit Grid | $n$ | $\gamma$ ($\rho$ exp.) | $\beta$ ($\epsilon$ exp.) | Critical $\alpha_c = \gamma/\beta$ | Critical $\ell_k \propto \ell^{p_c}$ ($p_c = 1-\alpha_c$) | $R^2$ | Unsmeared 1D Slope ($\epsilon=1$) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`tip_op1`** ($\phi \equiv 1$) | primary + `tip64` | $110$ | $0.7940 \pm 0.0050$ | $1.3246 \pm 0.0050$ | **$0.5994 \pm 0.0032$** | $0.4006$ (theory $2/5$) | `0.9985` | $+0.8077 \pm 0.0127$ (`R²=0.9988`) |
| `tip_op1` (primary $M=6$ at $10^6$) | all $\rho \ge 10^4$ | $110$ | $0.7914 \pm 0.0103$ | $1.3045 \pm 0.0105$ | $0.6067 \pm 0.0068$ | $0.3933$ | `0.9933` | $+0.8138 \pm 0.0122$ (`R²=0.9989`) |
| **`tip_op_nz`** ($\phi = 1 + x_1^2$) | primary + `tip64` | $110$ | $0.7935 \pm 0.0050$ | $1.3242 \pm 0.0050$ | **$0.5992 \pm 0.0032$** | $0.4008$ | `0.9985` | $+0.8078 \pm 0.0130$ (`R²=0.9987`) |
| **`tip_op_w`** ($\phi = t+1+x_1^2$) | primary + `tip64` | $110$ | $0.7537 \pm 0.0044$ | $1.2887 \pm 0.0045$ | **$0.5849 \pm 0.0030$** | $0.4151$ | `0.9987` | $+0.7597 \pm 0.0080$ (`R²=0.9994`) |
| **`act_k_ieh` / `act_k_rest`** (bulk $K$) | all $\rho \ge 10^4$ | $110$ | $0.2628 \pm 0.0160$ | $0.9410 \pm 0.0162$ | **$0.2793 \pm 0.0151$** | $0.7207$ | `0.9713` | $+0.4104 \pm 0.0366$ (`R²=0.9618`) |
| `act_k_rest` (excl. `N_1e6` $M=6$) | $\rho \in [10^4, 1.07\times 10^7]$ | $84$ | $0.2954$ | $0.9941$ | $0.2972$ | $0.7028$ | `0.9753` | — |
| `act_k_rest` (high-$\rho$ sensitivity) | $\rho \ge 10^5$ | $82$ | $0.2576 \pm 0.0196$ | $0.9251 \pm 0.0191$ | $0.2785 \pm 0.0190$ | $0.7215$ | `0.9696` | — |
| **`act_full_ieh`** ($\hat{I}_{\text{EH}}(C; D)$) | all $\rho \ge 10^4$ | $58$ | $0.3000 \pm 0.0267$ | $1.1119 \pm 0.0303$ | **$0.2698 \pm 0.0208$** | $0.7302$ | `0.9638` | $+0.4217 \pm 0.0288$ (`R²=0.9817`) |
| `act_full_ieh` (high-$\rho$ sensitivity) | $\rho \ge 10^5$ | $40$ | $0.3042 \pm 0.0274$ | $1.1754 \pm 0.0275$ | $0.2588 \pm 0.0209$ | $0.7412$ | `0.9816` | — |
| **`act_full_sbd`** ($S_{\text{BD}}(C; D)$) | all $\rho \ge 10^4$ | $58$ | $0.8000 \pm 0.0267$ | $1.1119 \pm 0.0303$ | **$0.7195 \pm 0.0209$** | $0.2805$ | `0.9640` | $+0.9217 \pm 0.0288$ (`R²=0.9961`) |
| `act_full_sbd` (high-$\rho$ sensitivity) | $\rho \ge 10^5$ | $40$ | $0.8042 \pm 0.0274$ | $1.1754 \pm 0.0275$ | $0.6842 \pm 0.0205$ | $0.3158$ | `0.9809` | — |

### 3.3 Power-Law Trajectories $\epsilon_\alpha(\rho) = \min(1, (\rho / 10^3)^{-\alpha})$

#### Single-Tip Operator `tip_op1` ($\phi \equiv 1$, continuum $-6.0$; `N_1e6` from $M = 64$ `tip64`)

| $\alpha$ | Regime | `rho_1e3` SD | `rho_1e4` SD | `rho_1e5` SD | `rho_1e6` SD | `N_1e5` SD | `N_3e5` SD | `N_1e6` SD (Mean, Sign Acc.) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0.00` | Unsmeared (diverges) | $1{,}852$ | $15{,}728$ | $100{,}083$ | $609{,}804$ | $1.72\times 10^6$ | $3.56\times 10^6$ | **$9.79\times 10^6$** ($-1.02\times 10^6$, $53\%$) |
| `0.50` | Sub-critical (grows) | $1{,}852$ | $687.2$ | $722.4$ | $824.8$ | $1{,}084$ | $1{,}299$ | **$1{,}539$** ($+102.2$, $50\%$) |
| `0.60` | **Critical plateau ($\alpha_c = 3/5$)** | $1{,}852$ | $452.1$ | $367.5$ | $348.5$ | $353.7$ | $349.6$ | **$398.4$** ($+64.9$, $41\%$) |
| `0.70` | Super-critical (shrinks) | $1{,}852$ | $305.1$ | $191.3$ | $150.9$ | $115.7$ | $114.6$ | **$110.5$** ($+15.7$, $45\%$) |
| `0.80` | Strongly super-critical | $1{,}852$ | $209.7$ | $101.2$ | $58.96$ | $39.86$ | $33.91$ | **$24.78$** ($-2.17$, $52\%$) |
| `0.90` | Strong smearing ($\rho_k = 2{,}853$) | $1{,}852$ | $146.1$ | $52.90$ | $23.77$ | $13.10$ | $9.06$ | **$5.36$** ($-4.04$, $73\%$) |
| `1.00` | Fixed $\rho_k = 10^3$ (biased!) | $1{,}852$ | $102.7$ | $27.33$ | $9.20$ | $4.66$ | $2.95$ | **$1.18$** ($-4.10$, $100\%$, bias $-4.06 \ne -6$) |

#### Compact-Interior Bulk Curvature Estimator `act_k_rest` ($\hat{R}_{K,\epsilon}(C)$, continuum $R = +12.0$)

| $\alpha$ | Regime | `rho_1e4` SD | `rho_1e5` SD | `rho_1e6` SD | `N_1e5` SD | `N_3e5` SD | `N_1e6` SD (Mean, Sign Acc.) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `0.00` | Unsmeared (diverges) | $5{,}919$ | $16{,}855$ | $36{,}741$ | $49{,}927$ | $63{,}382$ | **$106{,}290$** ($-42{,}263$, $33\%$) |
| `0.20` | Sub-critical / marginal | $1{,}383$ | $1{,}214$ | $1{,}159$ | $1{,}041$ | $1{,}063$ | $461.8$ ($+835.6$) |
| `0.333` | Super-critical ($\alpha > 0.28$) | $642.8$ | $392.8$ | $270.4$ | $237.0$ | $171.5$ | $172.0$ ($+32.5$) |
| `0.50` | Clean bulk concentration | $298.9$ | $120.8$ | $60.49$ | $42.49$ | $27.76$ | **$17.34$** ($+23.70$, $100\%$) |
| `0.60` | Strong bulk concentration | $202.3$ | $67.74$ | $26.18$ | $16.69$ | $11.80$ | **$7.80$** ($+15.17$, $100\%$) |
| `0.70` | **Sweet spot at $N = 10^6$** | $138.4$ | $39.02$ | $13.64$ | $7.84$ | $6.12$ | **$4.66$** (**$+12.13$** vs $+12.0$, $100\%$) |
| `0.80` | Tight scatter (finite-$\rho_k$ bias) | $94.38$ | $23.26$ | $8.19$ | $4.78$ | $3.56$ | **$2.12$** ($+9.40$, $100\%$) |
| `1.00` | Fixed $\rho_k = 10^3$ (biased!) | $44.37$ | $8.46$ | $2.47$ | $1.32$ | $0.72$ | **$0.28$** ($+9.88$, $100\%$, biased*) |

\* **Independent Analytical Cross-Check of Finite-$\rho_k$ Bias Inside $K$:** Because points in $K$ ($t \in [-1.45, -1.25]$) have a past diamond to $p = (-2, \vec{0})$ of height $0.55\text{–}0.75$ (volume $\sim 0.0030$, roughly $10\times$ smaller than $V_D$), exact Gauss–Legendre evaluation of $-2\,\mathbb{E}[B_{\rho_k}^{(4)}(1)]$ across $t \in [-1.45, -1.25]$ predicts the observed non-monotonic finite-$\rho_k$ bias oscillation verbatim: volume-weighted mean $\approx +9.9$ at $\rho_k = 10^3$ (measured $+10.00 \pm 0.09$ at $N = 3\times 10^5$, $+9.88 \pm 0.12$ at $N = 10^6$), dipping to $\approx +6.4$ at $\rho_k = 3\times 10^3$ (measured $+6.28 \pm 0.26$ at $N = 3\times 10^5$, $+6.40 \pm 0.54$ at $N = 10^6$), rising to $\approx +8.6$ at $\rho_k = 10^4$ (measured $+8.79 \pm 0.57$ at $N = 10^5$, $+7.90 \pm 0.58$ at $N = 3\times 10^5$, $+10.07 \pm 0.99$ at $N = 10^6$), and relaxing monotonically toward $+12.0$ for $\rho_k \ge 3\times 10^4$. This empirically confirms why $\alpha < 1$ strictly (so $\rho_k = \epsilon\rho \to \infty$) is required for zero asymptotic bias.

#### Full-Diamond Action `act_full_ieh` vs Quantum Action `act_full_sbd` (Up to $N = 10^5$, $M = 50$)

| $\alpha$ | `act_full_ieh` Mean (`rho_1e4` $\to$ `N_1e5`) | `act_full_ieh` SD (`rho_1e4` $\to$ `N_1e5`) | `act_full_sbd` SD (`rho_1e4` $\to$ `N_1e5`) |
| :---: | :--- | :--- | :--- |
| `0.00` | $+2.57 \to -0.83$ ($+35.1$ at $N = 3\times 10^5$) | $14.01 \to 122.5$ ($190.6$ at $3\times 10^5$) | $700 \to 115{,}905$ ($312{,}278$ at $3\times 10^5$) |
| `0.333` | $+2.23 \to +2.88$ | $1.527 \to 0.620$ | $76.36 \to 586.6$ (grows) |
| `0.50` | $+2.04 \to +2.68$ | $0.724 \to 0.095$ | $36.22 \to 89.87$ (grows) |
| `0.60` | $+1.95 \to +2.54$ | $0.485 \to 0.030$ | $24.27 \to 28.84$ (near-flat) |
| `0.70` | $+1.87 \to +2.36$ | $0.333 \to 0.013$ | $16.63 \to 12.55$ (shrinks) |
| `0.80` | $+1.79 \to +2.15$ | $0.233 \to 0.007$ | $11.67 \to 7.08$ (shrinks) |
| `1.00` ($\rho_k=10^3$) | $+1.628 \to +1.628$ (exact fixed-$\rho_k$ constancy) | $0.128 \to 0.0045$ ($\propto \rho^{-1/2}$) | $6.40 \to 4.28$ (constant $O(1)$!) |

Notice that full-diamond $\hat{I}_{\text{EH},\epsilon}(C; D)$ converges toward $\approx 2.9\text{–}3.1$, far above pure bulk $12 V_D = 0.3354$ and matching the inclusion of the codimension-2 waist 2-sphere joint contribution ($A_{\text{waist}} = 4\pi/9 \approx 1.3963$, $12 V_D + 2 A_{\text{waist}} = 3.1279$). Compact interior $K$ avoids this boundary/joint contribution completely, empirically confirming `CHAIN-6`'s Theorem 9 design choice.

---

## 4. Honest Recommendation for `CHAIN-6`: Which Single-Set Theorem Is Worth Trying in Lean?

Based on these computed measurements (strictly *computed, not proved*), here is the concrete roadmap for formalizing single-set concentration on top of `DeSitterFourDimensionalCurvatureLimit.lean`:

1. **Do NOT attempt unsmeared ($\epsilon = 1$) single-set concentration:** Our measurements speak against it: up to a million points the spread grows — $\operatorname{SD}(B_\rho^{(4)}(1))$ grows empirically like $\sim \rho^{0.81}$ (reaching $9.79 \times 10^6$ at $N = 10^6$), and the bulk-integrated unsmeared action $\hat{I}_{\text{EH}}(C; K)$ grows like $\sim \rho^{0.41}$.
2. **Best Tier-1 Single-Set Theorem to Prove in Lean (Cleanest, Shortest Path from `CHAIN-6`):**
   **$L^2$ Variance Bound + Chebyshev Concentration in Probability for the Smeared Single-Tip Operator $B_{\rho,\epsilon(\rho)}^{(4)}(\phi)(x_{\text{tip}})$ on Flat-Slice 4D de Sitter.**
   - **Exact algebraic leverage:** Because the Poisson-thinning identity $\mathbb{E}[B_{\rho,\epsilon}^{(4)}(\phi)(x_{\text{tip}})] = \mathbb{E}[B_{\epsilon\rho, 1}^{(4)}(\phi)(x_{\text{tip}})]$ holds identically, **ALL** of `CHAIN-6`'s existing expectation limit theorems (`expected_sprinkledOperator_deSitter4_const_one_tendsto` and `expected_sprinkledOperator_deSitter4_tendsto`) transfer immediately to the smeared mean whenever $\epsilon(\rho)\rho \to \infty$ (i.e. $\alpha < 1$)!
   - **What needs to be proved:** A single second-moment bound via the Mecke / Campbell–Slivnyak formula for the Poisson point process `finiteVolumeLaw ρ`:
     $$\operatorname{Var}_{\rho}\!\left(B_{\rho,\epsilon}^{(4)}(\phi)(x_{\text{tip}})\right) \le C(\phi, p, x_{\text{tip}}, H)\,\rho^{3/2}\,\epsilon^{5/2}\,\left(1 + \ln_+(\rho V_D)\right)$$
     (our measurements up to $N = 10^6$ fit $\operatorname{SD} \propto \rho^{0.794}\epsilon^{1.325}$ with finite-variance tails and $\alpha_c = 0.5994 \pm 0.0032$ nominal OLS error, so choosing any clean rational exponent $\alpha \in (3/5, 1)$ — e.g. **$\epsilon(\rho) = \rho^{-3/4}$** or **$\epsilon(\rho) = \rho^{-4/5}$**, avoiding the logarithmic factor at the critical boundary $\alpha = 3/5$ — makes $\operatorname{Var}_\rho \to 0$ polynomially as $\rho^{-3/8}$ or $\rho^{-1/2}$!).
   - **Immediate Lean corollaries (using standard Mathlib `MeasureTheory` Chebyshev + Borel–Cantelli):**
     1. **Convergence in probability on a single sprinkling:** for any $\delta > 0$, $\mathbb{P}_\rho\big(|B_{\rho, \rho^{-\alpha}}^{(4)}(\phi)(x_{\text{tip}}) - (\Box\phi - \tfrac{1}{2}R\phi)(x_{\text{tip}})| \ge \delta\big) \to 0$ for $\alpha \in (3/5, 1)$.
     2. **Almost-sure convergence along geometric density sequences** ($\rho_m = 2^m$) by the first Borel–Cantelli lemma, since $\sum_m \operatorname{Var}_{\rho_m} < \infty$ for every $\alpha \in (3/5, 1)$.
3. **Best Tier-2 Single-Set Theorem (Strongest Physical Payoff, Wider Smearing Window):**
   **Single-Set Concentration of the Smeared Compact-Interior Bulk Action $\hat{I}_{\text{EH},\epsilon(\rho)}(C; K) \to \int_K R\,dV$ (upgrading `CHAIN-6` Theorem 9 from continuum integral of ensemble mean to a single discrete causal set).**
   - **Why it is attractive:** Our measurements show $\alpha_c^{\text{bulk}\,K} \approx 0.28$, so even modest smearing such as **$\epsilon(\rho) = \rho^{-1/2}$** or **$\rho^{-2/3}$** drives single-set variance rapidly to zero while keeping $\rho_k = \rho^{1/2}$ or $\rho^{1/3}$ large enough for rapid bias decay to $12 V_K$.
   - **Why it is harder than Tier-1 in Lean:** Proving the variance bound for the double sum $\sum_{x \in C \cap K} \sum_{y \prec x} f_4(n(y, x), \epsilon)$ requires the 2-point and 3-point/4-point Campbell–Mecke covariance of overlapping past intervals inside $K$, whereas Tier-1 (`x_tip` fixed) only needs the 2-point Campbell–Mecke formula for pairs $(y_1, y_2) \prec x_{\text{tip}}$!
   - **Honest verdict:** Prove **Tier-1 (smeared single-tip operator $L^2$ + Chebyshev + Borel–Cantelli for $\alpha \in (3/5, 1)$)** FIRST as the cleanest next Lean milestone, then tackle **Tier-2 (smeared compact-interior bulk action for $\alpha \in (1/3, 1)$)** once the 2-point causal-diamond covariance integral engine is built.

---

## 5. Reproduction Commands & Disclosed Limitations

```bash
# 1. Exact analytical CHAIN-6 calibration (pure stdlib, ~2 s)
PYTHONPATH=. python3 -m campaigns.desitter4d_sprinkling_variance calibrate-exact

# 2. Primary 7-level local GPU sweep up to N = 1,000,000 (0.00 CU, ~35.5 min on RTX 5090 Laptop)
OMP_NUM_THREADS=4 PYTHONPATH=. python3 -m campaigns.desitter4d_sprinkling_variance run-local \
  --out /tmp/gpu5-local-results.json --seed 20261230 --max-wall-seconds 1800

# 3. High-M N = 1,000,000 single-tip companion (M = 64, 0.00 CU, ~2.9 min)
OMP_NUM_THREADS=4 PYTHONPATH=. python3 -m campaigns.desitter4d_sprinkling_variance run-n1e6-tip \
  --out /tmp/gpu5-n1e6-tip64.json --n-realizations 64 --seed 20261230

# 4. Fail-closed receipt validation
PYTHONPATH=. python3 -m campaigns.desitter4d_sprinkling_variance validate-receipt \
  --receipt docs/research/2026-12-30_gpu5_desitter4d_variance_summary.json
```

**Disclosed Limitations:**
- Single spacetime chart (flat-slice 4D de Sitter, $H = 1$), single diamond $D$, single tip $x_{\text{tip}}$, single compact interior cylinder $K$, and three smooth test fields; non-conformally-flat curved spacetimes (e.g. Schwarzschild / Weyl curvature) were not simulated.
- At $N = 1{,}000{,}000$, full untruncated interior-$K$ action took $243.2\text{ s}$ per realization (`M = 6` completed before the `1,800 s` wall-clock cap), and full-diamond action was measured up to $N = 10^5$ (untruncated smeared, $M = 50$) and $N = 3\times 10^5$ (unsmeared, $M = 10$); the $N = 10^6$ single-tip operator was refined to $M = 64$ in a separate un-spliced deterministic command (`run-n1e6-tip`).
- All empirical exponents carry finite-density logarithmic corrections (`~0.03–0.05`); all printed `±` values on 2D power-law fits are nominal grid-OLS standard errors treating $(\rho, \epsilon)$ cells as independent, which understate true sprinkling-level errors because the same $M$ sprinklings are reused across $\epsilon$ within each density $\rho$ (and `act_k_rest` at `N_1e6` rests on `M = 6` sprinklings; dropping `N_1e6` shifts $\alpha_c$ from `0.2793` to `0.2972`). All numbers are strictly **computed, not proved** (`kernel_authority == 0`).

**Primary Literature Consulted Directly:**
- R. D. Sorkin, *Does Locality Fail at Intermediate Length-Scales?*, `arXiv:gr-qc/0703099` (2007).
- D. M. T. Benincasa and F. Dowker, *The Scalar Curvature of a Causal Set*, Phys. Rev. Lett. **104**, 181301 (2010), `arXiv:1001.2725`.
- S. Aslanbeigi, M. Saravani, and R. D. Sorkin, *Generalized Causal Set d'Alembertians*, JHEP **06** (2014) 024, `arXiv:1403.1622`.
- A. Belenchia, D. M. T. Benincasa, and F. Dowker, *The continuum limit of a 4-dimensional causal set scalar d'Alembertian*, Class. Quantum Grav. **33**, 245018 (2016), `arXiv:1510.04656`.
