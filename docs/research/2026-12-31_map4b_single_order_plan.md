# MAP-4b Pre-Registered Plan: Single-Order Curvature Discriminability in Equal-Volume 4D Causal Diamonds

- **Lane:** `MAP-4b` (feeds `LAB-4` `#lab/which` — *"How many dots does it take to tell a slightly curved 4D double cone from a flat one of the same volume with 95% certainty?"*)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-4b` (base `5731482`)
- **Date Pre-Registered:** `2026-12-31` (committed and pushed before running any campaign simulation)
- **Hardware & Compute Policy:** Local consumer NVIDIA RTX 5090 GPU (`0.00 CU` cloud spend, zero rented machines, cooperative `fcntl.flock` GPU lock, free-RAM check `>= 8 GiB`, zero third-party top-level Python dependencies — pure Python stdlib + `libcuda.so.1` PTX 8.0 JIT via `ctypes`, plus an independent pure-Python CPU reference verifier sharing zero simulation code with the GPU engine).
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every numerical output produced by this campaign is strictly **`computed, not proved`** (`epistemic_label == "computed_not_proved"`). Finite-sample discrimination rates for one fixed family of conformally flat 4D causal diamonds at known curvature strength $H\tau$ do not prove general spacetime reconstruction or the causal-set *Hauptvermutung*.

---

## 1. Exact Spacetime Pairs & Analytical 4-Volume Matching

Both geometries are defined in conformally flat coordinates $ds^2 = \Omega(\eta)(-d\eta^2 + dx^2 + dy^2 + dz^2)$ so that the causal relation in coordinates is identically the flat Minkowski lightcone:
$$(\eta_1, \vec{x}_1) \prec (\eta_2, \vec{x}_2) \iff \eta_2 - \eta_1 > 0 \;\land\; (\eta_2 - \eta_1)^2 > \|\vec{x}_2 - \vec{x}_1\|^2.$$

1. **4D Flat-Slice de Sitter Causal Diamond $D_{\text{dS}}(\chi)$ (matching `PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalCurvatureLimit.lean` and `campaigns/desitter4d_sprinkling_variance.py`):**
   - Metric on $\eta < 0$ with $H = 1$ (scalar curvature $R = 12 H^2 = 12$):
     $$ds^2 = \frac{1}{(H\eta)^2}(-d\eta^2 + dx^2 + dy^2 + dz^2), \qquad \Omega_{\text{dS}}(\eta) = \frac{1}{(H\eta)^2}, \qquad \sqrt{-g} = \Omega_{\text{dS}}(\eta)^2 = \frac{1}{(H\eta)^4}.$$
   - Upright causal diamond $D_{\text{dS}}(\chi) = I^+(p) \cap I^-(q)$ with tips $p = (-e^{\chi}, \vec{0})$ and $q = (-1, \vec{0})$.
   - Exact proper time along the central timelike geodesic $\vec{x} = \vec{0}$:
     $$\tau = \int_{-e^{\chi}}^{-1} \frac{d\eta}{-H\eta} = \frac{\chi}{H} \implies \text{dimensionless curvature } H\tau = \chi > 0.$$
   - Exact 4-volume (with invariant $\sigma = \frac{(q_0 - p_0)^2}{4 p_0 q_0} = \sinh^2(\chi/2)$):
     $$V_{\text{dS}}(\chi) = \int_{D_{\text{dS}}(\chi)} \Omega_{\text{dS}}(\eta)^2\, d^4x = \frac{4\pi}{3 H^4}\left(\ln(1 + \sigma) - \frac{\sigma}{1 + \sigma}\right).$$
   - Exact marginal conformal-time CDF antiderivative on each half of $D_{\text{dS}}(\chi)$ (inverted in IEEE-754 FP64 to $< 10^{-15}$):
     $$F_a(\eta) = \int \frac{(\eta - a)^3}{\eta^4}\, d\eta = \ln(-\eta) + \frac{3a}{\eta} - \frac{3a^2}{2\eta^2} + \frac{a^3}{3\eta^3}.$$

2. **4D Flat Minkowski Causal Diamond $D_{\text{flat}}(L_{\text{flat}})$ of Identical 4-Volume:**
   - Metric $\Omega_{\text{flat}} = 1$, upright diamond $D_{\text{flat}} = I^+((0,\vec{0})) \cap I^-((L_{\text{flat}},\vec{0}))$.
   - Exact 4-volume:
     $$V_{\text{flat}}(L_{\text{flat}}) = \frac{\pi}{24} L_{\text{flat}}^4.$$
   - **Exact 4-Volume Matching:** For each $\chi = H\tau > 0$, we set
     $$L_{\text{flat}}(\chi) = \left(\frac{24\, V_{\text{dS}}(\chi)}{\pi}\right)^{1/4}$$
     so $V_{\text{flat}}(L_{\text{flat}}(\chi)) = V_{\text{dS}}(\chi)$ identically, verified numerically by 2D Gauss–Legendre integration of $\int \Omega^2\, d^4x$ to relative error $\le 10^{-12}$ (actual 96-point quadrature error $\le 1.4 \times 10^{-14}$ across all tested $\chi$).

3. **Conditioning on Dot Count $N$ (Exact Equivalence to Equal-Volume Poisson Sprinkling):**
   - For equal 4-volume $V_{\text{flat}} = V_{\text{dS}} = V$ at equal sprinkling density $\rho = N / V$, the Poisson count $N_{\text{Pois}} \sim \operatorname{Poisson}(\rho V)$ has the **exact same distribution** under both geometries and is strictly ancillary (carries zero curvature information).
   - Conditioned on observing $N$ dots, a Poisson sprinkling in $(D, \sqrt{-g}\, d^4x)$ is mathematically identical to $N$ i.i.d. points drawn from the normalized 4-volume measure $\sqrt{-g}\, d^4x / V$. Working at fixed $N$ therefore eliminates accidental count leakage while matching the physical question (*"given a single causal order of $N$ dots..."*).

---

## 2. Exact Analytical Continuum Pre-Computation (Fixed Before Running Data)

Before running any sprinkling simulation, we evaluated the exact continuum integrals over $D_{\text{flat}}$ and $D_{\text{dS}}(\chi)$ using independent 64-point and 96-point 2D Gauss–Legendre quadrature (maximum 64-vs-96 discrepancy $\le 2.2 \times 10^{-16}$):

- **Ordering fraction (comparable-pair probability):**
  $$p_2(\chi) = \frac{2}{V_D^2}\int_{D} V_+(x)\, dV_x, \qquad p_2^{\text{flat}} = \frac{1}{10} = 0.100000000000, \qquad p_2^{\text{dS}}(\chi) = \frac{1}{10} + \frac{1}{75}\,\chi^2 + O(\chi^4) > \frac{1}{10}.$$
  Positive de Sitter curvature **strictly increases** the ordering fraction $f_2$ relative to flat 4D Minkowski of equal volume.
- **Exact finite-$N$ U-statistic variance of $f_2$:**
  $$\operatorname{Var}(f_2) = \frac{4}{N}\zeta_1 + \frac{2}{N(N-1)}(\zeta_2 - 2\zeta_1), \qquad \zeta_1 = \operatorname{Var}_X\!\left(\frac{V_+(X) + V_-(X)}{V_D}\right), \qquad \zeta_2 = p_2(1 - p_2),$$
  with $\zeta_1^{\text{flat}} = \frac{1}{100} = 0.01$ and $\zeta_2^{\text{flat}} = \frac{9}{100} = 0.09$.
- **Exact 3-chain probability:**
  $$p_3(\chi) = \frac{6}{V_D^3}\int_D V_-(y)\, V_+(y)\, dV_y, \qquad p_3^{\text{flat}} = \frac{1}{350} \approx 2.8571428571 \times 10^{-3}.$$
- **Flat-diamond cone-root bound:** In $D_{\text{flat}}$, $(V_+(x)/V_D)^{1/4} + (V_-(x)/V_D)^{1/4} = \sqrt{uv} + \sqrt{(1-u)(1-v)} \le 1$ everywhere by Cauchy–Schwarz; in $D_{\text{dS}}(\chi)$, the midpoint of the central geodesic exceeds $1$ by $\sim \chi^2 / 32$, motivating a secondary diagnostic $s_{1/4}$.

| Curvature $H\tau$ | $R\tau^2 = 12(H\tau)^2$ | Exact $V_{\text{dS}}$ ($H=1$) | Matched $L_{\text{flat}}$ | Vol. Quad. Err. | Exact $p_2$ | $\Delta p_2$ | Apparent $d_{\text{MM}}(p_2)$ | Exact $p_3$ | Exact $\zeta_1$ | Analytical $N_{95}^{\text{pred}}(f_2)$ |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `0.00` (flat) | `0.00` | `0.130899693900` | `1.000000000000` | `0.0e+00` | `0.100000000000` | `+0.000000` | `4.0000` | `2.857143e-3` | `0.0100000000` | — |
| `0.25` | `0.75` | `5.06046019654e-4` | `0.249351994034` | `1.4e-14` | `0.100833252315` | `+0.000833` | `3.9901` | `2.908415e-3` | `0.0101054226` | `626,764` |
| **`0.50` (primary)** | **`3.00`** | **`7.85170312772e-3`** | **`0.494887301131`** | **`3.5e-15`** | **`0.103331871380`** | **`+0.003332`** | **`3.9610`** | **`3.065254e-3`** | **`0.0104213954`** | **`39,815`** |
| `0.75` | `6.75` | `3.78148320196e-2` | `0.733129822320` | `7.3e-16` | `0.107491250046` | `+0.007491` | `3.9141` | `3.336721e-3` | `0.0109465991` | `8,078` |
| `1.00` | `12.00` | `1.11743296037e-1` | `0.961215380998` | `1.2e-15` | `0.113300019983` | `+0.013300` | `3.8513` | `3.737874e-3` | `0.0116774856` | `2,652` |
| `1.50` (planted) | `27.00` | `4.73827583483e-1` | `1.379337130123` | `1.9e-15` | `0.129758559361` | `+0.029759` | `3.6890` | `5.018507e-3` | `0.0137207014` | `580` |
| `2.00` (planted) | `48.00` | `1.20442799113e+0` | `1.741648669182` | `2.2e-15` | `0.152308200577` | `+0.052308` | `3.4960` | `7.137747e-3` | `0.0164150027` | `209` |

Because $\Delta p_2 \propto (H\tau)^2$ and $\operatorname{SD}(f_2) \propto N^{-1/2}$, the theoretical threshold scales as $N_{95}(H\tau) \propto (H\tau)^{-4}$: halving the curvature requires roughly **$16\times$** as many dots.

---

## 3. Pre-Registered Primary Classifier, Secondary Diagnostics & Zero-Leakage Split

### 3.1 Primary Pre-Registered Statistic & Decision Rule (No Look-Elsewhere)

- **Primary statistic:** Ordering fraction (comparable-pair fraction) of a single $N$-dot causal order $C$:
  $$f_2(C) = \frac{2\,|\{(i, j) : x_i \prec x_j\}|}{N(N-1)} = \frac{2}{N(N-1)} \sum_{i=0}^{N-1} \operatorname{outdeg}(i).$$
- **Directional decision rule (fixed by Section 2's analytical proof that $p_2^{\text{dS}}(\chi) > p_2^{\text{flat}}$):**
  $$\hat{y}(C) = \begin{cases} \text{curved } (\mathrm{dS}_4) & \text{if } f_2(C) > \theta^*(H\tau, N), \\ \text{flat } (\mathbb{R}^{1,3}) & \text{if } f_2(C) \le \theta^*(H\tau, N). \end{cases}$$
- **Strict Train/Calibration vs Held-Out Test Split (Zero Data Leakage):**
  - Every `(H τ, N)` cell generates two strictly disjoint, independently seeded pools of equal-volume sprinklings:
    - **Calibration split (`cal`):** $M_{\text{cal}} = 200$ independent flat orders + $M_{\text{cal}} = 200$ independent de Sitter orders ($400$ total).
    - **Held-out test split (`test`):** $M_{\text{test}} = 500$ independent flat orders + $M_{\text{test}} = 500$ independent de Sitter orders ($1{,}000$ total, balanced 50/50 prior).
  - The decision threshold is computed **strictly from `cal` alone** via the inverse-SD-weighted equal-error midpoint:
    $$\theta^*(H\tau, N) = \frac{\hat\sigma_{\text{dS}}^{\text{cal}}\,\hat\mu_{\text{flat}}^{\text{cal}} + \hat\sigma_{\text{flat}}^{\text{cal}}\,\hat\mu_{\text{dS}}^{\text{cal}}}{\hat\sigma_{\text{flat}}^{\text{cal}} + \hat\sigma_{\text{dS}}^{\text{cal}}}$$
    (falling back to $\frac{1}{2}(\hat\mu_{\text{flat}}^{\text{cal}} + \hat\mu_{\text{dS}}^{\text{cal}})$ if both SDs are zero).
  - Test accuracy $\hat{A}(H\tau, N) = K_{\text{correct}} / (2 M_{\text{test}})$ and its exact two-sided **Wilson 95% confidence interval** ($z_{0.975} = 1.959963984540054$) are computed **strictly on `test`**.
  - **Zero sample reuse:** Different `(H τ, N)` cells, different splits (`cal` vs `test`), different classes (`flat` vs `ds`), and control runs all use cryptographically disjoint deterministic seeds.

### 3.2 Secondary Single-Order Diagnostics (Reported Alongside, Never Substituted for Primary)

Computed on the exact same single-order sprinklings with the exact same `cal` $\to$ `test` zero-leakage protocol:

1. **3-element chain fraction $f_3(C)$:**
   $$f_3(C) = \frac{6}{N(N-1)(N-2)} \sum_{i=0}^{N-1} \operatorname{indeg}(i)\,\operatorname{outdeg}(i).$$
2. **Myrheim–Meyer dimension estimator $d_{\text{MM}}(f_2)$:** Exact numerical inversion of $f_2(d) = \frac{\Gamma(d+1)\Gamma(d/2)}{2\Gamma(3d/2)}$ (monotone decreasing in $f_2$, identical accuracy to $f_2$, showing the apparent dimension shift).
3. **Mean cone-root sum $s_{1/4}(C)$:**
   $$s_{1/4}(C) = \frac{1}{N} \sum_{i=0}^{N-1} \left[\left(\frac{\operatorname{outdeg}(i)}{N-1}\right)^{1/4} + \left(\frac{\operatorname{indeg}(i)}{N-1}\right)^{1/4}\right],$$
   testing the analytical prediction that $s_{1/4}$ lowers $N_{95}$ by roughly $25\%$ relative to $f_2$.
4. **Threshold-free ROC-AUC** and **analytical-oracle threshold $\theta_{\text{analytic}}$** cross-check on the held-out `test` split.
5. **Exact link & 1-element interval diagnostic ($N_0$ links, $N_1$ 1-element Alexandrov intervals):** Evaluated on a pre-registered small/medium sub-grid $N \in \{40, 160, 640, 2560\}$ at $H\tau \in \{0.50, 1.00, 1.50\}$ ($M_{\text{cal}} = 100, M_{\text{test}} = 200$ per class) via exact bit-parallel `and.b64` + `popc.b64` interval counting.

---

## 4. Pre-Registered Sample-Size Grids, Controls & Deterministic Seed Scheme

### 4.1 Curvature & Sample-Size (`N`) Grids

- **Primary headline (`H τ = 0.50`, 17 sizes, `1,400` orders/cell):**
  `N ∈ {20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 32768, 40960, 49152, 65536, 98304, 131072}`
- **Curvature sweep (`1,400` orders/cell):**
  - `H τ = 0.25` (14 sizes; ultra-mild sub-95% scaling test up to `131,072`):
    `N ∈ {20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960, 65536, 131072}`
  - `H τ = 0.75` (14 sizes):
    `N ∈ {20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 8192, 10240, 16384, 24576, 32768}`
  - `H τ = 1.00` (12 sizes):
    `N ∈ {20, 40, 80, 160, 320, 640, 1280, 2560, 3840, 5120, 8192, 12288}`
  - `H τ = 1.50` (10 sizes; also serves as planted-signal control):
    `N ∈ {20, 40, 80, 160, 320, 640, 960, 1280, 2560, 4096}`
  - `H τ = 2.00` (9 sizes; also serves as planted-signal control):
    `N ∈ {20, 40, 80, 160, 240, 320, 480, 640, 1280}`
- **Null control (`H τ = 0.00`, flat vs flat, 4 sizes, `1,400` orders/cell):**
  `N ∈ {80, 640, 5120, 40960}` (class A = flat, class B = independent flat; identical calibration/test pipeline).
- **Representative causal-order samples for `LAB-4` (`#lab/which`):**
  Export 1 fresh independent pair (`flat` + `ds`) at `N ∈ {40, 80, 160}` for `H τ ∈ {0.50, 1.00, 1.50, 2.00}` (`24` compact orders with exact 4D coordinates, causal pair indices for `N <= 160`, and all single-order statistics) using a dedicated `lab4_sample` seed tag.

### 4.2 Deterministic Zero-Overlap Seed Derivation

Every single sprinkling receives a unique 64-bit seed derived via SHA-256:
```text
seed = int.from_bytes(
    sha256(f"MAP4B-2026-12-31|{tag}|{h_tau:.6f}|{N}|{split}|{cls}|{trial}".encode("ascii")).digest()[:8],
    "little",
)
```
where `tag ∈ {"primary", "null_control", "interval_diag", "lab4_sample", "oracle_verify"}`, `split ∈ {"cal", "test", "sample"}`, `cls ∈ {"flat", "ds", "flat_a", "flat_b"}`, and `trial ∈ {0, ..., M-1}`. Every seed set across `cal` and `test` is verified strictly disjoint (`len(cal_seeds & test_seeds) == 0`) by a fail-closed guard.

---

## 5. Pre-Registered Verification Gates, `N_95` Definitions & Decision Criteria

### 5.1 Mandatory Verification Gates (Run Before Full Campaign)

1. **4-Volume Matching Gate:** Numerical 2D quadrature agrees with exact closed-form $V_{\text{dS}}(\chi)$ and matched $V_{\text{flat}}(L_{\text{flat}}(\chi))$ to relative error $\le 10^{-12}$ for all $\chi \in \{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\}$.
2. **Independent CPU Reference Gate:** Pure-Python stdlib causal-order verifier (sharing zero simulation or GPU code with the PTX engine) agrees with the GPU PTX engine with **`0` integer mismatches** (`max_int_diff == 0`) across `outdeg`, `indeg`, $C_2$, $C_3$, $N_0$, and $N_1$ on both flat and de Sitter sprinklings at $N = 80$, $N = 320$, and $N = 1{,}000$, and matches $f_2, f_3, s_{1/4}$ to $\le 10^{-14}$.
3. **Pure-FP64 GPU Parity Gate:** Fast FP32-screen + exact FP64 lightcone tie-break PTX kernel agrees with pure IEEE-754 FP64 PTX kernel with **`0` integer mismatches** on both flat and de Sitter sprinklings at $N = 65{,}536$.
4. **Null Control Gate (`H τ = 0.00`, flat vs flat):** All 4 tested sizes $N \in \{80, 640, 5120, 40960\}$ have held-out test accuracy within chance: $|\hat{A}(N) - 0.50| \le 0.055$ ($\approx 3.5\,\text{SE}$ for $2 M_{\text{test}} = 1{,}000$).
5. **Planted-Signal Control Gate:** At $(H\tau = 1.50, N = 2{,}560)$ and $(H\tau = 2.00, N = 1{,}280)$, held-out test accuracy is $\ge 99.0\%$ with Wilson 95% CI lower bound $\ge 98.0\%$.
6. **Timing Pilot Stop Gate:** Run a small pilot measuring per-sprinkling time at $N \in \{10240, 32768, 65536, 131072\}$; proceed to the full campaign only if projected total wall-clock runtime is $\le 3{,}600$ seconds (`1 hour`) and available host RAM is $\ge 8$ GiB.

### 5.2 Exact Definitions of `N_95` (Fixed Before Running)

For each curvature $H\tau$ and statistic:

- **`N_95_grid_point`:** Smallest grid value $N$ at which held-out test accuracy $\hat{A}(N) \ge 0.95$ and remains $\ge 0.95$ for all larger tested $N$ (or `null` if not reached).
- **`N_95_wilson_lb` (strictly certified threshold):** Smallest grid value $N$ at which the two-sided **Wilson 95% CI lower bound** satisfies $\operatorname{WilsonLB}_{95}(\hat{A}(N)) \ge 0.95$ and remains $\ge 0.95$ for all larger tested $N$ (or `null` if not reached).
- **`N_95_interp` (continuous estimate with CI bracket `[N_95_lo, N_95_hi]`):** Linear interpolation in $(\ln N, \Phi^{-1}(\operatorname{clip}(\hat{A}(N), 0.5001, 0.9999)))$ across the unique crossing of $\Phi^{-1}(0.95) \approx 1.6448536$, with `[N_95_lo, N_95_hi]` obtained by intersecting `0.95` with the upper and lower Wilson 95% CI curves respectively.

### 5.3 Pre-Registered Verdict Criteria (YES / NO / UNCLEAR)

- **YES (Supported):**
  1. All 6 mandatory verification gates pass (volume matching, CPU oracle `0` diff, pure-FP64 GPU `0` diff, null control within $\pm 5.5\%$, planted-signal controls $\ge 99.0\%$ with Wilson LB $\ge 98.0\%$, timing pilot within budget);
  2. Primary headline $H\tau = 0.50$ achieves both `N_95_grid_point <= 131072` and `N_95_wilson_lb <= 131072`, with `N_95_interp` within $\pm 20\%$ of the analytical prediction (`39,815` dots);
  3. Across all 5 fully-resolved curvatures $H\tau \in \{0.50, 0.75, 1.00, 1.50, 2.00\}$, the OLS power-law fit $\ln N_{95,\text{interp}} = a + \beta \ln(H\tau)$ satisfies $\beta \in [-4.3, -3.7]$ with $R^2 \ge 0.98$, and ultra-mild $H\tau = 0.25$ remains below $95\%$ at $N = 131{,}072$ consistent with its predicted $N_{95} \approx 6.27 \times 10^5$.
- **NO (Falsified / Negative):**
  - Primary headline $H\tau = 0.50$ fails to reach $\hat{A}(N) \ge 0.95$ by $N = 131{,}072$, OR empirical $f_2$ sample means deviate by $|z| > 4.0$ from the exact analytical continuum expectations, OR any verification / null-control gate fails.
- **UNCLEAR:**
  - Primary headline $H\tau = 0.50$ reaches $\hat{A}(N) \ge 0.95$ within $N \le 131{,}072$ but fails `N_95_wilson_lb <= 131072`, OR empirical `N_95_interp` departs by $> 20\%$ from the analytical U-statistic prediction despite passing all oracle and null-control gates.
