# GPU-5 Local GPU Protocol — Single-Set Variance & Smearing Scaling in 4D de Sitter Spacetime (for CHAIN-6)

- **Lane:** `GPU-5` (`physproof-forge`, branch `gemini/r6-gpu-5-local`, base `c900f4c`)
- **Date Pre-Registered:** `2026-12-30` (committed and pushed before running any local GPU measurement)
- **Compute Pool / Cost:** Local consumer GPU (`0.00 CU`, zero rented cloud machines, zero third-party Python dependencies via pure-stdlib `ctypes` PTX JIT through the CUDA Driver API).
- **Epistemic Boundary:** `kernel_authority == 0`. Every numerical number produced by this campaign is strictly labelled **"computed, not proved"** (`epistemic_label == "computed_not_proved"`). No formal Lean proof is claimed; the measurements calibrate against CHAIN-6's exact analytical expectations and quantify realization-to-realization scatter so CHAIN-6 knows which single-set concentration theorem is mathematically viable in Lean.

## 1. Exact Geometry & Observables (Matching `DeSitterFourDimensionalCurvatureLimit.lean`)

- **Spacetime:** Flat-slice 4D de Sitter diamond $D = I^+(p) \cap I^-(x_{\text{tip}})$ with $H = 1$, $p = (-2, \vec{0})$, $x_{\text{tip}} = (-1, \vec{0})$, conformal time $t \in (-2, -1)$, metric $g_{\mu\nu}(y) = (H t)^{-2} \eta_{\mu\nu}$, scalar curvature $R = 12 H^2 = 12$, exact diamond volume:
  $$V_D = \frac{4\pi}{3 H^4}\left(\ln(1 + \sigma) - \frac{\sigma}{1 + \sigma}\right), \qquad \sigma = \frac{(x_0 - p_0)^2}{4 p_0 x_0} = \frac{1}{8}, \qquad V_D \approx 0.027947292182.$$
- **Compact Interior Bulk Region (matching CHAIN-6 Theorem 9, zero past-boundary joint term):**
  $$K = \{(t, \vec{x}) : t \in [-1.45, -1.25],\; \|\vec{x}\| \le 0.12\} \subset D, \qquad V_K = \frac{4\pi}{9}(0.12)^3\left(1.25^{-3} - 1.45^{-3}\right) \approx 0.000444061576,$$
  with boundary margin $\ge 0.13$ to every face of $\partial D$ and exact continuum bulk Einstein–Hilbert integral $\int_K R \, dV = 12 V_K$.
- **Exact Poisson Sprinkling (`finiteVolumeLaw`):** $N \sim \operatorname{Poisson}(\rho V_D)$, conformal time $t$ drawn by inverting the exact closed-form marginal CDF $F_a(t) = \ln(-t) + 3a/t - \frac{3}{2}a^2/t^2 + \frac{1}{3}a^3/t^3$ to $< 10^{-14}$ in IEEE-754 FP64, $\vec{x}$ uniform in $B(0, \min(t + 2, -1 - t))$, sorted ascending by $t$.
- **Sorkin / Benincasa–Dowker / Belenchia–Benincasa–Dowker 4D $\epsilon$-Smearing (`arXiv:1001.2725`, `arXiv:1510.04656`):**
  For $\epsilon = (\ell / \ell_k)^4 = \rho_k / \rho \in (0, 1]$ ($\epsilon = 1$ unsmeared):
  $$f_4(n, \epsilon) = (1-\epsilon)^n - 9\epsilon n(1-\epsilon)^{n-1} + 8\epsilon^2 n(n-1)(1-\epsilon)^{n-2} - \frac{4}{3}\epsilon^3 n(n-1)(n-2)(1-\epsilon)^{n-3},$$
  $$B_{\rho,\epsilon}^{(4)}\phi(x) = \frac{4\sqrt{\epsilon\rho}}{\sqrt{6}}\left[-\phi(x) + \epsilon \sum_{y \prec x} f_4(n(y, x), \epsilon)\phi(y)\right],$$
  $$S_{\text{BD},\epsilon}^{(4)}(C) = \frac{4\sqrt{\epsilon}}{\sqrt{6}}\left[N - \epsilon \sum_{n \ge 0} f_4(n, \epsilon) N_n(C)\right], \qquad \hat{I}_{\text{EH},\epsilon}(C; D) = \frac{2}{\sqrt{\rho}} S_{\text{BD},\epsilon}^{(4)}(C),$$
  $$\hat{I}_{\text{EH},\epsilon}(C; K) = \frac{1}{\rho}\sum_{x \in C \cap K} (-2) B_{\rho,\epsilon}^{(4)}(1_D)(x), \qquad \hat{R}_{K,\epsilon}(C) = \frac{\hat{I}_{\text{EH},\epsilon}(C; K)}{V_K}.$$
- **Test Fields at $x_{\text{tip}} = (-1, \vec{0})$:**
  1. $\phi_1(y) \equiv 1$: exact continuum limit $-\frac{1}{2} R = -6.0$; exact CHAIN-6 finite-$\rho$ means `-4.0578, -5.1911, -5.6685, -5.8694` at $\rho = 10^3, 10^4, 10^5, 10^6$; exact smearing identity $\mathbb{E}[B_{\rho,\epsilon}^{(4)}(1)] = \bar{B}_{\epsilon\rho}^{(4)}(1)$.
  2. $\phi_{\text{w}}(t, \vec{x}) = t + 1 + x_1^2$ (`witnessSmoothField`): continuum limit $(\Box - \frac{1}{2}R)\phi_{\text{w}}(x_{\text{tip}}) = 0.0$.
  3. $\phi_{\text{nz}}(t, \vec{x}) = 1 + x_1^2$: continuum limit $(\Box - \frac{1}{2}R)\phi_{\text{nz}}(x_{\text{tip}}) = 2 - 6 = -4.0$.

## 2. Pre-Registered Verification, Density Grid & Smearing Grid

- **Bit-Exactness & Precision Gates (Mandatory Before Recording Results):**
  1. **Oracle parity:** `0` integer discrepancies (`max_int_diff == 0`) between GPU PTX bit-parallel counting (`and.b64` + `popc.b64`) and independent pure-Python `int.bit_count()` reference on `N = 280` and `N = 1,000` sprinklings across out-degrees, full-diamond histograms, and interior-cylinder histograms (`<= 1e-12` FP64 operator/action relative diff).
  2. **FP32-screen + FP64-tiebreak parity:** `0` bit discrepancies (`max_int_diff == 0`) vs pure-IEEE-754-FP64 PTX on a full $\rho = 10^6$ ($N \approx 27{,}947$) sprinkling.
  3. **Volume pre-filter parity:** `0` integer discrepancies between unfiltered full bit-parallel counting and Chernoff-safe ($\mathbb{P} < 10^{-24}$) volume-prefiltered early-exit counting at $\rho = 10^6$ on $n \le 3$ and $n \le 500$.
  4. **CHAIN-6 calibration:** Individual layer counts $\mathbb{E}[N_0..N_3]$, unsmeared $B_\rho^{(4)}(1)$ at $\rho = 10^3..10^6$, and smeared fixed-$\rho_k$ anchors at $\rho_k \in \{10^3, 10^4, 10^5, 10^6\}$ all satisfy $|z| \le 3.5$ (and high-SNR anchor $\rho = 10^6, \rho_k = 10^3$ within $\le 10\%$ relative error of `-4.0578`).
- **Density Grid (up to $N = 10^6$ dots, budget `<= 30 min` local GPU wallclock):**
  - Calibration densities: $\rho \in \{10^3, 10^4, 10^5, 10^6\}$ ($E[N] \approx 28, 279, 2{,}795, 27{,}947$).
  - High-density scaling points: $E[N] \in \{10^5, 3\times 10^5, 10^6\}$ ($\rho \approx 3.578\times 10^6, 1.073\times 10^7, 3.578\times 10^7$).
  - Exact realization counts and measured wallclock seconds per level are recorded in the output receipt.
- **Smearing Grid & Scaling Fits:**
  - Fixed $\epsilon \in \{1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01, 3\times 10^{-3}, 10^{-3}, 3\times 10^{-4}, 10^{-4}, 3\times 10^{-5}, 10^{-5}\}$,
  - Fixed effective non-locality densities $\rho_k = \epsilon\rho \in \{10^3, 3\times 10^3, 10^4, 3\times 10^4, 10^5, 10^6\}$,
  - Power-law trajectories $\epsilon_\alpha(\rho) = \min(1, (\rho / 10^3)^{-\alpha})$ for $\alpha \in \{0, 0.2, 1/3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0\}$,
  - 2D OLS fit $\ln\operatorname{SD} = \ln A + \gamma \ln\rho + \beta \ln\epsilon$ yielding empirical critical threshold $\alpha_c = \gamma / \beta$ with standard error, plus skewness/excess kurtosis and quantile scatter (`q05..q95`, IQR, MAD, RMSE to continuum) for every observable.
