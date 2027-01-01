# MAP-3a Pre-Registered Plan: Mean 4D Benincasa–Dowker Action in a Finite-Curvature de Sitter Double Cone

- **Lane:** `MAP-3a` (Wave 1 GPU + high-precision quadrature gate for Wave 2 `MAP-3b` Lean formalization)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-map-3a` (base `573148263`)
- **Date Pre-Registered:** `2026-12-31` (committed and pushed before running any Benincasa–Dowker numerical quadrature or GPU Monte Carlo sweep)
- **Compute Pool / Cost:** Local consumer GPU only (`0.00 CU`, zero Colab or rented cloud compute, serialized via cooperative local GPU lock, pure Python `>= 3.10` standard library core with `pyproject.toml` `dependencies = []`).
- **Epistemic Boundary (`kernel_authority == 0`):** Every numerical output produced by this campaign is strictly labelled **"computed, not proved"** (`epistemic_code == "computed_not_proved"`). This plan specifies an empirical/numerical gate to determine whether the continuum limit of the mean 4D Benincasa–Dowker action in a finite-curvature 4D de Sitter double cone matches the exact non-perturbative Einstein–Hilbert bulk plus waist-area sum before investing in a Wave 2 Lean proof (`MAP-3b`).

---

## 1. Question and Stop Criteria

**Question:** Does the scaled mean 4D Benincasa–Dowker action $M(H, \tau, \rho) := \mathbb{E}_\rho[S_{\text{BD}}^{(4)}(C)] / \sqrt{\rho}$ of a Poisson sprinkling at density $\rho$ into a finite-curvature 4D de Sitter double cone $D(H, \tau)$ converge as $\rho \to \infty$ to the exact non-perturbative target $T(H, \tau) = \frac{1}{2}\int_{D(H,\tau)} R\,dV + A_{\text{waist}}(H, \tau)$ across both moderate and strong curvatures ($H\tau \in \{0.0, 0.3, 0.6, 1.0, 1.2\}$)?

- **Yes (`AGREE` — GO for Wave 2 `MAP-3b`):** All six verification gates (`V1`–`V6`) pass, AND for every primary geometry $H\tau \in \{0.0, 0.3, 0.6, 1.0, 1.2\}$ (plus the `H = 1, σ = 1/8` scale-covariance anchor):
  1. Raw relative deviation at the highest density $N_D = \rho V(H, \tau) = 10^{12}$ satisfies $\delta(H\tau, 10^{12}) := |M(H, \tau, \rho) - T(H, \tau)| / T(H, \tau) < 1.0 \times 10^{-3}$ (`0.1%`);
  2. Tail convergence is strictly monotonic with shrinkage $\delta(H\tau, 10^{12}) < 0.25\,\delta(H\tau, 10^{10}) < 0.25^2\,\delta(H\tau, 10^8)$ (or $\delta < 10^{-6}$);
  3. The pre-registered 3-parameter asymptotic extrapolation $M(N_D) = L + c_1 \ln(N_D)/\sqrt{N_D} + c_2/\sqrt{N_D}$ fitted on $N_D \in \{10^8, 10^9, 10^{10}, 10^{11}, 10^{12}\}$ satisfies $|L(H\tau) - T(H, \tau)| / T(H, \tau) < 1.0 \times 10^{-4}$ (`0.01%`), decisively separating $T(H, \tau)$ from the first-order perturbative prediction $T_{\text{1st}}(H, \tau)$ (`15.43%` away at $H\tau = 1.0$, `26.87%` away at $H\tau = 1.2$).
- **No (`DISAGREE` — STOP / REVISE before Wave 2 `MAP-3b`):** All six verification gates (`V1`–`V6`) pass, AND for at least one curved geometry $H\tau \in \{0.3, 0.6, 1.0, 1.2\}$, either:
  1. $M(H, \tau, \rho)$ stabilizes cleanly ($|M(10^{12}) - M(10^{10})| / |M(10^{12})| < 10^{-3}$ and $|L - M(10^{12})| / |M(10^{12})| < 10^{-3}$) to a finite value $L$ differing from $T(H, \tau)$ by $> 5.0 \times 10^{-3}$ (`0.5%`), OR
  2. $|M(H, \tau, \rho)|$ grows systematically by $> 10\%$ across $N_D = 10^8 \to 10^{10} \to 10^{12}$.
- **Unclear (`INCONCLUSIVE`):** Any verification gate `V1`–`V6` fails, OR at least one geometry lands in the intermediate buffer $\delta(H\tau, 10^{12}) \in [1.0 \times 10^{-3}, 5.0 \times 10^{-3}]$ without clean monotonic convergence or stabilization.

---

## 2. Exact Normalization, Geometry, and Literature Grounding

### 2.1 Exact Action Convention (Matching `PhysProof` Verbatim)

From `PhysProof/Foundations/Pregeometry/BenincasaDowkerAction.lean`, `BenincasaDowkerFourDimensionalCoefficients.lean`, `FlatFourDimDiamondActionLimit.lean`, and `DeSitterFourDimensionalCurvatureLimit.lean`:
- Element and interval coefficients in $d = 4$:
  $$\texttt{bdElementCoefficient 4} = \frac{4}{\sqrt{6}}, \qquad \texttt{bdCoefficient 4 } k = \frac{4}{\sqrt{6}} \cdot (-1,\; +9,\; -16,\; +8,\; 0, \dots).$$
- Discrete 4D Benincasa–Dowker action (`causalSetAction4d` in `FlatFourDimDiamondActionLimit.lean`):
  $$S_{\text{BD}}^{(4)}(C) = \frac{4}{\sqrt{6}}\bigl(N - N_0 + 9 N_1 - 16 N_2 + 8 N_3\bigr),$$
  where $N = |C|$ and $N_k$ is the number of ordered pairs $y \prec x$ in $C$ with $|\{z \in C : y \prec z \prec x\}| = k$.
- Scaled expectation (`scaledMeanAction4D` in `FlatFourDimDiamondActionLimit.lean`):
  $$M(H, \tau, \rho) := \frac{1}{\sqrt{\rho}}\,\mathbb{E}_\rho\!\left[S_{\text{BD}}^{(4)}(C)\right].$$
- Relation to the 4D Benincasa–Dowker operator $B_\rho^{(4)}(1)(x)$ (`sprinkledOperator` in `DeSitterFourDimensionalCurvatureLimit.lean`):
  $$B_\rho^{(4)}(1)(x) = -\frac{4\sqrt{\rho}}{\sqrt{6}}\bigl(1 - n_0(x) + 9 n_1(x) - 16 n_2(x) + 8 n_3(x)\bigr) \xrightarrow[\text{interior}]{\rho \to \infty} -\frac{1}{2} R = -6 H^2.$$
  By Slivnyak–Mecke for the Poisson process of density $\rho$ on $D$,
  $$M(H, \tau, \rho) = \int_D \bigl(-\mathbb{E}_\rho[B_\rho^{(4)}(1)(x)]\bigr)\,dV(x) = \frac{4\sqrt{\rho}}{\sqrt{6}}\left[V(D) - \rho \iint_{p \prec y \prec x \prec q} \operatorname{layerKernel}\bigl(\rho V_H(y, x)\bigr)\,dV(y)\,dV(x)\right],$$
  where $\operatorname{layerKernel}(\xi) = (1 - 9\xi + 8\xi^2 - \frac{4}{3}\xi^3)e^{-\xi}$.
- **Literature comparison (with $l_p = 1$, $l = \rho^{-1/4}$, so $l^2 / l_p^2 = 1/\sqrt{\rho}$):**
  - Dowker (`arXiv:2007.13206v2`, Conjecture 1 Eq. 1.2 and Section 4 Eq. 4.4–4.14) conjectures $\lim_{\rho\to\infty} \mathbb{E}[S_{\text{BD}}^{(4)}(M)]/\sqrt{\rho} = \frac{1}{2}\int_M R\sqrt{-g}\,d^4x + \operatorname{Vol}_2(J)$ and evaluates the 4D causal interval only to first order in curvature ($\Phi(t) = 1 + b t^2$, $R = 12 b$).
  - Machet & Wang (`arXiv:2007.13192v2`, Section 3.2 Eq. 3.14–3.27) independently evaluate a small 4D causal diamond of proper time $T = 2\tau$ in Riemann Normal Coordinates to first order in curvature, finding $\operatorname{Vol}(J_f^{(2)}) + \frac{\pi}{144} T^4 R = 4\pi\tau^2 + \frac{4\pi}{3} H^2\tau^4$ (for $R = 12 H^2$), splitting into bulk $\frac{1}{2} R V_f = 4\pi H^2\tau^4$ plus first-order joint deformation $\delta J^{(2)} = -\frac{8\pi}{3} H^2\tau^4$.
  - Neither paper evaluates the continuum limit at finite, non-perturbative curvature $H\tau \sim O(1)$.
  - In `FlatFourDimDiamondActionLimit.lean` (`scaledMeanAction4D_heightTwoTau_tendsto`), the flat $H = 0$ limit $M(0, \tau, \rho) \to 4\pi\tau^2 = A_{\text{waist}}(0, \tau)$ is proved formally in Lean with exact finite-$N_D$ identity $M(0, \tau, \rho) = \frac{4}{\sqrt{6}\sqrt{\rho}}\,\texttt{flat4DActionBracket}(N_D)$.

### 2.2 Exact 4D de Sitter Double Cone $D(H, \tau)$ Geometry

In flat-slice conformal coordinates $(t, \vec{x})$ with $t < 0$ (`deSitter4Metric H`):
$$ds^2 = \frac{-dt^2 + dx^2 + dy^2 + dz^2}{(H t)^2}, \qquad dV = (H t)^{-4}\,dt\,d^3x, \qquad R = 12 H^2.$$
For $H > 0$ and half-proper-time $\tau > 0$, define the upright causal diamond $D(H, \tau) = I^+(p) \cap I^-(q)$ with $p = (-e^{H\tau}, \vec{0})$ and $q = (-e^{-H\tau}, \vec{0})$ (by exact scale invariance $(t, \vec{x}) \mapsto (c t, c\vec{x})$, any upright diamond with $p_0 / x_0 = e^{2 H\tau}$ is isometric):
- Central geodesic proper time from $p$ to $q$: $\int_{p_0}^{x_0} (-H t)^{-1}\,dt = H^{-1}\ln(p_0 / x_0) = 2\tau$.
- $\mathrm{SO}^+(4, 1)$ causal-diamond invariant:
  $$\sigma_D := \frac{(x_0 - p_0)^2}{4 p_0 x_0} = \sinh^2(H\tau), \qquad 1 + \sigma_D = \cosh^2(H\tau).$$
- Exact 4D volume (`deSitter4DiamondVolume` in `DeSitterFourDimensionalCurvatureLimit.lean`):
  $$V(H, \tau) = \frac{4\pi}{3 H^4}\left(\ln(1 + \sigma_D) - \frac{\sigma_D}{1 + \sigma_D}\right) = \frac{4\pi}{3 H^4}\bigl(2\ln\cosh(H\tau) - \tanh^2(H\tau)\bigr).$$
- Exact waist 2-sphere $J = \partial I^+(p) \cap \partial I^-(q)$ (at $t_w = -\cosh(H\tau)$, coordinate radius $r_w = \sinh(H\tau)$, physical radius $R_w = r_w / (-H t_w) = H^{-1}\tanh(H\tau)$):
  $$A_{\text{waist}}(H, \tau) = 4\pi R_w^2 = \frac{4\pi}{H^2}\tanh^2(H\tau).$$
- Exact bulk Einstein–Hilbert term and exact Conjecture 1 target:
  $$I_{\text{bulk}}(H, \tau) = \frac{1}{2}\int_{D(H,\tau)} R\,dV = 6 H^2 V(H, \tau) = \frac{8\pi}{H^2}\bigl(2\ln\cosh(H\tau) - \tanh^2(H\tau)\bigr),$$
  $$T(H, \tau) = I_{\text{bulk}}(H, \tau) + A_{\text{waist}}(H, \tau) = \frac{4\pi}{H^2}\bigl(4\ln\cosh(H\tau) - \tanh^2(H\tau)\bigr).$$

### 2.3 Pre-Registered Geometry Suite ($\tau = 1.0$, plus `CHAIN-6` Scale-Covariance Anchor)

| Geometry | $H$ | $\tau$ | $\sigma_D = \sinh^2(H\tau)$ | Exact $V(H, \tau)$ | Exact $I_{\text{bulk}}$ | Exact $A_{\text{waist}}$ | Exact Target $T(H, \tau)$ | 1st-Order $T_{\text{1st}}$ (Gap) | $I_{\text{bulk}} / A_{\text{waist}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `flat_H0.0` (control) | `0.0` | `1.0` | `0.000000` | `2.09439510` | `0.00000000` | `12.56637061` | `12.56637061` | `12.56637061` (`0.00%`) | `0.000` |
| `ds_H0.3` (weak) | `0.3` | `1.0` | `0.092733` | `1.97467931` | `1.06632683` | `11.84911543` | `12.91544226` | `12.94336173` (`0.22%`) | `0.090` |
| `ds_H0.6` (moderate) | `0.6` | `1.0` | `0.405328` | `1.67578551` | `3.61969671` | `10.06783536` | `13.68753207` | `14.07433509` (`2.83%`) | `0.360` |
| `ds_H1.0` (strong 1:1) | `1.0` | `1.0` | `1.381098` | `1.20442799` | `7.22656795` | `7.28881739` | `14.51538534` | `16.75516082` (`15.43%`) | `0.991` |
| `ds_H1.2` (bulk-dom.) | `1.2` | `1.0` | `2.278474` | `0.99467191` | `8.59396527` | `6.06484465` | `14.65880992` | `18.59822851` (`26.87%`) | `1.417` |
| `chain6_anchor` | `1.0` | `0.346574` | `0.125000` | `0.02794729` | `0.16768375` | `1.39626340` | `1.56394715` | `1.56982008` (`0.38%`) | `0.120` |

---

## 3. Three Independent Computation Engines & Verification Gates

Every headline value is cross-checked by code sharing no geometric reduction with the primary integrator:

1. **Engine 1 — Primary Exact $\mathrm{SO}^+(4, 1)$-Invariant FP64 Quadrature (Pure Stdlib):**
   Using $\mathrm{SO}^+(4, 1)$ homogeneity of 4D de Sitter space, the volume density of points $y \in \mathrm{openInterval}(p, x)$ at invariant $s = \sigma(y, x) \in (0, \sigma')$ is exact in elementary form:
   $$g(s, \sigma') = 4\pi\left[\frac{(\sigma' - s)(\sigma' + s + 2 s \sigma')}{\sigma'(1 + \sigma')} - 2 s(1 + s)\ln\frac{\sigma'(1 + s)}{s(1 + \sigma')}\right], \qquad \int_0^{\sigma'} g(s, \sigma')\,ds = v(\sigma') := \frac{4\pi}{3}\left(\ln(1+\sigma') - \frac{\sigma'}{1+\sigma'}\right).$$
   Hence
   $$H^2 M(H, \tau, \rho) = \int_0^{\sigma_D} g(\sigma', \sigma_D)\,L_1(\sigma'; \rho_1)\,d\sigma', \qquad \rho_1 := \frac{\rho}{H^4},$$
   where $L_1(\sigma'; \rho_1) = \frac{4\sqrt{\rho_1}}{\sqrt{6}}\bigl[1 - \rho_1 \int_0^{\sigma'} g(s, \sigma')\,\operatorname{layerKernel}(\rho_1 v(s))\,ds\bigr]$ is evaluated with boundary-clustered composite Gauss–Legendre quadrature (orders `64` and `96`) and exact analytical cancellation of the leading singular/flat pieces via the exact identities $\int_0^{\xi_0} h_{\text{flat}}\operatorname{layerKernel} = 1 - e^{-\xi_0}$, $\int_0^{\xi_0}\xi^{-1/2}\operatorname{layerKernel} = \sqrt{\xi_0}(2 - \frac{14}{3}\xi_0 + \frac{4}{3}\xi_0^2)e^{-\xi_0}$, and $\int_0^{\xi_0}\operatorname{layerKernel} = \xi_0(1 - 4\xi_0 + \frac{4}{3}\xi_0^2)e^{-\xi_0}$.
   - **Density ladder:** 11 decades $N_D = \rho V(H, \tau) \in \{10^2, 10^3, 10^4, 10^5, 10^6, 10^7, 10^8, 10^9, 10^{10}, 10^{11}, 10^{12}\}$ for all 6 geometries.
2. **Engine 2 — Independent Direct Conformal-Coordinate Quadrature (Zero Shared Reduction):**
   Integrates $x = (t_x, r_x)$ directly over $D = \{(t_x, r_x) : p_0 < t_x < x_0,\; 0 < r_x < \min(t_x - p_0, x_0 - t_x)\}$ with $dV(x) = 4\pi r_x^2 (H t_x)^{-4}\,dt_x\,dr_x$ and evaluates the past-diamond integral over $y \in \mathrm{openInterval}(p, x)$ directly in boosted/shifted coordinates without using $g(s, \sigma)$ or analytical cancellation. Cross-checked across all curved geometries at $N_D \in \{10^2, 10^3, 10^4, 10^5, 10^6\}$.
3. **Engine 3 — Direct Local RTX 5090 Bit-Parallel IEEE-754 FP64 Poisson Monte Carlo (`0.00 CU`):**
   Directly sprinkles Poisson point clouds into flat-slice coordinates $(t, x, y, z) \in D(H, \tau)$ by exact closed-form marginal-CDF inversion, counts exact interval cardinalities $N_k(C)$ using pure-stdlib `ctypes` PTX 8.0 (`and.b64` + `popc.b64` with exact FP64 causal checking), and evaluates BOTH:
   - **Direct unsmeared (`ε = 1`) action** at $N_D = 200$ ($M = 600$ independent realizations per geometry) across all 5 primary geometries;
   - **Exact unbiased $\epsilon$-smeared Rao–Blackwellized estimator** (`arXiv:1001.2725`, `arXiv:1510.04656`), exploiting the exact Poisson-thinning identity $\mathbb{E}_\rho[S_{\text{BD},\epsilon}^{(4)}(C)/\sqrt{\rho}] \equiv \mathbb{E}_{\epsilon\rho}[S_{\text{BD},1}^{(4)}(C)/\sqrt{\epsilon\rho}]$ with zero finite-$\rho$ bias, at sprinkled size $N_D = 40{,}000$ ($M = 24$ independent realizations per geometry, fixed base seed `20261231`) evaluated at $\epsilon \in \{0.025, 0.10, 0.25\}$ giving exact finite-density cross-checks at $N_{\text{eff}} = \epsilon N_D \in \{10^3, 4\times 10^3, 10^4\}$ across all 5 primary geometries (plus $H = 0$ flat Minkowski control). Independent realizations supply all standard errors.

### 3.1 Pre-Registered Mandatory Verification Gates (`V1`–`V6`)

| Gate | Requirement | Pass Threshold |
| :--- | :--- | :--- |
| **`V1`** | Flat $H = 0$ quadrature vs `FlatFourDimDiamondActionLimit.lean` exact `flat4DActionBracket(N_D)` | Max rel err $< 10^{-10}$ across $N_D \in [10^2, 10^{12}]$ |
| **`V2`** | Engine 1 quadrature order sensitivity (`order = 64` vs `order = 96`) | Max rel diff $< 10^{-8}$ across all 66 $(H\tau, N_D)$ grid points |
| **`V3`** | Engine 1 vs Engine 2 (independent direct conformal-coordinate quadrature) | Max rel diff $< 10^{-5}$ ($N_D \le 10^5$), $< 10^{-4}$ ($N_D = 10^6$) |
| **`V4`** | GPU PTX bit-parallel vs independent pure-Python `int.bit_count()` oracle & pure-FP64 PTX | `max_int_diff == 0`, `max_rel_fp64_diff <= 1e-12` |
| **`V5`** | Engine 3 direct RTX 5090 Monte Carlo (unsmeared + exact $\epsilon$-smeared) vs Engine 1 | All cells $|z| \le 3.5$; high-SNR $N_{\text{eff}} = 10^3$ cells rel err $\le 1.0\%$ |
| **`V6`** | Exact de Sitter scale covariance (`chain6_anchor` vs `τ = 1`) + `CHAIN-6` tip parity | Scale cov rel diff $< 10^{-10}$; tip parity $< 10^{-4}$ |

### 3.2 Free-Choice Sensitivity Checks

In addition to `V1`–`V6`, the campaign records sensitivity checks varying:
- Quadrature order (`48`, `64`, `96`),
- Smearing $\epsilon$ at fixed $N_{\text{eff}} = 10^3$ ($\epsilon = 0.025$ at $N_D = 40{,}000$ vs $\epsilon = 0.10$ at $N_D = 10{,}000$, checking exact unbiasedness),
- Coordinate scaling shift $(p_0, x_0) = (-e^{H\tau}, -e^{-H\tau})$ vs $(-e^{2H\tau}, -1)$ at fixed $H\tau$,
- Asymptotic fit window ($N_D \in [10^7, 10^{12}]$ vs $[10^8, 10^{12}]$ vs $[10^9, 10^{12}]$) and fit model (2-term $L + c_1 \ln(N_D)/\sqrt{N_D}$ vs 3-term $L + c_1 \ln(N_D)/\sqrt{N_D} + c_2/\sqrt{N_D}$ vs 4-term including $N_D^{-1/4}$).
