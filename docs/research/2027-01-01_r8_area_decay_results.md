# Round 8 AREA-4 Results: 3D `ShareFadesAcross` Mutual-Information Decay Across Three Lattice Spacings

- **Job / Lane:** Round 8 `AREA` — `AREA-4` (`gemini/r8-area-4`)
- **Date:** `2027-01-01`
- **Frozen Pre-Registered Plan & Instrument Commit:** `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11` ([`docs/research/2027-01-01_r8_area_plan.md`](2027-01-01_r8_area_plan.md), [`campaigns/r8_area_instrument.py`](../../campaigns/r8_area_instrument.py))
- **Code, Tests & Raw Deterministic Receipt:**
  - [`campaigns/r8_area_decay.py`](../../campaigns/r8_area_decay.py) (zero third-party top-level dependencies; lazy `numpy`/`scipy`/`mpmath` imports)
  - [`tests/test_r8_area_decay.py`](../../tests/test_r8_area_decay.py) (`13/13` pass in `venv-gpu8`, `7/7` pure-stdlib tests pass with `numpy`/`scipy`/`mpmath` blocked)
  - [`campaigns/receipts/r8_area_decay_raw.json`](../../campaigns/receipts/r8_area_decay_raw.json) (`270,856` bytes, SHA-256 `461a4b7166a989f2dabbca97717eba7b32e0c94420819d1867c2e7eb15f55b4c`, generated `2027-01-01T23:58:35Z`, augmented `2027-01-02T00:45:47Z` with massive Dirac Run 1 / Run 2a and fresh held-out grids while preserving all Run 1 / Run 2 timestamps verbatim)
- **Epistemic Status (`kernel_authority == 0`):** **Every number in this report is strictly *computed, not proved* (`epistemic_label == "computed_not_proved"`).** Numerical lattice evaluations test and stress-test the physical conditions corresponding to `PhysProof.Gravity.OneSurfaceFactor.ShareFadesAcross`; they never mint a Lean 4 kernel theorem.

---

## 1. Plain-English Summary

The Lean theorem `OneSurfaceFactor.entropy_has_factor` in `PhysProof/Physics/Gravity/OneSurfaceFactor.lean` proves that if a 3D quantum state's mutual information per facing area between two parallel slabs fades to zero as the slabs move apart — **uniformly no matter how thick the slabs are** (`ShareFadesAcross`) — alongside the other spacetime and rotational rules, then large boxes approach one universal surface entropy density.

In **AREA-4**, we measured that exact facing-slab mutual information per physical area, $\eta(d) = I(A, B) / \mathcal{A}$, in 3D across **three distinct lattice spacings** over a **common `12×` physical separation window** ($d_{\text{phys}} \in [1.0, 12.0]$), keeping the slabs in the thick half-space regime ($w_{\text{phys}}(d) \ge \max(4.0, 4 d_{\text{phys}})$) and checking that doubling slab thickness ($w \to 2w$) satisfies $\text{rel\_change} = |\eta(2w) - \eta(w)| / \max(|\eta(2w)|, |\eta(w)|) \le 5\%$ (relative to the larger of the two values, as defined in `evaluate_a4_share_fades`).

**Main Computed Findings (Three-Tier Accounting):**
1. **Tier 1 — Pre-registered Run 1 (`a = 1, 1/2, 1/3`, `d ∈ [1, 12]`): `0/4` standard-range fading fields pass.** At $d_{\text{phys}} = 1.0$, the coarsest spacing $a = 1$ puts only a **single lattice cell** ($g = 1$) between the two slabs. That single-cell UV discretization error creates cross-spacing pointwise spreads of **`25.08%`** (3D massless scalar), **`33.99%`** (3D massive scalar, $m = 0.5$), **`49.54%`** (3D massless Wilson–Dirac), and **`51.18%`** pole-matched / **`75.85%`** unrenormalized (3D massive Wilson–Dirac, $m = 0.5$) — failing A4's strict `<= 15%` convergence limit across all four standard-range fields. All Run 1 curves, verdicts, and timestamps are preserved verbatim in [`campaigns/receipts/r8_area_decay_raw.json`](../../campaigns/receipts/r8_area_decay_raw.json).
2. **Tier 2 — Amended Run 2a (`a = 1/2, 1/3, 1/4`, `d ∈ [1, 12]`, dated `2027-01-01`): ONLY the two 3D free scalar fields pass (`2/4`).**
   - **3D Massless Free Scalar ($m = 0$): PASS (`fades`)** — `6.16%` pointwise spread (`<= 15%`), fitted $\alpha \in [2.007, 2.028]$ (continuum $\alpha = 2$), direct $w/g = 8$ value `5.534 × 10^{-3}` nats (`-0.12%` vs. Casini–Huerta's $5.54 \times 10^{-3}$ nats), and thick-slab $w \to \infty$ extrapolated $\kappa_B = 5.583 \times 10^{-3}$ nats (`+0.77%`).
   - **3D Massive Free Scalar ($m_{\text{phys}} = 0.5$): PASS (`fades`)** — `9.55%` pointwise spread (`<= 15%`), Yukawa fit $\eta(d) \sim A d^{-p} e^{-\gamma d}$ giving $\gamma = 0.964 \to 0.975$ (approaching $2 m = 1.00$), $p \approx 1.72$–$1.79$ ($R^2 = 0.999996$), and **8 smooth 50-digit `mpmath` escalations** at $d = 10, 12$ plus a deep-tail demonstration up to $d = 24$ where raw FP64 loses `97.43%` precision while 50-digit `mpmath` stays clean.
   - **3D Massless Wilson–Dirac Fermion ($n_F = 4$, $r_W = 1$): FAIL (`not_confirmed_fading`)** — **`29.31%`** pointwise spread (`19.95%` prefactor spread), because Wilson's $O(a)$ discretization term remains large at $g = 2$ ($a = 1/2, d = 1$).
   - **3D Massive Wilson–Dirac Fermion ($m_{\text{phys}} = 0.5$, $n_F = 4$, $r_W = 1$): FAIL (`not_confirmed_fading`)** — **`32.55%`** pointwise spread (`19.61%` prefactor spread, $R^2 = 0.98855 < 0.990$ at $a = 1/2$) even with exact pole-mass matching $m_0(a) = e^{m a} - 1$, and **`45.22%`** pointwise spread with unrenormalized bare mass $m_{\text{lat}} = m a$.
3. **Tier 3 — Post-Hoc Exploratory Refined Settings (`Run 2b`, NOT pre-registered):**
   - **3D Massless Wilson–Dirac ($a = 1/3, 1/4, 1/5$, $d ∈ [1, 12]$, chosen after Run 2a failed):** **PASS (`fades`)** with `12.25%` pointwise spread, $\alpha \in [2.015, 2.057]$, $w/g = 8$ value `2.171e-2` nats (`+0.87%` vs. Casini–Huerta's $4 \kappa_F = 2.152 \times 10^{-2}$ nats), and $w \to \infty$ extrapolated `2.205e-2` (`+2.48%`). **Confirmed PASS (`fades`, `12.21%`) on a fresh held-out odd-integer grid** $d \in [1, 3, 5, 7, 9, 11]$ (`11×` window, 4/6 brand-new distances).
   - **3D Massive Wilson–Dirac ($m_{\text{phys}} = 0.5$, $a = 1/3, 1/4, 1/5$, $d ∈ [1, 12]$, pole-mass matched $m_0(a) = e^{m a} - 1$):** **PASS (`fades`)** on `[1, 12]` with `14.75%` pointwise spread, pure-exp $R^2 = 0.9907$–$0.9918$, Yukawa $\gamma = 0.955 \to 0.974$, $R^2 = 0.999995$. On the **fresh held-out odd-integer grid** $d \in [1, 3, 5, 7, 9, 11]$, it passes every cross-spacing spread (`14.76%` pointwise, `10.30%` prefactor, `0.79%` rate, `0.32%` $w \to 2w$) and Yukawa $R^2 = 0.999987\text{–}0.999997$, while **narrowly failing** (`not_confirmed_fading`) the frozen instrument's 2-parameter pure-exponential linearity floor (`0.98893` / `0.98992` vs. `0.99000`) — honestly showing that `[1, 12]`'s pure-exponential $R^2$ pass sits right on the Yukawa curvature boundary.
   - **3D Anisotropic Lifshitz Scalar ($\omega_{\text{lat}}^2 = \hat{k}_x^2 + (\ell_0/a)^2(\hat{k}_y^2 + \hat{k}_z^2)^2$, shifted distance windows — NOT `[1, 12]`):** **PASS (`fades`)** on shifted windows $d \in [2, 24]$ along $x$ (`1, 1/2, 1/3`, $\alpha_x = 1.001$–$1.008$, `1.98%` spread) and $d \in [2, 20]$ along $y$ (`1/2, 1/3, 1/4`, $\alpha_y = 2.953$–$3.007$, `12.37%` spread), while explicitly breaking `SameInAllDirections` and triggering the instrument's fail-closed anisotropy guard (`use_axis_degeneracy=True` raises `ValueError`).
4. **Mandatory Negative Control — 3D Free Fermions with a 2D Fermi Surface ($\mu = 0$ and $\mu = -1$) FAIL A4 on BOTH Run 1 AND Amended Run 2a:** Doubling slab thickness ($w \to 2w$) **changes $\eta(d)$ by `34.40%`–`35.74%` of the larger value** ($\text{rel\_change} = |\eta(2w) - \eta(w)| / \max(|\eta(2w)|, |\eta(w)|)$, failing the `<= 5%` saturation limit by ~7× — an increase of about `53%`, specifically `52%` to `56%` over the thinner slab, e.g. from `0.224569` to `0.349447` at `a = 1, d = 1` and from `0.885136` to `1.351343` at `a = 1/2, d = 4`), and at fixed $w/d = 4$ the mutual information stays nearly flat (`1.02×`–`1.04×` total change over a `12×` distance span). Refining the lattice spacing does **not** rescue the Fermi surface, confirming the rejection is physical non-fading rather than a lattice artifact.
5. **Adversarial Stress Tests:** A sheet of long-range Bell pairs ($c_0 = 5 \times 10^{-4}$) is cleanly rejected by A4's non-zero floor detector ($\Delta\text{BIC} = 34.9$–$40.5 > 6.0$); the PBC wrap-around guard rejects `box_length = 24` ($d_{\max} = 12 > L/4 = 6$) and accepts `box_length = 48`; 3D power-law coupled bosons flatten sharply as coupling decay $\alpha$ drops across spatial dimension $d = 3$; and interlocking comb shapes with a *larger* centroid separation (`6.32 > 6.00`) share `5.77×` *more* mutual information than flat rectangles of equal volume, illustrating why `OneSurfaceFactor.ShareFadesAcross` requires flat separating slabs.

---

## 2. Three-Tier Verdict Ledger: Run 1 vs. Amended Run 2a vs. Post-Hoc Exploratory Run 2b

- **Amendment Date:** `2027-01-01`
- **Amendment Reason (Tier 2 — Run 2a):** *"a = 1 at d = 1 is a single lattice step with 25%-34% discretization error even for fading fields; refined to a = 1/2, 1/3, 1/4"*.
- **Strict Separation of Tiers:**
  - **Tier 1 (`Run 1`, pre-registered `1, 1/2, 1/3`, `d ∈ [1, 12]`):** `0/4` standard-range fading fields pass.
  - **Tier 2 (`Run 2a`, amended `1/2, 1/3, 1/4`, `d ∈ [1, 12]`):** **`2/4` pass — ONLY the two 3D free scalar fields pass**; both massless and massive Wilson–Dirac fermions **FAIL** at `a = 1/2, 1/3, 1/4`.
  - **Tier 3 (`Run 2b`, post-hoc exploratory, NOT pre-registered):** Wilson–Dirac fermions at `a = 1/3, 1/4, 1/5` (chosen after Run 2a failed at $g = 2$, plus fresh held-out odd-integer grid confirmation `[1, 3, 5, 7, 9, 11]`) and Lifshitz scalar on shifted windows `[2, 24]` / `[2, 20]`.
- All overlapping spacings share the exact same computed curves across tiers, and every Run 1, Run 2a, and Run 2b record + timestamp is preserved verbatim in [`campaigns/receipts/r8_area_decay_raw.json`](../../campaigns/receipts/r8_area_decay_raw.json).

| Model | Tier 1: Pre-Registered Run 1 (`1, 1/2, 1/3`, `[1, 12]`) | Tier 2: Amended Run 2a (`1/2, 1/3, 1/4`, `[1, 12]`) | Tier 3: Post-Hoc Exploratory Run 2b (NOT pre-registered) |
| :--- | :--- | :--- | :--- |
| **3D Massless Free Scalar ($m=0$)** | **FAIL** (`25.08%` ptwise, `17.80%` pref) | **PASS (`fades`)** — `6.16%` ptwise, `4.19%` pref, `1.03%` param, $w\to 2w$ `2.03%` | *(not needed — passed Tier 2)* |
| **3D Massive Free Scalar ($m=0.5$)** | **FAIL** (`33.99%` ptwise, `23.29%` pref) | **PASS (`fades`)** — `9.55%` ptwise, `5.94%` pref, `0.23%` param, $w\to 2w$ `0.19%` | *(not needed — passed Tier 2)* |
| **3D Massless Wilson–Dirac ($n_F=4$)** | **FAIL** (`49.54%` ptwise, `43.33%` pref, `11.49%` param) | **FAIL** (`29.31%` ptwise, `19.95%` pref — $O(a)$ at $g=2$) | **`1/3, 1/4, 1/5`, `[1, 12]`:** **PASS** (`12.25%` ptwise, `7.88%` pref, $w\to 2w$ `3.46%`) · **Fresh `[1, 3, 5, 7, 9, 11]`:** **PASS** (`12.21%` ptwise) |
| **3D Massive Wilson–Dirac ($m=0.5$, pole-matched $m_0 = e^{ma}-1$)** | **FAIL** (`51.18%` ptwise, `46.16%` pref, $R^2=0.9877/0.9886$) | **FAIL** (`32.55%` ptwise, `19.61%` pref, $R^2=0.9886$ at $a=1/2$) | **`1/3, 1/4, 1/5`, `[1, 12]`:** **PASS** (`14.75%` ptwise, `8.14%` pref, $R^2 \ge 0.9907$) · **Fresh `[1, 3, 5, 7, 9, 11]`:** **FAIL** (`14.76%` ptwise PASS, pure-exp $R^2 = 0.9889/0.9899 < 0.990$; Yukawa $R^2 \ge 0.999987$) |
| **3D Massive Wilson–Dirac ($m=0.5$, unrenormalized $m_{\text{lat}} = m a$)** | **FAIL** (`75.85%` ptwise, `40.60%` pref, $R^2=0.9827\text{–}0.9895$) | **FAIL** (`45.22%` ptwise, `17.23%` pref, $R^2=0.9864/0.9895$) | *(diverges due to exact $O(a)$ pole-mass shift $m_{\text{pole}} = \ln(1+ma)/a$)* |
| **3D Anisotropic Lifshitz Scalar** | *(not run on `[1, 12]`)* | *(not run on `[1, 12]`)* | **Shifted windows:** $x$ (`1, 1/2, 1/3`, `[2, 24]`): **PASS** (`1.98%` ptwise, $\alpha_x \approx 1.00$) · $y$ (`1/2, 1/3, 1/4`, `[2, 20]`): **PASS** (`12.37%` ptwise, $\alpha_y \approx 2.98$) |
| **3D Fermi Surface Neg. Ctrl ($\mu = 0$)** | **FAIL** ($w\to 2w$ `rel_change`: **`35.74%`** of larger value, `~56%` increase; decay `1.02×`) | **FAIL** ($w\to 2w$ `rel_change`: **`34.55%`** of larger value, `~53%` increase; decay `1.03×`) | *(negative control — fails both Tier 1 & Tier 2 as required)* |
| **3D Fermi Surface Neg. Ctrl ($\mu = -1$)** | **FAIL** ($w\to 2w$ `rel_change`: **`35.50%`** of larger value, `~55%` increase; decay `1.03×`) | **FAIL** ($w\to 2w$ `rel_change`: **`34.56%`** of larger value, `~53%` increase; decay `1.03×`) | *(negative control — fails both Tier 1 & Tier 2 as required)* |

---

## 3. Detailed Field-by-Field Results (Computed, Not Proved)

### 3.1 3D Massless Free Scalar ($m = 0$) vs. Casini–Huerta (`arXiv:0905.2562`)

- **Run 2 A4 Verdict:** **`fades`** (`decay_law = "power_law"`, `a ∈ {1/2, 1/3, 1/4}`, $d_{\text{phys}} \in [1.0, 12.0]$, $w_{\text{phys}}(d) = \max(4.0, 4 d_{\text{phys}})$):
  - $a = 1/2$: $\alpha = 2.0280 \pm 0.0075$, tail $\alpha = 2.0028$ (`drift = 1.2%`), $C = 5.685 \times 10^{-3}$, $R^2 = 0.999918$, max $w \to 2w$ change `2.03%`.
  - $a = 1/3$: $\alpha = 2.0123 \pm 0.0032$, tail $\alpha = 2.0013$ (`drift = 0.5%`), $C = 5.506 \times 10^{-3}$, $R^2 = 0.999985$, max $w \to 2w$ change `2.03%`.
  - $a = 1/4$: $\alpha = 2.0071 \pm 0.0018$, tail $\alpha = 2.0007$ (`drift = 0.3%`), $C = 5.447 \times 10^{-3}$, $R^2 = 0.999995$, max $w \to 2w$ change `2.03%`.
  - Cross-spacing spreads: $\alpha$ `1.03% <= 10%`, prefactor $C$ `4.19% <= 15%`, pointwise `6.16% <= 15%`.
- **Casini–Huerta Benchmark (`arXiv:0905.2562`, §3.3.1 Eq. (258) & Table 2: $\kappa_B(d=3) = 5.54 \times 10^{-3}$ nats):**
  At finite aspect ratio $w/g = 4$, the slab mutual information sits `~2.1%` below the half-space ($w \to \infty$) value. Evaluating $g = 6$ at $w/g \in \{4, 8, 12\}$ gives:
  - $w/g = 4$: $\eta d^2 = 5.4218 \times 10^{-3}$ (`-2.13%` vs. `5.54e-3`),
  - $w/g = 8$: $\eta d^2 = 5.5335 \times 10^{-3}$ (**`-0.12%`** vs. `5.54e-3`),
  - $w/g = 12$: $\eta d^2 = 5.5609 \times 10^{-3}$ (`+0.38%` vs. `5.54e-3`),
  - $1/(w/g)^2$ Richardson extrapolation ($w \to \infty$): **`5.5828 × 10^{-3}` nats (`+0.77%` vs. `5.54e-3`)**.
- **Quadrature & 50-Digit `mpmath` Checks:**
  - `n_quad` convergence at largest separation ($d_{\text{phys}} = 12.0, a = 1/4, g = 48, w = 192$): `n_quad = 24` vs. `44` relative difference **`2.00 × 10^{-5}`**.
  - 50-digit `mpmath` vs. FP64 on 1D $k_\perp$ slices (`(w, g, M_eff) = (24, 6, 0.1), (24, 6, 0.5), (32, 8, 0.25)`): true relative errors `1.16e-12`, `2.12e-10`, and `5.44e-11`, all conservatively bracketed by `PrecisionGuardConfig`.
- **Compact Facing Cubes (`arXiv:0905.2562`, §3.3.2 Eq. (269): $I(A, B) \sim d^{-4}$):** Two $2\times 2\times 2$ cubes on infinite $\mathbb{Z}^3$ (Schwinger–Bessel correlators, zero wrap-around) at $d_{\text{center}} \in [6, 20]$ fit $I \propto d^{-4.127 \pm 0.023}$ ($R^2 = 0.99988$), with $I \cdot d^4$ settling monotonically from `0.817` ($d=6$) to `0.696` ($d=20$).

### 3.2 3D Massive Free Scalar ($m_{\text{phys}} = 0.5$) & 50-Digit `mpmath` Escalation

- **Run 2 A4 Verdict:** **`fades`** (`decay_law = "exponential"`, `a ∈ {1/2, 1/3, 1/4}`, $d_{\text{phys}} \in [1.0, 12.0]$):
  - Pure exponential fits: $\gamma_{\text{eff}} = 1.331, 1.329, 1.328$ (`spread = 0.23%`), $R^2 = 0.9914, 0.9918, 0.9920$, tail drift `11.4%–11.6% <= 25%`, $w \to 2w$ change `0.19% <= 5%`, prefactor spread `5.94% <= 15%`, pointwise spread `9.55% <= 15%`.
  - **Yukawa / Power-Law Prefactor Fits ($\eta(d) = A d^{-p} e^{-\gamma d}$):**
    Because integrating the 1D massive tail $I_{1D}(d; M) \propto (M d)^{-1/2} e^{-2 M d}$ over the 2D transverse saddle point $M \approx m + k_\perp^2 / (2m)$ yields $\eta(d) \propto m^{1/2} d^{-3/2} e^{-2 m d}$, the 3-parameter Yukawa fit recovers:
    - $a = 1/2$: $\gamma = 0.9644 \pm 0.0057$, $p = 1.793 \pm 0.026$, $R^2 = 0.999991$
    - $a = 1/3$: $\gamma = 0.9727 \pm 0.0040$, $p = 1.741 \pm 0.018$, $R^2 = 0.999995$
    - $a = 1/4$: $\gamma = 0.9755 \pm 0.0035$, $p = 1.724 \pm 0.016$, $R^2 = 0.999996$
    (As $d$ increases from the crossover regime $m d = 0.5$ into $m d \gg 1$, $\gamma \to 2 m_{\text{phys}} = 1.00$ and $p \to 1.50$.)
- **FP64 Precision Cliff & Smooth 50-Digit `mpmath` Escalation:**
  - `PrecisionGuardConfig` flags `fp64_guard_safe = False` starting at $d_{\text{phys}} = 4.0$ ($a=1$), $3.0$ ($a=1/2$), and $2.0$ ($a=1/3, 1/4$).
  - All 8 deep-tail points ($d = 10, 12$ across $a \in \{1, 1/2, 1/3, 1/4\}$) were escalated to 50-digit `mpmath` using 7-node Chebyshev-in-$M$ interpolation on $[m, M_{\text{cut}}]$ integrated over a $36\times 36$ 2D Gauss–Legendre grid (`cheb_tail_log_err` $= 5.5\times 10^{-5}$ to $1.18\times 10^{-4}$). True FP64 vs. 50-digit `mpmath` errors on $d = 10, 12$ ranged from `3.76e-5` to `1.32e-4`, conservatively bounded by the FP64 guard (`1.73e-4` to `2.65e-2`).
  - **Deep-Tail FP64 Breakdown Demonstration ($a = 1.0, m = 0.5$):**
    - $d = 16.0$: FP64 `1.4182e-11` vs. `mpmath(50)` `1.4184e-11` (`rel_err = 1.04e-4`, guard `7.58e-2`)
    - $d = 20.0$: FP64 `1.8959e-13` vs. `mpmath(50)` `1.9212e-13` (`rel_err = 1.31%`, guard `483%`)
    - $d = 24.0$: FP64 `7.137e-17` vs. `mpmath(50)` **`2.7725e-15`** (**`97.43%` FP64 cancellation loss**, guard `76,551%`), while 50-digit `mpmath` preserves $\eta(24) \cdot 24^{3/2} e^{24} = 0.008635$ cleanly with zero silent clamping!
  - `n_quad` convergence at $d_{\text{phys}} = 8.0, a = 1/2$: `n_quad = 18` vs. `34` relative diff `1.50 × 10^{-6}`.

### 3.3 3D Free Dirac Fermion ($n_F = 4$ Real Majorana d.o.f., Wilson $r_W = 1$)

- **Exact Signed-Kernel Reduction & Degree-of-Freedom Convention (`arXiv:0905.2562`, Table 2 & Eq. (258)):**
  - Casini & Huerta Table 2 lists $\kappa_F(d=3) = 5.38 \times 10^{-3}$ nats per **1 real (Majorana) fermionic d.o.f.**, so a single 4-component 3+1D Dirac fermion ($n_F = 4$) has continuum prefactor **$4 \kappa_F(d=3) = 2.152 \times 10^{-2}$ nats**.
  - At fixed $\mathbf{k}_\perp = (k_y, k_z)$, the local-in-$x$ involution $Q = i \alpha_1 \alpha_\perp \beta$ commutes with the 4×4 Wilson–Dirac Hamiltonian $H_W(\mathbf{k}) = \sum_\mu \alpha_\mu \sin k_\mu + [m_0 + r_W \sum_\mu(1 - \cos k_\mu)]\beta$, block-diagonalizing $C^{(4\times 4)}$ exactly into two unitarily equivalent 2×2 blocks ($S^{(4\times 4)} = 2 S^{(2\times 2)}$, verified in unit tests to `< 1e-11`). Every 1D slab matrix is assembled with `r8.assemble_full_matrix_from_signed_kernel`, and complex vs. unitarily rotated real signed kernels agree at $g = 4, w = 16$ to `5.81 × 10^{-11}`.
- **Massless 3D Wilson–Dirac ($m = 0$, $w_{\text{phys}} = \max(5.0, 5 d_{\text{phys}})$):**
  - **Run 1 (`1, 1/2, 1/3`):** FAIL (`49.54%` pointwise, `43.33%` prefactor, `11.49%` param).
  - **Amended Run 2a (`1/2, 1/3, 1/4`):** FAIL (`29.31%` pointwise, `19.95%` prefactor, because the $O(a)$ Wilson term still contributes strongly at $g = 2$).
  - **Post-Hoc Exploratory Run 2b (`1/3, 1/4, 1/5`, $d_{\text{phys}} \in [1.0, 12.0]$, NOT pre-registered): PASS (`fades`)!**
    - $a = 1/3$: $\alpha = 2.0566 \pm 0.0176$, $C = 2.294 \times 10^{-2}$, $R^2 = 0.99956$, max $w\to 2w$ `3.44%`.
    - $a = 1/4$: $\alpha = 2.0267 \pm 0.0079$, $C = 2.162 \times 10^{-2}$, $R^2 = 0.99991$, max $w\to 2w$ `3.45%`.
    - $a = 1/5$: $\alpha = 2.0153 \pm 0.0044$, $C = 2.113 \times 10^{-2}$, $R^2 = 0.99997$, max $w\to 2w$ `3.46%`.
    - Cross-spacing spreads: $\alpha$ `2.01% <= 10%`, prefactor `7.88% <= 15%`, pointwise `12.25% <= 15%`.
  - **Fresh Held-Out Odd-Integer Grid Confirmation ($d \in [1, 3, 5, 7, 9, 11]$, `11×`, $a \in \{1/3, 1/4, 1/5\}$): PASS (`fades`)!**
    - Keeps the hardest UV boundary $d_{\min} = 1.0$ ($g = 3, 4, 5$) while replacing 4/6 points with brand-new odd separations `[5, 7, 9, 11]`.
    - $\alpha = 2.0706, 2.0329, 2.0187$ (`param_spread = 2.51%`), `prefactor_spread = 9.88%`, `pointwise_spread = 12.21% <= 15%`, $R^2 = 0.99967\text{–}0.99998$, $w \to 2w = 3.31\%\text{–}3.32\%$.
  - **Casini–Huerta & Naive/$8$ Cross-Checks at $g = 6$:**
    - Wilson $w/g = 4$: `2.0669e-2`; Naive/$8$ ($r_W = 0$, dividing 8 doublers by 8) $w/g = 4$: `2.0387e-2` (`1.36%` agreement).
    - Wilson $w/g = 8$: **`2.1708 × 10^{-2}` nats (`+0.87%` vs. `4 * kappa_F = 2.152e-2`)**.
    - $1/(w/g)^2$ Richardson extrapolation ($w \to \infty$): `2.2054 × 10^{-2}` nats (`+2.48%` vs. `2.152e-2`).
  - `n_quad` convergence at $d = 12.0, a = 1/3$ (`g = 36, w = 180`): `n_quad = 16` vs. `26` relative diff `6.46 × 10^{-4}`.
  - 50-digit `mpmath` 1D Wilson–Dirac verification (`(w, g) = (8, 3)` and `(10, 4)`): true relative errors `1.96e-12` and `1.30e-12`.
  - **Compact Facing 1×1×1 4-Spinor Cubes (`arXiv:0905.2562`, §3.3.2 Eq. (267): $I \sim d^{-6}$):** On periodic $L_{\text{box}} = 48$ ($d \in [6, 12] \le L_{\text{box}}/4 = 12$), $I \propto d^{-6.84 \pm 0.08}$ ($R^2 = 0.9995$, approaching $d^{-6}$ from above as finite-$g$ Wilson $O(1/d)$ artifacts subside; down from `7.36` on $d \in [4, 9]$).
- **Massive 3D Wilson–Dirac ($m_{\text{phys}} = 0.5$, $d_{\text{phys}} \in [1.0, 12.0]$ across ALL 5 spacings `1, 1/2, 1/3, 1/4, 1/5`):**
  - **Exact $O(a)$ Wilson Pole-Mass Shift Finding:** Setting $k_x = i \mu$ in $E_W^2(k_x) = \sin^2 k_x + (m_0 + 1 - \cos k_x)^2 = 0$ yields exact pole mass $m_{\text{pole}} = \frac{1}{a}\ln(1 + m_0)$. Unrenormalized $m_0 = m_{\text{phys}} a$ shifts $m_{\text{pole}}$ down to `0.4463` at $a = 1/2$ (`-10.7%`), causing a `20.49%` cross-spacing spread already at $d = 4$ (cut to `5.96%` by exact pole-mass matching $m_0(a) = e^{m_{\text{phys}} a} - 1$).
  - **Tier 1 — Pre-Registered Run 1 (`1, 1/2, 1/3`):**
    - Pole-mass matched: **FAIL (`not_confirmed_fading`)** — `51.18%` pointwise spread, `46.16%` prefactor spread, `3.39%` rate spread, pure-exp $R^2 = 0.98769$ ($a=1$), `0.98855` ($a=1/2$), `0.99068` ($a=1/3$) (Yukawa $R^2 = 0.999987, 0.999921, 0.999975$).
    - Unrenormalized ($m_{\text{lat}} = m a$): **FAIL (`not_confirmed_fading`)** — `75.85%` pointwise spread, `40.60%` prefactor spread, `5.17%` rate spread, pure-exp $R^2 = 0.98270, 0.98645, 0.98951$.
  - **Tier 2 — Amended Run 2a (`1/2, 1/3, 1/4`):**
    - Pole-mass matched: **FAIL (`not_confirmed_fading`)** — `32.55%` pointwise spread, `19.61%` prefactor spread, `1.46%` rate spread, pure-exp $R^2 = 0.98855$ ($a=1/2$), `0.99068` ($a=1/3$), `0.99152` ($a=1/4$).
    - Unrenormalized ($m_{\text{lat}} = m a$): **FAIL (`not_confirmed_fading`)** — `45.22%` pointwise spread, `17.23%` prefactor spread, `2.32%` rate spread, pure-exp $R^2 = 0.98645, 0.98951, 0.99070$.
  - **Tier 3 — Post-Hoc Exploratory Run 2b (`1/3, 1/4, 1/5`, pole-mass matched, NOT pre-registered):** **PASS (`fades`)** on `[1.0, 12.0]`:
    - Pure-exponential $R^2 = 0.99068, 0.99152, 0.99184$, $\gamma_{\text{eff}} = 1.337, 1.332, 1.330$ (`spread = 0.57%`), prefactor spread `8.14%`, pointwise spread `14.75% <= 15%`, $w \to 2w$ change `0.32%`.
    - Yukawa fits: $\gamma = 0.955, 0.969, 0.974 \to 2m = 1.00$, $p = 1.87, 1.78, 1.74$, $R^2 = 0.999975\text{–}0.999995$.
  - **Fresh Held-Out Odd-Integer Grid ($d \in [1, 3, 5, 7, 9, 11]$, `11×`, $a \in \{1/3, 1/4, 1/5\}$, pole-matched):** **FAIL (`not_confirmed_fading`)** on pure-exponential $R^2$ alone — every convergence spread passes (`14.76%` pointwise, `10.30%` prefactor, `0.79%` rate, `0.32%` $w \to 2w$) and Yukawa fits give $\gamma = 0.954, 0.968, 0.973$ with $R^2 = 0.999987\text{–}0.999997$, while the frozen instrument's 2-parameter pure-exponential linear $R^2$ sits at `0.98893` ($a=1/3$) and `0.98992` ($a=1/4$) vs. `0.99000` (`0.99030` at $a=1/5$). Preserved verbatim as an honest boundary finding: 3D massive slab MI is Yukawa $A d^{-p} e^{-2 m d}$, not pure exponential.

### 3.4 3D Anisotropic Lifshitz Scalar — Post-Hoc Exploratory Shifted Windows ($\omega_{\text{lat}}^2 = \hat{k}_x^2 + (\ell_0/a)^2(\hat{k}_y^2 + \hat{k}_z^2)^2$)

*(Note: Unlike the four standard-range fields evaluated on `d ∈ [1, 12]`, the anisotropic Lifshitz scalar was evaluated on shifted windows `d ∈ [2, 24]` along $x$ and `d ∈ [2, 20]` along $y$, and is therefore classified in **Tier 3 — Post-Hoc Exploratory**, not pre-registered.)* Keeping the physical length scale $\ell_0 = 1.0$ fixed across spacings introduces the exact dimensionless factor $\kappa_a = \ell_0 / a$ in the quartic transverse term, yielding **two distinct power laws along orthogonal axes**:
- **Slabs separated along $x$ (`a ∈ {1, 1/2, 1/3}`, $d \in [2, 24]$, $w_{\text{phys}} = \max(8, 8 d)$):** **PASS (`fades`)** with $\alpha_x = 1.0084, 1.0023, 1.0011$ (continuum $\alpha_x = 1$), `param_spread = 0.72%`, `prefactor_spread = 2.19%`, `pointwise_spread = 1.98%`, $w \to 2w$ change `3.66% <= 5%`. *(Note: at $w = 4d$, slower $1/d$ decay gave a `6.03%` $w \to 2w$ finite-thickness shift, so we used $w = 8d \ge \max(4, 4d)$, bringing $w \to 2w$ cleanly below `5%`.)*
- **Slabs separated along $y$ (`a ∈ {1/2, 1/3, 1/4}`, $d \in [2, 20]$, $w_{\text{phys}} = \max(4, 4 d)$):** **PASS (`fades`)** with $\alpha_y = 2.953, 2.989, 3.007$ (continuum $\alpha_y = 3$), `param_spread = 1.79%`, `prefactor_spread = 13.65%`, `pointwise_spread = 12.37%`, $w \to 2w$ change `0.36% <= 5%`.
- **Fail-Closed Anisotropy Guard & `SameInAllDirections` Violation:** On a $12^3$ periodic lattice ($m = 0.2$), `r8._check_axis_permutation_symmetry` returns `False`, `r8.boson_box_entropy(..., use_axis_degeneracy=True)` fails closed with `ValueError`, and $S(2\times 4\times 4) = 2.9400 \ne S(4\times 2\times 4) = 3.9330$. Thus this field obeys `ShareFadesAcross` along every axis while violating `SameInAllDirections`.

### 3.5 Mandatory Negative Control: 3D Free Fermions with a 2D Fermi Surface ($\mu = 0, -1$)

Running the exact same thick-slab ($w_{\text{phys}}(d) = \max(4.0, 4 d_{\text{phys}})$), $w \to 2w$ doubling, and `evaluate_a4_share_fades` pipeline produces **decisive A4 FAIL (`not_confirmed_fading`)** on **BOTH Run 1 (`1, 1/2, 1/3`) AND Run 2 (`1/2, 1/3, 1/4`)**:
- **Thickness saturation fails catastrophically:** Every transverse mode inside the Fermi sea acts as a gapless 1D $c = 1$ CFT whose slab MI grows as $\frac{1}{3}\ln((w+g)^2 / (g(2w+g)))$. Doubling $w \to 2w$ at fixed $w/d = 4$ gives an exact 1D CFT ratio $\ln(81/17)/\ln(25/9) \approx 1.53$ (about a `53%` increase); across all spacings, $\eta(d)$ changes by **`34.40%`–`35.74%` of the larger value** ($\text{rel\_change} = |\eta(2w) - \eta(w)| / \max(|\eta(2w)|, |\eta(w)|)$, nearly $7\times$ above the `5%` cap — an increase of about `53%` on Run 2a and up to `56%` at `a = 1`, e.g. from `0.885136` to `1.351343` at `mu = 0, a = 1/2, d = 4` and from `0.224569` to `0.349447` at `mu = 0, a = 1, d = 1`).
- **Zero physical decay at fixed $w/d = 4$:** Because the 1D CFT cross-ratio is fixed when $w = 4d$, total decay over the `12×` window $[1, 12]$ is only `1.018×`–`1.035×` (failing `>= 2.0×`), with $R^2 \in [0.73, 0.90] < 0.99$ and `75%`–`89%` cross-spacing divergence (because lattice Fermi-surface density scales as $a^{-2}$ with fixed lattice $\mu$).

### 3.6 Plan §6.2 Adversarial Stress Tests

1. **Bell-Sheet Constant Floor ($c_0 = 5 \times 10^{-4}$ added to Run 2 massless scalar):** **FAIL (`not_confirmed_fading`)** — caught by `nonzero_floor_detected` ($\Delta\text{BIC} = 34.86$–$40.50 > 6.0$), `tail_slope_collapse` (`drift = 70.3%–70.8%`), and $R^2 = 0.899$–$0.903 < 0.99$.
2. **Global GHZ/Cat Mixture:** Constant $I = \ln 2 \approx 0.6931$ nats contributes $\Delta \eta = (\ln 2)/L^2$ (`6.93e-3` at $L=10$, `6.93e-5` at $L=100 \to 0$), so a single global GHZ state does not violate `ShareFadesAcross`.
3. **Periodic-Box Wrap-Around Guard:** Supplying `box_length = 24` for $d_{\max} = 12$ ($12 > 24/4 = 6$) fails closed (`periodic_box_wraparound_risk`); `box_length = 48` ($12 \le 12$) passes `fades`.
4. **3D Power-Law Long-Range Coupled Bosons ($K(r) \propto |r|^{-\alpha}$ on $24 \times 12^2$, $d \in [1, 6] \le 24/4$):** Decay ratio $I(1)/I(6)$ and effective power exponent drop monotonically as $\alpha$ crosses spatial dimension $d = 3$: `2.84×` ($\alpha_{\text{eff}} = 0.575$) at $\alpha = 5.0$, `1.79×` ($0.321$) at $\alpha = 4.0$, `1.48×` ($0.217$) at $\alpha = 3.5$, `1.29×` ($0.141$) at $\alpha = 3.0$, and `1.17×` ($0.091$) at $\alpha = 2.5$.
5. **Interlocking Comb vs. Flat Rectangles (2D massless scalar, 36 sites per region):** Two 3-tooth interlocking combs with **larger** centroid distance (`6.325` vs. `6.000`) and minimum $L_1$ boundary distance `2` (vs. `4`) share **`0.6897` nats vs. `0.1195` nats (`5.77×` larger)** — demonstrating why `OneSurfaceFactor.ShareFadesAcross` requires flat hyperplane-separated slabs (`u' - v`).

---

## 4. Honest Log of Failed / Intermediate Runs & Numerical Catch History

Per project epistemic discipline, every failed run and numerical anomaly discovered during AREA-4 is logged alongside the passing runs:

1. **Failed Run 0 (Gauss–Legendre IR-Panel Aliasing at Large `max_r`):** In the initial full run (`task-107`, exited code 1), `r8.boson_1d_infinite_correlators` left its geometric IR sub-panel `[0.125, 0.25]` unsubdivided at large `max_r >= 287` ($g \ge 32, w \ge 128$), causing $\cos(2 r \theta)$ to execute $> 11$ cycles inside a single `gl_order = 28` panel. The precision guard caught it immediately via `symplectic_uncertainty_violated` (`max_viol = 3.7e-10` at $g=32$, `1.6e-5` and negative MI at $g=48$). Fixed cleanly in `campaigns/r8_area_decay.py` (without modifying the frozen instrument) via exact spectral 1D `irfft` when $e^{-\mu N_{\text{fft}}} < 10^{-19}$ plus `_subdivide_oscillatory_edges` enforcing $(b - a) \cdot 2 r_{\max} \le 0.35 G$ on every panel (reducing `max_sympl_viol` at $g = 72, w = 288$ to `6.85 × 10^{-13}`).
2. **Failed Tier 1 — Pre-Registered Run 1 (`a = 1, 1/2, 1/3` on `d ∈ [1, 12]`):** Preserved verbatim in `campaigns/receipts/r8_area_decay_raw.json`. `0/4` standard-range fading fields pass: single-lattice-step UV discretization at $a = 1, d = 1$ ($g = 1$) caused `25.08%` (massless scalar), `33.99%` (massive scalar), `49.54%` (massless Wilson–Dirac), and `51.18%` pole-matched / `75.85%` unrenormalized (massive Wilson–Dirac) pointwise spreads, failing the `15%` A4 gate — independently corroborating Claude's plan review.
3. **Failed Tier 2 — Amended Run 2a on Wilson–Dirac (`a = 1/2, 1/3, 1/4` on `d ∈ [1, 12]`):** Preserved verbatim in the receipt. While both 3D free scalars pass (`6.16%` massless, `9.55%` massive), **both** massless Wilson–Dirac (`29.31%`) and massive Wilson–Dirac (`32.55%` pole-matched, `45.22%` unrenormalized) **fail** due to Wilson's $O(a)$ discretization term at $g = 2$.
4. **Massive Wilson–Dirac Boundary Findings (Post-Hoc Run 2b & Fresh Held-Out Grid):** (a) Unrenormalized bare mass $m_{\text{lat}} = m_{\text{phys}} a$ fails convergence (`20.49%` at $d = 4$, `75.85%` Run 1, `45.22%` Run 2a) due to exact Wilson pole-mass shift $m_{\text{pole}} = \ln(1 + m a)/a$; exact pole-mass matching $m_0(a) = e^{m a} - 1$ cuts the $d = 4$ spread to `5.96%` and passes post-hoc Run 2b (`1/3, 1/4, 1/5` on `[1, 12]`, `14.75%` pointwise, $R^2 = 0.99068\text{–}0.99184$). (b) On the fresh held-out odd-integer grid `[1, 3, 5, 7, 9, 11]` (`11×`), massive Wilson–Dirac passes every cross-spacing spread (`14.76%` pointwise, `10.30%` prefactor, `0.79%` rate, `0.32%` $w \to 2w$) and Yukawa $R^2 = 0.999987\text{–}0.999997$, while narrowly failing `evaluate_a4_share_fades`'s pure-exponential linearity floor (`0.98893` / `0.98992` vs. `0.99000`) — confirming that pure-exponential $R^2 \ge 0.990$ is borderline for genuinely Yukawa 3D massive slabs at $m d_{\min} = 0.5$. (By contrast, massless Wilson–Dirac confirms PASS at `12.21%` on the identical fresh grid.)
5. **Intermediate Chebyshev-in-$s$ `mpmath` Interpolation Error:** Initial 6-node Chebyshev interpolation in $s = M^2 - m^2$ had `cheb_tail_log_err = 0.056` (`2.45%` interpolation bias at $d = 10$ due to $\sqrt{m^2 + s}$ curvature). Switching to 7-node Chebyshev interpolation directly in $M \in [m, M_{\text{cut}}]$ reduced `cheb_tail_log_err` by `500×` to `5.5e-5`–`1.18e-4`.

---

## 5. References Opened and Verified

1. **Horacio Casini and Marina Huerta**, *"Entanglement entropy in free quantum field theory"*, `arXiv:0905.2562`, *J. Phys. A: Math. Theor.* **42**, 504007 (2009) — §3.3.1 Eq. (258) & Table 2 ($\kappa_B(d=3) = 5.54 \times 10^{-3}$ and $\kappa_F(d=3) = 5.38 \times 10^{-3}$ nats per real d.o.f., hence $4\kappa_F = 2.152 \times 10^{-2}$ nats for a 3D 4-component Dirac fermion); §3.3.2 Eq. (267) ($d^{-6}$ compact Dirac cubes) & Eq. (269) ($d^{-4}$ compact scalar cubes).
2. **PhysProof Formalization:** `PhysProof/Physics/Gravity/OneSurfaceFactor.lean` (`ShareFadesAcross`, `HasSurfaceFactor`, `entropy_has_factor`, `plate_le_two_mul_factor`) and `PhysProof/Physics/Gravity/BoxEntropy.lean` (`IsBlockEntropy`, `SameInAllDirections`).
3. **Frozen Pre-Registered Plan & Instrument:** [`docs/research/2027-01-01_r8_area_plan.md`](2027-01-01_r8_area_plan.md) & [`campaigns/r8_area_instrument.py`](../../campaigns/r8_area_instrument.py) (commit `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11`).
