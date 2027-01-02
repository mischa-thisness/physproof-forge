# Round 8 AREA-2 Results: Eight Area-Law Breaker Families & Mandatory Negative Controls

- **Job / Lane:** Round 8 `AREA` (`area-2` — Breaker Atlas & Negative Controls)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r8-area-2` (branched from frozen critic-approved plan commit `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11`)
- **Code, Tests & Raw Receipt:**
  - Runner: [`campaigns/r8_area_breakers.py`](../../campaigns/r8_area_breakers.py) (zero third-party top-level dependencies; lazy `numpy`/`scipy`/`mpmath`)
  - Unit tests: [`tests/test_r8_area_breakers.py`](../../tests/test_r8_area_breakers.py) (passes in both `venv-gpu8` and bare Python stdlib)
  - Raw JSON receipt: [`campaigns/receipts/r8_area_breakers_raw.json`](../../campaigns/receipts/r8_area_breakers_raw.json) (`sha256`: `0e45de329c562ec1eb3068bfecd32b7e1941c9590a9db00e5472f3a1ec3adfcd`; includes top-level `field_glossary` explaining how to read the frozen `breaks_area_rule` boolean strictly as finite-size `"growth seen up to size L"`, computed not proved)
- **Epistemic Status (`kernel_authority == 0`):** **Every number in this report is strictly *computed, not proved* (`epistemic_label == "computed_not_proved"`).**
  - **Finite-Size Wording Rule:** Because a gapped lattice chain with a tiny gap (e.g. `1e-4`) obeys the area law asymptotically yet looks like growth on finite sizes `L = 8..128`, finite-size numerical runs NEVER prove asymptotic breaking; only a Lean kernel theorem does. Every empirical A2 outcome below is therefore stated strictly as **`"growth seen up to size L"`** or **`"no growth above area seen up to size L"`** (recording the frozen `r8_area_instrument.evaluate_a2_area_break` raw flag alongside it in the JSON receipt).
  - **Lattice vs. Continuous Relativistic Spacetime:** A lattice system has a single preferred rest frame, whereas `PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor` quantifies over continuous 3+1D Minkowski spacetime regions and all Lorentz boosts $\Gamma$. None of these lattice systems is a counterexample to `entropy_has_factor`.
  - **Analytical vs. Numerical Separation:** The rightmost column of Table 1 ("Failing Assumption of `OneSurfaceFactor.entropy_has_factor`") is strictly a **pre-registered analytical / structural argument** written prior to running the numerics (from reading `OneSurfaceFactor.lean`, `BoxEntropy.lean`, and `CellEntropyLimitedFrames.lean`), **NOT** a numerical output of the runs.

---

## 1. Plain-English Summary

We tested all eight classic lattice families known in quantum many-body physics to grow entanglement faster than boundary area, calibrated against five real lattice negative controls (3D massless bosons, 2D gapped and massless bosons, and 1D gapped fermions) whose entanglement stays proportional to boundary area:

1. **Zero false positives on negative controls:** All five real lattice negative controls returned **`no growth above area seen up to size L`** under both logarithmic (`ln L`) and linear (`L`) growth tests.
2. **Exact pre-registered vs. exploratory split across the eight breaker families** (every numerical family verified to `< 5.4e-13` relative accuracy against 50-digit — and for rainbow chains, `>= 70`-digit — `mpmath` arithmetic):
   - **Pre-registered regimes passing A2 (`growth seen up to size L`):** **F1** (2D and 3D Fermi surfaces), **F2** (1D `h = 0.5, 0.7` and 2D `h = 0.5` rainbow chains once evaluated with `>= 70`-digit `mpmath` QL instead of naive FP64), **F5** (1D, 2D, and 3D thermal states at $T \ge 0.5$–$1.0$), **F6** (1D and 2D global quenches in 7/8 submodels), **F7 checkerboard** (1D `N = 512` and 2D `N = 64^2` maximal checkerboard eigenstates), **F8** (all 8/8 Motzkin and Fredkin chains up to `n = 2048`), and **F4 gapless hopping fermions** (driven by their Fermi surface rather than the power-law tail).
   - **Three families where the pre-registered test failed and growth was seen only in an exploratory follow-up:**
     - **F3 (Random-coupling XX):** the pre-registered plain `ln L` test **fails** at all three disorder strengths ($\delta \in \{1, 2, 4\}$ on $N = 1024, L \le 256$); `"growth seen up to size 256"` is seen **only** at $\delta = 2$ under the **exploratory** periodic-ring chord length $\ln(\frac{N}{\pi}\sin\frac{\pi L}{N})$.
     - **F4 (Long-range couplings):** at the pre-registered $\alpha \in \{1.2, 1.5, 2.0, 2.5, 3.0, 4.0\}$, strictly gapped harmonic bosons ($m = 0.1$) return `"no growth above area seen"` in both 1D and 2D (while gapless hopping fermions already grow via their Fermi surface). The clean gapped long-range crossover at $\alpha_c = 1.0$ (`growth seen up to size 128` for $\alpha \in \{0.5, 0.8\}$, `no growth` for $\alpha \ge 1.0$) comes from an **exploratory** 1D gapped Kitaev pairing addition (`arXiv:1405.5440`, $\mu = 3.0, N = 4096$); $\alpha = 0.5$ and $0.8$ were **not** in the pre-registered plan.
     - **F7 (Random excited eigenstates):** on the pre-registered finite volumes ($N = 512$ in 1D, $N = 64^2$ in 2D), random half-filled eigenstates **fail** A2 due to Page/Vidmar finite-volume purity turnover; they pass **only** with an **exploratory** larger bath ($N = 2048$ in 1D, $N = 256^2$ in 2D) not in the pre-registered plan.
3. **Four things to watch (known numerical and finite-size effects, all reported honestly alongside passing runs):**
   - **Rainbow chain IEEE-754 FP64 saturation cliff (Family #2; `arXiv:1003.1292`, `arXiv:1407.3456`):** Naive FP64 `eigh(H)` silently saturates around `S ~ 5.97` (`0.0933/site` at `L = 64` for `h = 0.5`) once outer hoppings $h^{L-1}$ drop below machine epsilon ($2.2 \times 10^{-16}$), falsely reporting `"no growth above area seen up to size 128"` for `h = 0.5` and `h = 0.7` even though the resulting correlation matrix `C_A` looks numerically well-conditioned. Exact mirror-reflection reduction to a single $L \times L$ tridiagonal matrix $H_+$ solved via `>= 70`-digit `mpmath` implicit-shift QL (`dps = 83` at `L = 128, h = 0.5`, resolving $\min |E| = 1.93 \times 10^{-39}$) recovers the exact linear rainbow law (`S(64)/64 = 0.117157/site`, `S(128) = 14.265366`, slope `0.105743`).
   - **Random-coupling XX chiral collapse & strong-disorder nullspace mixing (Family #3; `arXiv:cond-mat/0406737`):** Naive FP64 `eigh(H)` on a disordered $N = 1024$ ring collapses sub-$10^{-16}$ chiral doublets into unentangled single-sublattice vectors, dropping $\ln 2$ of true singlet entanglement. Bipartite SVD polar factorization ($W = U V^T$) preserves exact 50/50 chiral pairing and yields $c_{\text{eff}} = 0.23062$ (`delta = 1`, `0.19%` from the Refael–Moore random-singlet value $(\ln 2)/3 = 0.23105$) and `0.22874` (`delta = 2`). However, on a periodic ring of length $N = 1024$ at $L_{\max} = 256 = N/4$, the finite-ring CFT chord $\frac{N}{\pi}\sin(\frac{\pi L}{N})$ bends down by `10.5%`, causing the pre-registered plain `ln L` test to fail at all three strengths ($\delta = 1, 2, 4$), while the exploratory periodic-ring chord basis clears `"growth seen up to size 256"` at `delta = 2` (`c = 0.23405`). At strong disorder `delta = 4`, an average of `6.25` singular values per chain fall below `1e-14`, causing FP64 nullspace mixing that artificially inflates `c` to `0.345` (flagged fail-closed as `fp64_nullspace_mixing_warning = True`).
   - **Long-range gapped bosons vs. exploratory gapped Kitaev fermions (Family #4; `arXiv:1405.5440`):** At the pre-registered $\alpha \in \{1.2, 1.5, 2.0, 2.5, 3.0, 4.0\}$, strictly gapped power-law harmonic bosons ($m = 0.1, K(r) = -|r|^{-\alpha}$) return `"no growth above area seen"` in both 1D and 2D (consistent with gapped long-range area-law stability for $\alpha > 1$ in 1D and unnormalized spring stiffening for $\alpha \le 2$ in 2D), while single-band half-filled hopping fermions $t(r) = |r|^{-\alpha}$ in 1D give the exact same $|k| \le \pi/2$ Fermi sea for every $\alpha > 0$. By contrast, in the **exploratory** strictly gapped 1D long-range Kitaev pairing chain (`arXiv:1405.5440`, $\mu = 3.0, N = 4096$, zero Fermi surface, fixed basis `g(L) = ln L`), adding $\alpha \in \{0.5, 0.8\}$ resolves the known transition at $\alpha_c = 1.0$: `"growth seen up to size 128"` for $\alpha \in \{0.5, 0.8\}$ and `"no growth above area seen up to size 128"` for all $\alpha \ge 1.0$.
   - **Finite-volume Page/Vidmar purity turnover on random excited states (Family #7):** On the pre-registered finite Table 4 volumes ($N = 512$ with $L_{\max}/N = 1/8$ in 1D; $N = 64^2$ with $L_{\max}^2/N^2 = 1/16$ in 2D), typical random half-filled eigenstates already curve downward toward purity turnover at $f = 1/2$, failing A2's bounded-null and slope-stability guards (`"no growth above area seen"`). Increasing the bath size in an **exploratory** follow-up ($N = 2048$ in 1D, $f \le 1/32$; $N = 256^2$ in 2D, $f \le 1/256$) clears `"growth seen up to size 64 / 16"` cleanly (`c = 0.67639` in 1D, `c = 0.69092` in 2D), matching the pre-registered checkerboard eigenstates (`c = ln 2 = 0.69315`).

---

## 2. Master Summary Table: 8 Breaker Families + 3 Mandatory Negative Controls

> **Column Warning:** The last column is an **analytical / structural pre-run argument** mapping each physical family to the exact hypothesis of `PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor` that excludes it; it is **NOT** a numerical output of the computation.

| ID | Family & Primary Representative | Grid & Basis $g(L)$ | Fitted $c_{\text{grow}}$ | Empirical A2 Outcome (Computed, Not Proved) | Failing Assumption of `OneSurfaceFactor.entropy_has_factor` *(Analytical / Structural Pre-Run Argument — NOT Numerical)* |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **F1** | **2D/3D Fermi surface** (3D tight-binding $\mu = 0$, 3-term w/ $c_{\text{edge}}/L$) | 3D $L \in \{3..16\}$, $\ln L$ | `0.61836` (exact GK `0.63039`) | **growth seen up to size 16** *(2D: up to size 80)* | `ShareFadesAcross` (1D $c=1$ slab MI grows as $\frac{1}{3}\ln(w/d)$ with thickness $w$) & `∀ Γ, IsCellEntropyUpTo.cell_le` ($k_F$ fixes a rest frame) |
| **F2** | **1D/2D Rainbow chain** (1D $h = 0.5$, `>= 70`-digit `mpmath` QL) | 1D $L \in \{8..128\}$, $L$ | `0.10574` (`S(64)/64 = 0.11716`) | **growth seen up to size 128** *(2D $h=0.5$: size 16; naive FP64 fails!)* | `IsBlockEntropy.shift`, `ShareFadesAcross` (mirror singlets across $j_0$), `∀ Γ, IsCellEntropyUpTo.cell_le`, & `SameInAllDirections` (2D stripes / 3D stacks) |
| **F3** | **1D Random-coupling XX** ($\delta = 2$, 100 seeds × 16 shifts, $N = 1024$) | 1D $L \in \{8..256\}$, **exploratory** chord $\ln(\frac{N}{\pi}\sin\frac{\pi L}{N})$ | `0.23405` (plain $\ln L$: `0.22874`; RS $\frac{\ln 2}{3} = 0.23105$) | **no growth above area seen up to size 256** *(pre-registered plain $\ln L$ fails at $\delta=1,2,4$)*; **growth seen up to size 256** *(exploratory chord at $\delta=2$)* | Quenched: `IsBlockEntropy.shift`. Disorder-averaged $\overline{S}$: keeps `IsBlockEntropy` (incl. `shift`), breaks `∀ Γ, IsCellEntropyUpTo` ($z = \infty$), `ShareFadesAcross`, & `SameInAllDirections` (3D stacks) |
| **F4** | **1D/2D Power-law long-range** $r^{-\alpha}$ (**exploratory** 1D gapped Kitaev $\mu = 3, \alpha = 0.5, 0.8$) | 1D $L \in \{8..128\}$, $\ln L$ *(exploratory $\alpha = 0.5, 0.8$; fixed basis)* | `0.17082` ($\alpha = 0.8$: `0.12314`) | **growth seen up to size 128** *(exploratory Kitaev $\alpha = 0.5, 0.8$)*; **no growth above area seen** *(all pre-registered gapped bosons $\alpha \in [1.2, 4.0]$ & Kitaev $\alpha \ge 1.0$)* | `IsCellEntropyUpTo.bending` (no finite Lieb–Robinson light cone at small $\alpha$) & `ShareFadesAcross` |
| **F5** | **3D Thermal (Gibbs) state** (3D massless boson, $T = 1.0$, exact $\infty$-vol) | 3D $L \in \{3..16\}$, $L$ | `0.37588` (exact $s_{\text{th}} = 0.37690$) | **growth seen up to size 16** *(1D/2D/3D $T \ge 0.5$)* | **Isolates `∀ Γ, IsCellEntropyUpTo.cell_le` alone** (continuum KMS preserves `IsBlockEntropy`, `SameInAllDirections`, `ShareFadesAcross`, `subadditive`, `bending`) |
| **F6** | **1D/2D Global quench** (1D boson $m_0=4 \to m_1=0.5$, $t = 2 L / v_{\max}$) | 1D $L \in \{6..64\}$, $L$ | `0.80755` (2D: `0.53240`) | **growth seen up to size 64** *(7/8 quench submodels clear A2)* | `∀ Γ, IsCellEntropyUpTo.cell_le` (spacetime translates across quench + boosts $\Gamma$); *preserves* `IsCellEntropyUpTo.bending` inside causal diamonds |
| **F7** | **1D/2D Excited eigenstate** (2D checkerboard + **exploratory** larger-bath random) | 2D $L \in \{3..16\}$, $L$ | `0.69315` (exploratory $256^2$ rand: `0.69092`) | **growth seen up to size 16** *(pre-registered checkerboard & exploratory larger bath; pre-registered finite-$N$ random fails)* | `∀ Γ, IsCellEntropyUpTo.cell_le` (finite bulk excitation energy density fixes a preferred frame) |
| **F8** | **1D Motzkin / Fredkin chains** (Motzkin $s = 2$; all $s \in \{1..4\}$) | 1D $n \in \{16..2048\}$, $\sqrt{n}$ ($s=1$: $\ln n$) | `0.72667` (all 8/8 clear A2) | **growth seen up to size 2048** | `IsBlockEntropy.shift` (boundary projectors), `∀ Γ, IsCellEntropyUpTo` ($z \ge 2$, gap $O(n^{-c})$), `ShareFadesAcross`, & `SameInAllDirections` (3D stacks) |
| **NC1** | **Negative Control:** 3D massless free boson cubes (infinite $\mathbb{Z}^3$) | 3D $L \in \{3..16\}$, $\ln L$ & $L$ | `0.00917` | **no growth above area seen up to size 16** | *(Area-law control — 0 false positives)* |
| **NC2** | **Negative Control:** 2D gapped free boson boxes ($m = 1.0$; also $0.5, 0.0$) | 2D $L \in \{4..24\}$, $\ln L$ & $L$ | `0.00262` | **no growth above area seen up to size 24** | *(Area-law control — 0 false positives)* |
| **NC3** | **Negative Control:** 1D gapped free fermion intervals ($m = 0.5$, infinite $\mathbb{Z}$) | 1D $L \in \{8..128\}$, $\ln L$ & $L$ | `0.00057` | **no growth above area seen up to size 128** | *(Area-law control — 0 false positives)* |

---

## 3. Detailed Submodel Results & Honest Disclosure of Inconclusive / Failed Regimes

### 3.1 Family #1 — 2D & 3D Fermi Surfaces + Direct `ShareFadesAcross` Witness
- **2D boxes (`L = 4..80`):** All three Fermi seas clear `"growth seen up to size 80"` under both 2-term and 3-term (`+ c_0 / L`) fits, closely tracking Gioev–Klich (`quant-ph/0504151`, Eq. (1)):
  - Half-filled tight-binding ($\mu = 0$): `c_3term = 0.65471` vs. exact `2/3 = 0.66667` (`1.79%`).
  - Smooth convex tight-binding ($\mu = -1.0$): `c_3term = 0.44162` vs. exact `4/9 = 0.44444` (`0.64%`).
  - Circular Fermi sea ($k_F = 1.5$): `c_3term = 0.31732` vs. exact `1/\pi = 0.31831` (`0.31%`).
- **3D cubes (`L = 3..16`, double-endpoint $\sin(\frac{\pi}{2}\xi)$ cusp-split quadrature, cubic symmetry error `<= 2.1e-14`):**
  - With the 3D cubic edge term (`include_subleading_inv_l=True`), both $\mu = 0$ (`c = 0.61836` vs. exact 3D Widom integral `0.63039`, `1.91%`) and $\mu = -2.0$ (`c = 0.48504` vs. exact `0.50000`, `2.99%`) return **`growth seen up to size 16`**.
  - *Honest disclosure:* Omitting the $c_{\text{edge}}/L$ term on small 3D cubes (`L = 3..16`) returns `"no growth above area seen up to size 16"` (`delta_bic = -4.16` and `-9.42` against `rational_L0 = 8.49`) because 3D cubes have $12L$ edges on $6L^2$ faces.
- **Direct 3D facing-slab mutual information $w$-divergence ($\mu = 0$, fixed separation $d = 2$):**
  `I(w, d=2, w) / A` grows monotonically across $w \in \{4, 8, 16, 32, 64\}$: `0.12417 -> 0.21925 -> 0.33539 -> 0.46433 -> 0.60071` nats/face (doubling increments `0.0951 -> 0.1161 -> 0.1289 -> 0.1364`, converging toward the exact 1D $c=1$ CFT asymptote $f_{\text{FS}} \frac{\ln 2}{3} = 0.14565$), directly witnessing unbounded growth with slab thickness $w$ at fixed $d$.

### 3.2 Family #2 — 1D & 2D Rainbow Chains (Naive FP64 Cliff vs. `>= 70`-Digit `mpmath` QL)

| Submodel ($t_m = h^m$) | Naive FP64 `eigh(H)` at $L=64$ ($S/L$) | Exact `>= 70`-digit `mpmath` QL at $L=64$ ($S/L$) | Max $|S_{\text{FP64}} - S_{\text{mp}}|$ on $L \le 128$ | Naive FP64 A2 Outcome | Exact `>= 70`-digit `mpmath` QL A2 Outcome |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1D Rainbow $h = 0.5$** | `0.093299` (`S=5.9711`) | **`0.117157`** (`S=7.4980`) | `8.2942` (at $L=128$) | *no growth above area seen up to size 128* *(FP64 artifact!)* | **growth seen up to size 128** (`c = 0.10574`) |
| **1D Rainbow $h = 0.7$** | `0.069170` (`S=4.4269`) | `0.069170` (`S=4.4269`) | `1.6686` (at $L=128$) | *no growth above area seen up to size 128* *(FP64 artifact!)* | **growth seen up to size 128** (`c = 0.05810`) |
| **1D Rainbow $h = 0.85$** | `0.038959` (`S=2.4934`) | `0.038959` (`S=2.4934`) | `< 1e-12` | no growth above area seen up to size 128 | no growth above area seen up to size 128 *(crossover scale $\xi_h = 6.15$; `c = 0.02727` vs CFT `0.02709`, `dBIC = -1.98`)* |
| **2D Stripes $h = 0.5$** ($N_y = 64, t_\perp = 0.5$) | — | — | — | — | **growth seen up to size 16** (`c = 0.11223`) |
| **2D Stripes $h = 0.7, 0.85$** | — | — | — | — | no growth above area seen up to size 16 *(crossover + small-$L$ odd/even oscillation on $L \le 16$)* |

### 3.3 Family #3 — 1D Random-Coupling XX Chains & Disordered Boson Contrast
- **Quenched `shift` violation witness (seed `20270200`, $\delta = 2$, $L = 32$):** Five translated blocks at start sites `{0, 248, 496, 744, 992}` yield `S = [2.3619, 1.2330, 2.1874, 1.5183, 2.2175]` (`max_shift_diff = 1.1289` nats).
- **Disorder-averaged $N = 1024$, 100 seeds (`20270200..20270299`) × 16 spatial shifts per ring (bipartite chiral-preserving SVD polar factor $W = U V^T$):**
  - $\delta = 1$: `c_plain = 0.23062` (`0.19%` of $(\ln 2)/3 = 0.23105$), `c_chord = 0.23601`, `sv < 1e-14 = 0.41/chain`; `no growth above area seen up to size 256` (`dBIC = -2.93` plain, `1.04` chord — just shy of `2.0`).
  - $\delta = 2$: the pre-registered plain $\ln L$ test fails (`c_plain = 0.22874`, `no growth above area seen up to size 256`, `dBIC = -0.87`, `null = gapped_crossover_xi = 431` from periodic chord bend at $L = N/4$); under the **exploratory** zero-parameter periodic-ring chord basis $g_{\text{chord}}(L) = \ln(\frac{N}{\pi}\sin\frac{\pi L}{N})$: **`growth seen up to size 256`** (`c = 0.23405`, `dBIC = 2.06`, `0` failure reasons, `agg_err = 1.44e-11`).
  - $\delta = 4$: **`fp64_nullspace_mixing_warning = True`** (`mean_sv_below_1e14 = 6.25/chain`; `97` single-block tiny-$S$ guard triggers; ensemble aggregate error stays `1.19e-11`, but mixing ~6 sub-$10^{-16}$ singular vectors artificially inflates $c$ to `0.345` and returns `no growth above area seen up to size 256`).
- **Disordered 1D gapped bosons contrast ($\delta = 2, m = 0.1, N = 512$, 30 seeds):** Anderson-localized (`c = 0.00223`) -> **`no growth above area seen up to size 128`**.

### 3.4 Family #4 — 1D & 2D Power-Law Long-Range Couplings $r^{-\alpha}$
All evaluations used fixed bases without in-sample $\gamma(\alpha)$ tuning (`growth_exponent_pre_registered = True`; anti-loophole rejection of `False` verified in receipt). Crucially, the pre-registered plan specified $\alpha \in \{1.2, 1.5, 2.0, 2.5, 3.0, 4.0\}$ for hopping fermions and gapped bosons; the gapped Kitaev model and $\alpha \in \{0.5, 0.8\}$ below are **exploratory additions**:
- **Exploratory Addition — 1D Gapped Long-Range Kitaev Pairing Fermions (`arXiv:1405.5440`, $\mu = 3.0, N = 4096$, `g(L) = ln L`, zero Fermi surface):** Resolves the known area-law crossover at $\alpha_c = 1.0$:
  - $\alpha = 0.5$ *(exploratory, not in pre-registered plan)*: **`growth seen up to size 128`** (`c = 0.17082`);
  - $\alpha = 0.8$ *(exploratory, not in pre-registered plan)*: **`growth seen up to size 128`** (`c = 0.12314`);
  - $\alpha \in \{1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0\}$: **`no growth above area seen up to size 128`** (`c` drops monotonically `0.06155 -> 0.00001`).
- **Table 4 Gapped Long-Range Harmonic Bosons ($m = 0.1, K(r) = -|r|^{-\alpha}$, $\alpha \in [1.2, 4.0]$):** Both 1D ($N = 1024$) and 2D ($N = 96^2$) return **`no growth above area seen up to size 128 / 24`** across all six $\alpha$ values.
- **Table 4 Gapless Power-Law Hopping Fermions ($t(r) = |r|^{-\alpha}$, half-filled):** In 1D ($N = 1024$), monotone $\varepsilon(k)$ reproduces the exact $|k| \le \pi/2$ Fermi sea (`c = 0.33852`, **`growth seen up to size 128`** for all $\alpha$). In 2D ($N = 96^2$), `growth seen up to size 24` clears at $\alpha \in \{1.2, 2.0, 2.5, 3.0, 4.0\}$ (`c = 0.527..0.549`; $\alpha = 1.5$ sits at `dBIC = 0.31 < 2.0` on finite $96^2$).

### 3.5 Families #5–#8 — Thermal, Global Quench, Excited Eigenstates & Motzkin/Fredkin
- **Family #5 (Thermal):** All 1D & 2D runs ($T \in \{0.5, 1.0\}$) and all 3D boson runs at $T \in \{0.5, 1.0, 2.0\}$ (both gapped $m = 1.0$ and exact infinite-volume massless $m = 0.0$) plus 3D fermions at $T \in \{1.0, 2.0\}$ return **`growth seen up to size L`**, with fitted volume-law slopes matching exact analytical thermodynamic entropy density $s_{\text{th}}(T)$ within `0.01%–1.0%` (e.g., 3D massless boson $T = 1.0$: `0.37588` vs. `0.37690`; 3D gapped boson $T = 1.0$: `0.30933` vs. `0.30939`). Low-$T$ 3D runs where $s_{\text{th}}(T)$ is still smaller than the surface/Fermi-surface term on $L \le 16$ (`T = 0.2` bosons/fermions and `T = 0.5` fermions) honestly return `"no growth above area seen up to size 16"`.
- **Family #6 (Global Quench):** 7 of 8 submodels clear **`growth seen up to size 64 / 16`** (`1D/2D boson` $m_0 = 4.0 \to m_1 = 0.5$ at both $t = L/(2 v_{\max})$ and $t = 2 L/v_{\max}$; `1D fermion` $\Delta_0 = 4.0 \to \Delta_1 = 0.2$ at both times; `2D fermion` at $t = 2 L/v_{\max}$, `c = 0.50235`). Only early-time `2D fermion` at $t = L/(2 v_{\max})$ on $L \le 16$ returns `"no growth above area seen up to size 16"` (`dBIC = -37.07`).
- **Family #7 (Excited Eigenstates):** Pre-registered checkerboard Fock states clear **`growth seen up to size 64`** (1D, $N = 512$) and **`size 16`** (2D, $N = 64^2$) at exact `c = ln 2 = 0.69315`. Random half-filled mode selections (`30` seeds `20270700..20270729`) **fail** A2 on the pre-registered finite volumes $N = 512$ ($f_{\max} = 1/8$) and $N = 64^2$ ($f_{\max} = 1/16$) due to Page/Vidmar purity turnover (`"no growth above area seen"`), and pass **`growth seen up to size 64 / 16`** only in an **exploratory** larger-bath follow-up at $N = 2048$ (`c = 0.67639`) and $N = 256^2$ (`c = 0.69092`).
- **Family #8 (Motzkin & Fredkin, `n = 16..2048`):** All 8/8 submodels (Motzkin $s = 1..4$ and Fredkin $s = 1..4$) clear **`growth seen up to size 2048`** (`0` failure reasons) using exact big-integer combinatorics verified against `r8_area_instrument`.

---

## 4. Precision Verification (`PrecisionGuardConfig` + 50-Digit `mpmath` Spot Checks)

Every FP64 matrix solve ran under `PrecisionGuardConfig` (`max_rel_err = 1e-8`, `boson_max_cond = 1e8`, `max_boundary_viol = 1e-10`), and all 8 families plus all 3 mandatory negative controls were independently cross-checked against 50-digit (80-digit for Rainbow QL) `mpmath`:

| Spot Check | Matrix / Size | Precision (`dps`) | `S_fp64` | `S_mpmath` | Relative Diff |
| :--- | :--- | :-: | :---: | :---: | :---: |
| `nc1_3d_massless_boson_L6` | 3D $6^3$ parity blocks | 50 | `4.809321242835` | `4.809321242835` | `2.087e-14` |
| `nc2_2d_gapped_boson_m1p0_L12` | 2D $12^2$ parity blocks | 50 | `1.196475490752` | `1.196475490752` | `2.672e-14` |
| `nc3_1d_gapped_fermion_m0p5_L32` | 1D $32 \times 32$ | 50 | `0.894746392512` | `0.894746392512` | `3.226e-15` |
| `family_1_3d_fermion_mu0_L6` | 3D $6^3$ parity blocks | 50 | `56.572104756614` | `56.572104756614` | `1.507e-15` |
| `family_2_1d_rainbow_h0p5_L32` | 1D $L=32$ $H_+$ vs 80-digit QL | 80 | `4.114389422021` | `4.114389422021` | `5.613e-15` |
| `family_3_random_xx_delta4_N64_L16` | 1D $N=64, L=16$ ($\delta=4$) | 50 | `0.238670581624` | `0.238670581624` | `1.009e-13` |
| `family_4_kitaev_alpha0p5_L24` | 1D $48 \times 48$ Majorana | 50 | `0.696184184089` | `0.696184184089` | `8.293e-15` |
| `family_5_3d_thermal_massless_boson_T1_L6` | 3D $6^3$ parity blocks ($T=1$) | 50 | `85.444820926966` | `85.444820926966` | `0.000e+00` |
| `family_6_1d_boson_quench_L16_even_block` | 1D $16 \times 16$ general $2n$ cov | 50 | `7.059473223368` | `7.059473223368` | `1.761e-15` |
| `family_7_1d_random_excited_complex_L24` | 1D $24 \times 24$ complex Hermitian | 50 | `16.516450973628` | `16.516450973628` | `0.000e+00` |
| `family_8_motzkin_s2_n2048` | Exact big-int counts ($n = 2048$) | 50 | `34.049944040065` | `34.049944040047` | `5.353e-13` |

- **Maximum relative difference across all 11 spot checks:** **`5.353e-13`**.
- **Table provenance & correction note:** This entire 11-row table is generated directly from `campaigns/receipts/r8_area_breakers_raw.json` (`mpmath_spot_checks`, SHA-256 `0e45de329c562ec1eb3068bfecd32b7e1941c9590a9db00e5472f3a1ec3adfcd`, unchanged since initial `AREA-2` commit `6406a0a`). In draft commits `6406a0a` and `f4d3ed8`, the table had been transcribed manually rather than generated from the JSON receipt, introducing five mismatched `S_fp64`/`S_mpmath` entries (`nc1_3d_massless_boson_L6`, `nc2_2d_gapped_boson_m1p0_L12`, `nc3_1d_gapped_fermion_m0p5_L32`, `family_1_3d_fermion_mu0_L6`, and `family_3_random_xx_delta4_N64_L16`) that did not appear in any committed receipt while all 11 `Relative Diff` entries and the other 6 rows matched the receipt. Regenerating the table programmatically from the receipt corrects all five rows.

---

## 5. A1 Prerequisite Reference Disclosure (Plan `2e83d25` §§3.2–3.3)

All AREA-2 runs build on the critic-hardened A1-verified instrument at plan commit `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11` (`A1 4/4 PASS`). For full transparency on A1 Check 3 (2D half-filled tight-binding fermions vs. Gioev–Klich `c_log = 2/3`), both the original Run-2 failure and final Run-4 pass are recorded verbatim:
- **A1 Run 2 (original range `L >= 24`, 2-term fit omitting $c_0/L$):** relative error **`3.039%`** (*missed* the `< 3%` mark);
- **A1 Run 4 (extended to `L <= 72`, 2-term fit on `L >= 32`):** relative error **`2.603%`** (PASS `< 3%`), alongside **`1.067%`** for the 3-term fit including the $c_0/L$ corner term.

---

## 6. References (Primary Sources Opened and Verified)

1. **G. Refael and J. E. Moore**, *"Entanglement entropy of random quantum critical points in one dimension"*, `arXiv:cond-mat/0406737`, *Phys. Rev. Lett.* **93**, 260602 (2004), DOI `10.1103/PhysRevLett.93.260602` — Family #3 random-singlet effective central charge $c_{\text{eff}} = \ln 2$.
2. **Dimitri Gioev and Israel Klich**, *"Entanglement entropy of fermions in any dimension and the Widom conjecture"*, `arXiv:quant-ph/0504151`, *Phys. Rev. Lett.* **96**, 100503 (2006) — Eq. (1) (Family #1 Fermi-surface prefactor) & Eq. (12) (Family #5 finite-temperature crossover).
3. **G. Vitagliano, A. Riera, and J. I. Latorre**, *"Violation of area-law scaling for the entanglement entropy in spin 1/2 chains"*, `arXiv:1003.1292`, *New J. Phys.* **12**, 113049 (2010), DOI `10.1088/1367-2630/12/11/113049` — Family #2 inhomogeneous ("rainbow") concentric-singlet chain.
4. **Davide Vodola, Luca Lepori, Elisa Ercolessi, Alexey V. Gorshkov, and Guido Pupillo**, *"Kitaev chains with long-range pairing"*, `arXiv:1405.5440`, *Phys. Rev. Lett.* **113**, 156402 (2014), DOI `10.1103/PhysRevLett.113.156402` — Family #4 exploratory 1D gapped long-range Kitaev pairing chain.
5. **Giovanni Ramírez, Javier Rodríguez-Laguna, and Germán Sierra**, *"From conformal to volume-law for the entanglement entropy in exponentially deformed critical spin 1/2 chains"*, `arXiv:1407.3456`, *J. Stat. Mech.* (2014) P10004, DOI `10.1088/1742-5468/2014/10/P10004` — Family #2 rainbow chain conformal-to-volume-law crossover.
6. **Ramis Movassagh and Peter W. Shor**, *"Power law violation of the area law in quantum spin chains"*, `arXiv:1408.1657`, *Proc. Natl. Acad. Sci. USA* **113**(47), 13278–13283 (2016) — Eq. (1) & Eqs. (9)–(14) (Family #8 colored Motzkin chain).
7. **PhysProof Formalization:** `PhysProof/Physics/Gravity/OneSurfaceFactor.lean` (`entropy_has_factor`, `ShareFadesAcross`, `HasSurfaceFactor`), `BoxEntropy.lean` (`IsBlockEntropy`, `SameInAllDirections`), `CellEntropyLimitedFrames.lean` (`IsCellEntropyUpTo`, `isCellEntropyUpTo_cellVolume`), and `CellEntropyBound.lean` (`IsCellEntropy`).
8. **Pre-Registered Plan & Instrument:** [`docs/research/2027-01-01_r8_area_plan.md`](2027-01-01_r8_area_plan.md) and [`campaigns/r8_area_instrument.py`](../../campaigns/r8_area_instrument.py) (frozen at commit `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11`).
