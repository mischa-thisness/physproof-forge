# GPU-7 Pre-Registered Pilot Plan — Magic States with Exact Rational Certificates (`n = 3, 4, 5` Qubits)

- **Lane:** `GPU-7` (`physproof-forge`, branch `gemini/r6-gpu-7`, base `origin/main` `37ec04f`)
- **Date Pre-Registered:** `2026-12-30` (committed and pushed strictly BEFORE any Colab GPU session launch)
- **Lane Ceiling:** `200.0 CU` upper limit (pilot cap `<= 9.0 CU`, strictly below the `10.0 CU` hard pilot cap)
- **Epistemic Status (`KERNEL_AUTHORITY == 0`):** A GPU solver never proves anything. On Colab FP64 (`H100 -> A100`), the worker solves high-dimensional linear programs numerically and proposes candidate sparse primal decompositions and dual witness operators. Every mathematical claim rests solely on an independent, zero-dependency Python standard-library exact-arithmetic checker (`int` / `fractions.Fraction` / exact quadratic field $\mathbb{Q}(\sqrt{d})$ over `Fraction`) in `campaigns/magic_polytope_cert.py` that recomputes each state's exact Pauli expectation vector from its exact amplitudes, verifies exact primal affine reconstruction ($A x = b$, $\sum_j x_j = 1$) from independently validated rank-$n$ commuting stabilizer generators, and exhaustively verifies exact dual feasibility ($|\mathrm{Tr}(W |s\rangle\langle s|)| \le 1$) across **all** $|\mathrm{stab}(n)|$ pure $n$-qubit stabilizer states (`1,080` at $n=3$, `36,720` at $n=4$, `2,423,520` at $n=5$). Any number without a verified dual-checked exact certificate is labelled **computed, not proved**.

## 1. Verified Literature Baseline & Exact Scope Beyond Heinrich & Gross (`arXiv:1807.10296`)

All cited figures below were read directly from the opened papers:
- **Heinrich & Gross (2019),** *Robustness of Magic and Symmetries of the Stabiliser Polytope*, `arXiv:1807.10296v3` (accepted in *Quantum* 2019-04-01).
- **Howard & Campbell (2017),** *Application of a resource theory for magic states to fault-tolerant quantum computing*, `arXiv:1609.07488v2` (*Phys. Rev. Lett.* 118, 090501).

### 1.1 Published Tables for `n = 1..5` Qubits

| $n$ | $|\mathrm{stab}(n)|$ (H&G Table 1, p. 14) | Ambient Pauli dim $4^n - 1$ | H&G $|V_n^H|$ / $|V_n^T|$ (Table 1) | H&G $\mathcal{R}(|H\rangle^{\otimes n})$ (Fig. 7, p. 15) | H&C exact $|H\rangle^{\otimes n}$ (Eqs. 45–49) | H&G $\mathcal{R}(|T\rangle^{\otimes n})$ (Fig. 8, p. 15) | H&C exact $|F\rangle^{\otimes n}$ (Eqs. 50–52) |
|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 6 | 3 | 2 / 2 | `1.41422` | $\sqrt{2}$ | `1.73206` | $\sqrt{3}$ |
| 2 | 60 | 15 | 4 / 4 | `1.74754` | $(1+3\sqrt{2})/3$ | `2.23206` | $(1+2\sqrt{3})/2$ |
| 3 | 1,080 | 63 | 8 / 6 | `2.21896` | $(1+4\sqrt{2})/3$ | `3.09808` | $(1+3\sqrt{3})/2$ |
| 4 | 36,720 | 255 | 13 / 12 | `2.86274` | $(3+8\sqrt{2})/5$ | `4.33100` | $(13+20\sqrt{3})/11$ |
| 5 | 2,423,520 | 1,023 | 32 / 22 | `3.68705` | $\approx 3.68705$ (*"without a neat symbolic expression"*, Eq. 49) | `6.04494` | not given symbolically |

*(Notation note: Heinrich & Gross Eq. 11 denote the Bloch vector $(1,1,1)/\sqrt{3}$ as $|T\rangle$ and $(1,1,0)/\sqrt{2}$ as $|H\rangle$; Howard & Campbell Eqs. 38–39 denote $(1,1,1)/\sqrt{3}$ as $|F\rangle$ and $(1,0,1)/\sqrt{2}$ as $|H\rangle$, which is Clifford-equivalent.)*

Additional multi-qubit numerical values in Howard & Campbell (`1609.07488v2`, not in Heinrich & Gross):
- 2-qubit $|CS\rangle$: $\mathcal{R}(|CS\rangle) = 2.2 = 11/5$ (Table III; already certified with exact strong duality in `PhysProof` and `campaigns/magic_polytope_cert.py`).
- 3-qubit $|CCZ\rangle$: $\mathcal{R}(|CCZ\rangle) = 2.55556$ (Table III; `campaigns/magic_polytope_cert.py` currently has only the dual lower bound $\ge 23/9$ without a primal decomposition).
- 3-qubit Hoggar fiducial state $|\mathrm{Hoggar}\rangle = (1+i, 0, -1, 1, -i, 1, 0, 0)^T/\sqrt{6}$: $\mathcal{R}(|\mathrm{Hoggar}\rangle) = 3.8$ (Eq. 53, p. 9).
- 3-qubit 3rd-level Clifford hierarchy classification (Table III, p. 10): 7 classes (`1.41421`, `1.74755`, `2.2`, `2.21895`, `2.55556`, `2.80061`, `3.12132`).
- 4-qubit Choi state $|J_{U_2}\rangle$ of optimal 2-qubit unitary (Eqs. 56–57, p. 9): $\mathcal{R}(|J_{U_2}\rangle) = 23/5$.

### 1.2 What Heinrich & Gross (`1807.10296`) Did NOT Provide — and What GPU-7 Claims

We strictly separate **calibration benchmarks** from **claims going beyond Heinrich & Gross's tables**:

1. **Calibration benchmarks (reproduction + certification upgrade only — never claimed as new RoM values):**
   - Reproducing `|H>^{\otimes 3}`, `|H>^{\otimes 4}`, `|H>^{\otimes 5}`, `|T>^{\otimes 3}`, `|T>^{\otimes 4}`, `|T>^{\otimes 5}` against H&G Figs. 7–8 and `|CCZ>`, `|Hoggar>`, `|J_{U_2}>` against H&C.
   - **Certification upgrade beyond H&G's floating-point 5-decimal tables:** H&G solved floating-point LPs on the $n$-dimensional symmetry-projected polytopes without publishing exact rational dual witnesses $W$ verified against all $|\mathrm{stab}(n)|$ states or exact algebraic primal decompositions. Because the dual feasible region $\{y \in \mathbb{R}^{4^n} : |A^T y|_\infty \le 1\}$ is defined strictly by integer inequalities $A_{k,j} \in \{-1, 0, +1\}$, **every extreme optimal dual witness $W = \sum_k y_k P_k$ is purely rational ($y \in \mathbb{Q}^{4^n}$)** even for irrational states $|H\rangle^{\otimes n}$ and $|T\rangle^{\otimes n}$, and every extreme optimal primal solution for $|H\rangle^{\otimes n}$ (resp. $|T\rangle^{\otimes n}$) lies in $\mathbb{Q}(\sqrt{2})$ (resp. $\mathbb{Q}(\sqrt{3})$). Certifying the exact $\mathbb{Q}(\sqrt{2})$ strong-duality expression $(a + b\sqrt{2})/c$ for $|H\rangle^{\otimes 5}$ (closing H&C Eq. 49's missing symbolic expression) and the exact $\mathbb{Q}(\sqrt{3})$ value for $|T\rangle^{\otimes 5}$ with pure rational dual witnesses checked over all `2,423,520` stabilizer states goes directly beyond H&G's 5-decimal floating-point tables.
2. **Genuinely new non-symmetric and entangled 3-, 4-, and 5-qubit magic states NOT in Heinrich & Gross (`1807.10296`):**
   Heinrich & Gross's symmetry groups $G_H = \langle SX \rangle^{\otimes n} \rtimes S_n$ and $G_T = \langle SH \rangle^{\otimes n} \rtimes S_n$ apply solely to identical tensor powers of single-qubit $|H\rangle$ and $|T\rangle$. GPU-7 computes and independently exact-certifies Robustness of Magic on full $4^n$-dimensional polytopes (`36,720` and `2,423,520` stabilizer states) for genuinely new rational and entangled states absent from H&G:
   - **4th- and 5th-level Clifford hierarchy multi-qubit magic states:** $|CCCZ\rangle = \mathrm{CCCZ}|+\rangle^{\otimes 4}$ ($n=4$, exact rational Pauli expectations, $D_x = 8$) and $|CCCCZ\rangle = \mathrm{CCCCZ}|+\rangle^{\otimes 5}$ ($n=5$, exact rational, $D_x = 16$).
   - **Exact rational multi-copy and cross-state submultiplicativity:** $|CS\rangle^{\otimes 2}$ ($n=4$, exact rational, $D_x = 4$, comparing against $(11/5)^2 = 121/25 = 4.84$) and $|CS\rangle \otimes |CCZ\rangle$ ($n=5$, exact rational, $D_x = 8$, comparing against $(11/5)(23/9) = 253/45 \approx 5.6222$).
   - **Multipartite entangled W and Dicke magic states (exact rational Pauli expectations):** $|W_3\rangle$ ($n=3$), $|W_4\rangle$ and $|D_4^2\rangle$ ($n=4$), $|W_5\rangle$ and $|D_5^2\rangle$ ($n=5$).
   - **Non-symmetric multi-gate Clifford-hierarchy circuit resource states (production suite after pilot GO):** $|CS_{12}CS_{23}CS_{34}CS_{41}\rangle$, $|CCZ_{123}CS_{34}\rangle$, $|H\rangle \otimes |CCZ\rangle$ ($n=4$); $|CCZ_{123}CCZ_{345}\rangle$, $|CS_{12}CS_{23}CS_{34}CS_{45}CS_{51}\rangle$, $|CCCZ_{1234}CS_{45}\rangle$ ($n=5$).

## 2. Exact Mathematical Formulation & Independent Checker Specification

For an $n$-qubit density operator $\rho$ with Pauli expectations $b_k = \mathrm{Tr}(P_k \rho)$ ($k = 0, \dots, 4^n - 1$, $P_0 = I^{\otimes n}$, $b_0 = 1$) and the full set $\mathrm{stab}(n) = \{s_1, \dots, s_N\}$ of pure $n$-qubit stabilizer projectors ($N = 2^n \prod_{j=1}^n (2^j + 1)$):

$$\text{Primal:}\quad \mathcal{R}(\rho) = \min_{x \in \mathbb{R}^N} \sum_{j=1}^N |x_j| \quad \text{s.t.} \quad \sum_{j=1}^N x_j \mathrm{Tr}(P_k s_j) = b_k \;\;\forall k \in \{0, \dots, 4^n - 1\},$$
$$\text{Dual:}\quad \mathcal{R}(\rho) = \max_{y \in \mathbb{R}^{4^n}} \left|\sum_{k=0}^{4^n - 1} y_k b_k\right| \quad \text{s.t.} \quad \left|\mathrm{Tr}(W s_j)\right| = \left|\sum_{k=0}^{4^n - 1} y_k \mathrm{Tr}(P_k s_j)\right| \le 1 \;\;\forall s_j \in \mathrm{stab}(n),$$
where $W = \sum_{k=0}^{4^n-1} y_k P_k$ is the Hermitian witness operator.

**Independent Zero-Dependency Exact Checker (`campaigns/magic_polytope_cert.py`):**
1. **State validity:** Recomputes exact $b_k = \langle \psi | P_k | \psi \rangle / \langle \psi | \psi \rangle$ directly from exact pure-state amplitudes in $\mathbb{Q}[i]$ or $\mathbb{Q}(\sqrt{d})[i]$ (guaranteeing $\rho \succeq 0$ and $\mathrm{Tr}(\rho) = 1$ with zero rounding).
2. **Primal upper bound ($\mathcal{R}(\rho) \le U$):** Accepts a sparse list of $(G_j, w_j)$ where $G_j$ gives $n$ signed Pauli generators and $w_j$ is an exact `Fraction` (or `QuadRat` in $\mathbb{Q}(\sqrt{d})$). Independently verifies every $G_j$ has $\mathbb{F}_2$-rank $n$, pairwise commuting symplectic inner products, and valid signs $\pm 1$; expands its $2^n$ stabilizer group elements; checks $\sum_j w_j = 1$ and $\sum_j w_j \mathrm{Tr}(P_k s_j) = b_k$ for every $k = 0, \dots, 4^n - 1$; computes exact $U = \sum_j |w_j|$.
3. **Dual lower bound ($\mathcal{R}(\rho) \ge L$):** Accepts exact integers $(Y_0, \dots, Y_{4^n-1})$ and positive integer denominator $D_y$ defining $y_k = Y_k / D_y \in \mathbb{Q}$. Independently enumerates **every** maximal isotropic (Lagrangian) subspace of $\mathbb{F}_2^{2n}$ via the canonical Dehaene–De Moor RREF $(U, S)$ bijection ($\sum_{k=0}^n \binom{n}{k}_2 2^{k(k+1)/2} = \prod_{j=1}^n (2^j + 1)$ subspaces: `135` at $n=3$, `2,295` at $n=4$, `75,735` at $n=5$) and runs an exact arbitrary-precision Python `int` $2^n$-point Walsh–Hadamard transform on each subspace to compute $\max_{s \in \mathrm{stab}(n)} |\sum_{g \in S(s)} \mathrm{sgn}(g) Y_{P_g}|$ across all `1,080` / `36,720` / `2,423,520` stabilizer states with zero symmetry assumptions. Checks $\max \le D_y$ and evaluates exact $L = |\sum_k Y_k b_k| / D_y$.
4. **Strong duality / interval certification:** Verifies $L \le U$ and computes exact `gap = U - L` (`exact_strong_duality = (gap == 0)`).

## 3. GPU FP64 Column-Generation + Exact Rational Polishing Algorithm

- **Why GPU FP64 (`H100 -> A100`) is required:** For non-symmetric 4- and 5-qubit states without $G_H$/$G_T$ symmetry, every pricing step evaluates $|\mathrm{Tr}(W |s\rangle\langle s|)|$ across all `36,720` ($n=4$) or `2,423,520` ($n=5$) stabilizer states. On H100/A100 in strict IEEE-754 `float64` (`torch.float64`, `allow_tf32=False`), the `75,735 x 32` Pauli-index/sign table occupies `< 30 MB` VRAM and prices all `2,423,520` 5-qubit stabilizer states in a single batched 5-stage Walsh–Hadamard butterfly in `< 5 ms`.
- **Pipeline per state:**
  1. **FP64 column generation:** Iteratively price all $|\mathrm{stab}(n)|$ states on GPU in `float64`, append the most violated stabilizer columns ($|\mathrm{Tr}(W s_j)| > 1 + 10^{-11}$) to the restricted master LP, and solve the restricted $4^n \times m$ LP via high-precision simplex/IPM (`scipy.optimize.linprog(..., method="highs")`) until dual violation $< 10^{-11}$.
  2. **Exact rational polishing (off-GPU exact arithmetic):** Extract the optimal active basis $B^*$ and tight dual facet rows, solve the exact sparse integer/rational basis systems (exact `Fraction` / modular CRT rational reconstruction / `QuadRat` basis solve for $\mathbb{Q}(\sqrt{d})$ targets), and verify feasibility against all $|\mathrm{stab}(n)|$ states. If any off-basis vertex violates $|A_{:,j}^T y| \le 1$, add the violated vertex as an exact cutting plane and repeat; if stopping with nonzero gap, scale $y$ by exact $\max_s |\mathrm{Tr}(W s)|$ so dual feasibility is always strictly exact.
  3. **Independent checker gate:** Every saved certificate JSON must pass `campaigns/magic_polytope_cert.py::verify_exact_magic_certificate` fail-closed before being counted as certified.

## 4. Hardware, Account Priority, Queue Integration & Pilot Cap

- **Queue & rental:** Strictly via `campaigns/r6_gpu_queue.py::R6GpuQueue` (`PaidSession`-only rental, in-VM watchdog, single zero-PII telemetry stream labelled `U1`/`U2`/`U3`, `live_room="lab"`). **No Colab GPU is rented until `GPU-0 V3 CLEARED` is confirmed.**
- **Account priority:** `U1` first (`U1 >= 3,500 CU`, `U2 >= 1,000 CU`, `U3 >= 1,000 CU`, combined `>= 5,500 CU` reserves strictly untouched).
- **Precision & GPU lock:** `precision = "fp64"` — strictly `H100 -> A100` ONLY (`G4`, `L4`, `T4`, `TPU` forbidden).
- **Pilot CU ceiling:** `max_pilot_cu = 9.0 CU` (strictly below the `10.0 CU` hard pilot ceiling; expected actual burn `~1.0–3.5 CU` over `5–15 min`).
- **Full lane ceiling (ONLY after pilot `GO`):** `<= 200.0 CU` upper bound (projected production spend `~15–45 CU`).

## 5. Pre-Registered Pilot Suite (7 States) & Quantitative GO / STOP Threshold

### 5.1 Fixed Pilot Benchmark & Frontier Suite (`n = 3, 4, 5`)

| # | `state_id` | $n$ | $|\mathrm{stab}(n)|$ | Field | Role | Reference Value |
|---:|---|---:|---:|---|---|---|
| 1 | `3q_ccz` | 3 | 1,080 | $\mathbb{Q}$ | Calibration + primal upgrade (`magic_polytope_cert.py` lacks primal) | H&C Table III: `2.55556` (`23/9`) |
| 2 | `3q_hoggar` | 3 | 1,080 | $\mathbb{Q}$ | Calibration + exact strong-duality upgrade | H&C Eq. 53: `3.8` (`19/5`) |
| 3 | `4q_h_tensor4` | 4 | 36,720 | $\mathbb{Q}(\sqrt{2})$ | H&G `n=4` calibration + full-polytope exact cert | H&G Fig. 7: `2.86274`; H&C Eq. 48: $(3+8\sqrt{2})/5$ |
| 4 | `4q_cccz` | 4 | 36,720 | $\mathbb{Q}$ | **NEW beyond H&G (`1807.10296`)**: 4th-level Clifford hierarchy $|CCCZ\rangle$ | Not in H&G or H&C Table III |
| 5 | `4q_cs_tensor2` | 4 | 36,720 | $\mathbb{Q}$ | **NEW beyond H&G (`1807.10296`)**: $|CS\rangle^{\otimes 2}$ submultiplicativity | $\le (11/5)^2 = 121/25 = 4.84$ |
| 6 | `5q_h_tensor5` | 5 | 2,423,520 | $\mathbb{Q}(\sqrt{2})$ | H&G `n=5` calibration + exact $\mathbb{Q}(\sqrt{2})$ upgrade (H&C Eq. 49) | H&G Fig. 7: `3.68705` |
| 7 | `5q_ccccz` | 5 | 2,423,520 | $\mathbb{Q}$ | **NEW beyond H&G (`1807.10296`)**: 5th-level Clifford hierarchy $|CCCCZ\rangle$ | Not in H&G or H&C |

### 5.2 Exact Quantitative `PilotRegistration` Contract (`campaigns/r6_gpu_queue.py`)

- **`lane`:** `"gpu-7"`
- **`max_pilot_cu`:** `9.0`
- **`question`:** Can FP64 GPU column generation (`H100 -> A100`) followed by exact rational / $\mathbb{Q}(\sqrt{2})$ polishing produce exact primal + dual Robustness-of-Magic certificates across 3-, 4-, and 5-qubit stabilizer polytopes (`1,080` to `2,423,520` vertices) that pass our independent zero-dependency exact checker with duality gap $\le 10^{-6}$ (target `0`), reproduce Heinrich & Gross (`1807.10296`) and Howard & Campbell (`1609.07488`) on all 4 calibration states, and certify 3 genuinely new 4- and 5-qubit magic states within `<= 9.0 CU`?
- **`metric_name`:** `"pilot_certified_states_passed"` (exact integer count in `0..7` of pilot states passing independent exact primal+dual verification over all $|\mathrm{stab}(n)|$ states with `gap <= 1e-6`, exact state-amplitude recomputation, and published-table parity within `1e-4` on all 4 calibration states).
- **`comparison_op`:** `">="`
- **`threshold`:** `7.0` (ALL `7/7` pre-registered pilot states MUST pass!)

### 5.3 GO Criterion

The pilot passes (**GO** for the full `n = 3..5` production campaign up to the `200.0 CU` lane ceiling) **if and only if ALL FIVE conditions hold**:
1. **`pilot_certified_states_passed >= 7`:** Every one of the 7 pre-registered pilot states passes `verify_exact_magic_certificate` independently with zero primal reconstruction error, exact dual feasibility $\max_{s \in \mathrm{stab}(n)} |\mathrm{Tr}(W s)| \le 1$ across all `1,080` / `36,720` / `2,423,520` stabilizer states, and exact duality gap $U - L \le 10^{-6}$ (with `exact_zero_gap_count` reported transparently).
2. **Calibration parity (`4/4`):** `3q_ccz` (`23/9`), `3q_hoggar` (`19/5`), `4q_h_tensor4` (`(3+8\sqrt{2})/5 \approx 2.86274`), and `5q_h_tensor5` (`3.68705`) agree with Heinrich & Gross (`1807.10296`) and Howard & Campbell (`1609.07488`) within `1e-4` (exact equality when `gap == 0`).
3. **New 4- and 5-qubit certification (`3/3`):** `4q_cccz`, `4q_cs_tensor2`, and `5q_ccccz` produce exact dual-checked rational certificates independently verified by the pure-stdlib checker.
4. **Throughput & budget projection:** Wall-clock time per 5-qubit state projects the full `12`-state 4- and 5-qubit production suite at `<= 160.0 CU` (`<= 80%` of GPU-7's `200.0 CU` ceiling).
5. **Hardware & hygiene compliance:** Allocated GPU in `{"h100", "a100"}`, strict FP64 (`allow_tf32=False`), zero NaNs/Infs, total pilot spend `<= 9.0 CU`, and confirmed `PaidSession` teardown with `0` leaked machines.

### 5.4 STOP Criterion

**STOP** immediately and do NOT launch the production campaign if ANY of the following occurs:
- `pilot_certified_states_passed < 7` (any state fails independent exact primal/dual verification, exceeds `gap > 1e-6`, or disagrees with Heinrich & Gross / Howard & Campbell by `> 1e-4`);
- Either 5-qubit state (`5q_h_tensor5` or `5q_ccccz`) fails to converge or fails exact rational/$\mathbb{Q}(\sqrt{2})$ dual feasibility within the `<= 9.0 CU` pilot budget;
- Projected cost of the full production suite exceeds `160.0 CU` without a verified algorithmic improvement;
- Any FP64 lock breach, non-finite value (`NaN`/`Inf`), or unconfirmed session teardown.
