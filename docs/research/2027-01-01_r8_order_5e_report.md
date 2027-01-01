# Round 8 `ORDER-5e`: Testing the 2D Flat Causal Diamond From 4-Event Posets Alone

- **Lane:** `ORDER-5e` (`PhysProof` Round 8, `physproof-forge` worktree branch `gemini/r8-order-5e`)
- **Date:** `2027-01-01`
- **Epistemic Status:** Analytic proof blueprint + exact rational and numerical verification (`epistemic_label: "computed_not_proved"`, `kernel_authority: 0` until formalized and checked in the Lean 4 kernel)
- **Artifacts:**
  - Search & exact SOS verifier: `campaigns/r8_order_5e_search.py`
  - Pure-stdlib unit tests: `tests/test_r8_order_5e_search.py`
  - Raw GPU-backed receipt (`sha256: 2c24de07250ff0296bcb4653a30e999dd5443c0679f220d361b97deacf9d3ae6`): `campaigns/receipts/r8_order_5e_raw.json`

---

## 1. Executive Verdict (`POSITIVE`)

**Question (`ORDER-5e`):** Let $\mu$ be an arbitrary 2D copula on $[0,1]^2$ (a Borel probability measure with $\mathrm{Unif}[0,1]$ marginals, so ties have probability $0$), and let $p(\mu) \in \mathbb{R}^{16}$ be the vector of probabilities of the $K = 16$ unlabelled 4-event 2D partial-order isomorphism classes obtained from 4 i.i.d. draws $V_1, V_2, V_3, V_4 \sim \mu$ under the light-cone order $V_i \prec V_j \iff X_i < X_j \text{ and } Y_i < Y_j$ (**the causal order alone, without knowing left from right**). Does there exist a weight vector $w \in \mathbb{R}^{16}$ such that $T_w(\mu) := w \cdot p(\mu)$ attains a **strict global minimum** at the flat 2D diamond $\mu = \mathrm{Unif}([0,1]^2)$ across **all** 2D copulas $\mu$?

**Answer: YES.** Moreover, the winning functional does not even require distinguishing past from future — it depends **solely on the undirected comparability graph** of the 4 events:

Let $Z(V_i, V_j) \in \{+1, -1\}$ be $+1$ if $V_i$ and $V_j$ are causally comparable ($V_i \prec V_j$ or $V_j \prec V_i$) and $-1$ if they are incomparable (spacelike). Define the **4-cycle comparability trace** (equivalently, the **interleaved-pairing concordance**):
$$T(\mu) \;:=\; \mathbb{E}_{\mu^{\otimes 4}}\!\Big[\, Z(V_1, V_2)\, Z(V_2, V_3)\, Z(V_3, V_4)\, Z(V_4, V_1) \,\Big] - \frac{1}{9} \;=\; \frac{4}{9}\,\big(w^* \cdot p(\mu)\big),$$
where the exact integer weight vector $w^* \in \{-1, +2\}^{16}$ assigns:
- **`w*_c = +2`** to the **7** poset classes (8 of the 24 permutations in $S_4$) whose undirected comparability graph has all 4 vertex degrees of the **same parity** ($E_4$, $2K_2$, $K_{1,3}$ [two orientations], $C_4$, $K_3 + K_1$, $K_4$), and
- **`w*_c = -1`** to the remaining **9** poset classes (16 of the 24 permutations in $S_4$).

Equivalently, let $G(x,y) := F_\mu(x,y) - x y$ be the CDF discrepancy from the flat diamond and let $\Phi(x,y)$ be its doubly-centered periodic projection:
$$\Phi(x, y) \;:=\; G(x, y) - \int_0^1 G(x, v)\,dv - \int_0^1 G(u, y)\,du + \iint_{[0,1]^2} G(u, v)\,du\,dv.$$
Then for **every** 2D copula $\mu$ (smooth, checkerboard, or singular), $T(\mu)$ satisfies the **exact elementary sum-of-squares identity**:
$$\begin{aligned}
T(\mu) &= 128 \iint_{[0,1]^2} \Phi(x,y)^2\,dx\,dy \;+\; 64 \iint_{[0,1]^2} \Phi(x,y)^2\,d\mu(x,y) \\
       &\quad + 32 \left(\iint_{[0,1]^2} \Phi(x,y)\,d\mu(x,y)\right)^2 \;+\; 32 \iint\!\!\iint_{[0,1]^4} \Phi(x_1, y_2)\,\Phi(x_2, y_1)\,d\mu(x_1,y_1)\,d\mu(x_2,y_2) \\[6pt]
       &= 96 \iint_{[0,1]^2} \Phi(x,y)^2\,dx\,dy \;+\; 64 \iint_{[0,1]^2} \Phi(x,y)^2\,d\mu(x,y) \\
       &\quad + 32 \left(\iint_{[0,1]^2} \Phi(x,y)\,d\mu(x,y)\right)^2 \;+\; 16 \iint\!\!\iint_{[0,1]^4} \Big(\Phi(x_1, y_2) + \Phi(x_2, y_1)\Big)^2 d\mu(x_1,y_1)\,d\mu(x_2,y_2) \\[6pt]
       &\ge 96 \iint_{[0,1]^2} \Phi(x,y)^2\,dx\,dy \;\ge\; 0,
\end{aligned}$$
with equality **$T(\mu) = 0$ if and only if $\mu = \mathrm{Unif}([0,1]^2)$**.

- **Also note (Primary Literature Reconciliation):** Our independently derived winning set $S_{8b} = \{1234, 1432, 2143, 2341, 3214, 3412, 4123, 4321\}$ matches verbatim **Theorem 7** (`thm:set8b`) of Chan, Král', Noel, Pehova, Sharifzadeh, and Volec (`arXiv:1909.11027`, 2019), which proves $\sum_{\pi \in S_{8b}} d(\pi, \mu) \ge 1/3$ (equality iff $\mu$ uniform) via a $3\times 3$ flag-algebra positive matrix over 6-event patterns (720 patterns) plus support Lemmas 3–5 (`lm:supp`, `lm:A1`, `lm:A2`). Moreover, among all 10 $\Sigma$-forcing 4-permutation sets classified in their Theorem 2 (`thm:main`), $S_{8b}$ and its complement are the **unique** ones measurable from the 4-event partial order alone! Our 5-lemma elementary real-space Bernoulli sum-of-squares proof (Section 3) gives a **zero-flag-algebra, zero-720-pattern, quantitative $L^2$ proof** of `arXiv:1909.11027` Theorem 7 — AND immediately yields **Theorem 3.1** of Crudele, Dukes, and Noel (`arXiv:2303.04776`, *Discrete Analysis* 2024:8) as a 1-line corollary via the exact identity $\rho^* - \frac{11}{24} = \frac{1}{4}(P(S_{8b}) - \frac{1}{3}) + \frac{3}{8}\,\tau(\mu)^2$!

The proof is completely elementary (Section 3): it uses **no Fourier series** and **no 6-event flag-algebra SDP**, only 1D Bernoulli polynomials $B_1, B_2$, Fubini's theorem on bounded measurable functions on $[0,1]^2$, completing the square, and continuity of copula CDFs. It is directly ready for formalization in Lean 4 (`PhysProof`) on top of `FourEventDiamondTest.lean`.

---

## 2. The 16 Poset Classes, Why Separated-Pairing Concordance Fails, and Why 4-Cycle Concordance Succeeds

Sorting 4 i.i.d. points by $X_{(0)} < X_{(1)} < X_{(2)} < X_{(3)}$ induces a permutation $\pi \in S_4$ of their $Y$-ranks. Left-right swap $(x,y) \mapsto (y,x)$ maps $\pi \mapsto \pi^{-1}$ and leaves the unlabelled 2D poset invariant; the 24 permutations collapse to exactly **$K = 16$** unlabelled 4-event 2D posets (all 16 four-element posets have Dushnik–Miller dimension $\le 2$). Time reversal $(x,y) \mapsto (1-x, 1-y)$ fixes 8 classes and swaps 4 pairs, reducing time-reversal-symmetric weights to 12 degrees of freedom.

| Class `c` | Patterns in $S_4$ | Size | Edges | Comp. Degrees | Parity-Uniform | `rev(c)` | `w*_c` | $\operatorname{Tr}(T_Z^4)$ val | Sep.-Pairing (BD-style) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| `0` | `4321` | 1 | 0 | `[0,0,0,0]` | Yes | `0` | `+2` | `1` | `[+2]` |
| `1` | `3421 4231 4312` | 3 | 1 | `[0,0,1,1]` | No | `1` | `-1` | `-1/3` | **`[+2, -1, +2]` (SPLITS!)** |
| `2` | `3412` | 1 | 2 | `[1,1,1,1]` | Yes | `2` | `+2` | `1` | `[+2]` |
| `3` | `3241 4213` | 2 | 2 | `[0,1,1,2]` | No | `5` | `-1` | `-1/3` | `[-1, -1]` |
| `4` | `3214` | 1 | 3 | `[1,1,1,3]` | Yes | `11` | `+2` | `1` | `[-1]` |
| `5` | `2431 4132` | 2 | 2 | `[0,1,1,2]` | No | `3` | `-1` | `-1/3` | `[-1, -1]` |
| `6` | `2413 3142` | 2 | 3 | `[1,1,2,2]` | No | `6` | `-1` | `-1/3` | `[-1, -1]` |
| `7` | `2143` | 1 | 4 | `[2,2,2,2]` | Yes | `7` | `+2` | `1` | `[+2]` |
| `8` | `2341 4123` | 2 | 3 | `[0,2,2,2]` | Yes | `8` | `+2` | `1` | `[-1, -1]` |
| `9` | `2314 3124` | 2 | 4 | `[1,2,2,3]` | No | `12` | `-1` | `-1/3` | `[-1, -1]` |
| `10` | `2134` | 1 | 5 | `[2,2,3,3]` | No | `14` | `-1` | `-1/3` | `[+2]` |
| `11` | `1432` | 1 | 3 | `[1,1,1,3]` | Yes | `4` | `+2` | `1` | `[-1]` |
| `12` | `1342 1423` | 2 | 4 | `[1,2,2,3]` | No | `9` | `-1` | `-1/3` | `[-1, -1]` |
| `13` | `1324` | 1 | 5 | `[2,2,3,3]` | No | `13` | `-1` | `-1/3` | `[-1]` |
| `14` | `1243` | 1 | 5 | `[2,2,3,3]` | No | `10` | `-1` | `-1/3` | `[+2]` |
| `15` | `1234` | 1 | 6 | `[3,3,3,3]` | Yes | `15` | `+2` | `1` | `[+2]` |

**Key structural contrast:**
- For 4 distinct reals $x_{(1)} < x_{(2)} < x_{(3)} < x_{(4)}$, there are 3 pairings into two pairs: **separated** $P_1 = \{\{1,2\},\{3,4\}\}$, **interleaved** $P_2 = \{\{1,3\},\{2,4\}\}$, and **nested** $P_3 = \{\{1,4\},\{2,3\}\}$.
- **Separated-pairing concordance** ($P(P_1^X = P_1^Y) - 1/3$) is **NOT** order-only: in class `c = 1` (one comparable pair + two isolated points), `3421` and `4312` are separated-concordant (`+2`) whereas `4231` is discordant (`-1`).
- **Interleaved-pairing concordance** ($P(P_2^X = P_2^Y) - 1/3$) **IS** order-only! For any 4-cycle $C$ on $\{1,2,3,4\}$, $\prod_{(i,j)\in C} \operatorname{sign}(x_i - x_j) = -1$ if the missing diagonal pairing of $C$ is $P_2^X$, and $+1$ for the other two 4-cycles. Averaging $\prod_{(i,j)\in C} Z(V_i, V_j)$ over the 3 cycles gives $+1$ when $P_2^X = P_2^Y$ and $-1/3$ otherwise, so
  $$T(\mu) = \mathbb{E}\!\big[Z_{12} Z_{23} Z_{34} Z_{41}\big] - \frac{1}{9} = \frac{4}{3}\!\left(P(P_2^X = P_2^Y) - \frac{1}{3}\right) = \frac{4}{9}\, w^* \cdot p(\mu).$$
- Moreover, $P_2^X$ is invariant under circular shifts $x \mapsto (x + \alpha) \bmod 1$, so $T(\mu)$ is **torus-shift-invariant** on $(\mathbb{R}/\mathbb{Z})^2$. That symmetry eliminates the boundary terms that forced `I2` (which requires knowing left from right) in `four_event_check.py` Check 1.

### 2.1 Primary Literature Reconciliation & Unification

1. **Chan, Král', Noel, Pehova, Sharifzadeh, & Volec (`arXiv:1909.11027`, 2019), *"Characterization of quasirandom permutations by a pattern sum"*:**
   - **Theorem 2 (`thm:main`):** Completely classifies all 10 $\Sigma$-forcing sets of 4-permutations (5 sets and their complements):
     - $S_{8a} = \{1234, 1243, 2134, 2143, 3412, 3421, 4312, 4321\}$ (**Theorem 6 / `thm:set8a`**): Bergsma–Dassios separated-pairing concordance — **not** order-only (splits class `1 = {3421, 4231, 4312}`).
     - **$S_{8b} = \{1234, 1432, 2143, 2341, 3214, 3412, 4123, 4321\}$ (Theorem 7 / `thm:set8b`):** Exact union of our **7** parity-uniform 4-event poset classes (`c ∈ {0, 2, 4, 7, 8, 11, 15}`) — **order-only** (and undirected comparability-graph-only)!
     - $S_{8c}$ (`thm:set8c`, `{1324, 1342, 2413, 2431, 3124, 3142, 4213, 4231}`), its rotation, and $S_{12} = S_{8a} \cup S_{8b}$ (`thm:set12`): all split class `1` (and $S_{8c}$ also splits classes `3, 5, 9, 12`) — **not** order-only.
   - Hence **$S_{8b}$ and its complement are the unique order-only $\Sigma$-forcing sets of 4-permutations**.
   - Chan et al. prove Theorem 7 via a $3\times 3$ positive matrix over 6-event permutations (720 patterns) plus support Lemmas 3–5 (`lm:supp`, `lm:A1`, `lm:A2`). Our Section 3 gives a strictly shorter, elementary real-space SOS proof with quantitative bound $P(S_{8b}) - \frac{1}{3} = \frac{3}{4} T(\mu) \ge 72 \iint \Phi^2\,dx\,dy \ge 0$.
2. **Crudele, Dukes, & Noel (`arXiv:2303.04776`, *Discrete Analysis* 2024:8, 26 pp.), *"Six Permutation Patterns Force Quasirandomness"*:**
   - **Theorem 3.1:** $d(\rho^*, \mu) \ge \frac{11}{24}$ with equality iff $\mu$ is uniform, where $\rho^* = 123 + 321 + 2143 + 3412 + \frac{1}{2}(2413 + 3142)$.
   - Checking all 24 permutations in $S_4$ verifies that $\rho^*$ is also **100% order-only** (`M_AA = 0` identically) and satisfies the exact algebraic identity:
     $$d(\rho^*, \mu) - \frac{11}{24} \;=\; \frac{1}{4}\!\left(P(S_{8b}) - \frac{1}{3}\right) + \frac{3}{8}\,\tau(\mu)^2 \;=\; \frac{3}{16}\,T(\mu) + \frac{3}{8}\,\tau(\mu)^2.$$
   - Thus Theorem 3.1 is a 1-line corollary of our Section 3 SOS identity plus $\tau(\mu)^2 \ge 0$.
3. **Bergsma & Dassios (`arXiv:1007.4259`, *Bernoulli* 20(2):1006–1028, 2014, DOI `10.3150/13-BEJ514`) and Bergsma & Dassios (`arXiv:2609.06529`, 2026):**
   - `arXiv:1007.4259` introduces $\tau^*$ via separated-pairing concordance ($S_{8a}$).
   - `arXiv:2609.06529` establishes the tie-symmetrised decomposition $\tau^*(X,Y) = 12\widetilde{D} + 24\widetilde{R}$ (reducing for atomless margins to $12 D + 24 R = 12 (I_1 + 2 I_3 - 2 I_2 - 1/9)$, matching `FourEventDiamondTest.lean` and `four_event_check.py` Check 1) and notes that the combination $D + 2 R$ already appears in Yanagimoto (1970, proof of Prop. 9, p. 62).

---

## 3. Complete Elementary Real-Space Proof (5 Lemmas — Ready for Lean 4)

Define the periodic 1D Bernoulli kernels on $\mathbb{R}$:
$$B_1(\{t\}) \;:=\; (t - \lfloor t \rfloor) - \frac{1}{2}, \qquad B_2(s) \;:=\; s^2 - s + \frac{1}{6}.$$
Note that $B_1(\{t\})$ is bounded ($|B_1| \le \frac{1}{2}$), odd off integers ($B_1(\{-t\}) = -B_1(\{t\})$ for $t \notin \mathbb{Z}$), and satisfies $\int_0^1 B_1(\{t\})\,dt = \int_0^1 B_2(t)\,dt = 0$.

### Lemma 1 (Four Elementary 1D Identities)
1. **(1a)** For all $t \in [0, 1]$: $(1 - 2 t)^2 = \frac{1}{3} + 4 B_2(t)$.
   *Proof:* Expand $(1 - 2t)^2 = 1 - 4t + 4t^2 = \frac{1}{3} + 4(t^2 - t + \frac{1}{6})$. $\square$
2. **(1b)** For all $x_1 \neq x_2 \in [0, 1)$: $(1 - 2|x_1 - x_2|)\,\operatorname{sign}(x_2 - x_1) = 2\,B_1(\{x_1 - x_2\})$.
   *Proof:* If $x_2 > x_1$, LHS $= 1 - 2(x_2 - x_1) = 2((1 + x_1 - x_2) - \frac{1}{2}) = 2 B_1(\{x_1 - x_2\})$. If $x_2 < x_1$, LHS $= -(1 - 2(x_1 - x_2)) = 2((x_1 - x_2) - \frac{1}{2}) = 2 B_1(\{x_1 - x_2\})$. $\square$
3. **(1c)** For all $x_1, x_2 \in [0, 1)$: $\int_0^1 B_1(\{x_1 - u\})\,B_1(\{x_2 - u\})\,du = \frac{1}{2}\,B_2(|x_1 - x_2|)$.
   *Proof:* By 1-periodicity, shift $u \mapsto u + x_1$ and set $d = |x_2 - x_1| \in [0, 1)$. Splitting $[0, 1] = [0, d] \cup [d, 1]$ evaluates directly to $\frac{1}{2}(d^2 - d + \frac{1}{6}) = \frac{1}{2} B_2(d)$. $\square$
4. **(1d)** For any three distinct $a, b, c \in [0, 1)$:
   $$B_1(\{a-b\})B_1(\{b-c\}) + B_1(\{b-c\})B_1(\{c-a\}) + B_1(\{c-a\})B_1(\{a-b\}) \;=\; -\frac{1}{2}\Big(B_2(|a-b|) + B_2(|b-c|) + B_2(|c-a|)\Big).$$
   *Proof:* Let $u = \{a-b\}, v = \{b-c\}, w = \{c-a\} \in (0, 1)$. Since $u + v + w \in \mathbb{Z} \cap (0, 3) = \{1, 2\}$, we have $B_1(u) + B_1(v) + B_1(w) = (u+v+w) - \frac{3}{2} \in \{-\frac{1}{2}, +\frac{1}{2}\}$, hence $(B_1(u) + B_1(v) + B_1(w))^2 = \frac{1}{4}$. Expanding the square and substituting $B_1(s)^2 = (s - \frac{1}{2})^2 = B_2(s) + \frac{1}{12}$ cancels the $\frac{1}{4}$ identically (and $B_2(\{s\}) = B_2(|s|)$ since $B_2(1-t) = B_2(t)$). $\square$

### Lemma 2 (Doubly-Centered Discrepancy = Bernoulli Convolution)
For every 2D copula $\mu$ with CDF $F(x,y) = \mu([0,x]\times[0,y])$ and $G(x,y) = F(x,y) - xy$,
$$\Phi(x, y) \;:=\; \iint_{[0,1]^2} B_1(\{x - u\})\,B_1(\{y - v\})\,d\mu(u, v) \;=\; G(x, y) - \int_0^1 G(x, w)\,dw - \int_0^1 G(w, y)\,dw + \iint_{[0,1]^2} G(w_1, w_2)\,dw_1\,dw_2.$$
*Proof:* For $x, u \in [0, 1)$, $B_1(\{x - u\}) = (x - \mathbf{1}_{u \le x}) + (\frac{1}{2} - u)$ (check $u \le x$ and $u > x$). Multiplying the $x$- and $y$-factors yields four terms whose integrals against $d\mu(u,v)$ — using uniform marginals and $1 - v = \int_0^1 \mathbf{1}_{v \le w}\,dw$ via Fubini — are respectively $G(x, y)$, $-\int_0^1 G(x, w)\,dw$, $-\int_0^1 G(w, y)\,dw$, and $+\iint G(w_1, w_2)\,dw_1\,dw_2$. Moreover $\int_0^1 \Phi(x, y)\,dx = \int_0^1 \Phi(x, y)\,dy = 0$ everywhere. $\square$

*(Bonus corollary checked exactly in rational arithmetic: integrating $\Phi$ against $d\mu$ gives $\iint \Phi\,d\mu = \frac{1}{12}(3\tau(\mu) - 2\rho_S(\mu))$, where $\tau$ is Kendall's tau and $\rho_S$ is Spearman's rho.)*

### Lemma 3 (Exact Decomposition of $(T_Z^2)(u, w)$)
Let $(T_Z^2)(u, w) := \iint Z(u, v)\,Z(v, w)\,d\mu(v)$ for $u = (x_1, y_1)$ and $w = (x_2, y_2)$ with $x_1 \neq x_2$ and $y_1 \neq y_2$. Then
$$(T_Z^2)(u, w) \;=\; A(u, w) + B(u, w),$$
where:
$$A(u, w) := (1 - 2|x_1 - x_2|)(1 - 2|y_1 - y_2|), \qquad B(u, w) := 4\,\operatorname{sign}(x_2 - x_1)\operatorname{sign}(y_2 - y_1)\Big[\Phi(x_1, y_1) + \Phi(x_2, y_2) - \Phi(x_1, y_2) - \Phi(x_2, y_1)\Big].$$
*Proof:* $\operatorname{sign}(x_1 - x)\operatorname{sign}(x - x_2) = 2\,\mathbf{1}_{x \in I(x_1, x_2)} - 1$ (a.e.), where $I(x_1, x_2)$ is the open interval between $x_1$ and $x_2$. Multiplying with the $y$-factor and integrating against $d\mu(x,y)$ (using uniform marginals $\mu(I_x \times [0,1]) = |x_1 - x_2|$ and $\mu([0,1] \times I_y) = |y_1 - y_2|$) gives $(T_Z^2)(u, w) = 4\,\mu(I_x \times I_y) - 2|x_1 - x_2| - 2|y_1 - y_2| + 1 = A(u, w) + 4\,\Delta_\mu(I_x \times I_y)$, where $\Delta_\mu(I_x \times I_y) = \operatorname{sign}(x_2-x_1)\operatorname{sign}(y_2-y_1)[G(x_1,y_1)+G(x_2,y_2)-G(x_1,y_2)-G(x_2,y_1)]$. Replacing $G$ by $\Phi$ cancels the additive 1D centering terms identically. $\square$

### Lemma 4 (Evaluation of the Three Squared Terms)
By Fubini's theorem, $\operatorname{Tr}(T_Z^4) = \iint (T_Z^2)(u, w)^2\,d\mu(u)\,d\mu(w) = \iint A^2\,d\mu^{\otimes 2} + 2\iint A B\,d\mu^{\otimes 2} + \iint B^2\,d\mu^{\otimes 2}$. Denote:
$$I_{dxdy} := \iint \Phi^2\,dx\,dy, \quad I_{d\mu} := \iint \Phi^2\,d\mu, \quad I_{\text{mean}} := \iint \Phi\,d\mu, \quad I_{\text{cross}} := \iint\!\!\iint \Phi(x_1, y_2)\,\Phi(x_2, y_1)\,d\mu_1\,d\mu_2.$$
1. **$\iint A^2\,d\mu^{\otimes 2} - \frac{1}{9} = 64\,I_{dxdy}$:**
   By Lemma 1a, $A^2 = (\frac{1}{3} + 4 B_2(|x_1 - x_2|))(\frac{1}{3} + 4 B_2(|y_1 - y_2|))$. The two cross terms vanish because $\int_0^1 B_2(|x_1 - x_2|)\,dx_1 = 0$. The remaining term $16 \iint B_2(|x_1-x_2|) B_2(|y_1-y_2|)\,d\mu_1\,d\mu_2$ equals $64\,I_{dxdy}$ by Lemma 1c and Fubini:
   $$16 \iint \left(2\int_0^1 B_1(\{x_1-u\})B_1(\{x_2-u\})\,du\right)\!\left(2\int_0^1 B_1(\{y_1-v\})B_1(\{y_2-v\})\,dv\right)d\mu_1\,d\mu_2 = 64 \iint \Phi(u,v)^2\,du\,dv.$$
2. **$\iint B^2\,d\mu^{\otimes 2} = 32\,I_{dxdy} + 32\,I_{d\mu} + 32\,I_{\text{mean}}^2 + 32\,I_{\text{cross}}$:**
   Since $\operatorname{sign}(x_2-x_1)^2 \operatorname{sign}(y_2-y_1)^2 = 1$ $\mu^{\otimes 2}$-a.e., expand $16[\Phi_{11} + \Phi_{22} - \Phi_{12} - \Phi_{21}]^2$. Every mixed cross term such as $\Phi_{11}\Phi_{12}$ vanishes upon integrating out the independent coordinate $y_2$ (since $\int_0^1 \Phi(x_1, y_2)\,dy_2 = 0$), and $\iint \Phi(x_1, y_2)^2\,d\mu_1\,d\mu_2 = I_{dxdy}$ because $x_1$ and $y_2$ are independent $\mathrm{Unif}[0,1]$.
3. **$2 \iint A B\,d\mu^{\otimes 2} = 32\,I_{dxdy} + 32\,I_{d\mu}$:**
   By Lemma 1b, $2 A(u, w) B(u, w) = 32\,B_1(\{x_1 - x_2\})\,B_1(\{y_1 - y_2\})\,[\Phi_{11} + \Phi_{22} - \Phi_{12} - \Phi_{21}]$.
   - Integrating out $(x_2, y_2)$ in the $\Phi_{11}$ term (and $(x_1, y_1)$ in the $\Phi_{22}$ term) via Lemma 2 yields $+32\,I_{d\mu} + 32\,I_{d\mu} = +64\,I_{d\mu}$.
   - For the $-\Phi_{12}$ and $-\Phi_{21}$ terms, let $L := -\iint B_1(\{x_1 - x_2\})\,B_1(\{y_1 - y_2\})\,\Phi(x_1, y_2)\,d\mu_1\,d\mu_2$. Substituting Lemma 2 for $\Phi(x_1, y_2)$ writes $L$ as a 3-point integral $\iiint X_1 Y_2\,d\mu_1\,d\mu_2\,d\mu_3$ where $X_1 := B_1(\{x_2 - x_1\}) B_1(\{x_1 - x_3\})$ (and cyclically $X_2, X_3$ for vertices $2, 3$, and $Y_1, Y_2, Y_3$ for $y$). Notice $\iiint X_i Y_i\,d\mu^{\otimes 3} = I_{d\mu}$ for $i=1,2,3$ and $\iiint X_i Y_j\,d\mu^{\otimes 3} = L$ for all 6 pairs $i \neq j$, so
     $$3\,I_{d\mu} + 6\,L \;=\; \iiint (X_1 + X_2 + X_3)(Y_1 + Y_2 + Y_3)\,d\mu^{\otimes 3}.$$
     By Lemma 1d, $X_1 + X_2 + X_3 = -\frac{1}{2}(B_2(|x_1-x_2|) + B_2(|x_2-x_3|) + B_2(|x_3-x_1|))$ (and identically for $Y$). Multiplying and integrating over $\mu^{\otimes 3}$, all 6 mismatched pairs vanish ($\int_0^1 B_2(|x_1 - x_2|)\,dx_1 = 0$), and the 3 matched pairs each give $\frac{1}{4}(4 I_{dxdy}) = I_{dxdy}$. Hence $3 I_{d\mu} + 6 L = 3 I_{dxdy}$, i.e. $L = \frac{1}{2} I_{dxdy} - \frac{1}{2} I_{d\mu}$, so the $-\Phi_{12} - \Phi_{21}$ contribution is $64 L = 32 I_{dxdy} - 32 I_{d\mu}$. Adding $+64 I_{d\mu}$ gives $32 I_{dxdy} + 32 I_{d\mu}$. $\square$

### Lemma 5 (Sum-of-Squares Completion and Uniqueness)
Summing the three parts of Lemma 4 gives
$$T(\mu) \;=\; 128\,I_{dxdy} + 64\,I_{d\mu} + 32\,I_{\text{mean}}^2 + 32\,I_{\text{cross}}.$$
Since $x_1$ and $y_2$ are independent $\mathrm{Unif}[0,1]$ under $\mu^{\otimes 2}$, we have $\iint (\Phi(x_1, y_2)^2 + \Phi(x_2, y_1)^2)\,d\mu_1\,d\mu_2 = 2\,I_{dxdy}$, and therefore
$$32\,I_{\text{cross}} \;=\; 16 \iint\!\!\iint \Big(\Phi(x_1, y_2) + \Phi(x_2, y_1)\Big)^2 d\mu_1\,d\mu_2 \;-\; 32\,I_{dxdy}.$$
Substituting back produces the manifestly nonnegative identity:
$$T(\mu) \;=\; 96\,I_{dxdy} + 64\,I_{d\mu} + 32\,I_{\text{mean}}^2 + 16 \iint\!\!\iint \Big(\Phi(x_1, y_2) + \Phi(x_2, y_1)\Big)^2 d\mu_1\,d\mu_2 \;\ge\; 96\,I_{dxdy} \;\ge\; 0.$$
**Uniqueness:** If $T(\mu) = 0$, then $I_{dxdy} = \iint_{[0,1]^2} \Phi(x,y)^2\,dx\,dy = 0$. Every 2D copula CDF $F$ is 1-Lipschitz ($|F(x',y') - F(x,y)| \le |x'-x| + |y'-y|$), so $G$ and $\Phi$ are continuous on $[0,1]^2$. Thus $\Phi(x,y) = 0$ for **every** $(x,y) \in [0,1]^2$, meaning $G(x,y) = \alpha(x) + \beta(y) - c$. Evaluating at the boundary $G(x, 0) = 0$, $G(0, y) = 0$, and $G(0, 0) = 0$ yields $\alpha(x) \equiv \alpha(0)$ and $\beta(y) \equiv \beta(0)$, hence $G(x, y) \equiv G(0, 0) = 0$, i.e., $F(x, y) = xy$ everywhere and $\mu = \mathrm{Unif}([0,1]^2)$. $\square$

---

## 4. Full Local & Global Landscape — and What Failed (Honest Report)

Why did we discover $T(\mu)$ rather than another vector in $\mathbb{R}^{16}$? Analyzing the exact rational nullspace and second-order operator at $\mathrm{Unif}$ explains the entire landscape — including two instructive failures:

1. **Exact First-Order & High-Frequency Symbol Nullspace (`campaigns/r8_order_5e_search.py`):**
   - Requiring $w \cdot p(\mathrm{Unif}) = 0$ and $\nabla(w \cdot p)(\mathrm{Unif}) = 0$ cuts $\mathbb{R}^{16}$ to a **9-dimensional** subspace (**7-dimensional** after time-reversal symmetrization).
   - Integrating the second variation $Q_w(\delta)$ by parts into $G(x, y) = F(x, y) - xy$ decomposes the leading high-frequency operator into a **skew-tensor** term $A^X \otimes A^Y$ of order $O(\xi\eta)$ (with bilinear symbol $M_{AA}(x,y)$ in the $3 \times 3$ Bernstein basis $c_p(x)c_r(y)$) plus a symmetric local weight $M_{SS}(x,y)\,G(x,y)^2$ of order $O(1)$.
   - Whenever $M_{AA} \neq 0$, flipping the sign of $\xi\eta$ in a localized wave packet $G(x,y) = \chi(x,y)\cos(\xi x + \eta y)$ drives $Q_w(\delta) < 0$. Setting $M_{AA}(w) = 0$ cuts the 9D nullspace down to an **exact 3-dimensional subspace** spanned by three undirected comparability-graph invariants:
     $$\operatorname{span}\!\Big\{\; \operatorname{Tr}(T_Z^4) - \tfrac{1}{9},\;\; \tau(\mu)^2,\;\; K_4(\mu) := \mathbb{E}[\operatorname{sgn}(\pi)] \;\Big\}.$$
2. **Failed Baseline — `four_event_check.py` Check-3 vector `w_check3`:**
   - The numerical weight vector from `four_event_check.py` Check 3 had strictly positive Hessian on degree $\le 5$ Legendre perturbations (`min_eig = +2.845e-4`, `0` negative eigenvalues at $J=5$), **but** has $\|M_{AA}(w_{\text{check3}})\|_F = 4.5978 \neq 0$.
   - As predicted by our symbol analysis, it **fails immediately** at higher Legendre degree: `6` negative eigenvalues at $J=8$ (`-6.277e-4`), `22` at $J=12$, `52` at $J=16$, and `102` at $J=20$ (`-9.725e-4`).
   - Direct GPU Sinkhorn adversarial optimization on $12\times 12$ checkerboards refuted `w_check3` explicitly with **`min_value = -1.3431e-5 < 0`** at Frobenius distance `0.0501` from uniform.
3. **Failed Decoy — `u0 + u2 = (9/8) T + (3/8) tau^2 - (3/8) K4`:**
   - Because $H(K_4) \equiv 0$ identically at $\mathrm{Unif}$ (checked to `0.0` max-abs entry at $J=16$), adding $-\frac{3}{8} K_4$ preserves `0` negative Hessian eigenvalues through $J=20$ (`min_eig = +2.252e-8`, even larger than $w^*$ at $J=20$!) and survived all CPU adversarial attacks at $m \le 8$.
   - **However**, GPU Sinkhorn adversarial optimization at $m=12$ **broke** `u0 + u2` cleanly with **`min_value = -2.1821e-3 < 0`** at Frobenius distance `0.1713` from uniform! This confirms that the quartic permutation-sign term $K_4$ violates global nonnegativity despite passing all local second-order tests.
4. **Why no negative $\beta < 0$ works in $T + \beta \tau^2$:**
   - At $J=16$, the generalized Rayleigh quotient $\max \frac{v^T H(\tau^2) v}{v^T H(T) v}$ already reaches **`7701.33`** (and diverges as $J \to \infty$ because $\Phi$ projects out boundary-concentrated $\alpha(x) + \beta(y)$ modes while $\tau$ does not). Thus every $\beta < 0$ breaks locally, while every $\alpha > 0, \beta \ge 0$ in $\alpha T(\mu) + \beta \tau(\mu)^2$ is globally nonnegative with strict minimum at $\mathrm{Unif}$.

---

## 5. Verification Summary (`computed, not proved`, `kernel_authority == 0`)

All numbers below are reproduced verbatim in `campaigns/receipts/r8_order_5e_raw.json` (executed on CUDA float64 via `campaigns/r8_order_5e_search.py --gpu`):

| Check | Scope / Family | Result | Status |
|---|---|---|---|
| Exact Bernoulli Lemmas `1a`–`1d` (`Fraction`) | `194` rational triples + `105` exact symbolic pairs | `0` failures (`exact_diff = 0`) | **PASS** |
| Analytical extreme copulas $M$ ($y=x$) and $W$ ($y=1-x$) | Exact $\Phi_M(x,y) = \frac{1}{2}B_2(\|x-y\|)$ | LHS `= 8/9`, RHS `= 8/9`, diff `= 0` | **PASS** |
| Exact `Fraction` $3\times 3$ non-symmetric checkerboard | `I_dxdy = 5/52488`, `I_mean = 1/648 = (3τ-2ρ)/12` | LHS `= 161/8748`, RHS `= 161/8748`, diff `= 0` | **PASS** |
| Exact `Fraction` $4\times 4$ asymmetric checkerboard | `I_dxdy = 1/10240 != I_dmu = 17/192000` | LHS `= 8729/480000`, RHS `= 8729/480000`, diff `= 0` | **PASS** |
| Smooth degree-5 non-symmetric polynomial copulas | 10 random copulas (`N=36` Gauss-Legendre, incl. $I_{\text{cross}} < 0$) | `max_abs_err = 4.90e-13`, `min_lhs = +7.25e-5` | **PASS** |
| Legendre Hessian scaling ($J = 5, 8, 12, 16, 20$) | `w_star` vs `w_check3` vs `u0 + u2` | `w_star`: `0` neg eigs (`+9.42e-9` at $J=20$); `w_check3`: `102` neg eigs at $J=20$ | **PASS / REFUTES `w_check3`** |
| Convex-Hull LP (Test A) | `426` non-uniform copulas (mixtures, shuffles, checkerboards $m=2..8$) | Strictly separated (`t = +5.98e-4`, `w_star` min `= +3.09e-5`) | **NO REFUTATION** |
| Exhaustive permutations $N = 2..7$ (exact continuum $O(N^3)$) | All $N!$ perm-checkerboards & shuffles-of-$M$ | Strictly $> 0$ for every $N$ (`min_cb = +0.064` at $N=5$) | **PASS** |
| Singular maps ($N=300$) & SA permutations ($N=8,12,24,60$) | Shifts, $2x\bmod 1$, tent, bit-reversal, $137x\bmod 300$, SA | Strictly $> 0$ everywhere (`min = +1.89e-4` on $137x\bmod 300$) | **PASS** |
| GPU Sinkhorn adversarial attack on $T(\mu)$ ($m=3,4,6,8,12$) | 64 restarts $\times$ 350 Adam steps, `dist >= 0.05` | `min_value = +2.743e-5 > 0` (`best_m = 12`) | **SURVIVED** |
| GPU Sinkhorn adversarial attack on decoy `u0 + u2` | Same setup (`m = 3..12`) | **`min_value = -2.182e-3 < 0` (`m = 12`)** | **REFUTED (reported)** |
| GPU Sinkhorn adversarial attack on `w_check3` | Same setup (`m = 3..12`) | **`min_value = -1.343e-5 < 0` (`m = 12`)** | **REFUTED (reported)** |
| Exact collision attack (Test B, `dist >= 0.08`, $m=4,6,8,12$) | Minimize $\|p(M) - p(\mathrm{Unif})\|_2$ | `min_l2 = 5.04e-4` (`m=6`), `T = +1.19e-3` | **NO COLLISION** |

---

## 6. Direct Blueprint for Lean 4 Formalization (`PhysProof`) on Top of `FourEventDiamondTest.lean`

To formalize this theorem in `PhysProof` (zero new axioms, standard `{propext, Classical.choice, Quot.sound}`, crediting Chan et al. `arXiv:1909.11027` Theorem 7 for the $S_{8b}$ characterization and Crudele–Dukes–Noel `arXiv:2303.04776` Theorem 3.1 as a 3-line corollary):

1. **Definitions (directly matching `FourEventDiamondTest.lean`):**
   - Reuse `I × I`, `jointCDF`, `rankMap`, `rankLaw`, `lightRayRect`, `openLightRayRect`, `conformalRectMeasure`, `nullLogMixedDeriv`, `groupSlice`, and all witnesses (`diagonalCopula`, `flatHalfDiamondMeasure`, `curvedConformalFactor`, `reparametrizedFlatFactor`) from `FourEventDiamondTest.lean`.
   - `compSign (u v : α × α) : ℝ := if Precedes u v ∨ Precedes v u then 1 else -1` (manifestly order-only — uses only `MyrheimMeyerTwoDimensional.Precedes` and not even past vs future!).
   - `orderFourEventStat (μ) := (1 / 12 : ℝ) * (P(S_{8b})(μ) - 1 / 3) = (1 / 16 : ℝ) * T(μ)` (or directly `P(S_{8b})(μ) - 1 / 3 = (3 / 4 : ℝ) * T(μ)`).
   - `B1_per (t : ℝ) := Int.fract t - 1 / 2`, `B2 (s : ℝ) := s ^ 2 - s + 1 / 6`, `Phi μ x y := ∫ p, B1_per (x - p.1) * B1_per (y - p.2) ∂μ`.
2. **Why our 5-lemma Bernoulli SOS proof is far simpler in Lean 4 than Chan et al.'s flag-algebra proof:**
   - Avoids 6-event (`6! = 720` pattern) expansion, $3\times 3$ SDP certificates, and topological support chasing (`Lemmas 3–5` of `arXiv:1909.11027`).
   - All integrands (`B1_per`, `B2`, `Phi`, `Z`) are bounded measurable on `I × I`, so `Integrable` and `MeasureTheory.integral_prod` (Fubini) apply cleanly with zero unbounded-density hypotheses:
     - `bernoulli_identities`: Lemmas `1a`, `1b`, `1c`, `1d` (`ring`/`linarith` + 1D polynomial `intervalIntegral`).
     - `phi_eq_centered_cdf`: Lemma 2 (`B1_per (x - u) = (x - indicator (· ≤ x) u) + (1/2 - u)` + Fubini).
     - `tz2_decomp`: Lemma 3 (`(T_Z^2)(u, w) = A(u, w) + B(u, w)` a.e. for copula `μ`).
     - `orderFourEventStat_exact_sos`: Lemmas 4 & 5 (`P(S_{8b}) - 1/3 = 72*I_dxdy + 48*I_dmu + 24*I_mean^2 + 12*I_sq_cross`).
     - `orderFourEventStat_eq_zero_iff_unif`: 1-Lipschitz continuity of `jointCDF` -> `Continuous (Phi μ)` -> `Phi = 0` everywhere -> `G(x, 0) = G(0, y) = 0` -> `F_μ(x, y) = x * y` -> `μ = volume`.
3. **2-Valued Hoeffding Bound & Gauss Curvature Link (`FourEventDiamondTest.lean` comparison):**
   - Because `indicator S8b` is `{0, 1}`-valued, the normalized statistic `T_scaled = (P(S_{8b}) - 1/3) / 12` has score range `b - a = 1/12` (vs. `range = 5` for `fourEventScore` in `FourEventDiamondTest.lean`), yielding:
     $$\mathbb{P}\big(|\widehat{T}_m - T_{\text{scaled}}| \ge \varepsilon\big) \;\le\; 2 \exp(-288\, m\, \varepsilon^2),$$
     which is **`3,600×` sharper** than `2 * exp(-2 * m * ε^2 / 25)` at fixed $\varepsilon$ (and trivially proved from Mathlib's `hasSubgaussianMGF_of_mem_Icc`).
   - Computing the actual signal and net Hoeffding SNR $= (\text{signal}/\text{range})^2$ on the three non-atomic `FourEventDiamondTest.lean` witnesses (`computed, not proved`, 64/120-pt Gauss-Legendre):
     - `diagonalCopula`: `fourEventStat = 1/18`, `(P(S_{8b}) - 1/3)/12 = 1/18` -> **`3,600×` sharper** net Hoeffding SNR.
     - `curvedConformalFactor` ($\Omega(u,v) = 1 + u v$, Gauss curvature $K = -2/(1+uv)^3 \neq 0$): `fourEventStat = 8.533e-5`, `P(S_{8b}) - 1/3 = 1.138e-4` (`(P(S_{8b}) - 1/3)/12 = 9.481e-6`) -> **`44.44×` sharper** net Hoeffding SNR (`(1.138e-4 / 1)^2 / (8.533e-5 / 5)^2`).
     - `flatHalfDiamondMeasure`: `fourEventStat = 7.162e-3`, `P(S_{8b}) - 1/3 = 1.909e-2` -> **`177.64×` sharper** net Hoeffding SNR.
   - All downstream conformal-factor and Gauss-curvature theorems (`atomless_zero_iff_indep`, `conformal_rect_zero_iff_product_and_flat`, `nullLogMixedDeriv Ω = 0`) transfer **verbatim** from `FourEventDiamondTest.lean` as soon as `orderFourEventStat_eq_zero_iff_unif` is proved!
   - **Combinatorial bridge:** Finite `decide` over `Equiv.Perm (Fin 4)` verifies that `S_{8b}` is the exact union of the 7 parity-uniform 4-event poset classes, and that `d(ρ*, μ) - 11/24 = (1/4)*(P(S_{8b}) - 1/3) + (3/8)*τ^2`.

---

## 7. Sources Opened

- `round8/four_event_check.py` (baseline `I1`, `I2`, `I3` order-only check and degree-`<=5` Check-3 local Hessian search) and `FourEventDiamondTest.lean` (draft Lean 4 theorem surface for `fourEventStat`).
- Timothy F. N. Chan, Daniel Král', Jonathan A. Noel, Yanitsa Pehova, Maryam Sharifzadeh, and Jan Volec, *"Characterization of quasirandom permutations by a pattern sum"*, `arXiv:1909.11027` (2019) — TeX source inspected for Theorem 2 (`thm:main`), Lemmas 3–5 (`lm:supp`, `lm:A1`, `lm:A2`), and Theorems 6–9 (`thm:set8a`, `thm:set8b`, `thm:set8c`, `thm:set12`).
- Gabriel Crudele, Peter Dukes, and Jonathan A. Noel, *"Six Permutation Patterns Force Quasirandomness"*, `arXiv:2303.04776` (*Discrete Analysis*, 2024:8, 26 pp.) — arXiv record and HTML Theorem 3.1 inspected.
- Wicher Bergsma and Angelos Dassios, *"A consistent test of independence based on a sign covariance related to Kendall's tau"*, `arXiv:1007.4259`, *Bernoulli* 20(2):1006–1028 (2014), DOI `10.3150/13-BEJ514` — arXiv record inspected.
- Wicher Bergsma and Angelos Dassios, *"Bergsma–Dassios sign covariance with ties: a nonnegative decomposition and sharp bounds"*, `arXiv:2609.06529` (2026) — arXiv record and HTML reference to Yanagimoto (1970, proof of Prop. 9, p. 62) inspected.
- `campaigns/r8_order_5e_search.py`, `tests/test_r8_order_5e_search.py`, and `campaigns/receipts/r8_order_5e_raw.json` (authored and run in this lane).
