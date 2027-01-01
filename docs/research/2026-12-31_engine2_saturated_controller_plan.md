# ENGINE-2 Pre-Registered Experimental Plan — Can a Piecewise-Linear ReLU Controller Beat Every Linear Controller Under Hard Force Saturation Far From Rest?

- **Date Pre-Registered:** `2026-12-31` (committed and pushed ahead of all campaign code and runs)
- **Lane / Repo / Branch:** `ENGINE-2` (Round 7, Wave 3) in `physproof-forge` (`gemini/r7-engine-2`, base `origin/main` `2abe638`)
- **Compute Budget & Hardware:** **`0.00 CU`** cloud spend — strictly local CPU and local workstation NVIDIA RTX 5090 (`libcuda.so.1` PTX 8.0 strict IEEE-754 `f64`, serialized cooperatively via `/tmp/physproof-r7-gpu.lock`, requiring `>= 8 GiB` free RAM before heavy runs, hard wall-time cap `<= 30 min`). Zero Colab, zero rented machines, zero Google Cloud, zero `lake build`.
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every SDP solve, LMI solve, linear/ReLU search, and forward-rollout simulation runs strictly outside the formal trust base (`computed_not_proved`). Only rounded exact integer certificates verified by `control/lifted_certificate.py::check` AND `Lifted.safe_of_check` with **zero axioms (`[]`)** in **both** unmodified `nanoda_lib 0.4.33` (`kernel.wasm`, passing 3-axis browser limits) and empty-environment Lean `v4.37.0` count as kernel-verified theorems of the idealised discrete-time lifted models.

---

## 1. Exact One-Sentence Question

On five physically recognizable discrete-time plants with explicit hard actuator force limits $|u| \le u_{\max}$ started far from rest, can a piecewise-linear ReLU controller (`u(0) = 0`) earn a dual-kernel zero-axiom `LiftedSystem` quadratic Lyapunov certificate on an invariant region whose scale-invariant inscribed radius exceeds the best jointly-optimized linear controller $(K, P)$ by at least `1.25x` (`>= 1.5625x` in certified squared level), while passing both a linear-projection honesty control and independent nonlinear rollout verification?

---

## 2. Why Round 6 Linear Tied ReLU (Structural Diagnosis)

In Round 6 (`docs/research/2026-12-31_gpu2_local_rtx5090_receipt.md`), genuine nonlinear neural wins fell from `5/36` to `0/36` after linear-projection control for two structural reasons:
1. **Saturation was excluded by construction:** Every Round 6 loop enforced `|u_in| <= u_max` as a safety invariant, so the output clamp never fired inside the certified region.
2. **Bias-free networks were positively homogeneous of degree 1:** Every trained Round 6 network enforced `b1 = 0, b2 = 0` (`u(lambda * s) = lambda * u(s)` for `lambda >= 0`), making it mathematically impossible for the network to vary its effective gain with distance from rest `||s||`.

In Round 7 (`ENGINE-2`), we remove BOTH restrictions cleanly and symmetrically:
- Every plant includes the **exact 2-ReLU hard actuator saturation** $\operatorname{sat}_{u_{\max}}(u_{\text{cmd}})$ inside `LiftedSystem`, WITHOUT forbidding `|u_cmd| > u_max` (only the physically applied output `|u| <= u_max` and state bounds are required as safety rows).
- ReLU controllers allow **origin-preserving symmetric threshold pairs** $\operatorname{relu}(w^T s - b) - \operatorname{relu}(-w^T s - b)$ with $b \ge 0$ (which satisfy $\pi_{\text{NN}}(0) = 0$ identically while permitting radius-dependent gain scheduling and curved switching boundaries).

---

## 3. Five Pre-Registered Physical Benchmark Plants (All Parameters Fixed Before Running)

In every plant below, the actuator output applied to the plant is the exact 2-ReLU saturation:
$$u_k = \operatorname{sat}_{u_{\max}}(u_{\text{cmd},k}) := u_{\text{cmd},k} - \operatorname{relu}(u_{\text{cmd},k} - u_{\max}) + \operatorname{relu}(-u_{\text{cmd},k} - u_{\max})$$
(mathematically identical to `u_max - relu(2 * u_max - relu(u_cmd + u_max))` for all $u_{\text{cmd}} \in \mathbb{R}$, with both clamp ReLUs inactive at $u_{\text{cmd}} = 0$). No plant contains any artificial ReLU inside its dynamics.

### Plant 1: `di2d_sat` — Hard-Saturated 2D Double Integrator
- **State:** $s = (x, v) \in \mathbb{R}^2$.
- **Dynamics (exact ZOH, $h = 1/4$):**
  $$x_{k+1} = x_k + \tfrac{1}{4} v_k + \tfrac{1}{32} u_k, \qquad v_{k+1} = v_k + \tfrac{1}{4} u_k, \qquad u_{\max} = 1.$$
- **Canonical Reference Ellipsoid:** $P_0 = \operatorname{diag}(1/16, 1/4)$ (unit scale: $|x| = 4, |v| = 2$).
- **Target Contraction Contract:** $\rho = 63/64$, $\varepsilon / c = 1/1024$.
- **Physical Mechanism:** Neutrally stable 2D cart with hard force limit; the time-optimal braking curve $x + \frac{1}{2} v |v| = 0$ is nonlinear far from rest.

### Plant 2: `invpend2d_sat` — Hard-Saturated 2D Inverted Pendulum
- **State:** $s = (\theta, \omega) \in \mathbb{R}^2$.
- **Dynamics (semi-implicit Euler, $h = 1/8$, cubic $\sin\theta$ with exact dyadic $c_3 = 171/1024 \approx 1/6$):**
  $$\omega_{k+1} = \omega_k + \tfrac{1}{8}\Big(10\big(\theta_k - \tfrac{171}{1024}\theta_k^3\big) - \tfrac{1}{2}\omega_k + u_k\Big), \qquad \theta_{k+1} = \theta_k + \tfrac{1}{8}\omega_{k+1}, \qquad u_{\max} = 8.$$
- **Canonical Reference Ellipsoid:** $P_0 = \operatorname{diag}(1, 1/4)$ (unit scale: $|\theta| = 1\text{ rad}, |\omega| = 2\text{ rad/s}$).
- **Target Contraction Contract:** $\rho = 63/64$, $\varepsilon / c = 1/1024$.
- **Physical Mechanism:** Open-loop unstable softening-gravity pendulum that is strictly underactuated past $\theta_{\text{crit}} \approx 0.928\text{ rad}$ ($u_{\max} = 8 < g_0 = 10$).

### Plant 3: `amb2d_sat` — Hard-Saturated 2D Active Magnetic Bearing (Cubic Magnetic Pull-In)
- **State:** $s = (x, v) \in \mathbb{R}^2$.
- **Dynamics (semi-implicit Euler, $h = 1/4$, exact 3rd-order two-coil magnetic attraction $a x + \beta x^3$, viscous damping $d = 1$):**
  $$v_{k+1} = v_k + \tfrac{1}{4}\big(x_k + 64 x_k^3 - v_k + u_k\big), \qquad x_{k+1} = x_k + \tfrac{1}{4} v_{k+1}, \qquad u_{\max} = 256.$$
- **Canonical Reference Ellipsoid:** $P_0 = \operatorname{diag}(1, 1/16)$ (unit scale: $|x| = 1, |v| = 4$).
- **Target Contraction Contract:** $\rho = 31/32$, $\varepsilon / c = 1/1024$.
- **Physical Mechanism & Pre-Registered Analytical Linear Impossibility Bound:**
  At $(0, 0)$, the closed-loop Jacobian of ANY linear controller $u = \operatorname{sat}_{256}(-k_1 x - k_2 v)$ has $\gamma = 1 - \frac{1}{4}(1 + k_2)$ and $\alpha = \frac{1}{16}(k_1 - 1)$, with Jury local stability requiring $|\gamma| < 1$, $\alpha > 0$, and $\alpha < 2 + 2\gamma < 4$, hence strictly:
  $$k_1 < 1 + \frac{4}{(1/4)^2} = 65.$$
  Consequently, EVERY locally stabilizing linear controller possesses an exact nonzero equilibrium $(x_{\text{eq}}, 0)$ with $x_{\text{eq}} = \sqrt{(k_1 - 1)/64} < 1.000$ (so no linear controller can stabilize $|x| \ge 1.000$ under ANY Lyapunov function), whereas the physical controllability ceiling under $u_{\max} = 256$ is $x_{\text{crit}} \approx 1.584$. A piecewise-linear ReLU controller can keep a gentle slope near $x = 0$ (avoiding flip bifurcation) and step up its restoring slope for $|x| > x_b$ to cancel the cubic pull-in force up toward $x_{\text{crit}}$.

### Plant 4: `ti3d_sat` — Hard-Saturated 3D Triple Integrator
- **State:** $s = (x_1, x_2, x_3) \in \mathbb{R}^3$.
- **Dynamics (semi-implicit Euler, $h = 1/2$):**
  $$x_{3,k+1} = x_{3,k} + \tfrac{1}{2} u_k, \qquad x_{2,k+1} = x_{2,k} + \tfrac{1}{2} x_{3,k+1}, \qquad x_{1,k+1} = x_{1,k} + \tfrac{1}{2} x_{2,k+1}, \qquad u_{\max} = 1.$$
- **Canonical Reference Ellipsoid:** $P_0 = \operatorname{diag}(1/64, 1/16, 1/4)$ (unit scale: $|x_1| = 8, |x_2| = 4, |x_3| = 2$).
- **Target Contraction Contract:** $\rho = 127/128$, $\varepsilon / c = 1/1024$.
- **Physical Mechanism:** Classic Sussmann-Sontag-Yang (1994) / Teel (1992) saturated linear plant where no saturated linear feedback is globally stabilizing, while nested-saturation piecewise-linear control is globally stabilizing.

### Plant 5: `cartpole4d_sat` — Hard-Saturated 4D CartPole (Round 6 Plant With Saturation Unlocked)
- **State:** $s = (x, \dot{x}, \theta, \dot{\theta}) \in \mathbb{R}^4$.
- **Dynamics:** Exact `control/lifted_systems.py::_cartpole4d` with shipped `control/polytope_crown_nd.py` parameters (`h = 1/32`, `u_max = 4`, actuator quantization disturbance `|d_u| <= 1/1024`), keeping the explicit 2-ReLU `±4` clamp and `bounded_state` + `|u| <= 4` safety rows, while removing Round 6's artificial non-saturation row `|u_in| <= 4`.
- **Canonical Reference Ellipsoid:** $P_0 = P_{\text{shipped}} / c_{\text{shipped}}$ (so $\alpha_{\text{in}} = 1.0$ matches Round 6's `1x` published ellipsoid, and $\alpha_{\text{in}} = \sqrt{3} \approx 1.732$ matches Round 6's `3x` linear limit).
- **Target Contraction Contract:** $\rho = 31/32$, $\varepsilon / c = 1/100$ (matching Round 6).
- **Physical Mechanism:** Direct continuation of Round 6's 4D nonlinear benchmark with hard actuator saturation genuinely unlocked far from rest.

---

## 4. Scale-Invariant Metric & Quantitative Definition of "Beats"

### Primary Metric: Certified Inscribed Scale $\alpha_{\text{in}}(P, c)$
Because raw $c$ depends arbitrarily on the scaling of $P$, every certified invariant ellipsoid $\mathcal{E}(P, c) = \{s \in \mathbb{R}^n : s^T P s \le c\}$ is scored by its **scale-invariant inscribed radius** relative to the plant's fixed canonical metric $P_0$:
$$\alpha_{\text{in}}(P, c) := \sqrt{\frac{c}{\lambda_{\max}\!\left(P_0^{-1/2} P P_0^{-1/2}\right)}},$$
which is the exact largest $\alpha > 0$ such that the full $n$-dimensional ball $\{s^T P_0 s \le \alpha^2\} \subseteq \mathcal{E}(P, c)$. (Equivalently, $\alpha_{\text{in}}^2$ is the certified squared energy level.) We also record secondary scale-invariant diagnostics:
- **Rest-start reach:** $r_{\text{rest}}(P, c) = \sqrt{c / P_{00}}$ (largest certified initial state from rest $(x_1, 0, \dots, 0)$).
- **Normalized volume:** $v_{\text{norm}}(P, c) = \sqrt{c^n / \det(P_0^{-1} P)}$.

### Exact Per-Plant Verdict Criteria (`BEATS_LINEAR` vs `TIES_OR_LOSES` vs `INCONCLUSIVE`)
A ReLU controller receives verdict **`BEATS_LINEAR`** on a plant **if and only if ALL FIVE conditions hold:**
1. **Dual-Kernel Exact Certificate + Browser 3-Axis Compliance:** The ReLU controller yields an exact integer `Certificate` passing `control/lifted_certificate.py::check`, unmodified `nanoda_lib 0.4.33` (`kernel.wasm`, `0` axioms, `proves_target == true`), AND empty-environment Lean `v4.37.0` (`0` axioms), AND passing all 3 browser limits (`<= 25 MiB` raw, `<= 256 MB` Wasm RAM, `<= 5,000 ms` 1T verify, either monolithic or verified per-identity split bundle via `forge/lifted_split.py`).
2. **Quantitative Margin Over Best Jointly-Optimized Linear Controller:**
   $$\alpha_{\text{in}}^{\text{NN}} \ge 1.25 \times \alpha_{\text{in}}^{\text{lin}} \qquad \Longleftrightarrow \qquad \left(\frac{\alpha_{\text{in}}^{\text{NN}}}{\alpha_{\text{in}}^{\text{lin}}}\right)^2 \ge 1.5625$$
   (or linear fails to certify any positive region at the target contract while ReLU certifies $\alpha_{\text{in}}^{\text{NN}} > 0$).
3. **Linear-Projection Honesty Control Passes:** Both the local origin Jacobian $K_{\text{jac}} = D\pi_{\text{NN}}(0)$ and the 2,000-sample ellipsoid least-squares projection $K_{\text{lsq}}$ of the winning ReLU controller FAIL to certify on $(P_{\text{NN}}, c_{\text{NN}})$ (ruling out hidden linear-gain wins).
4. **Independent Nonlinear Rollout Confirmation:** An independent pure-Python float64 forward simulator (sharing zero code with `LiftedSystem`/SDP) confirms that:
   - Across `2,000` sampled states + `2n` canonical-axis extremes inside $\mathcal{E}(P_{\text{NN}}, c_{\text{NN}})$, `100%` of ReLU steps satisfy $V_{\text{NN}}(s_{k+1}) - \varepsilon \le \rho (V_{\text{NN}}(s_k) - \varepsilon)$ and every trajectory enters $\{V_{\text{NN}} \le \varepsilon\}$ within `200` steps; AND
   - At least one explicit witness state $s_{\text{wit}} \in \mathcal{E}(P_{\text{NN}}, c_{\text{NN}})$ causes the best linear controller $K_{\text{best}}$ to fail (diverging $\|s_T\| > 10 \|s_0\|$, failing to reach $\{V_{\text{lin}} \le \varepsilon\}$ in `200` steps, or violating single-step contraction $V_{\text{lin}}(s_+) - \varepsilon > \rho (V_{\text{lin}}(s) - \varepsilon)$).
5. **Saturation & Nonlinearity Disclosure:** Exact actuator saturation rate on $\mathcal{E}(P_{\text{NN}}, c_{\text{NN}})$ and relative nonlinear deviation `nl_dev` from $K_{\text{lsq}}$ are recorded in full.

Otherwise, the plant verdict is **`TIES_OR_LOSES`** (if both families certify and $\alpha_{\text{in}}^{\text{NN}} < 1.25 \times \alpha_{\text{in}}^{\text{lin}}$ or a linear-projection control matches ReLU) or **`INCONCLUSIVE`** (if neither certifies or the compute cap expires before completing the comparison).

---

## 5. Fair Linear Baseline Search & ReLU Search Protocols (All Tries Counted)

### Fair Linear Controller Search (Jointly Optimizing BOTH $K$ and $P$)
For EVERY plant, the saturated linear family $u = \operatorname{sat}_{u_{\max}}(K s)$ is optimized over BOTH $K$ and $P \succ 0$:
1. **LQR / DARE Sweep:** Sweep control efforts $R \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 0.5, 2.0, 10.0, 50.0\}$ and target rates $\in \{0.65, 0.80, 0.90, 0.95, 0.98\}$ (plus scaled state weights), producing `(K, P_LQR)` pairs and solving discrete Lyapunov matrices `P_lyap(K)` for each stabilizing gain.
2. **Global Stabilizing Grid (2D Plants) + Coordinate Refinement (All Plants):** On 2D plants (`di2d_sat`, `invpend2d_sat`, `amb2d_sat`), sweep a dense grid (`>= 200` points) across the entire Schur-Cohn / Jury locally-stabilizing region of $(k_1, k_2)$, score each candidate with its best quadratic $P$ (testing both `P_LQR`, discrete Lyapunov $P(Q)$ over multiple aspect ratios $Q$, and $P_0$), refine the top `8` candidates with coordinate search over $(K, P)$, and binary-search $\alpha$ (tolerance `0.02`) through the exact lifted SDP certificate search to find the **maximum dual-kernel-certified** $\alpha_{\text{in}}^{\text{lin}}$.
3. **Linear-Projection Controls:** Also run exact certification attempts on $K_{\text{jac}}$ and $K_{\text{lsq}}$ extracted from every winning ReLU controller (on both $P_{\text{NN}}$ and re-optimized $P$).

### ReLU Controller Search (All Architectures & Seeds Logged)
- **Origin-Preserving Symmetric ReLU Architecture:**
  $$u_{\text{cmd}}(s) = K_0 s + \sum_{j=1}^{H/2} c_j \Big(\operatorname{relu}(w_j^T s - b_j) - \operatorname{relu}(-w_j^T s - b_j)\Big), \qquad b_j \ge 0$$
  quantized to exact dyadic rationals (`Q20` / `Q10`), passed through the exact same 2-ReLU actuator clamp $\operatorname{sat}_{u_{\max}}$.
  Note: $K_0 s$ is strictly part of the affine input to the output layer (adding zero hidden ReLUs beyond the $H$ threshold ReLUs, and strictly equaling $0$ at $s = 0$).
- **Pre-Registered Widths & Seed Budgets:**
  - 2D plants (`di2d_sat`, `invpend2d_sat`, `amb2d_sat`): $H \in \{2, 4, 6, 8\}$ ReLUs (`3` deterministic seeds per width + `1` structured piecewise-linear braking/secant initialization = up to `13` candidates per plant).
  - 3D plant (`ti3d_sat`): $H \in \{4, 6, 8\}$ ReLUs (`3` deterministic seeds per width + `1` Teel nested-saturation initialization = up to `10` candidates).
  - 4D plant (`cartpole4d_sat`): $H \in \{4, 8\}$ ReLUs (`3` deterministic seeds per width + `1` warm-start initialization = up to `7` candidates).
- **Exact Polynomial Tightening Facts (Inside Unmodified `LiftedSystem`):**
  For smooth cubic plants (`invpend2d_sat`, `amb2d_sat`), the certificate builder may emit valid `Step("lin")` facts proved inside `Lifted.check` (e.g., $(x - a)^2 \ge 0$ and $(R \pm x)(x - a)^2 \ge 0$ in coordinates $(x, x^2, x^3, 1)$, plus pairwise `("gg", ...)` ReLU cross-terms in safety rows), using **zero modifications** to `control/lifted_certificate.py::check`, `forge/cic0/theory/`, or `THEORY_PIN`.
- **Look-Elsewhere Accounting:** Every linear and ReLU candidate evaluated (including every failed/null candidate) is counted and recorded in `docs/research/2026-12-31_engine2_saturated_controller_raw_output.json`.

---

## 6. Independent Verification, Stop Rules & Honest Reporting

1. **Three-Way Verification of Every Winning Certificate:**
   - Exact Python checker `control/lifted_certificate.py::check`,
   - Unmodified Rust `nanoda_lib 0.4.33` (`kernel.wasm`, `0` axioms, 3-axis browser meter),
   - Empty-environment Lean `v4.37.0` C++ kernel (`forge/lean_check.py`, `0` axioms),
   - Plus independent pure-Python float64 forward rollout simulator sharing zero code with `LiftedSystem`/SDP.
2. **Hard Stop Rules:**
   - Stop at `<= 30 min` local wall-clock time (or immediately if free RAM drops below `8 GiB`).
   - Spend strictly **`0.00 CU`** (zero cloud/Colab calls).
   - If `0/5` plants achieve `BEATS_LINEAR`, stop honestly, record all failed/tied comparisons and exact numbers, and report `NONE_FOUND_AMONG_TESTED`.
3. **Honest Wording Guarantee:** Report exact counts (`"beats all N linear gains tested"` and, on `amb2d_sat`, separate the exact algebraic Jury ceiling proof from the numerical linear grid search), never extrapolate from idealised discrete-time models to physical hardware, and state explicitly what is NOT proved.
