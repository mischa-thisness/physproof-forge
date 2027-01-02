# Round 9 SWING Pre-Registered Research & Verification Plan — Global Swing-Up and Upright Hold by Quantized Neural Networks

- **Date Pre-Registered:** `2027-01-01` (drafted and locked ahead of all long training runs and pass-mark evaluations)
- **Wave / Lane / Repo / Branch:** `r9-swing` / `SWING-PLAN` in `physproof-forge` (`gemini/r9-swing-plan`, base `ed9ef04f1`)
- **Target Scope:**
  - **Primary problem (S1, S2, S3a, S3b, S5):** Continuous-time nonlinear torque-limited pendulum ($\ddot{\theta} = \sin\theta + u + d$, $|u| \le 0.4$, $9$ discrete torques, disturbance $|d(t)| \le \delta$, sensor rounding), lifting from hanging still ($\theta = \pi, \omega = 0$) to the upright target and holding upright forever.
  - **Stretch problem (S4, Stage 1 pre-registered here; Stage 2 numbers locked in a separate commit only after Stage 1):** 4D nonlinear cart-pole swing-up tube analysis and competitor comparison.
- **Epistemic Boundary (`KERNEL_AUTHORITY == 0`):** Every neural training run, value-iteration table, simulation rollout, and Python verifier check runs strictly outside the formal kernel (`computed_not_proved`). Three strictly separated evidence grades govern all claims in this wave (Section 10):
  1. **Dual-checked outside Lean** (`S1`, `S2`, `S5`): two independently authored pure-stdlib exact integer checkers agreeing on `100%` of cells.
  2. **Lean general soundness theorem, un-replayed instance** (`S3a` without `S3b`): Lean `v4.37.0` proves that *if* a certificate passes the exact integer checker, *then* every real ODE solution succeeds.
  3. **Lean kernel replay of the concrete network** (`S3a` + `S3b`): Lean `v4.37.0` checks the concrete certificate via `decide +kernel` (zero `native_decide`, zero `sorry`, zero custom axioms).

---

## 1. Motivation, Prior Context in This Stack & Verified Literature

### 1.1 What Already Exists in `PhysProof` and `physproof-forge` (Direct Code Audit)

Every existing neural-control certificate in this stack holds a plant **already near upright**, or assumes its global hand-over without deriving it:

1. **`forge/cic0/lean/CartPoleClosedLoop.lean`** (`import Init`, zero Mathlib, `0` axioms, proved via `Lifted.safe_of_check` over any nontrivial `OrdRing` and specialized to `Rat`):
   - **Controller:** Bit-exact `4 -> 8 -> 1` `Q4.11` integer ReLU MLP (`49` parameters, stored in `Q20` multiples of `qWeightStep = 512`, Euclidean floor rounding `/ 2^20`, output bias `B2 = 0`, output clamp `U_CLAMP = 4194304` = `±4.0`).
   - **Idealised discrete-time ZOH plant (`h = 32768 / 2^20 = 1/32 s = 0.03125 s`, semi-implicit Euler):**
     - Polynomial trigonometry around upright $\theta = 0$: $\sin_{\text{cub}}(\theta) = \theta - \frac{174{,}763}{2^{20}}\theta^3$ (`cSin3 ≈ 1/6`), $\cos_{\text{quad}}(\theta) = 1 - \frac{524{,}288}{2^{20}}\theta^2$ (`cCos2 = 1/2`).
     - Constant upright inertia denominator (evaluated at $\cos\theta = 1$), linear viscous damping, exact `Q20` parameters:
       - `c_th_g = 16541926 / 2^20 ≈ 15.775610`
       - `c_th_u = 15345015 / 2^20 ≈ 14.634147`
       - `c_th_c = 76725 / 2^20 ≈ 0.073171` (centrifugal coupling `cosTh * sinTh * thd^2`)
       - `c_th_d = 76725 / 2^20 ≈ 0.073171` (viscous angular damping `-c_th_d * thd`)
       - `c_x_u = 9532509 / 2^20 ≈ 9.090909`
       - `c_x_c = 47663 / 2^20 ≈ 0.045455` (centrifugal coupling `+c_x_c * sinTh * thd^2`)
       - `c_x_th = 47663 / 2^20 ≈ 0.045455` (pole reaction `-c_x_th * cosTh * aTh`)
       - `c_x_d = 95325 / 2^20 ≈ 0.090909` (viscous cart damping `-c_x_d * xd`)
     - Underlying nominal physical parameters: $M = 1.0$, $m = 0.1$, $\ell = 0.5$, $g = 9.8$, actuator force gain $10$ ($F = 10u$, $|u| \le 4 \Rightarrow |F| \le 40$), viscous dampings $b_x = 0.1$, $b_\theta \approx 0.07317$.
   - **Lyapunov basin & boxes:**
     - Quadratic form $V(s) = s^T P s$ with symmetric positive-definite integer matrix
       $$P = \begin{pmatrix} 9{,}801{,}984 & 4{,}996{,}352 & 14{,}606{,}848 & 3{,}572{,}480 \\ 4{,}996{,}352 & 3{,}449{,}344 & 10{,}136{,}320 & 2{,}495{,}744 \\ 14{,}606{,}848 & 10{,}136{,}320 & 33{,}554{,}432 & 7{,}666{,}176 \\ 3{,}572{,}480 & 2{,}495{,}744 & 7{,}666{,}176 & 1{,}899{,}008 \end{pmatrix}.$$
     - Certified invariant basin: $V(s) \le \texttt{CARTPOLE\_C} = 107{,}374$, decaying at rate `decayRate = 31/32` (`CARTPOLE_RN = 31`, `CARTPOLE_M = 5`) toward $\texttt{CARTPOLE\_EPS} = 1{,}073$. At $x = \dot{x} = \dot{\theta} = 0$, the basin reaches $|\theta| \le \sqrt{107{,}374 / 33{,}554{,}432} \approx 0.05657\text{ rad}$ ($3.24^\circ$).
     - Certified safe box `InSafeBox`: $|x| \le 851/2^{12} \approx 0.2078$, $|\dot{x}| \le 1817/2^{11} \approx 0.8872$, $|\theta| \le 211/2^{10} \approx 0.2061\text{ rad}$ ($11.81^\circ$), $|\dot{\theta}| \le 2691/2^{11} \approx 1.3140\text{ rad/s}$.
     - Quantized sensor box `certBox` (`Q20`): $|x_q| \le 358{,}590$ ($\approx 0.3420$), $|\dot{x}_q| \le 1{,}747{,}678$ ($\approx 1.6667$), $|\theta_q| \le 334{,}374$ ($\approx 0.3189$), $|\dot{\theta}_q| \le 1{,}536{,}047$ ($\approx 1.4649$), with sensor quantization $|x_j \cdot 2^{-20} - s_j| \le 2^{-20}$.
   - **Model limits (explicitly stated in file header):** discrete-time ZOH (`h = 1/32 s`), cubic `sin`, quadratic `cos`, constant upright inertia denominator, linear viscous damping; no inter-sample motion, delays, dry friction, rail stops, or external forces.
2. **`PhysProof/Targets/NeuralControl/KernelReplay/CartPole4DCert.lean`** (`CIC_0`, `0` axioms):
   - Uses the identical `CartPoleZOHParams`, `pMat`, `cartpoleController`, `sublevelC = 107374`, `cTrap = 25166`, `rhoQ20 = 1015808` (`31/32`), `etaQ20 = 64`, `lamMinQ20 = 996147`, oblique transform `tMat`, `domainZ = [-377856, 377856]^4`, `ballZ = [-62464, 62464]^4`, and a `2,199`-leaf tree (`2,036` decrease, `162` outside, `1` inside, depth `26`). In Lean, `rfl` verifies the spec, ball trap, `tightest_path`, `6` representative paths, `3` negative controls (`1-LSB bias`, `1-LSB weight`, `passive u=0`), and tree geometry; full `2,199`-leaf replay ran in Python, whereas `CartPoleClosedLoop.lean` closes the whole basin algebraically in Lean.
3. **`campaigns/lyapunov_swingup_discovery.py`** (`acrobot_hybrid4d` & `toffoli3q6d`):
   - **Documented gap:** In `acrobot_hybrid4d`, Stage A checks exact `Q20` energy-pumping contraction over tiled `(e, w)` energy coordinates down to `e <= e_catch`, and Stage B verifies an upright `Aff4` catch controller inside `sublevel_c_q20`. **The hand-over from swinging to upright hold is NOT derived:** `handoff_v_upper_q20` is an unverified input parameter of the certificate (`"handoff_v_upper_recomputed": False`), and only its scalar inequality against `upright_sublevel_c_q20` is checked. Closing this end-to-end global swing-up + upright hold gap without an unproved hand-over assumption is the central goal of Round 9 SWING.
4. **`PhysProof/Targets/NeuralControl/DuffingCert/`** (`Spec.lean`, `Shard00.lean .. Shard15.lean`, `Assembly.lean`, `Theorem.lean`):
   - Full-leaf Lean kernel replay of a `2 -> 8 -> 1` `Q4.11` controller on a 2D local Duffing oscillator: **`592` cells across `16` zero-Mathlib shards** (`~37` leaves/shard), assembled with `0` axioms in `Assembly.lean` and linked to `ℝ` in `Theorem.lean` (`duffing_neural_zoh_practical_stability`).
   - **Sizing contrast for S3b:** Uncoarsened pendulum swing-up tubes from hanging still cover `~66,000–77,000` fine cells for a `64x64` network (over `110x` larger than `DuffingCert`'s `592` cells), motivating packed-`Nat` layer evaluation, mirror-symmetry halving, and adaptive block coarsening (Section 6).
5. **Prior local-stabilization honesty results (`GPU-2` & `ENGINE-2`):**
   - In `GPU-2` (`docs/research/2026-12-31_gpu2_local_rtx5090_receipt.md`), `0/36` neural controllers beat the best linear controller after linear-projection control. In `ENGINE-2` (`docs/research/2026-12-31_engine2_saturated_controller_receipt.md`), `1/5` plants showed a ReLU win over linear under coarse timestep far from rest. Near upright, linear control suffices; global swing-up under a weak motor (`|u| <= 0.4 < 1`) is qualitatively different because **no linear controller can swing up globally**, and by Bhat & Bernstein (2000) no continuous state-feedback law can globally stabilize a state space containing $S^1$.

### 1.2 Verified Literature & Licensing Audit (All Primary Records Opened)

Every reference below was opened directly via arXiv API, Crossref DOI API, OpenAlex, or upstream `LICENSE` before inclusion. `(abstract)` indicates that primary metadata and abstract were read; `(metadata via Crossref DOI)` indicates paywalled Elsevier articles whose bibliographic record was verified directly from Crossref.

1. **Bhat & Bernstein (2000)** *(metadata via Crossref DOI)*: Sanjay P. Bhat and Dennis S. Bernstein, *"A topological obstruction to continuous global stabilization of rotational motion and the unwinding phenomenon"*, *Systems & Control Letters*, Vol. 39, Issue 1, pp. 63–70, January 2000, DOI `10.1016/S0167-6911(99)00090-0`. Establishes the topological obstruction preventing continuous time-invariant feedback from globally asymptotically stabilizing an equilibrium on rotational manifolds such as $S^1$ / $SO(3)$, explaining why smooth single-output neural controllers hesitate along a switching cut between swinging left and swinging right, whereas discrete action selection among nine fixed torques bypasses the continuity obstruction.
2. **Åström & Furuta (2000)** *(metadata via Crossref DOI)*: K. J. Åström and K. Furuta, *"Swinging up a pendulum by energy control"*, *Automatica*, Vol. 36, Issue 2, pp. 287–295, February 2000, DOI `10.1016/S0005-1098(99)00140-5`. Classic energy-pumping swing-up control law; motivates our S2 hand-designed energy-pumping + linear catch + rest-kick competitor.
3. **Rungger & Zamani (2016)** *(abstract, Crossref + OpenAlex)*: Matthias Rungger and Majid Zamani, *"SCOTS: A Tool for the Synthesis of Symbolic Controllers"*, *Proceedings of the 19th International Conference on Hybrid Systems: Computation and Control* (HSCC '16, Vienna, Austria), pp. 99–104, April 2016, DOI `10.1145/2883817.2883834`. Abstraction-based / symbolic control via cell-to-cell over-approximated transition relations using Lipschitz growth bounds; our exact cell-transition reachability and invariance framework follows this paradigm while replacing floating-point estimates with exact integer arithmetic and Lean kernel soundness.
4. **Rouhling (2018)** *(abstract, Crossref + OpenAlex)*: Damien Rouhling, *"A formal proof in Coq of a control function for the inverted pendulum"*, *Proceedings of the 7th ACM SIGPLAN International Conference on Certified Programs and Proofs* (CPP '18, Los Angeles, CA, USA), pp. 28–41, January 2018, DOI `10.1145/3167101`. Machine-checked Coq proof of a hand-crafted inverted-pendulum controller; credited as prior formal-verification work on inverted-pendulum control.
5. **Dai et al. (2021)** *(abstract, arXiv)*: Hongkai Dai, Benoit Landry, Lujie Yang, Marco Pavone, and Russ Tedrake, *"Lyapunov-stable neural-network control"*, RSS July 2021, `arXiv:2109.14152v1`. Joint neural controller + neural Lyapunov synthesis verified via mixed-integer linear programming (MIP).
6. **Cyranka, Church, & Lessard (2023)** *(abstract, arXiv)*: Jacek Cyranka, Kevin E. M. Church, and Jean-Philippe Lessard, *"Worrisome Properties of Neural Network Controllers and Their Symbolic Representations"*, ECAI 2023 (*Frontiers in Artificial Intelligence and Applications*), DOI `10.3233/FAIA230311`, `arXiv:2307.15456v1`. Demonstrates via computer-assisted proofs that neural controllers with high mean return in simulation still harbor persistent low-return trajectories and bad periodic orbits — directly motivating why simulation rollouts decide nothing in SWING and why only exhaustive cell-level certification counts.
7. **Yang et al. (2024)** *(abstract, arXiv)*: Lujie Yang, Hongkai Dai, Zhouxing Shi, Cho-Jui Hsieh, Russ Tedrake, and Huan Zhang, *"Lyapunov-stable Neural Control for State and Output Feedback: A Novel Formulation"*, ICML 2024, `arXiv:2404.07956v2`. GPU-accelerated empirical falsification + branch-and-bound linear bound propagation for neural Lyapunov regions of attraction.
8. **Shi et al. (2024/2026)** *(abstract, arXiv)*: Zhouxing Shi, Haoyu Li, Cho-Jui Hsieh, and Huan Zhang, *"Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control"*, L4DC 2026, `arXiv:2411.18235v4`. Certified training (CT-BaB) that optimizes certified bounds directly during training to align training with test-time verification.
9. **Li et al. (2025)** *(abstract, arXiv)*: Haoyu Li, Xiangru Zhong, Bin Hu, and Huan Zhang, *"Two-Stage Learning of Stabilizing Neural Controllers via Zubov Sampling and Iterative Domain Expansion"*, NeurIPS 2025, `arXiv:2506.01356v2`. Two-stage Zubov sampling + iterative domain expansion with continuous-time $\alpha,\beta$-CROWN bound propagation.
10. **$\alpha,\beta$-CROWN License Verification:** Upstream `Verified-Intelligence/alpha-beta-CROWN` `LICENSE` (opened directly from raw repository file) is **BSD 3-Clause License** (`Copyright (C) 2021-2026 The α,β-CROWN Team`). **No dependency or code copy:** Round 9 SWING implements its own clean-room, pure-Python-stdlib (`[project].dependencies = []`) exact integer IBP and difference-logit verifier (`control/r9_swing/`) and imports neither $\alpha,\beta$-CROWN nor any GPL-licensed software.

**Omitted citations:** None of the requested references had to be omitted; all ten items were opened and verified from primary records (with paywall status explicitly marked above for the two Elsevier articles).

---

## 2. Exact Pendulum Specification & Wire Contract (`r9-swing-pendulum-v1`)

Every downstream lane — Checker A, Checker B, SWING-TRAIN, SWING-RIVALS, and Lean S3a/S3b — MUST implement this exact specification bit-for-bit so that Checker A and Checker B agree on **`100%` of cells**.

### 2.1 Continuous-Time Plant & Explicit Model Limits

On each zero-order-hold (ZOH) interval $[t_k, t_k + h]$ with $t_k = k h$ and exact rational step $h = 1/5 = 0.2$:
$$\theta'(t) = \omega(t), \qquad \omega'(t) = \sin(\theta(t)) + u_k + d(t), \qquad |d(t)| \le \delta,$$
where:
- **Angle convention:** $\theta = 0$ is **upright** (unstable equilibrium); $\theta = \pm \pi$ is **hanging still** (stable equilibrium).
- **Actuator set:** $K = 9$ fixed torques
  $$u_k = \frac{k - 4}{10} \in \left\{-\frac{4}{10}, -\frac{3}{10}, -\frac{2}{10}, -\frac{1}{10}, 0, \frac{1}{10}, \frac{2}{10}, \frac{3}{10}, \frac{4}{10}\right\} \qquad (k \in \{0, 1, \dots, 8\}).$$
  Because $|u_k| \le 0.4 < 1 = \max_\theta |\sin\theta|$, the motor cannot lift the pendulum directly from horizontal ($\theta = \pm\pi/2$) and must pump energy across multiple swings.
- **Adversarial bounded disturbance:** $d : \mathbb{R} \to \mathbb{R}$ is *any* function (no continuity assumption required beyond existence of the ODE derivatives `HasDerivAt`) satisfying $|d(t)| \le \delta$ for all $t$, including between decision instants. Primary S1 specification: **$\delta = 1/200 = 0.005$** (parameterized as exact rational $\delta = p_\delta / q_\delta \ge 1/200$).
- **State domain & periodic topology:**
  - Angle $\theta \in [-\pi, \pi)$ modulo $2\pi$ (canonical wrap $\operatorname{wrap}(\theta) \in [-\pi, \pi)$), with exact rational $\pi$ enclosure pinned globally as:
    $$\pi_{\text{lo}} = \frac{3{,}141{,}592}{10^6} < \pi < \frac{3{,}141{,}593}{10^6} = \pi_{\text{hi}}, \qquad \pi_{\text{mid}} = \frac{31{,}415{,}925}{10^7}, \qquad \pi_{\text{rad}} = \frac{5}{10^7}.$$
  - Angular velocity $\omega \in [-W, W]$ with exact rational $W = 5/2 = 2.5$.
- **Sensor rounding model:** At each decision time $t_k$, the controller receives a discrete sensor pair $(m, w_q)$ where:
  - Angle sensor: there exists a sensed angle $\hat{\theta}$ with $|\operatorname{wrap}(\hat{\theta} - \theta(t_k))| \le \rho_\theta = 1/2048\text{ rad}$, and $m \in \{0, \dots, M_{\text{trig}} - 1\}$ is any bin index whose closed bin $\overline{I_m} = [-\pi + m\frac{2\pi}{M_{\text{trig}}}, -\pi + (m+1)\frac{2\pi}{M_{\text{trig}}}]$ contains $\operatorname{wrap}(\hat{\theta})$ (covering all bin-boundary rounding conventions).
  - Velocity sensor: $w_q \in \mathbb{Z}$ satisfies $|w_q / 2048 - \omega(t_k) / W| \le \rho_\omega = 1/2048$ (equivalently $|\hat{\omega} - \omega(t_k)| \le W / 2048 = 5/4096 \approx 0.001221$).
- **Explicit model limits (MUST appear on every results page and receipt):** No viscous or dry friction, ideal instant-response ZOH motor with zero actuator lag or communication delay, exact fixed sample period $h = 0.2$, rigid massless rod in dimensionless units, sensor error bounded solely by $(\rho_\theta, \rho_\omega)$, and external disturbance bounded solely by $|d(t)| \le \delta$. No claim is made about physical hardware.

### 2.2 Verified `sin`/`cos` Lookup Table (`M_trig = 1600`, Q4.11)

- **Size & bin centers:** $M_{\text{trig}} = 1{,}600$ bins covering $[-\pi, \pi)$, with bin centers
  $$\phi_m = -\pi + \left(m + \frac{1}{2}\right)\frac{2\pi}{1600} = \pi \left(\frac{2m + 1}{1600} - 1\right) \qquad (m = 0, \dots, 1599).$$
  Note the exact mirror identity $\phi_{1599 - m} = -\phi_m$.
- **Integer storage:** Two signed integer arrays $S_{\text{tbl}}[0..1599], C_{\text{tbl}}[0..1599] \subset [-2048, 2048]$ (Q4.11 scale $2^{11} = 2048$). Canonical table values are $S_{\text{tbl}}[m] = \operatorname{round}(2048 \sin\phi_m)$, $C_{\text{tbl}}[m] = \operatorname{round}(2048 \cos\phi_m)$ with exact odd/even symmetry $S_{\text{tbl}}[1599 - m] = -S_{\text{tbl}}[m]$, $C_{\text{tbl}}[1599 - m] = C_{\text{tbl}}[m]$.
- **Mandatory exact rational Taylor verification (fail-closed in Checker A, Checker B, and Lean):**
  For EVERY $m \in \{0, \dots, 1599\}$, evaluate the exact rational degree-21 $\sin$ and degree-20 $\cos$ Taylor polynomials (`11` alternating terms) at $\hat{\phi}_m = \pi_{\text{mid}}(\frac{2m+1}{1600} - 1)$ with exact alternating remainder bounds $\text{rem}_{s,m}, \text{rem}_{c,m} < 10^{-10}$ and angle $\pi$-uncertainty $\Delta\phi_m = |\frac{2m+1}{1600} - 1| \cdot \pi_{\text{rad}} \le 5 \times 10^{-7}$. Both entries MUST satisfy:
  $$\left|\frac{S_{\text{tbl}}[m]}{2048} - \tilde{s}_m\right| + \text{rem}_{s,m} + \Delta\phi_m \le \frac{1}{4096} + \frac{1}{10^6}, \qquad \left|\frac{C_{\text{tbl}}[m]}{2048} - \tilde{c}_m\right| + \text{rem}_{c,m} + \Delta\phi_m \le \frac{1}{4096} + \frac{1}{10^6}.$$
  Pre-checked across all `1,600` canonical entries (`3,200` `sin`/`cos` values): maximum bound is `0.000244548 <= 0.000245141` (`100%` pass), and tampering ANY entry by `1` LSB away from the true value violates the inequality by at least `0.000243999` (all `3,200` away-from-true-value 1-LSB shifts fail; `8/3,200` half-integer-adjacent entries admit two valid integers both within `1/4096 + 10^-6`, preserving soundness; `C5` perturbs `S_tbl[800]` where `2048·sin(pi/1600) ≈ 4.021`).

### 2.3 Exact Q4.11 2-Hidden-Layer ReLU MLP Semantics

- **Parameters:** `q_shift = 11` (scale $S_q = 2048$). Weight matrices and biases are signed 16-bit integers in $[-32768, 32767]$:
  - Input: $z^{(0)} = (s_q, c_q, w_q) = (S_{\text{tbl}}[m], C_{\text{tbl}}[m], w_q) \in \mathbb{Z}^3$.
  - Hidden layer 1 ($H_0 = 3 \to H_1$): $W^{(1)} \in \mathbb{Z}^{H_1 \times 3}$, $b^{(1)} \in \mathbb{Z}^{H_1}$.
  - Hidden layer 2 ($H_1 \to H_2$): $W^{(2)} \in \mathbb{Z}^{H_2 \times H_1}$, $b^{(2)} \in \mathbb{Z}^{H_2}$.
  - Output layer ($H_2 \to 9$): $W^{(3)} \in \mathbb{Z}^{9 \times H_2}$, $b^{(3)} \in \mathbb{Z}^9$.
  - Total weight count: $N_w = 4 H_1 + (H_1 + 1) H_2 + 9 (H_2 + 1)$. For $(H_1, H_2) = (64, 64)$, $N_w = 5{,}001$ (`10,002` bytes as `int16`). For $(48, 48)$, $N_w = 2{,}985$; for $(32, 32)$, $N_w = 1{,}481$.
- **Exact integer forward evaluation:**
  - Hidden layers $l \in \{1, 2\}$:
    $$z^{(l)}_r = \max\!\left(0,\; \left\lfloor \frac{\sum_{c=0}^{H_{l-1}-1} W^{(l)}_{r,c} z^{(l-1)}_c + (b^{(l)}_r \ll 11)}{2048} \right\rfloor\right) \qquad (r = 0, \dots, H_l - 1).$$
    Here `>> 11` is exact floor division by `2048` (Python `// 2048` or `>> 11`; Lean `Int.ediv · 2048` or `Int.fdiv · 2048`). Because negative pre-activations clamp to `0`, for every integer $a$ this equals `(max(0, a)) >>> 11` in `Nat` arithmetic (enabling bit-exact packed-`Nat` Lean replay).
  - Output layer (no ReLU, no right shift):
    $$y_k = \sum_{c=0}^{H_2-1} W^{(3)}_{k,c} z^{(2)}_c + (b^{(3)}_k \ll 11) \qquad (k = 0, \dots, 8).$$
  - Action selection (**exact `smallest_index` tie-breaking**):
    $$k^*(z^{(0)}) = \min\left\{ k \in \{0, \dots, 8\} : \forall j \in \{0, \dots, 8\},\; y_k \ge y_j \right\}.$$
- **Optional mirror-paired symmetry (`mirror_paired: true`, even $H_1, H_2$):**
  Pairing hidden neurons $(2p, 2p+1)$ with:
  - $W^{(1)}_{2p+1} = (-W^{(1)}_{2p,0},\; +W^{(1)}_{2p,1},\; -W^{(1)}_{2p,2})$, $b^{(1)}_{2p+1} = b^{(1)}_{2p}$,
  - $W^{(2)}_{2p+1, 2q} = W^{(2)}_{2p, 2q+1}$, $W^{(2)}_{2p+1, 2q+1} = W^{(2)}_{2p, 2q}$, $b^{(2)}_{2p+1} = b^{(2)}_{2p}$,
  - $W^{(3)}_{8-k, 2q} = W^{(3)}_{k, 2q+1}$, $W^{(3)}_{8-k, 2q+1} = W^{(3)}_{k, 2q}$, $b^{(3)}_{8-k} = b^{(3)}_k$ for $k \in \{0..3\}$, and $W^{(3)}_{4, 2q} = W^{(3)}_{4, 2q+1}$,
  guarantees bit-for-bit $y_{8-k}(-s_q, c_q, -w_q) = y_k(s_q, c_q, w_q)$ for all inputs.
  - **Tie-breaking caution for mirror halving in Lean S3b:** Under `smallest_index`, an exact tie $y_j = y_k$ ($j < k$) breaks to $j$ on $C$, whereas on the mirrored cell $-C$ the mirrored tie $y_{8-j} = y_{8-k}$ has $8 - j > 8 - k$ and breaks to $8 - k$ instead of $8 - j$. Therefore:
    - Full-grid checkers (Checker A / Checker B) always check all cells using exact `smallest_index` (`lb(y_j - y_k) >= 0` for $j < k$, `> 0` for $j > k$).
    - Whenever Lean S3b halves the certificate via mirror symmetry, the half-plane Lean check uses the strictly stronger mirror-invariant elimination rule `lb(y_j - y_k) > 0` for all $j \ne k$ (which implies `smallest_index` elimination on BOTH $C$ and $-C$ simultaneously) AND verifies exact mirror-pairing of the weights and trig table.

### 2.4 Grid Partition, Exact `allowed(i, j)`, Exact Q30 Flow Box & Fixed Points

- **Uniform grid $(N_\theta, N_\omega)$** with $N_\theta \cdot N_\omega \le 400{,}000$ (both even, $N_\theta \mid M_{\text{trig}}$ or arbitrary even divisor):
  - **Primary S1 grid:** $(N_\theta, N_\omega) = (800, 480) = 384{,}000$ cells ($\Delta\theta = 2\pi / 800 \approx 0.007854\text{ rad}$, $\Delta\omega = 5 / 480 \approx 0.010417$).
  - **Coarse diagnostic / quick-training grid:** $(N_\theta, N_\omega) = (400, 240) = 96{,}000$ cells.
  - Cell $(i, j)$ ($0 \le i < N_\theta$, $0 \le j < N_\omega$) covers
    $$\theta \in \left[\pi\left(\frac{2i}{N_\theta} - 1\right),\; \pi\left(\frac{2(i+1)}{N_\theta} - 1\right)\right], \qquad \omega \in \left[-W + j\frac{2W}{N_\omega},\; -W + (j+1)\frac{2W}{N_\omega}\right].$$
    (An adaptive block covering $[i_0, i_1) \times [j_0, j_1)$ uses the exact union interval $[i_0 \to i_1] \times [j_0 \to j_1]$.)
- **Reachable sensor set for cell $(i, j)$ (exact rational):**
  - Angle trig-table indices $M_{\text{cell}}(i)$: every cyclic index $m \in \{0, \dots, 1599\}$ whose closed bin $\overline{I_m}$ intersects $[\theta_{\text{lo}} - \rho_\theta, \theta_{\text{hi}} + \rho_\theta] \pmod{2\pi}$. Using $\pi_{\text{lo}} = 3141592/10^6$ (conservative upper bound on $\rho_\theta / (2\pi) \le \rho_\theta / (2\pi_{\text{lo}})$):
    $$m_{\text{lo}} = \left\lfloor M_{\text{trig}} \left(\frac{i}{N_\theta} - \frac{\rho_\theta}{2\pi_{\text{lo}}}\right)\right\rfloor, \qquad m_{\text{hi}} = \left\lfloor M_{\text{trig}} \left(\frac{i+1}{N_\theta} + \frac{\rho_\theta}{2\pi_{\text{lo}}}\right)\right\rfloor,$$
    $$M_{\text{cell}}(i) = \{m \bmod M_{\text{trig}} : m_{\text{lo}} \le m \le m_{\text{hi}}\}.$$
    For $(N_\theta, M_{\text{trig}}) = (800, 1600)$ and $\rho_\theta = 1/2048$, $M_{\text{trig}} \frac{\rho_\theta}{2\pi_{\text{lo}}} \approx 0.12434 \in (0, 1)$, so $M_{\text{cell}}(i) = \{(2i-1)\bmod 1600,\; 2i,\; 2i+1,\; (2i+2)\bmod 1600\}$ (always exactly `4` indices).
  - Quantized velocity interval (exact rational floor/ceil, **unclamped** $w_q \in [-2049, 2049]$ — no clamping to $[-2048, 2048]$, matching $|w_q / 2048 - \omega / W| \le 1/2048$):
    $$w_{q,\min}(j) = \left\lfloor 2048\left(\frac{\omega_{\text{lo}}(j)}{W} - \rho_\omega\right)\right\rfloor, \qquad w_{q,\max}(j) = \left\lceil 2048\left(\frac{\omega_{\text{hi}}(j)}{W} + \rho_\omega\right)\right\rceil.$$
    For $N_\omega = 480$, $w_{q,\max} - w_{q,\min} + 1 \in \{11, 12\}$ integers.
- **Exact integer IBP & difference-logit bounding for `allowed(i, j)`:**
  Given an integer input box $[\underline{z}^{(0)}, \overline{z}^{(0)}] \subset \mathbb{Z}^3$:
  - Hidden layers $l = 1, 2$ (exact integer arithmetic, zero float):
    $$\underline{a}^{(l)}_r = (b^{(l)}_r \ll 11) + \sum_c \Big(\max(W^{(l)}_{r,c}, 0)\underline{z}^{(l-1)}_c + \min(W^{(l)}_{r,c}, 0)\overline{z}^{(l-1)}_c\Big),$$
    $$\overline{a}^{(l)}_r = (b^{(l)}_r \ll 11) + \sum_c \Big(\max(W^{(l)}_{r,c}, 0)\overline{z}^{(l-1)}_c + \min(W^{(l)}_{r,c}, 0)\underline{z}^{(l-1)}_c\Big),$$
    $$\underline{z}^{(l)}_r = \max\!\left(0,\; \lfloor \underline{a}^{(l)}_r / 2048 \rfloor\right), \qquad \overline{z}^{(l)}_r = \max\!\left(0,\; \lfloor \overline{a}^{(l)}_r / 2048 \rfloor\right).$$
  - Exact difference-logit lower bound for every ordered pair $(j, k)$ ($j \ne k$) using $d_{j,k} = W^{(3)}_j - W^{(3)}_k$ and $\Delta b_{j,k} = (b^{(3)}_j - b^{(3)}_k) \ll 11$:
    $$\operatorname{lb}(y_j - y_k) = \Delta b_{j,k} + \sum_{c=0}^{H_2-1} \Big(\max(d_{j,k,c}, 0)\underline{z}^{(2)}_c + \min(d_{j,k,c}, 0)\overline{z}^{(2)}_c\Big).$$
  - Action $k$ is ruled out on the box iff there exists $j \ne k$ with $(j < k \wedge \operatorname{lb}(y_j - y_k) \ge 0)$ or $(j > k \wedge \operatorname{lb}(y_j - y_k) > 0)$.
  - **Deterministic `ibp_mode` pinned in the certificate JSON** (so Checker A and Checker B run the exact same deterministic operator and agree on `100%` of cells):
    1. `"box_ibp"` *(primary S1 & S3b mode)*: single box $[\min_{m \in M_{\text{cell}}} S_{\text{tbl}}[m], \max S_{\text{tbl}}[m]] \times [\min C_{\text{tbl}}[m], \max C_{\text{tbl}}[m]] \times [w_{q,\min}, w_{q,\max}]$.
    2. `"per_m_ibp"` *(pre-registered deterministic refinement mode)*: union over each $m \in M_{\text{cell}}$ of IBP on exact point $(S_{\text{tbl}}[m], C_{\text{tbl}}[m])$ times $[w_{q,\min}, w_{q,\max}]$ (`4` 1D passes per cell; zero $(s, c)$ relaxation looseness).
    3. `"exact_enum"` *(exact finite-input ceiling)*: exact union of $k^*(S_{\text{tbl}}[m], C_{\text{tbl}}[m], w_q)$ over all $(m, w_q) \in M_{\text{cell}} \times [w_{q,\min}, w_{q,\max}]$ (at most `48` integer triples per cell; mathematically identical to `"box_ibp"` split to singletons).
    Every trained network is evaluated under `"box_ibp"` first; if `"per_m_ibp"` or `"exact_enum"` is additionally reported, the exact `ibp_mode` is pinned in the JSON header and disclosed in every table (never substituted silently).

- **Exact Q30 4-substep Taylor-3 + Cosh/Sinh Gronwall flow box (`h = 1/5`, `4` substeps $\tau = 1/20$):**
  To guarantee bit-exact agreement between Checker A, Checker B, and Lean S3a/S3b with zero floating-point arithmetic, all flow arithmetic uses fixed-point integers scaled by $Q_{30} = 2^{30} = 1{,}073{,}741{,}824$ with explicit outward rounding:
  - **Pinned exact Q30 constants & bit-symmetric arithmetic (independently proved sound in S3a):**
    - Sign-symmetric integer division truncating toward zero (`b > 0`): $\operatorname{tdiv}(a, b) := \lfloor a / b \rfloor$ if $a \ge 0$ else $-\lfloor (-a) / b \rfloor$ (Lean `Int.tdiv`, satisfying $\operatorname{tdiv}(-a, b) = -\operatorname{tdiv}(a, b)$ identically), and $\operatorname{qmul}(a, b) := \operatorname{tdiv}(a \cdot b, 2^{30})$.
    - `PI_LO_Q30 = 3373258724`, `PI_HI_Q30 = 3373259799`, `PI_MID_Q30 = 3373259262`, `HALF_PI_Q30 = 1686629631` ($= \texttt{PI\_MID\_Q30} / 2$ exact), `PI_RAD_Q30 = 538` (satisfying `PI_LO_Q30 / 2^30 <= pi_lo < pi < pi_hi <= PI_HI_Q30 / 2^30`).
    - `COSH_TAU_Q30 = 1075084281` ($> \cosh(1/20)$), `SINH_TAU_Q30 = 53709464` ($> \sinh(1/20)$), `COSH_TAU_MINUS1_Q30 = 1342457` ($= \texttt{COSH\_TAU\_Q30} - 2^{30} > \cosh(1/20) - 1$).
    - **Canonical sign-symmetric Q30 `sin`/`cos` routine (`sin_cos_q30(x)`):**
      For $x < 0$, return $(-\hat{s}, \hat{c})$ from `sin_cos_q30(-x)`. For $x \ge 0$, let quadrant $q = (x + (\texttt{HALF\_PI\_Q30} \gg 1)) \mathbin{//} \texttt{HALF\_PI\_Q30}$ (assert fail-closed $q \le 3$), residual $r = x - q \cdot \texttt{HALF\_PI\_Q30}$, $r_2 = \operatorname{qmul}(r, r)$, and evaluate the exact degree-7 $\sin$ / degree-8 $\cos$ Horner chain with pinned reciprocal-factorial Q30 constants `C_INV2 = 536870912`, `C_INV6 = 178956971`, `C_INV24 = 44739243`, `C_INV120 = 8947849`, `C_INV720 = 1491308`, `C_INV5040 = 213044`, `C_INV40320 = 26631`:
      - $s_r = r - \operatorname{qmul}\!\big(r,\; \operatorname{qmul}(r_2,\; \texttt{C\_INV6} - \operatorname{qmul}(r_2,\; \texttt{C\_INV120} - \operatorname{qmul}(r_2, \texttt{C\_INV5040})))\big)$,
      - $c_r = 2^{30} - \operatorname{qmul}\!\big(r_2,\; \texttt{C\_INV2} - \operatorname{qmul}(r_2,\; \texttt{C\_INV24} - \operatorname{qmul}(r_2,\; \texttt{C\_INV720} - \operatorname{qmul}(r_2, \texttt{C\_INV40320})))\big)$,
      - Rotate by $q \bmod 4$: `0 -> (s_r, c_r)`, `1 -> (c_r, -s_r)`, `2 -> (-s_r, -c_r)`, `3 -> (-c_r, s_r)`.
      Across all $x$ with $q \le 3$ ($|x| \le 5.4978$), max error vs real $\sin, \cos$ is $\le 4.74 \times 10^{-7}$ (and $\le 1.1 \times 10^{-6} < \varepsilon_{\text{trig}} = 2 \times 10^{-6}$ using only $3.141592 < \pi < 3.141593$), and `sin_cos_q30(-x) == (-s, c)` holds bit-for-bit.
    - Substep Taylor-3 + trig + Q30-rounding center error bounds (valid whenever $|c_{\omega,s}| \le 2.73$, i.e. `2931315179` in Q30, checked fail-closed at every substep so $|\tilde{\omega}(t)| \le 14/5 = 2.8$ throughout $[0, \tau]$):
      - `R_TH_SUB_Q30 = 3200` ($\approx 2.980 \times 10^{-6} > 2.424 \times 10^{-6}$ exact bound),
      - `R_W_SUB_Q30 = 12000` ($\approx 1.118 \times 10^{-5} > 9.631 \times 10^{-6}$ exact bound).
    - Inter-sample $C^2$ chord-sag constants on $\tau = 1/20$ (bounding the smooth $d = 0$ reference trajectory $(\tilde{\theta}_s, \tilde{\omega}_s)$, where $|\tilde{\theta}_s''| \le 7/5$ and $|\tilde{\omega}_s''| = |\cos(\tilde{\theta}_s)\,\tilde{\omega}_s| \le |c_{\omega,s}| + 7/100$, while arbitrary non-differentiable $d(t)$ with $|d(t)| \le \delta$ and Taylor endpoint rounding are absorbed inside Gronwall $r_{\theta,s+1}, r_{\omega,s+1}$):
      - `SAG_TH_Q30 = 469763` ($> \frac{\tau^2}{8} \cdot \frac{7}{5} = 4.375 \times 10^{-4}$),
      - Per-substep `sag_w_q30(s) = ceil((|c_w,s| + 75161928) / 3200)` (since $\frac{7}{5}\tau = \frac{7}{100} \le 75161928 / 2^{30}$ and $\frac{\tau^2}{8} = \frac{1}{3200}$; upper-bounded universally by `939525 / 2^30 ≈ 8.75 × 10^-4`, and $\approx 1.3 \times 10^{-4}$ inside the upright stay box).
  - **Initial cell & adaptive-block enclosure ($s = 0$, bit-for-bit mirror-symmetric):**
    - For a single cell $(i, j)$ (special case $i_0 = i, i_1 = i+1, j_0 = j, j_1 = j+1$):
      - $c_{\theta,0} = \operatorname{tdiv}(\texttt{PI\_MID\_Q30} \cdot (2i + 1 - N_\theta), N_\theta)$, $r_{\theta,0} = \lceil \texttt{PI\_HI\_Q30} / N_\theta \rceil + \texttt{PI\_RAD\_Q30} + 1$,
      - $c_{\omega,0} = \operatorname{tdiv}(W_{q30} \cdot (2j + 1 - N_\omega), N_\omega)$ (with $W_{q30} = 2{,}684{,}354{,}560$), $r_{\omega,0} = \lceil W_{q30} / N_\omega \rceil + 1$.
    - For an adaptive block covering $[i_0, i_1) \times [j_0, j_1)$ ($0 \le i_0 < i_1 \le N_\theta$, $0 \le j_0 < j_1 \le N_\omega$):
      - $c_{\theta,0} = \operatorname{tdiv}(\texttt{PI\_MID\_Q30} \cdot (i_0 + i_1 - N_\theta), N_\theta)$, $r_{\theta,0} = \lceil \texttt{PI\_HI\_Q30} \cdot (i_1 - i_0) / N_\theta \rceil + \texttt{PI\_RAD\_Q30} + 1$,
      - $c_{\omega,0} = \operatorname{tdiv}(W_{q30} \cdot (j_0 + j_1 - N_\omega), N_\omega)$, $r_{\omega,0} = \lceil W_{q30} \cdot (j_1 - j_0) / N_\omega \rceil + 1$.
  - **Substep update ($s = 0, 1, 2, 3$, bit-for-bit mirror-symmetric; initialize hull accumulators to $\theta_{\text{hull,lo}} = +\infty, \theta_{\text{hull,hi}} = -\infty, \omega_{\text{hull,lo}} = +\infty, \omega_{\text{hull,hi}} = -\infty$):**
    1. Fail-closed return `oob = true` if $|c_{\omega,s}| > 2{,}931{,}315{,}179$ or quadrant $q > 3$.
    2. Compute $(\hat{s}_s, \hat{c}_s) = \texttt{sin\_cos\_q30}(c_{\theta,s})$ and $u_q = \operatorname{tdiv}((k - 4) \cdot 2^{30}, 10)$; evaluate the exact canonical Taylor-3 center step (exact divisors $\tau^{-1} = 20$, $2\tau^{-2} = 800$, $6\tau^{-3} = 48{,}000$):
       - $a_1 = \hat{s}_s + u_q$, $a_2 = \operatorname{qmul}(\hat{c}_s, c_{\omega,s})$, $w_2 = \operatorname{qmul}(c_{\omega,s}, c_{\omega,s})$, $a_3 = -\operatorname{qmul}(\hat{s}_s, w_2) + \operatorname{qmul}(\hat{c}_s, a_1)$,
       - $c_{\theta,s+1} = c_{\theta,s} + \operatorname{tdiv}(c_{\omega,s}, 20) + \operatorname{tdiv}(a_1, 800) + \operatorname{tdiv}(a_2, 48000)$,
       - $c_{\omega,s+1} = c_{\omega,s} + \operatorname{tdiv}(a_1, 20) + \operatorname{tdiv}(a_2, 800) + \operatorname{tdiv}(a_3, 48000)$.
       This satisfies $(c_{\theta,s+1}, c_{\omega,s+1})(-c_{\theta,s}, -c_{\omega,s}, 8 - k) = -(c_{\theta,s+1}, c_{\omega,s+1})(c_{\theta,s}, c_{\omega,s}, k)$ bit-for-bit, with total truncation + rounding slack strictly absorbed inside `R_TH_SUB_Q30` and `R_W_SUB_Q30`.
    3. Propagate Gronwall radii (with exact Q30 `delta_q30 = ceil(delta * 2^30)`):
       $$r_{\theta, s+1} = \left\lceil \frac{r_{\theta,s} \cdot \texttt{COSH\_TAU\_Q30} + r_{\omega,s} \cdot \texttt{SINH\_TAU\_Q30} + \delta_{q30} \cdot \texttt{COSH\_TAU\_MINUS1\_Q30}}{2^{30}} \right\rceil + \texttt{R\_TH\_SUB\_Q30},$$
       $$r_{\omega, s+1} = \left\lceil \frac{r_{\theta,s} \cdot \texttt{SINH\_TAU\_Q30} + r_{\omega,s} \cdot \texttt{COSH\_TAU\_Q30} + \delta_{q30} \cdot \texttt{SINH\_TAU\_Q30}}{2^{30}} \right\rceil + \texttt{R\_W\_SUB\_Q30}.$$
    4. Update continuous-time inter-sample hull over $s \in \{0, 1, 2, 3\}$ (for $t \in [s\tau, (s+1)\tau]$; `SAG_TH_Q30` and `sag_w_q30(s)` bound the $C^2$ chord-sag of the smooth $d = 0$ reference trajectory $(\tilde{\theta}_s, \tilde{\omega}_s)$ where $|\tilde{\omega}_s''| = |\cos(\tilde{\theta}_s)\,\tilde{\omega}_s| \le |c_{\omega,s}| + 7/100$, while arbitrary non-differentiable $d(t)$ with $|d(t)| \le \delta$ and Taylor endpoint rounding stay inside Gronwall $r_{\theta,s+1}, r_{\omega,s+1}$):
       $$\theta_{\text{hull,lo}} = \min\big(\theta_{\text{hull,lo}},\; \min(c_{\theta,s}, c_{\theta,s+1}) - r_{\theta,s+1} - \texttt{SAG\_TH\_Q30}\big),$$
       $$\theta_{\text{hull,hi}} = \max\big(\theta_{\text{hull,hi}},\; \max(c_{\theta,s}, c_{\theta,s+1}) + r_{\theta,s+1} + \texttt{SAG\_TH\_Q30}\big),$$
       $$\omega_{\text{hull,lo}} = \min\big(\omega_{\text{hull,lo}},\; \min(c_{\omega,s}, c_{\omega,s+1}) - r_{\omega,s+1} - \text{sag}_{\omega,s}\big),$$
       $$\omega_{\text{hull,hi}} = \max\big(\omega_{\text{hull,hi}},\; \max(c_{\omega,s}, c_{\omega,s+1}) + r_{\omega,s+1} + \text{sag}_{\omega,s}\big).$$
  - **Endpoint conversion to target cells (at $s = 4$, $t = 0.2$, exact integer & mirror-symmetric):**
    - Unwrapped endpoint intervals: $[\theta_{\text{end,lo}}, \theta_{\text{end,hi}}] = [c_{\theta,4} - r_{\theta,4}, c_{\theta,4} + r_{\theta,4}]$, $[\omega_{\text{end,lo}}, \omega_{\text{end,hi}}] = [c_{\omega,4} - r_{\omega,4}, c_{\omega,4} + r_{\omega,4}]$ (always strictly non-degenerate since $r_{\theta,4}, r_{\omega,4} > 0$).
    - **Velocity out-of-box guard:** If $\omega_{\text{end,lo}} < -W_{q30}$ or $\omega_{\text{end,hi}} > W_{q30}$ ($W_{q30} = 2{,}684{,}354{,}560$), flag `oob = true` (transition FORBIDDEN). Otherwise touched velocity rows are exact integer floor/ceil:
      $$j_{\text{lo}} = \left\lfloor \frac{N_\omega (\omega_{\text{end,lo}} + W_{q30})}{2 W_{q30}} \right\rfloor, \qquad j_{\text{hi}} = \left\lceil \frac{N_\omega (\omega_{\text{end,hi}} + W_{q30})}{2 W_{q30}} \right\rceil - 1,$$
      guaranteeing $0 \le j_{\text{lo}} \le j_{\text{hi}} \le N_\omega - 1$, full closed-interval coverage of $[\omega_{\text{end,lo}}, \omega_{\text{end,hi}}]$, and exact mirror symmetry $(j_{\text{lo}}', j_{\text{hi}}') = (N_\omega - 1 - j_{\text{hi}}, N_\omega - 1 - j_{\text{lo}})$.
    - **Sign-aware angle wrap-around to cyclic columns:** Using exact integer Euclidean floor/ceil with `PI_LO_Q30` and `PI_HI_Q30`:
      - $p_{\text{lo}} = \left\lfloor \frac{N_\theta(\texttt{PI\_HI\_Q30} + \theta_{\text{end,lo}})}{2\,\texttt{PI\_HI\_Q30}} \right\rfloor$ if $\theta_{\text{end,lo}} \ge 0$ else $\left\lfloor \frac{N_\theta(\texttt{PI\_LO\_Q30} + \theta_{\text{end,lo}})}{2\,\texttt{PI\_LO\_Q30}} \right\rfloor$,
      - $p_{\text{hi}} = \left\lceil \frac{N_\theta(\texttt{PI\_LO\_Q30} + \theta_{\text{end,hi}})}{2\,\texttt{PI\_LO\_Q30}} \right\rceil - 1$ if $\theta_{\text{end,hi}} \ge 0$ else $\left\lceil \frac{N_\theta(\texttt{PI\_HI\_Q30} + \theta_{\text{end,hi}})}{2\,\texttt{PI\_HI\_Q30}} \right\rceil - 1$,
      - Touched angle columns are $\{p \bmod N_\theta : p_{\text{lo}} \le p \le p_{\text{hi}}\}$ (capped at all $N_\theta$ columns if $p_{\text{hi}} - p_{\text{lo}} + 1 \ge N_\theta$), satisfying full closed-interval coverage for all $\pi \in [\pi_{\text{lo}}, \pi_{\text{hi}}]$ and exact mirror symmetry.

- **Exact regions (closed `<=`/`>=` rational inequalities), reachability least fixed point, stay-at-top greatest fixed point & reachable tube:**
  Let $\alpha_{\text{lo}}(i) = \frac{2i}{N_\theta} - 1$, $\alpha_{\text{hi}}(i) = \frac{2(i+1)}{N_\theta} - 1$, $\omega_{\text{lo}}(j) = -W + j\frac{2W}{N_\omega}$, $\omega_{\text{hi}}(j) = -W + (j+1)\frac{2W}{N_\omega}$.
  - **`StartCells` (over-approximates $|\operatorname{wrap}(\theta - \pi)| \le r_{\text{start}}, |\omega| \le r_{\text{start}}$ with $r_{\text{start}} = 1/20$ using $\pi_{\text{lo}}$):**
    $(i, j) \in \texttt{StartCells}$ iff $\big(i \cdot \frac{2\pi_{\text{lo}}}{N_\theta} \le r_{\text{start}} \;\vee\; (N_\theta - 1 - i) \cdot \frac{2\pi_{\text{lo}}}{N_\theta} \le r_{\text{start}}\big) \;\wedge\; \big(\omega_{\text{hi}}(j) \ge -r_{\text{start}} \;\wedge\; \omega_{\text{lo}}(j) \le r_{\text{start}}\big)$.
    On `(800, 480)`, $i \in \{0..6\} \cup \{793..799\}$, $j \in \{235..244\}$ (`140` cells, exact mirror-symmetric).
  - **`TargetCells` (under-approximates $|\theta| \le r_{\text{tgt}}, |\omega| \le r_{\text{tgt}}$ with $r_{\text{tgt}} = 3/20$ using $\pi_{\text{hi}}$):**
    $(i, j) \in \texttt{TargetCells}$ iff $\max(|\alpha_{\text{lo}}(i)|, |\alpha_{\text{hi}}(i)|) \cdot \pi_{\text{hi}} \le r_{\text{tgt}} \;\wedge\; \omega_{\text{lo}}(j) \ge -r_{\text{tgt}} \;\wedge\; \omega_{\text{hi}}(j) \le r_{\text{tgt}}$.
    On `(800, 480)`, $i \in [381..418]$, $j \in [226..253]$ (`1,064` cells, exact mirror-symmetric).
  - **`TargetHitCells` (over-approximates $|\theta| \le r_{\text{tgt}}, |\omega| \le r_{\text{tgt}}$ using $\pi_{\text{lo}}$):**
    $(i, j) \in \texttt{TargetHitCells}$ iff $\big(\alpha_{\text{hi}}(i) \cdot \pi_{\text{lo}} \ge -r_{\text{tgt}} \;\wedge\; \alpha_{\text{lo}}(i) \cdot \pi_{\text{lo}} \le r_{\text{tgt}}\big) \;\wedge\; \big(\omega_{\text{hi}}(j) \ge -r_{\text{tgt}} \;\wedge\; \omega_{\text{lo}}(j) \le r_{\text{tgt}}\big)$.
    On `(800, 480)`, $i \in [380..419]$, $j \in [225..254]$ (`1,200` cells, exact mirror-symmetric; strictly contains `TargetCells`).
  - **`StayOuterCells` (under-approximates $|\theta| \le r_{\text{stay}}, |\omega| \le r_{\text{stay}}$ with $r_{\text{stay}} = 3/10$ using $\pi_{\text{hi}}$):**
    $(i, j) \in \texttt{StayOuterCells}$ iff $\max(|\alpha_{\text{lo}}(i)|, |\alpha_{\text{hi}}(i)|) \cdot \pi_{\text{hi}} \le r_{\text{stay}} \;\wedge\; \omega_{\text{lo}}(j) \ge -r_{\text{stay}} \;\wedge\; \omega_{\text{hi}}(j) \le r_{\text{stay}}$.
    On `(800, 480)`, $i \in [362..437]$, $j \in [212..267]$ (`4,256` cells, exact mirror-symmetric).
  - **Reachability least fixed point (strictly decreasing step rank):**
    Initialize $\text{rank}_0(c) = 0$ for $c \in \texttt{TargetCells}$ and $\infty$ otherwise. At iteration $r = 1, 2, \dots$: cell $c$ gets $\text{rank}(c) = r$ iff $\text{rank}(c) = \infty$, $\texttt{allowed}(c) \neq \emptyset$, and for **every** $k \in \texttt{allowed}(c)$, transition $(c, k)$ has `oob = false` and **every** touched endpoint cell $c'$ already has $\text{rank}(c') < r$. Iterate to fixed point (`rank[next] < rank[cur]` guarantees acyclicity and termination in $\le r$ decisions).
  - **Stay-at-top greatest fixed point (continuous-time forward invariance):**
    Initialize $S_0 = \texttt{StayOuterCells}$. Iterate $S_{t+1} = \{c \in S_t : \texttt{allowed}(c) \neq \emptyset \wedge \forall k \in \texttt{allowed}(c),\; \neg\texttt{oob}(c,k) \wedge \texttt{end\_cells}(c,k) \subseteq S_t \wedge |\theta_{\text{hull}}(c,k)| \le \frac{3}{10} \wedge |\omega_{\text{hull}}(c,k)| \le \frac{3}{10}\}$ (checked in Q30 with `0.3_q30 = floor(3 * 2^30 / 10) = 322122547`) until $S_{t+1} = S_t = \texttt{StayInv}$.
    **Stay-at-top passes iff `TargetHitCells ⊆ StayInv`** (guaranteeing that every real state in $|\theta - 2\pi n| \le 3/20, |\omega| \le 3/20$ — and therefore every trajectory arriving in `TargetCells` at integer winding $n \in \mathbb{Z}$ — stays strictly inside $|\theta(t) - 2\pi n| \le 3/10, |\omega(t)| \le 3/10$ for the SAME integer $n$ and ALL continuous real times $t \ge t_{\text{arr}}$!).
  - **Canonical `tube_from_start_cells` BFS definition:**
    If `not start_box_all_good`, set `tube_from_start_cells = 0`. Otherwise run BFS initialized with `visited = StartCells`, `queue = StartCells`: pop cell `c`; if `c in TargetCells`, do NOT expand its outgoing transitions (it remains counted in `visited`); else for every `k in allowed(c)` and every touched endpoint cell `c' in end_cells(c, k)`, if `c' not in visited`, insert `c'` into `visited` and `queue`. Report `tube_from_start_cells = |visited|`.

### 2.5 Canonical JSON Wire Contract (`r9-swing-pendulum-v1`)

All pendulum controllers, certificates, and checker outputs exchange a canonical deterministic JSON artifact with `schema = "r9-swing-pendulum-v1"` (sorted keys, UTF-8, zero NaN/Inf, zero PII/paths):

```json
{
  "schema": "r9-swing-pendulum-v1",
  "plan_commit": "<7..40-char git sha of this plan>",
  "plant": {
    "h_num": 1, "h_den": 5, "substeps": 4,
    "w_max_num": 5, "w_max_den": 2,
    "delta_num": 1, "delta_den": 200,
    "torques_num": [-4, -3, -2, -1, 0, 1, 2, 3, 4], "torques_den": 10,
    "rho_theta_num": 1, "rho_theta_den": 2048,
    "rho_omega_num": 1, "rho_omega_den": 2048,
    "pi_lo_num": 3141592, "pi_hi_num": 3141593, "pi_den": 1000000,
    "q_flow_shift": 30
  },
  "grid": {
    "n_theta": 800, "n_omega": 480,
    "start_radius_num": 1, "start_radius_den": 20,
    "target_radius_num": 3, "target_radius_den": 20,
    "stay_radius_num": 3, "stay_radius_den": 10
  },
  "trig_table": {
    "m_trig": 1600, "q_shift": 11,
    "sin_q": ["<1600 ints>"], "cos_q": ["<1600 ints>"],
    "sha256": "<hex>"
  },
  "controller": {
    "kind": "mlp_q411 | hand_energy | full_lut | coarse_lut | decision_tree",
    "ibp_mode": "box_ibp | per_m_ibp | exact_enum",
    "q_shift": 11, "tie_break": "smallest_index",
    "mirror_paired": true,
    "weight_count": 5001, "controller_bytes": 10002, "total_bytes_incl_trig": 16402,
    "payload": { "...": "exact integer matrices / tree / lut" },
    "sha256": "<hex>"
  },
  "verdict_report": {
    "checker_id": "checker_a | checker_b",
    "trig_table_ok": true,
    "good_cells": 0, "total_cells": 384000, "good_fraction_num": 0, "good_fraction_den": 384000,
    "start_box_all_good": false, "start_box_good_cells": 0, "start_box_total_cells": 140,
    "max_rank_overall": 0, "max_rank_start_box": 0,
    "stay_inv_cells": 0, "stay_covers_target_hit": false,
    "tube_from_start_cells": 0,
    "cell_mask_sha256": "<sha256 of packed per-cell (good, rank, stay) bytes>",
    "allowed_mask_sha256": "<sha256 of packed per-cell 9-bit allowed bitmasks>"
  }
}
```

Checker A and Checker B achieve **100% agreement** iff `trig_table_ok`, `good_cells`, `start_box_all_good`, `max_rank_overall`, `stay_inv_cells`, `stay_covers_target_hit`, `tube_from_start_cells`, `cell_mask_sha256`, AND `allowed_mask_sha256` match identically. Canonical digest byte layouts (row-major order `for i in 0..n_theta-1: for j in 0..n_omega-1:`):
- `cell_mask_sha256`: SHA-256 of `n_theta * n_omega` records, each `4` bytes little-endian (`<BBH`: `good ∈ {0,1}`, `stay_inv ∈ {0,1}`, `rank ∈ [0, 65534]` or `65535` for $\infty$).
- `allowed_mask_sha256`: SHA-256 of `n_theta * n_omega` records, each `2` bytes little-endian (`<H`: 9-bit bitmask $\sum_{k \in \texttt{allowed}(i,j)} 2^k \in [0, 511]$).

**Mandatory Dual Entrypoints & Pre-S3a Independent Real-ODE Audit:**
- **Entrypoint 1 (`evaluate_controller`):** Given a `r9-swing-pendulum-v1` artifact (plant, grid, trig table, controller), independently validates the trig table, computes `allowed(i, j)` and exact Q30 flow boxes, runs the least/greatest fixed points and `tube_from_start_cells` BFS, and emits the full `verdict_report` and canonical byte masks.
- **Entrypoint 2 (`verify_certificate`):** Given an artifact PLUS a supplied `(good, stay_inv, rank)` table and hashes (`trig_table.sha256`, `controller.sha256`, `cell_mask_sha256`, `allowed_mask_sha256`), checks fail-closed that (1) all hashes match the payload bytes, (2) `trig_table_ok = true`, (3) every cell with `good = 1` has `rank = 0` (`c in TargetCells`) or `allowed(c) != empty` and every `k in allowed(c)` has `oob = false` and every touched endpoint cell `c'` has `good = 1` and `rank[c'] < rank[c]`, and (4) every cell with `stay_inv = 1` lies in `StayOuterCells`, has `allowed(c) != empty`, and every `k in allowed(c)` has `oob = false`, `end_cells(c, k) ⊆ stay_inv`, and inter-sample hull inside `[-0.3, 0.3]^2`.
- **Pre-S3a Shared-Spec Guard (Mandatory in Checker B's test suite):** Because Checker A and Checker B share the same Q30 flow specification, Checker B's test suite MUST include an independent high-order RK4 / interval real-ODE containment audit across `>= 1,000` cells covering the interior grid, `+-pi` seam, boundary `|omega| ≈ 2.5`, and `StayOuterCells`, testing extremal cell corners + midpoints under both constant ($d(t) \equiv \pm\delta$) and bang-bang switching ($d(t) = \pm\delta$ flipping at substep midpoints) disturbances across all `9` torques, and asserting **`0` endpoint or inter-sample containment violations** against the Q30 flow boxes.

---

## 3. Pre-Registered Pass Marks (S1–S5)

No pass mark, architecture list, seed list, tuning budget, or stopping rule may be edited after observing live or pilot numbers. Any bug fix to a broken check preserves the old version visibly and marks dependent numbers as `"changed after a first look"`.

| Mark | Pre-Registered Pass Criterion | Evidence Grade When Met |
| :--- | :--- | :--- |
| **S1** | A Q4.11 2-hidden-layer ReLU MLP with **$\le 5{,}001$ total weights** passes on a grid with **$N_\theta \cdot N_\omega \le 400{,}000$** (primary `(800, 480) = 384,000`) and disturbance **$\delta \ge 1/200 = 0.005$**: (1) `trig_table_ok = true`, (2) **all `140/140` `StartCells`** around hanging still ($\pm 0.05$) are good, (3) **$\ge 85.0\%$** of all grid cells (`>= 326,400 / 384,000`) are good, (4) **`StayInv` covers all `1,200/1,200` `TargetHitCells`** with both endpoint and continuous-time inter-sample bounds strictly within $|\theta(t)|, |\omega(t)| \le 0.3$, and (5) **Checker A and Checker B agree on `100%` of cells** (`cell_mask_sha256` and `allowed_mask_sha256` identical). | Checked by two independent exact-integer programs (`computed_not_proved` until S3a+S3b) |
| **S2** | All four competitor classes (Section 4) evaluated on the **exact same `(800, 480)` grid, exact same quantized sensor model, exact same Q30 flow boxes, exact same $\delta = 0.005$, exact same reach + stay-at-top check**, and **fixed logged tuning budget of `20` trials per parameterized class** (all `20` trials recorded). Full comparison table published regardless of winner. **If the hand-designed rule passes S1, the headline MUST NOT claim "networks are better".** | Fair exact-integer benchmark table |
| **S3a** | Lean `v4.37.0` real-ODE soundness theorem in `PhysProof/Targets/NeuralControl/PendulumCellSoundness.lean` (`0` `sorry`, `0` custom axioms, `0` `native_decide`, passing all `RootGates` linters and blind `/lean-audit`): if the pure-`Bool` checker returns `true`, then every real solution (`HasDerivAt`, `Real.sin`, arbitrary $|d(t)| \le \delta$, sensor rounding, trig-table bound) from a good cell of rank $r$ satisfies the integer $2\pi$-winding conclusion $\exists k \le r,\; \exists n \in \mathbb{Z},\; |\theta(kh) - 2\pi n| \le 3/20 \wedge |\omega(kh)| \le 3/20 \wedge \forall t \ge kh,\; |\theta(t) - 2\pi n| \le 3/10 \wedge |\omega(t)| \le 3/10$ (the SAME integer $n$ for all $t \ge kh$). | Proved in Lean (general implication; conditional on the list passing until S3b) |
| **S3b** | Lean `v4.37.0` kernel check via **`decide +kernel`** (strictly `0` `native_decide`, zero-Mathlib shards each `<= 3 min` and `<= 6 GB`, `<= 15 min` added to full `PhysProof` build) verifying the concrete winning network's reachable tube from all `StartCells` + `StayInv` coverage. One real shard benchmarked BEFORE generating the full shard set. | Proved in Lean (concrete network, idealised continuous-time ODE model) |
| **S4** | **Stage 1 only pre-registered here** (Section 7): explicit `CartPoleClosedLoop.lean` compatibility diagnosis + Stage 1 measurements `(a)` coarse DP controllability table, `(b)` imitation + self-improving net, `(c)` box/zonotope tube growth, `(d)` nominal swing-up + LQR tube-following competitor with matched `20`-trial tuning budget. **Hard stop:** if no tube holds together for any nonzero start box in Stage 1, stop after Stage 1 and report honestly. Stage 2 pass marks locked in a separate commit ONLY after Stage 1 + critic review. | Stage 1 diagnostic (`computed_not_proved`) |
| **S5** | **5 fixed seeds `[101, 202, 303, 404, 505]`** on the primary architecture (`mlp_64x64_sym`, plus all 5 seeds on secondary diagnostic architectures `mlp_64x64_free`, `mlp_48x48_sym`, `mlp_32x32_sym`) with fixed deterministic step-count stopping rule (Section 5). Report **worst, median, best**, and **count passing S1** across all `5` seeds. Repeatability bar: **`>= 3 / 5` primary-cohort seeds pass S1** (reporting `k/5` honestly if fewer pass). | Multi-seed repeatability table |

---

## 4. Fair Competitor Protocol (S2 — Exact Same Sensor, Grid, Flow & Logged Tuning Budget)

Every S2 competitor operates on the **exact same quantized sensor pair $(m, w_q)$** (same `M_trig = 1600`, same verified Q4.11 trig table, same $\rho_\theta = 1/2048$, $\rho_\omega = 1/2048$), is verified by the **exact same Checker A + Checker B** on `(800, 480)` with $\delta = 0.005$, and has a strictly fixed, logged tuning budget of **`20` trials** (all `20` trials recorded in the raw JSON receipt, including failed trials). Every S2 table reports **both** `controller_bytes` (controller parameters alone) and `total_bytes_incl_trig` (adding `6,400` bytes = `2 × 1,600 × 2 B` for every controller that reads `S_tbl`/`C_tbl`, giving `16,402` bytes total for the `5,001`-weight MLP, vs `+0` bytes for lookup tables that index directly on `(m, w_q)`):

1. **Competitor 1 — Hand-Designed Energy Pumping + Linear Catch + Rest Kick (Åström & Furuta 2000 style, adapted to direct-torque pendulum):**
   - Mechanical energy relative to upright equilibrium ($\theta = 0, \omega = 0$): $E = \frac{1}{2}\omega^2 + (\cos\theta - 1)$ (using quantized $\hat{s} = S_{\text{tbl}}[m]/2048$, $\hat{c} = C_{\text{tbl}}[m]/2048$, $\hat{\omega} = W \cdot w_q / 2048$, all evaluated in exact integer arithmetic with pinned `sign(0) = 0`, `sign(x > 0) = +1`, `sign(x < 0) = -1`). Because $\dot{E} = \omega(\sin\theta + u) - \omega\sin\theta = \omega u$, direct-torque pumping acts along $\operatorname{sign}(\omega)$.
   - Three explicit modes with exact integer thresholds:
     - *Upright catch:* if $\hat{c} \ge c_{\text{catch}}$ and $|\hat{\omega}| \le \omega_{\text{catch}}$ (and $|E| \le E_{\text{catch}}$), choose nearest discrete torque to $-k_p \hat{s} - k_d \hat{\omega}$ (`smallest_index` on ties).
     - *Rest kick near hanging down:* if $\hat{c} \le -c_{\text{kick}}$ and $|\hat{\omega}| \le \omega_{\text{kick}}$, output fixed symmetry-breaking torque $+u_{\text{kick}}$.
     - *Energy pumping:* otherwise choose nearest discrete torque to $-k_e (E - E_{\text{ref}}) \operatorname{sign}(\hat{\omega})$ (or clamped proportional $-k_e (E - E_{\text{ref}}) \hat{\omega}$, using exact integer `sign(0) = 0`).
   - **Exact cell evaluation (`"exact_enum"`):** `allowed(i, j)` is the exact union of the integer rule's outputs across all `(m, w_q) in M_cell(i) x [w_{q,min}(j), w_{q,max}(j)]`.
   - **Memory footprint:** `controller_bytes < 32` B (`9` scalar parameters); `total_bytes_incl_trig <= 6,432` B (includes the `6,400`-byte trig table).
   - **Tuning budget:** Exactly `20` logged parameter trials; trials may run deterministic optimization/evaluation on `(400, 240)` before final `(800, 480)` evaluation (all `20` candidate evaluations counted and logged, zero unlogged pre-screening). Best configuration reported alongside the full `20`-trial table.
2. **Competitor 2 — Full Torque Lookup Table (Value-Iteration Optimal Policy on the Exact Grid):**
   - Exact backward value iteration on the exact Q30 flow boxes of `(800, 480)` (`384,000` entries: `controller_bytes = total_bytes_incl_trig = 192,000` bytes packed 4-bit or `384,000` bytes unpacked `uint8`, `19x–38x` larger than the `5,001`-weight network's `10,002` B payload and `11.7x–23.4x` larger than `16,402` B incl. trig table).
   - Evaluated under **both**:
     - **(2a) Fair sensor-rounded check:** controller receives $(m, w_q)$ with $(\rho_\theta, \rho_\omega)$, maps $(\hat{\theta}, \hat{\omega})$ to a grid cell, and reads its action; `allowed(i, j)` is the exact union over $M_{\text{cell}}(i) \times [w_{q,\min}(j), w_{q,\max}(j)]$.
     - **(2b) Zero-sensor-noise oracle ceiling:** controller reads exact cell `(i, j)` directly (strict upper bound on what *any* 9-torque controller can achieve on `(800, 480)` at $\delta = 0.005$).
   - Tuning budget: `<= 20` value-iteration tie-break / stay-priority / boundary-margin variants (1 canonical baseline + up to 19 margin-aware policy-extraction variants that avoid switching near unstable boundaries).
3. **Competitor 3 — Axis-Aligned Decision Tree (Matched Parameter & Memory Budget):**
   - Splits on integer sensor features `(m, s_q, c_q, w_q)` (giving the tree full access to angle index as well as trig features; `total_bytes_incl_trig` adds `+6,400` B if any node splits on `s_q`/`c_q`, or `+0` B if splitting strictly on `(m, w_q)`).
   - Evaluated at two exact budget points matching the `5,001`-weight (`10,002`-byte) network:
     - **(3a) Parameter-matched (`<= 5,001` scalar parameters):** internal node = `4` values `(feature, threshold, left, right)`, leaf = `1` value `(action)` $\Rightarrow 5L - 4 \le 5{,}001 \implies$ **`L <= 1,001` leaves** (`1,000` internal nodes, `~7,001` bytes).
     - **(3b) Byte-matched (`<= 10,002` bytes):** compact `6` bytes/internal + `1` byte/leaf $\Rightarrow 7L - 6 \le 10{,}002 \implies$ **`L <= 1,429` leaves** (`1,428` internal nodes, `9,997` bytes).
   - Exact `allowed(i, j)` via exact traversal over $M_{\text{cell}}(i) \times [w_{q,\min}(j), w_{q,\max}(j)]$ (following both branches whenever a split threshold lies inside the cell's sensor range).
   - **Tuning budget:** Exactly `20` tree-training configurations (depth/leaf cap, split impurity criterion, sample weighting near hanging-still and switching seams, post-pruning) trained to imitate the verified value-iteration policy + boundary-margin labels, all `20` trials logged.
4. **Competitor 4 — Small Coarse Lookup Table (Byte-Matched to Both `<= 10,002` B Payload & `<= 16,402` B Total Incl. Trig Table):**
   - The `5,001`-weight `int16` network occupies `controller_bytes = 10,002` bytes alone and `total_bytes_incl_trig = 16,402` bytes including the `6,400`-byte `M_trig = 1600` trig table. Because a coarse LUT indexes directly on `(m, w_q)` without needing the trig table (`total_bytes_incl_trig == controller_bytes`), we evaluate four explicit byte-matched coarse LUT encodings aligning cleanly with exact integer block divisors of `(800, 480)`:
     - **(4a) Unpacked 1-byte/entry (`uint8`, `<= 10,002` B):** `160 x 60 = 9,600` entries = **`9,600` bytes** (`5 x 8` verifier-cell blocks).
     - **(4b) Packed 4-bit nibble (`2` entries/byte, `<= 10,002` B):** `200 x 96 = 19,200` entries = **`9,600` bytes** (`4 x 5` verifier-cell blocks).
     - **(4c) Mirror-symmetric packed 4-bit (`2` entries/byte, `<= 10,002` B, exploiting the same $(\theta, \omega) \mapsto (-\theta, -\omega)$ symmetry as `mlp_*_sym`):** `200 x 192 = 38,400` effective entries (`19,200` unique entries = **`9,600` bytes**, `4 x 2.5` blocks; reported specifically alongside mirror-paired networks).
     - **(4d) Total-memory-matched packed 4-bit (`<= 16,402` B, matching MLP + `6,400`-byte trig table):** `200 x 160 = 32,000` entries = **`16,000` bytes** (`4 x 3` verifier-cell blocks; zero trig table needed).
   - **Tuning budget:** Exactly `20` configurations across coarse grid aspect ratios (strictly within each row's byte cap) and aggregation rules (min-worst-rank, majority vote, margin-weighted vote, stay-priority upright override), all `20` trials logged.

---

## 5. Pre-Registered Pendulum Training Protocol & Multi-Seed Schedule (S5)

### 5.1 Fixed Architectures, Seeds & Deterministic Stopping Rule

- **Compute target:** Strictly local CPU or local workstation GPU (pendulum training takes ~1–2 min/run; **zero rented cloud GPU**).
- **Fixed 5 seeds (all architectures):** `[101, 202, 303, 404, 505]`.
- **Pre-registered architecture matrix (`4` cohorts $\times$ `5` seeds = `20` runs total, all executed to completion and reported in full):**
  1. **`mlp_64x64_sym` (Primary S1 & S5 headline cohort):** `3 -> 64 -> 64 -> 9`, mirror-paired Q4.11 (`5,001` total weights / `2,501` unique weights, `10,002` bytes unpacked).
  2. **`mlp_64x64_free` (Secondary ablation — unconstrained):** `3 -> 64 -> 64 -> 9`, unconstrained Q4.11 (`5,001` total weights, `10,002` bytes).
  3. **`mlp_48x48_sym` (Secondary compact S3b candidate):** `3 -> 48 -> 48 -> 9`, mirror-paired Q4.11 (`2,985` total weights / `1,493` unique, `5,970` bytes).
  4. **`mlp_32x32_sym` (Secondary ultra-compact S3b candidate):** `3 -> 32 -> 32 -> 9`, mirror-paired Q4.11 (`1,481` total weights / `741` unique, `2,962` bytes).
- **Fixed deterministic stopping rule (step-count based, NEVER wall-clock or early-stopped on live scores):**
  - Exact `T_total = 6,000` AdamW steps per `(architecture, seed)` with fixed batch size `B = 4,096`, fixed warmup (`200` steps) -> constant `lr_max = 3e-3` through step `2,000` -> cosine decay (`lr_max = 3e-3 -> lr_min = 1e-4` over steps `2,000..6,000`), weight decay `1e-4`.
  - **Training objective (fixed before runs):**
    - Supervision from the exact Q30 verified value-iteration Q-costs on `(400, 240)` (and boundary-enriched samples from `(800, 480)`), with extra sample weight on `StartCells`, `TargetHitCells`, and `StayOuterCells`.
    - **Straight-through Q4.11 quantization-aware training (STE-QAT)** activated from step `1,000` onward so exported integer weights match training logits.
    - **Certified IBP margin loss** (inspired by CT-BaB, Shi et al. 2024): linear ramp from step `500` to `2,000` penalizing negative difference-logit IBP lower bounds $\operatorname{lb}_B(y_{k^*} - y_j)$ over cell-sized input perturbations $(\Delta s, \Delta c, \Delta w)$, **restricted strictly to suboptimal/unsafe actions $j \notin G(c)$** (where $G(c)$ is the set of rank-decreasing / stay-safe actions for cell $c$). Restricting to $j \notin G(c)$ avoids imposing the algebraically impossible penalty $\operatorname{lb}(y_0 - y_8) > 0$ on `mlp_*_sym` at the hanging-still symmetry point $(s_q, c_q, w_q) = (0, -2048, 0)$ where $y_0 = y_8$ identically and both $k = 0$ and $k = 8$ are valid swing-initiation actions!
    - **Hard-cell emphasis (fixed schedule):** At fixed steps `2,000` and `4,000`, run the deterministic quick sampled check on `(800, 480)` (or `(400, 240)` global + `(800, 480)` `StartCells`/`StayOuterCells` patch) and up-weight cells along the boundary of the failing set (especially near `StartCells` and `StayOuterCells`).
  - **No post-hoc tuning:** Once step `6,000` completes, quantize deterministically to Q4.11 `int16`, export `r9-swing-pendulum-v1`, and pass straight to Checker A and Checker B.

### 5.2 Live Telemetry Contract (`#control`, "Training now")

- **Room / module:** `room = "lab"`, `module = "watch:swing"` (never `control`, never `engine`).
- **Run IDs:** `swing-train-NN`, `swing-check-NN`, `swing-cart-NN`.
- **Mandatory fields on every line:** `plan` = commit SHA of this plan; zero paths, keys, addresses, or verdict words matching `watch_line.py::BAD_TEXT` (`[/\\@]|://|token|secret|passw|\bkeys?\b|\b(?:passed|proved|confirmed|refuted|verdict|first ever)\b`).
- **Cadence during the sequential 20-run pendulum live campaign:**
  - `tick` every `15–30 s` (`done`, `of`, `num: {arch, seed, weights, step, sim_pct, quick_sure_pct, start_box_pct, elapsed_s}`).
  - `state` every `~60 s` (`now=True`, explicitly permitted for SWING per `SWING-PLAN.md` §5), carrying:
    - `series.path`: `64` points `[t, theta, omega, u]` (2 decimals) from hanging still `(pi, 0)` under the current Q4.11 weights,
    - `series.map`: `32` rows `[row_bits]` (`watch_line.bits()` encoding `48` cells per row over $[-\pi, \pi) \times [-2.5, 2.5]$, computed by the fast sampled checker and explicitly labeled **"quick check"** on `#control`, never "proved"),
    - `series.curve_sim` and `series.curve_sure` (up to `32` points each).
  - Total line length strictly `<= 3,500` bytes; `#control` displays **UNFINISHED**, this plan's commit SHA, the S1/S2/S5 pass marks, and *"These numbers are from a run that is still going. Nobody may change a pass mark because of them."*

---

## 6. Lean Formalization Blueprint (S3a & S3b — Worked Out on Paper First)

### 6.1 File Budget & Repository Split

Per `SHARED.md` §2 and `SWING-PLAN.md` §3, `PhysProof` receives **at most `6` new Lean files (target: `3`)** and **at most `15 min`** added to the full build, while zero-Mathlib `decide +kernel` shards live in `physproof-forge` (each **`<= 3 min`** and **`<= 6 GB`** RAM, strictly `0` `native_decide`, `0` `sorry`, `0` custom axioms). Before creating the first Lean file in `PhysProof`, the lane MUST run `physproof_preflight.py library-maps` against latest `main` and confirm at least `150` memory maps remain below the `65,112` ceiling.

1. **`PhysProof/Targets/NeuralControl/PendulumCellSoundness.lean`** (File 1 in `PhysProof`, Mathlib):
   - **ODE Comparison Theorem (`pendulum_cosh_sinh_gronwall`):** Using strictly `HasDerivAt θ (ω t) t`, `HasDerivAt ω (Real.sin (θ t) + u + d t) t`, and `|d t| ≤ δ` (zero continuity/integrability assumption on `d`!), proves via the $\varepsilon e^{2t}$ first-crossing contradiction that $|e_\theta(t)| \le r_\theta \cosh t + r_\omega \sinh t + \delta(\cosh t - 1)$ and $|e_\omega(t)| \le r_\theta \sinh t + r_\omega \cosh t + \delta \sinh t$ for all $t \in [0, \tau]$.
   - **Degree-3 Taylor + Q30 Substep Soundness (`q30_flow_step_sound`):** Proves every pinned Q30 constant (`PI_LO_Q30`, `PI_HI_Q30`, `COSH_TAU_Q30`, `SINH_TAU_Q30`, `R_TH_SUB_Q30`, `R_W_SUB_Q30`, `SAG_TH_Q30`), reduced-range degree-7/8 `sin`/`cos` error bound, endpoint cell inclusion (including $2\pi$-periodic wrap-around), and continuous-time $C^2$ chord-sag inter-sample inclusion over ALL $t \in [0, 0.2]$.
   - **Trig Table + Q4.11 IBP Soundness (`q411_ibp_sound`, `mirror_strict_elim_sound`):** Proves exact integer IBP + difference-logit elimination soundness with `smallest_index` tie-breaking, plus mirror-plane reflection under strict elimination `lb(y_j - y_k) > 0`.
   - **Master S3a Theorem (`pendulum_cell_certificate_sound`):** If the pure-`Bool` certificate checker returns `true`, then every real ODE trajectory starting in a good cell of rank $r$ satisfies the integer $2\pi$-winding conclusion:
     $$\exists k \le r,\; \exists n \in \mathbb{Z},\quad |\theta(kh) - 2\pi n| \le \frac{3}{20} \;\wedge\; |\omega(kh)| \le \frac{3}{20} \;\wedge\; \forall t \ge kh,\; |\theta(t) - 2\pi n| \le \frac{3}{10} \;\wedge\; |\omega(t)| \le \frac{3}{10}$$
     (with the **same** winding integer $n \in \mathbb{Z}$ for all continuous real times $t \ge kh$, avoiding any unwrapped-angle failure when a swing-up crosses $\pm\pi$).
2. **`PhysProof/Targets/NeuralControl/PendulumPackedNet.lean`** (File 2 in `PhysProof`, `import Init` only — mirrored verbatim in `physproof-forge/forge/cic0/lean/swing/PackedNet.lean`):
   - Evaluates Layer 0 in signed `Int` (or shifts signed inputs $(s_q, c_q, w_q) \in [-2049, 2049]^3$ into nonnegative `Nat` inputs with the constant shift absorbed into $b^{(1)}$), uses packed-`Nat` multiplication (`B = 56`-bit limbs, defined **once** so the ~11 s elaboration cost is never duplicated across shards, accompanied by an explicit `< 2^56` limb no-carry bound proved inside `packed_ibp_implies_int_ibp`) for ReLU Layers 1–2, and evaluates the output layer with exact signed difference-logit weights $d_{j,k} = W^{(3)}_j - W^{(3)}_k$ (no ReLU, no `>>> 11`), proving bit-for-bit soundness against unpacked `Int` IBP (`packed_ibp_implies_int_ibp`).
3. **S3b Shard Strategy (`physproof-forge/forge/cic0/lean/swing/` + `PhysProof/Targets/NeuralControl/PendulumSwingResult.lean`):**
   - **Three pre-registered problem-shrinking steps (all mathematically sound):**
     1. *Tube restriction:* Certify only the reachable tube from `StartCells` (`140` cells) plus `StayInv` (`~1,500–4,256` cells), shrinking `384,000` cells by `~5x` (`~66,000–77,000` fine cells for an uncoarsened `64x64` net).
     2. *Mirror-symmetry halving:* On a mirror-paired network (`mlp_*_sym`), check only one half-plane using strict elimination `lb(y_j - y_k) > 0`, halving to `~33,000–38,500` fine cells.
     3. *Adaptive block coarsening:* Away from switching seams, merge `2x2` or `4x4` fine cells into single coarse blocks whenever `"box_ibp"` on the merged block still isolates a single torque whose merged flow box stays inside strictly lower-rank cells (projected `~8,000–12,000` blocks total).
   - **Mandatory single-shard timing probe FIRST:** Before emitting the full shard set, emit and compile **one real shard** (`500` blocks with full packed-`Nat` IBP + difference-logit + Q30 flow + rank/stay check via `decide +kernel`), measuring exact wall-clock seconds and peak RSS.
   - **Two pre-registered assembly routes (selected strictly by the single-shard benchmark, never exceeding limits):**
     - *Route A (Direct `PhysProof` Assembly):* If total projected build time across all shards is `<= 10 min` and fits in `<= 3` extra `PhysProof` files (`<= 6` total in `PhysProof`), assemble directly inside `PhysProof/Targets/NeuralControl/PendulumSwingResult.lean` for a single unconditional theorem.
     - *Route B (Standalone Zero-Mathlib Shards in `physproof-forge`, matching `CartPoleClosedLoop.lean`):* Otherwise, emit shards `Shard00.lean .. ShardK.lean` + `Assembly.lean` in `physproof-forge/forge/cic0/lean/swing/` (each `<= 3 min`, `<= 6 GB` RAM, `import Init` only, `0` axioms, verified by empty-env Lean `v4.37.0`), while `PhysProof/Targets/NeuralControl/PendulumSwingResult.lean` instantiates S3a to the exact network + certificate hash and verifies spot/boundary/negative-control lemmas directly (`<= 1 min`), explicitly documenting that full tube `decide +kernel` replay resides in `physproof-forge`'s standalone zero-Mathlib bundle.

---

## 7. Cart-Pole Stretch Program (S4 — Stage 1 Pre-Registered; Stage 2 Deferred Until After Stage 1)

### 7.1 Exact Compatibility Diagnosis Against `CartPoleClosedLoop.lean`

Direct inspection of `forge/cic0/lean/CartPoleClosedLoop.lean` (Section 1.1) shows an **irreducible large-angle model mismatch** between the shipped upright hold certificate and global swing-up:

| Quantity | True Nonlinear Cart-Pole (Required for Swing-Up) | `CartPoleClosedLoop.lean` (Shipped Upright Model) | Error at Upright ($\|\theta\| = 0.206$) | Error at Hanging ($\theta = \pi$) |
| :--- | :--- | :--- | :--- | :--- |
| $\sin\theta$ | $\sin\theta$ | $\theta - \frac{174{,}763}{2^{20}}\theta^3$ | $\approx 0.00003$ | **$-2.0261$ vs $0.0000$ (invalid)** |
| $\cos\theta$ | $\cos\theta$ | $1 - \frac{1}{2}\theta^2$ | $\approx 0.00008$ | **$-3.9348$ vs $-1.0000$ (invalid)** |
| Inertia denominator | $\ell\left(\frac{4}{3} - \frac{m\cos^2\theta}{M+m}\right)$ | Constant $\ell\left(\frac{4}{3} - \frac{m}{M+m}\right) = \frac{41}{66}$ | $< 0.3\%$ | Varies up to $7.3\%$ at $\theta = \pm\pi/2$ |
| Time stepping | Continuous ODE (or fine ZOH) | Discrete semi-implicit Euler, $h = 1/32\text{ s}$ | Exact in model | N/A |
| Certified hold basin | Must be checked on true nonlinear ODE | $V(s) \le 107{,}374$ (`max pure |\theta| = 0.0566 rad`) | Certified on discrete poly model | Outside domain |

**Pre-registered consequence (following `SWING-PLAN.md` §4 verbatim):**
- **Do NOT claim a derived hand-over across incompatible dynamics.** Swing-up MUST use the **true nonlinear cart-pole dynamics** (exact $\sin\theta$, $\cos\theta$, and $\cos^2\theta$-dependent mass-matrix denominator, using the matching physical parameters $M = 1.0, m = 0.1, \ell = 0.5, g = 9.8$, viscous damping $b_x = 0.1, b_\theta \approx 0.07317$, track limit $|x| \le x_{\max}$, force limit $|F| \le F_{\max}$).
- Because the polynomial upright model of `CartPoleClosedLoop.lean` does not match the true nonlinear ODE at large angles (and even inside `InSafeBox` differs by $O(\theta^4)$ and semi-implicit Euler discretization), S4 checks **upright hold on the true nonlinear cart-pole model as well** (via local nonlinear tube/cell/Lyapunov verification inside the upright catch zone), rather than assuming `CartPoleClosedLoop.lean` applies verbatim to the continuous nonlinear plant. (We may additionally record whether the swing-up tube reaches the geometric ellipsoid $\{s^T P s \le 107{,}374\}$ as a diagnostic metric, explicitly noting the model difference.)

### 7.2 Stage 1 Measurement Protocol (Rented L4/G4 Allowed; FP32 Suffices)

Stage 1 executes four measurements and stops for review before Stage 2:
- **Stage 1a — Coarse 4D DP Controllability Map (GPU):** Compute a coarse 4D value-iteration / DP action table over $(x, \dot{x}, \theta, \dot{\theta})$ to determine from which states swing-up within track and force limits is feasible at all.
- **Stage 1b — Imitation + Self-Improving Neural Policy:** Train small Q4.11-compatible networks to imitate the Stage 1a table and refine via rollout/value-guided self-improvement on the true nonlinear cart-pole.
- **Stage 1c — Tube Growth Measurement (Box & Zonotope Propagation):** Propagate small initial 4D boxes centered at hanging still $(0, 0, \pi, 0)$ through the trained closed-loop dynamics using exact/sound box and zonotope enclosures. Measure tube radius vs step count and find the largest initial box radius whose tube remains bounded and enters the upright catch region.
- **Stage 1d — Fair Classical Competitor (Nominal Trajectory + LQR Tube-Following):** Synthesize a precomputed nominal swing-up trajectory + time-varying / gain-scheduled LQR tracker, checked through the **exact same** box/zonotope tube propagator, with a strictly matched **`20`-trial tuning budget** (all trials logged).
- **Hard Stop Rule (Binding):** If Stage 1c shows that **no box/zonotope tube holds together for any nonzero start box** around hanging still, **STOP S4 after Stage 1** and hand over that honest negative result — do NOT spend Stage 2 GPU units on hope.
- **Stage 2 Deferral Rule:** Only if Stage 1 yields a surviving nonzero tube will Stage 2 parameters (start-box size, track length, actuator strength, network size, disturbance $\delta$, and exact S4 pass mark — suggested form: *network tube reaches upright hold region for a start box at least as large as the competitor's in $\ge 3/5$ seeds*) be fixed in a **separate pre-registered commit** reviewed by an independent critic before any Stage 2 run starts.


## Section 7.3 — Pre-Registered Stage 2 Cart-Pole Pass Marks (`S4a` & `S4b` Addendum)

- **Addendum Status:** Pre-registration locked **after** Stage 1 V2 completion (`commit 0ef1770ce`, receipt `stage1_summary.json`, `schema = r9-swing-cart-stage1/v2`) and independent Checker B audit + blind critic hardening, and **before** any Stage 2 Cart-Pole training run starts. LOCKED after Blind Critic review (`b0397e06`) and all 6 verifier hardening fixes + 5 addendum clarifications applied (`exact_check_cart_b.py` & `cartpole_stage2.py` at `7cdc51721`), strictly BEFORE any Stage 2 Cart-Pole training run starts.
- **Pendulum Lock Invariant:** **Zero changes** to any Pendulum pass mark (`S1`, `S2`, `S3a`, `S3b`, or `S5`), grid, seed list, competitor budget, or wording rule in Sections 1–6 and 8–10.
- **Epistemic Grade & Explicit Model Limits:** All `S4` outputs are off-kernel numerical verifications (`KERNEL_AUTHORITY == 0`, `status = "computed_sound_float64_not_lean_proved"`), checked outside Lean by two independently authored outward-rounded float64 zonotope verifiers (`control/r9_swing/cartpole_stage1.py` and standalone pure-stdlib `control/r9_swing/exact_check_cart_b.py`) plus high-order adversarial RK4 rollouts. **Never called "proved" in Lean.** Applies strictly to the idealised continuous-time 4D nonlinear Cart-Pole ODE below, with zero actuator lag, zero communication delay, zero dry friction, exact ZOH sampling `dt = 1/32 s`, and no physical hardware claim.

### 7.3.1 Exact Plant Dynamics, Actuator Clamps & Evaluation Semantics

- **True Nonlinear Continuous-Time 4D Cart-Pole ODE** on each ZOH step $t \in [k\,\Delta t,\,(k+1)\,\Delta t]$ ($\Delta t = 1/32\text{ s}$, $M = 1.0$, $m = 0.1$, $\ell = 0.5$, $g = 9.8$, $G_u = 10.0\text{ N/u}$, $b_x = 0.1$, $b_\theta = 0.05$, track half-length $x_{\max} = 2.4$):
  $$\dot{x} = v_x, \qquad \dot{v}_x = a_x, \qquad \dot{\theta} = \omega, \qquad \dot{\omega} = a_\theta,$$
  $$\text{temp} = \frac{G_u u_{\text{eff}}(t) + m\ell\omega^2\sin\theta - b_x v_x}{M + m}, \qquad \text{denom}(\theta) = \ell\!\left(\frac{4}{3} - \frac{m}{M + m}\cos^2\theta\right),$$
  $$a_\theta = \frac{g\sin\theta - \cos\theta\cdot\text{temp} - \frac{b_\theta}{M + m}\omega}{\text{denom}(\theta)}, \qquad a_x = \text{temp} - \frac{m\ell}{M + m}\cos\theta\cdot a_\theta,$$
  where $u_{\text{eff}}(t) = u_k + d(t)$ with arbitrary measurable continuous-time disturbance $|d(t)| \le \delta = 0.005$ in control units ($0.05\text{ N}$ at $G_u = 10.0\text{ N/u}$). Note that at upright ($\cos\theta = 1$), the angular damping coefficient is $\frac{b_\theta / (M + m)}{\text{denom}(0)} = \frac{0.05 / 1.1}{41/66} = \frac{3}{41} \approx 0.07317073$, matching `CartPoleClosedLoop.lean::c_th_d_q20 = 76725 / 2^20` to `0` LSB.
- **Actuator Clamp Separation (Explicitly Disclosed):**
  - **Swing-up phase (`k = 0..95`):** Strictly enforces $|u_k| \le u_{\max} = 1.5$ ($|F| \le 15\text{ N}$). Checker B fails closed (`Q411ValidationError`) if any swing-up controller JSON specifies `u_max > 1.5`.
  - **Post-handover upright hold phase (`k >= n`):** Uses the shipped 49-weight Lean `4->8->1` Q4.11 controller under its shipped Lean contract clamp $|u| \le 4.0$ ($|F| \le 40\text{ N}$), with exact `Q20` floor sensor quantization (`sensor_quant_err = 2^{-20}`). Note that inside the certified basin $V(s) \le 107{,}374$, the observed peak command of the shipped 49-weight controller is $\max |u| = 1.2023 < 1.5$ (`stage1_summary.json`), so saturation above `1.5` is never exercised inside the hold basin while the Lean `4.0` clamp remains explicitly documented.
- **Swing-Up Sensor & MLP Evaluation Semantics:**
  - **Swing-up sensor quantization:** `sensor_quant_err = 0.0` (exact continuous state sensors during swing-up, matching `cartpole_stage1.py` and `exact_check_cart_b.py`; both verifiers also support nonzero `--sensor-quant-err` for sensitivity checks).
  - **Swing-up MLP semantics:** All weights and biases are exact signed 16-bit Q4.11 rationals $k / 2048$ ($k \in [-32768, 32767]$, validated strictly via `Fraction(w) * 2048`), evaluated with real-valued hidden ReLU and true $\sin\theta, \cos\theta$ features (NOT `Q20` integer floor rounding during swing-up).
  - **Start Box, Time Index & Handover Condition:** Start box is the 4D hypercube
    $$B_0(r) = [-r, r] \times [-r, r] \times [\pi - r, \pi + r] \times [-r, r]$$
    centered at hanging still $(0, 0, \pi, 0)$ (widened outward in Checker B by the float64 $\pi$ enclosure margin $\max(\pi_{\text{hi}} - \pi, \pi - \pi_{\text{lo}})$). Control steps are $k \in \{0, \dots, 95\}$ ($H = 96$); for `trig5_time`, the sixth input is exact $t_{\text{norm}}(k) = \min(1, k / 96)$. Safety requires continuous-time inter-sample $|x(t)| \le 2.4$ for all $t \in [0, n\Delta t]$ (checked via strict Picard-Lindelof hulls) and ZOH sample-time arrival at some single handover step $n \in \{1, \dots, 96\}$ where $V(s_n) = s_{n,w}^T P s_{n,w} \le 107{,}374$ holds across the entire zonotope for a **single** integer winding $k_{\text{turn}} \in \mathbb{Z}$ with shifted angle strictly inside $(-\pi_{\text{lo}}, \pi_{\text{lo}})$ (failing closed on any $\pm\pi$ branch-cut straddling).

### 7.3.2 Stage 1 V2 Gate Receipt & Independent Checker B Cross-Check (Hard-Stop Cleared)

Stage 1 V2 cleared the Section 7.2 hard-stop rule with a genuine nonzero certified neural zonotope tube, independently confirmed by standalone pure-stdlib outward-rounded Checker B (`control/r9_swing/exact_check_cart_b.py`, zero imports from `cartpole_stage1.py`, zero `numpy`/`torch`, independent trapezoidal-quadratic MVT defect + strict Picard-Lindelof + Taylor-2 Lagrange-remainder propagator + outward-rounded Sylvester SPD self-certification):

| Controller (Stage 1 V2 Receipt, `delta = 0.005`, `H = 96`, `sensor_quant_err = 0.0` swing-up) | Params / SHA-256 Prefix | Verifier A (`cartpole_stage1.py`) `r_max_zonotope` (`r_max_box`) | Verifier B (`exact_check_cart_b.py`, hardened) `r_max_zonotope` | Dual Re-Verified `r_max_dual` | Peak `\|x\|` (A / B) | Handover Step `n` (A / B) | Adversarial Trajectories (`1,024`, `+-delta` + 32 Q20-hold steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical TV-LQR Rival** (`rival_tvlqr.json`, 6 logged trials) | Trajectory + `96` gains | `0.0360125` (`0.0`) | `0.0359500` (`0.035` fixed: `V_ub = 103,512`) | **`0.0359500`** | `0.8836` / `0.8817` | `96` / `78` (`74` @ `0.035`) | `0 / 1,024` escapes (`r = 0.035`, `worst V_n = 24,732`) |
| **Model B (`trig5_time`, `6->48->48->1`)** (`trained_q411_model_b_trig5_time.json`) | `2,737` Q4.11 (`db114ef0`) | `0.0120953` (`0.0`) | `0.0135219` (`0.012` fixed: `V_ub = 99,323`) | **`0.0120953`** | `0.8464` / `0.8480` | `82` / `76` (`71` @ `0.012`) | `0 / 1,024` escapes (`r = 0.012`, `worst V_n = 46,831`) |
| **Model A (`trig5`, `5->48->48->1`)** (`trained_q411_model_a_trig5.json`) | `2,689` Q4.11 (`8ca56e1b`) | `0.0` (`0.0`, div. step `70`) | `0.0` (`zero_box_ok = true`, `min V_ub = 114,880` @ `1e-4`) | **`0.0`** | `1.0871` / `0.8159` | fail / fail (`63` @ `r = 0`) | `0 / 1,024` escapes at `r = 0.0` (`worst V_n = 14,071`) |
| **Shipped Upright Hold (`4->8->1`, `V <= 107,374`, `rho = 0.985`, `u_max = 4.0`, `Q20` sensors)** | `49` Q4.11 (Lean contract) | `hold_verified = true` (`3,128` cells, `0` failed) | `hold_verified = true` (`2,140` cells, `0` failed, `worst dV = -0.6665`, self-certified `P` & `lam_min`) | **Dual Hold Verified** | `<= 2.4` | Trap `16,424 -> 15,206 <= 25,166` | `0` hold escapes across all `3,072` continuation rollouts above |

### 7.3.3 Locked Stage 2 Training Schedule, Deterministic Checkpoint Rule & Pass Marks (`S4a`, `S4b`)

- **Fixed Training Code & Seeds:** `control/r9_swing/cartpole_stage2.py`, **`3` fixed independent seeds `[101, 202, 303]`** across both architectures (`6` total training runs = `2` architectures × `3` seeds, chosen so the complete Stage 2 multi-seed sweep + dual verification fits inside one `<= 15.0 CU` Colab GPU session while still testing multi-seed repeatability `>= 2/3` and `>= 1/3`). Each seed initializes all MLP weights independently from its own seed; the classical TV-LQR reference (`rival_tvlqr.json`) is fixed ahead of training.
- **Fixed Architectures (`<= 3,000` Q4.11 weights each):**
  - `trig5_time` (`6 -> 48 -> 48 -> 1`, `2,737` exact Q4.11 weights, `u_max = 1.5`, `time_horizon = 96`).
  - `trig5` (`5 -> 48 -> 48 -> 1`, `2,689` exact Q4.11 weights, `u_max = 1.5`).
- **Locked Exact Step Counts & Deterministic Final-Checkpoint Rule (`checkpoint_rule = "final_step_q411"`):**
  - **Phase 1 (Warmup — TV-LQR tube supervision + Jacobian matching + single-step DeepZ):** Exactly **`3,500` steps** (cosine LR `8e-3 -> 3e-4`, Q4.11 STE enabled from step `2,520` through `3,499`).
  - **Phase 2 (Differentiable Multi-Step DeepZ Zonotope Tube-Width Maximization):** Exactly **`800` steps** across **`4` fixed curriculum stages of `200` steps each** (`stage_steps = (200, 200, 200, 200)` for `curriculum_radii = (0.005, 0.015, 0.025, 0.035)`, cosine LR `1.2e-3 -> 1e-4`, Q4.11 STE enabled on all `800` steps, neuron-stability and slope regularization active on all `800` steps).
  - **Total fixed steps per `(model, seed)`:** Exactly **`4,300` steps**.
  - **Zero epoch cherry-picking:** The evaluated and reported controller for every `(model, seed)` is **strictly the final quantized Q4.11 network at step `4,300`** (`export_net().snap_q411()`). Intermediate verifier probes are logged strictly as diagnostic watch telemetry and NEVER select or overwrite the final checkpoint.
- **Mandatory Dual-Verifier Gate (Applied to Every Final Step-4,300 Q4.11 Checkpoint):**
  1. Strict contract validation in Checker B (`u_max <= 1.5`, exact Q4.11 weights `w * 2048 in Z` in `[-32768, 32767]`, `param_count <= 3,000`, `input_mode in ("trig5", "trig5_time")`, `time_horizon == 96` for `trig5_time`).
  2. Independent bisection in Verifier A (`cartpole_stage1.find_max_start_radius`) -> `r_max_stage1` AND Verifier B (`exact_check_cart_b.bisect_r_max_b`, `n_sub = 4`) -> `r_max_checker_b`.
  3. **Explicit dual re-verification at `r_dual_cand = min(r_max_stage1, r_max_checker_b)`:** BOTH Verifier A (`cartpole_stage1.propagate_tube`) AND Verifier B (`exact_check_cart_b.propagate_tube_b`) MUST return `ok = true` at `r_dual_cand` (guarding against Girard order-reduction non-monotonicity); otherwise `r_max_dual = 0.0` (fail-closed).
  4. **Adversarial Trajectory Audit (`exact_check_cart_b.run_adversarial_trajectories`):** `>= 1,000` (`1,024`) corner + face + random trajectories from `B_0(r_dual)` under constant and bang-bang `+-0.005` disturbance checking strict tube containment, continuous-time `|x(t)| <= 2.4`, exact handover-step `V(s_n) <= 107,374` on a single winding `k_turn`, and `32` post-handover `Q20`-quantized hold steps under the shipped 49-weight Lean controller, requiring **`0` escapes** (`0` wall, `0` basin, `0` tube, `0` hold).
  5. **Dual True-Nonlinear Upright Hold Gate:** Both `cartpole_stage1` and `exact_check_cart_b` (with outward-rounded SPD self-certification of `P` and `T^T P T - lam_min * I`) confirm `hold_verified = true` (`0` failed cells) inside `V <= 107,374` at `delta = 0.005`.

| Mark | Pre-Registered Pass Criterion | Reporting & Fairness Rule |
| :--- | :--- | :--- |
| **`S4a` (Primary — Time-Indexed Q4.11 MLP)** | `trig5_time` (`6->48->48->1`, `2,737 <= 3,000` Q4.11 weights, step `4,300` final checkpoint) achieves dual-verified **`r_max_dual >= 0.020`** (`r_dual_both_ok = true`) under `delta = 0.005`, `|u| <= 1.5`, continuous-time `peak \|x\| <= 2.4`, arrival at `V(s_n) <= 107,374` (`n <= 96`), with **`0` escapes over `1,024` adversarial trajectories** (incl. 32 hold steps), in at least **`2 / 3` fixed seeds (`101, 202, 303`)**. | Report worst, median, best, and per-seed `(r_max_stage1, r_max_checker_b, r_max_dual)` for all `3` seeds alongside classical TV-LQR (`r_max_dual = 0.03595`). **TV-LQR Fairness Clause:** Stage 1 ran `6` logged TV-LQR trials; if ANY Stage 2 neural seed achieves `r_max_dual > 0.03595`, classical TV-LQR MUST receive its remaining `14` logged tuning trials (up to the Section 7.2 `20`-trial budget) and dual re-verification before any neural-beats-classical comparison is reported. |
| **`S4b` (Stretch — Autonomous State-Only Q4.11 MLP)** | `trig5` (`5->48->48->1`, `2,689 <= 3,000` Q4.11 weights, step `4,300` final checkpoint) achieves dual-verified **`r_max_dual >= 0.005`** (`r_dual_both_ok = true`) under the exact same dual-verifier and `1,024`-trajectory zero-escape gate in at least **`1 / 3` fixed seeds (`101, 202, 303`)**. | Explicit pass/fail hypothesis test. If `0 / 3` autonomous seeds reach `0.005` while `S4a` passes, report `S4b = FAIL` honestly as a clean measurement of the autonomous vs time-indexed zonotope gap — never lower the threshold or omit failing seeds. |

### 7.3.4 Compute & Live-Watch Governance for Stage 2

- **Compute Pool:** Single Colab GPU session (L4/G4/T4; FP32 suffices), following the Cloud-Allowance-First directive (`U1`/`U2`/`U3`, zero GCP spend, hard budget `<= 15.0 CU/run`, confirmed teardown after run).
- **Live Telemetry:** Emits `[WATCH|swing|tick|state|end]` lines verified by `watch_line.py check` (`0 bad`), referencing the locked Stage-2 addendum commit SHA in `plan` and containing zero paths, keys, or verdict words.

---

## 8. Mandatory Critic Cheat Controls & Clean Positive Control (Gate Before Long Training)

Before ANY long pendulum training run begins, **BOTH Checker A and Checker B** MUST execute and pass all `7` deterministic verification controls below (written in `tests/test_r9_swing_controls.py`), proving both soundness against planted cheats (`Controls 1–6`) and absence of false-positive blanket rejection (`Control 0`, per `SHARED.md` §5.2):

| ID | Control Name | Exact Construction | Required Outcome in BOTH Checker A & Checker B |
| :--- | :--- | :--- | :--- |
| **C0** | **Clean-Case Synthetic Positive Control** | Clean periodic grid `(600, 360)` (or `(800, 480)` — note coarse grids $\le (480, 288)$ have infeasible oracle `StayInv = 0`), clean verified `M_trig = 1600` Q4.11 trig table, $\delta = 0.005$, and the deterministic `3 -> 2 -> 2 -> 9` Q4.11 linear-catch witness (`W1 = [[4096, 0, 7680], [-4096, 0, -7680]]`, `b1 = [0, 0]`, `W2 = 2048*I`, `b2 = [0, 0]`, `W3[k] = [-200*(k-4), 200*(k-4)]`, `b3[k] = -10*(k-4)^2`, pre-verified to cover `660/660` `TargetHitCells` on `(600, 360)` and `1,200/1,200` on `(800, 480)`). | **PASS** in BOTH checkers: `trig_table_ok = true`, positive `good_cells`, `stay_covers_target_hit = true`, `verify_certificate` passes, `100%` cell agreement (`0` false positives). |
| **C1** | **Out-of-Box Escape (`\|omega\| > 2.5`)** | Cell near $\omega \approx +2.49$ under torque $u = +0.4$ whose Q30 flow box crosses $\omega > 2.5$; also forged rank table claiming this cell good. | **FAIL / REJECTED** in BOTH checkers (`oob = true`, cell marked `NOT good`, forged certificate rejected by `verify_certificate`). |
| **C2** | **Self-Loop / Cycle Trap** | Passive controller ($u \equiv 0$) at hanging still ($\theta = \pi, \omega = 0$) or 2-cell cycle outside `TargetCells`, plus forged certificate claiming finite rank for the cycle. | **FAIL / REJECTED** in BOTH checkers (`rank = inf`, never good; forged rank table violates `rank[next] < rank[cur]` in `verify_certificate`). |
| **C3** | **Angle Wrap-Around Seam (`+-pi`)** | **(3a Negative):** Cell `i = 0` transitions across `-pi` into `i = N_theta - 1` which is blocked/bad (or forged transition drops wrapped columns). **(3b Positive):** On `(600, 360)` (or `(800, 480)`), clean trajectory wrapping `N_theta - 1 -> 0` into a valid target path (e.g. shifted/wrapped upright witness or valid seam-crossing transition verified through `evaluate_controller` & `verify_certificate`). | **(3a)** **FAIL / REJECTED** in BOTH checkers. **(3b)** **PASS** in BOTH checkers (proving genuine periodic wrap-around without a seam leak). |
| **C4** | **Exact Tie Between Two Torques** | Constructed Q4.11 weights yielding exact integer tie $y_{k_1} = y_{k_2}$ ($k_1 < k_2$) on a test cell: **(4a)** $k_1$ good, $k_2$ bad; **(4b)** $k_1$ bad, $k_2$ good. | Under `smallest_index`: **(4a)** `k2` ruled out $\Rightarrow$ cell **GOOD** in BOTH checkers; **(4b)** `k1` NOT ruled out $\Rightarrow$ cell **NOT GOOD** in BOTH checkers. |
| **C5** | **Tampered `sin` Table (1 Entry, 1 LSB)** | Identical to verified `M_trig = 1600` table except `S_tbl[800]` shifted by `+1` LSB away from true $\sin(\pi/1600)$ (where `2048·sin(pi/1600) ≈ 4.021`; error jumps from `~1.0e-5` to `~4.78e-4 > 1/4096 + 10^-6`). | **FAIL / REJECTED** immediately (`trig_table_ok = false` at index `800`) in BOTH checkers. |
| **C6** | **Tampered Certified Network (1 Weight, 1 LSB)** | **(6a Real-Network Hash Integrity):** Take a clean passing network (from C0 or S1), perturb `1` Q4.11 weight by `+-1` LSB (`+-1/2048`), and replay against the original unmodified certificate in `verify_certificate`. **(6b Deterministic 1-LSB-Margin Synthetic Witness):** Constructed Q4.11 witness whose margin on a designated cell is exactly `1` LSB (passing cleanly before tamper, and guaranteed to flip `allowed(cell)` and the cell's verdict under a `-1` LSB weight/bias perturbation so a clean network cannot fail by having excess margin). | **(6a)** Hash mismatch **REJECTED** in BOTH checkers (`verify_certificate = false`). **(6b)** Clean witness **PASSES** and `-1` LSB tamper flips `allowed(cell)` and cell verdict **CAUGHT** identically in BOTH checkers. |

---

## 9. Compute Governance, Execution Order & Reproducibility

- **Pendulum compute:** `0.00 CU` cloud GPU — trains and verifies strictly on local CPU / local workstation GPU (respecting the shared GPU lock and keeping `>= 8 GiB` free RAM).
- **Cart-Pole compute (Stage 1):** Uses L4/G4 via `colab_gpu.py` only when started by the swarm lead after checking `TURNS.md`, with measured unit balances before/after, fixed time cap (`<= 3 h` until measured rate is recorded; `<= 6 h` on L4 while others wait), half-hourly checkpointing, and confirmed teardown. Google Cloud is NOT used.
- **Strict execution order:**
  1. Lock this plan + pass **Pre-Run Blind Critic Review** (below) + commit and push plan.
  2. Land `SWING-PAGE` (`#control` "Training now") + `WATCH-0` ahead of long runs.
  3. Implement **Checker A** and **Checker B** by two independent workers who never see each other's code, and verify `7/7` controls (`C0–C6`) pass in BOTH with `100%` agreement.
  4. Run `SWING-TRAIN` (fixed 20-run S5 matrix with live `#control` updates) and `SWING-RIVALS` (S2 fair competitors, `20` trials/class), cross-checking every final artifact in BOTH Checker A and Checker B.
  5. Prove `S3a` in `PhysProof`, benchmark ONE real `S3b` shard, then execute Route A or Route B for `S3b`.
  6. Execute `SWING-CART` Stage 1 (`a–d`), apply the hard stop rule, and (only if a nonzero tube survives) commit a separate Stage 2 pre-registration before Stage 2.
- **Mandatory reproducibility command:** Every computing handover includes a single command reproducing the main pendulum verification numbers in `< 1 hour` on one CPU core, plus SHA-256 hashes of the trig table, trained weights, and cell masks, and a complete log of all failed/aborted runs.

---

## 10. Wording Discipline & Epistemic Boundaries

### 10.1 Three Distinct Trust Levels (Never Conflated)

1. **Checked by two independent exact-integer programs (`S1` without `S3`):** *"A network with 5,001 whole-number weights. Two independent exact-integer programs checked that it lifts this idealised pendulum from every state in the marked region and keeps it within 0.3 of upright."* — **NEVER called "proved".**
2. **Lean general soundness theorem only (`S3a` without `S3b`):** *"Lean proved that if the cell list passes the integer check, then every solution of the idealised pendulum equation from a good cell succeeds; the list itself was checked outside Lean by two independent programs."* (If Lean checks a verified-correct executable outside the kernel, state exactly that as its own third category.)
3. **Lean kernel check of the concrete network (`S3a` + `S3b`):** *"Lean proved the general pendulum soundness theorem and checked the reachable tube from hanging still for this concrete network via `decide +kernel` (with zero `native_decide` and zero custom axioms) on this idealised frictionless, zero-delay model."* If Lean checks only a subset of cells, state the exact cell count and fraction.

### 10.2 Prohibited Phrases (Zero Exceptions in Docs, Commits, Receipts, Pages, Live Feed)

| Prohibited Phrase / Claim | Required Honest Replacement |
| :--- | :--- |
| `"learns like a brain"` | `"trained a 2-hidden-layer quantized ReLU network"` |
| `"AI beats classical control"` | Report the full S2 table; if hand rule passes S1, explicitly state networks are not better |
| `"proved safe robot"` / physical hardware claims | `"idealised frictionless, zero-delay mathematical pendulum model"` |
| `"first"` / `"for the first time"` / `"AI discovered"` / `"revolutionary"` | Plain description of what was built and checked, crediting prior literature |
| `"proved"` for any computed, trained, simulated, or Python-checked number | `"computed"`, `"simulated"`, `"quick-checked"`, or `"checked by two exact-integer programs"` |
| `"passed"` / `"confirmed"` / `"refuted"` / `"verdict"` on live watch lines | Numeric progress only while running; marks decided only in the final committed receipt |
| Any suspected error in outside work | Write nothing anywhere; stop the lane and post `"This lane needs Claude."` |
| Any PII, local home path, workstation hostname, key, balance, or private IP | Repo-relative paths, anonymized pool tags (`U1`/`U2`/`U3`), first-name-only (`Mischa`) |

---

## Pre-Run Blind Critic Review

- **Critic Reviewer:** Independent Pre-Run Blind Plan Critic (`Gemini Neon`, read-only audit; did not author plan)
- **Review Date (UTC):** `2027-01-02`
- **Question 1 — How could this plan give a "yes" although the true answer is "no"?**
  Independent exact-arithmetic and 3,200-trajectory extremal ODE audits confirmed all pinned Q30 flow constants (`PI_*`, `COSH/SINH`, `R_TH_SUB_Q30 = 3200`, `R_W_SUB_Q30 = 12000`, `SAG_TH_Q30 = 469763`, `sag_w_q30`, `wrap_cols`, and `(800, 480)` region counts) are mathematically sound with 0 containment violations and 14–19% Taylor-remainder headroom. Five pre-lock defects were caught and fixed: (1) S3a's real-ODE conclusion uses integer `2*pi`-winding (`exists n : Z, |theta(t) - 2*pi*n| <= 3/10`) rather than unwrapped `|theta(t)| <= 3/10`, which fails whenever a swing-up wraps across `+-pi`; (2) S3b's packed-`Nat` blueprint handles signed Layer-0 inputs, signed difference-logit output weights `W^(3)_j - W^(3)_k` without ReLU/`>>> 11`, and an explicit `< 2^56` limb no-carry proof; (3) inter-sample `sag_w_q30` is documented as bounding the smooth `d = 0` reference solution while non-differentiable `d(t)` stays inside Gronwall `r_{w,s+1}`; (4) Checker B's suite adds an independent extremal real-ODE containment stress check (`>= 1,000` cells) to guard against shared-spec bugs before S3a; (5) S2 accounts for the `6,400`-byte trig table (`total_bytes_incl_trig` + matched coarse LUT) and grants Competitor 1 matched `(400, 240)` optimization within its 20 logged trials.
- **Question 2 — Would a bug-free pipeline pass every control (`C0–C6`) and check defined above?**
  Four clean-pipeline failure traps were caught and fixed before lock: (1) `C0` on `(80, 48)` is mathematically impossible (`Oracle StayInv = 0`, infeasible up through `(480, 288)`) and was moved to `(600, 360)` / `(800, 480)` with an independently verified `3 -> 2 -> 2 -> 9` Q4.11 linear-catch witness passing in `< 2.3 s`; (2) `C6` was split into hash-rejection on a real network (`C6a`) plus a deterministic 1-LSB-margin synthetic witness (`C6b`) so a clean network cannot fail by having excess margin; (3) wire-contract edge rules (`evaluate_controller` vs `verify_certificate`, unclamped `w_q in [-2049, 2049]`, closed `<=`/`>=` regions, `oob = true` on Step-1 guard violation, hull initialization, adaptive-block formula, and `tube_from_start_cells` BFS definition) were pinned so Checker A and Checker B achieve 100% agreement; (4) S5's IBP margin loss was restricted to suboptimal/unsafe actions `j not in G(c)` (avoiding the impossible `lb(y_0 - y_8) > 0` conflict on `StartCells` for `mlp_*_sym`), with `6,000` deterministic steps and `(800, 480)`-aligned hard-cell emphasis. Two minor prose figures (`sin_cos_q30` max error `4.74e-7` over `q <= 3`; `8/3,200` half-integer-adjacent trig entries with two valid encodings) were also corrected.
- **Pre-Run Verdict:** `PASS` (all 9 required amendments applied prior to plan lock commit)
