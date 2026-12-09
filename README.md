<!-- oled-neon:hero:start -->
<p align="center">
  <img src="docs/assets/hero-banner.png" alt="PhysProof Forge — Untrusted GPU CEGIS, Exact Q4.11 CROWN BaB Certificate Synthesis & Gate-0 Anti-Goodhart Guards for Lean 4.36 Physics" width="100%" />
</p>
<!-- oled-neon:hero:end -->

<p align="center">
  <a href="https://github.com/mischa-thisness/PhysProof"><img src="https://img.shields.io/badge/Target_Kernel-PhysProof_Lean_4.36-A855F7?style=flat-square&labelColor=111116" alt="Target Kernel: PhysProof Lean 4.36" /></a>
  <a href="https://physproof.thisness.us/#verify"><img src="https://img.shields.io/badge/Certificate-PP--0034_%C2%B7_592_Cells_%C2%B7_16_Shards-FF5E1A?style=flat-square&labelColor=111116" alt="PP-0034: 592 Gap-Free Cells across 16 Shards" /></a>
  <a href="guards/rsi_guard.py"><img src="https://img.shields.io/badge/Gate_0_Guards-IMMUTABLE__PATHS_%2B_SHA--256_Cone-00FF94?style=flat-square&labelColor=111116" alt="Gate 0 Anti-Goodhart Guards" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Core_Runtime-Python_%E2%89%A53.10_Stdlib-00E5FF?style=flat-square&labelColor=111116" alt="Pure Python >=3.10 Stdlib Core" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-A1A1AA?style=flat-square&labelColor=111116" alt="MIT License" /></a>
</p>

> **The zero-trust off-kernel synthesis, exact integer certificate replay, and anti-Goodhart quarantine workbench for [`PhysProof`](https://github.com/mischa-thisness/PhysProof).**
>
> **Strict architectural invariant:** `physproof-forge` has **zero authority inside any proof kernel**. Every neural controller, Lyapunov candidate, branch-and-bound certificate tree, and candidate patch synthesized here must pass independent machine verification by the Lean 4 (`v4.36.0`) kernel, `PhysProof`'s compile-time epistemic linters, and the unmodified Rust `nanoda_lib 0.4.33` WebAssembly verifier at [`physproof.thisness.us`](https://physproof.thisness.us/#verify).

<p align="center">
  <a href="#why-physproof-forge-exists">Why This Repo Exists</a> ·
  <a href="#what-it-accomplishes-today--gated-roadmap">Capabilities &amp; Roadmap</a> ·
  <a href="#architecture--zero-trust-boundary">Architecture</a> ·
  <a href="#technical-specification-exact-q411-crown-bab">Q4.11 CROWN Spec</a> ·
  <a href="#technical-specification-gate-0-anti-goodhart-guards">Anti-Goodhart Spec</a> ·
  <a href="#cli-reference--reproducibility">CLI Reference</a> ·
  <a href="docs/README.md">Council &amp; Research Docs</a> ·
  <a href="#4-repository-verified-stack">Ecosystem</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Why `physproof-forge` Exists

Formalizing mathematical physics and verified neural control creates an inherent tension between **heavy numerical/AI search** and **small, auditable proof kernels**:

1. **Keeping `PhysProof` Pure Lean (`CC0-1.0`, Zero Python/PyTorch Bloat).**
   Synthesizing a non-linear neural feedback controller and partitioning a continuous phase-space domain into hundreds of gap-free certified cells requires PyTorch gradient descent, GPU counterexample-guided inductive synthesis (CEGIS), and priority-queue branch-and-bound (BaB) refinement. None of that belongs inside [`PhysProof`](https://github.com/mischa-thisness/PhysProof). Isolating all untrusted Python search, quantization, and code emission in `physproof-forge` keeps `PhysProof` a pure Lean 4 repository while preserving a reproducible, bit-exact producer for every generated Lean shard.

2. **Eliminating Floating-Point Drift Between Search and Kernel Replay.**
   Standard neural verification pipelines train in IEEE-754 `float32`/`float64` and hand off floating-point bounds that fail or diverge when replayed in exact arithmetic. `physproof-forge` enforces a **Quantize-Before-Verify** discipline: PyTorch trains candidate weights, immediately snaps every weight and bias to exact `Q4.11` (`1/2048`) integers, and hands the candidate to a pure-Python stdlib mirror ([`control/q411_crown.py`](control/q411_crown.py)) whose `2^20`-scaled outward-rounded affine arithmetic (`Aff2`) matches Lean 4's `Int.ediv` semantics **bit-for-bit**. If `verify_cert.py` accepts a tree, Lean 4's zero-Mathlib `checkCertTree` accepts the exact same integer tree without a single rounding discrepancy.

3. **Preventing Reward Hacking ("Goodharting") Before Any Automated Proof Search Runs.**
   AI-assisted proof synthesis can easily produce a false "green" build by weakening a theorem statement, mutating an upstream helper `def`, suppressing a linter, or touching a locked frontier file. Rather than building an autonomous loop first and bolting on safety later, `physproof-forge` ships the **Gate 0 anti-Goodhart barrier** ([`guards/rsi_guard.py`](guards/rsi_guard.py)) upfront — locking down immutable trust-base paths and computing transitive dependency-cone cryptographic pins (`statement_and_defs_sha256`) that fail closed whenever either a target statement or *any* upstream helper definition drifts.

---

## What It Accomplishes Today & Gated Roadmap

### Operational Today (Verified End-to-End)

| Subsystem | What It Delivers Today | Downstream Kernel Proof / Gate | Entrypoint |
| :--- | :--- | :--- | :--- |
| **Exact Q4.11 CROWN BaB Engine** | Bit-for-bit Python stdlib mirror of Lean 4's `Init`-only `Aff2` outward-rounded affine arithmetic (`2^20` resolution, strict `Q4.11` `w % 512 = 0` weights, fused `affDot`, exact 3-vertex `affReLU`, forced dissipative Strang-split ZOH Duffing propagation, priority-queue BSP tree builder). | Replayed verbatim by `PhysProof/Targets/NeuralControl/KernelReplay/{Dyadic,MLP,CertTree}.lean` (`0 sorry`, `0 native_decide`). | [`control/q411_crown.py`](control/q411_crown.py) |
| **GPU Quantize-Before-Verify CEGIS** | Trains a width-8 ReLU neural controller + positive-definite quadratic Lyapunov function $V(x,v) = p_{11}x^2 + 2p_{12}xv + p_{22}v^2$ on the double-well Duffing basin $D = [-0.75, 0.75] \times [-1, 1]$, harvesting CROWN counterexamples and tightening the decrease margin to $\eta = 160 / 2^{20}$. | Certifies **`PP-0034` (`whole`)** — `duffing_neural_zoh_practical_stability` across **`592` gap-free cells** (`6` actively switching ReLU neurons in basin). | [`control/cegis_duffing.py`](control/cegis_duffing.py) |
| **Balanced 16-Shard Lean Emitter & Negative Controls** | Partitions any verified `CertTree` into 16 balanced zero-Mathlib Lean 4 shards (`<= 200k` heartbeats/shard), exports compact Canvas2D visualization JSON, and checks both **1-LSB (`-1/2048`) bias tamper rejection** and **passive $u \equiv 0$ failure** before emitting Lean. | Emits `DuffingCert/{Spec,Shard00..Shard15,Assembly,Theorem}.lean` (`PP-0147`–`PP-0149`); 4 closures independently re-checked in browser Wasm `nanoda_lib 0.4.33`. | [`control/emit_lean_shards.py`](control/emit_lean_shards.py)<br>[`control/verify_cert.py`](control/verify_cert.py) |
| **Wave 1A Dual-Witness Synthesizers (`CNL-20261208-15A8`)** | Bit-exact pure-stdlib (+ optional lazy `[gpu]` PyTorch) asymmetric $\alpha \in [0, 1]$ lower-slope optimizer (`-36.4%` multi-layer bound width vs. symmetric chord) and convex rational SDP dual-multiplier $\lambda$ synthesizer with automatic 1-LSB tamper negative controls & pure-`Init` Lean 4.36 witness emitters. | Matches `PhysProof/Targets/NeuralControl/KernelReplay/AlphaCrown.lean` (`PP-0156`) and zero-Mathlib `SDPCrown/RatKernel.lean` (`PP-0036`, `PP-0155`) bit-for-bit. | [`control/alpha_crown_synth.py`](control/alpha_crown_synth.py)<br>[`control/sdp_crown_synth.py`](control/sdp_crown_synth.py) |
| **Gate 0 Anti-Goodhart Quarantine, Transitive Cone Pinning, Kernel NDJSON Pinning, Guard-Mutation CI, Saturation Stoppers & Blind-Review Gate** | Zero-dependency fail-closed `IMMUTABLE_PATHS` quarantine (`10` `GapCorrectness*` files, `12` locked `PermanentSorryRegistry` modules, `Validation/*`, `Util/*`, `Linter.lean`, `LiveAxiomInventory.lean`, `TheoryCerts/Contract.lean`, `TRUST.md`, `README.md`, `LICENSE`, `NOTICE.md`, `LICENSES/*`, `vendor/*`, `formalization.yaml`, `lakefile.*`, `.github/*`), positive `TheoryCerts/<Id>/` write-allowlist, `v2` BFS transitive `statement_and_defs_sha256` pinning (hashing anonymous `instance`s + `macro`/`notation`/`elab`), kernel-level `lean4export 3.1.0` NDJSON Merkle-DAG pinning + statement-origin separation + recursor-rule auditing (`guards/ndjson_pin.py`), `21/21` single-guard mutation CI gate (`guards/guard_mutation.py`), split `PPLE v1` + Class-C receipts mandating `first_unjustified_step` & `saturation_state`, Wave 1A/Wave 2 information-saturation early stoppers, and fail-closed 3-mode blind audit + clean-room reproduction promotion gate (`74/74` zero-dep stdlib unit tests PASS). | Enforced branch-agnostically in `PhysProof`'s blocking PR gate (`.github/workflows/hygiene-gate.yml` + `verify-pin`) and `physproof-forge` CI (`.github/workflows/ci.yml`). | [`guards/rsi_guard.py`](guards/rsi_guard.py)<br>[`guards/ndjson_pin.py`](guards/ndjson_pin.py)<br>[`guards/guard_mutation.py`](guards/guard_mutation.py)<br>[`guards/spdx_audit.py`](guards/spdx_audit.py)<br>[`guards/pple_receipt.py`](guards/pple_receipt.py)<br>[`guards/saturation.py`](guards/saturation.py)<br>[`guards/blind_review.py`](guards/blind_review.py) |
| **Wave 2 MVW2 + Real UV/BSM Cert #2 & `G2-Phase2` Readiness (`CNL-20261208-2E61`)** | Pure-MIT, zero-MSVC native Windows 11 SMEFT/WET falsification slice (`BasisGen v1.0.4`, `wilson`, 8-obs `flavio` + `pyhf` + live `pdg==2026.0` + WP25; 4 anomaly-free UV templates $U(1)_{L_\mu - L_\tau}$, $U(1)_{B-L}$, $S_3$, $U_1$; 4-diagnostic Occam panel + post-hoc shimmed `smelli` max `|Δχ²| <= 0.52`; split `PPLE v1` `edge.wasm` `rc=0`) plus Gate `G2-Phase2` Colab Linux `CLASS`/`smelli`/`candl-like` (`0.200 CU/ep <= 1.5 CU`) & local GPU `sbi v0.28.0` SBC/TARP (`100%` exact-LL recall, `98–99%` OOD rejection) benchmark drivers. | Emits pure-`Init` Class A `Mvw2Pilot/Cert.lean` (Cert #1, `224.3 ms`) and `UvZPrimeLeptoquark/Cert.lean` (Cert #2, `233.9 ms`, `4.80 MiB` `nanoda_lib 0.4.33` Wasm); see [`docs/uv_sweep_verdict_card.md`](docs/uv_sweep_verdict_card.md) & [`docs/research/G2_phase2_readiness_audit.md`](docs/research/G2_phase2_readiness_audit.md). | [`wave2/run_uv_sweep.py`](wave2/run_uv_sweep.py)<br>[`wave2/uv_models.py`](wave2/uv_models.py)<br>[`wave2/benchmarks/`](wave2/benchmarks/) |

### Gated Roadmap (Executive Council Charters `CNL-20261208-15A8` & `CNL-20261208-2E61`)

> [!IMPORTANT]
> **Autonomous RSI Execution Status: DISABLED BY DEFAULT (All 4 Pre-Activation Gates `G0-Sec`, `G0-Data`, `G0-SPDX`, `G1-MVW2` + All 5 `G2-Phase2` Readiness Criteria CLEARED).**
> Under ratified Executive Council Decisions [`CNL-20261208-15A8`](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261208-15A8_physproof_rsi_charter.md) and [`CNL-20261208-2E61`](docs/council/CNL-20261208-2E61_wave2_physproof_forge_charter.md) (grounded in Deep Research Dossier [`DR-20261208-D203`](docs/research/DR-20261208-D203_wave2_physproof_forge_unified_physics.md)), `physproof-forge` is governed strictly outside the kernel TCB. Manual native Windows 11 MVW2 (`Mvw2Pilot` + real UV sweep `UvZPrimeLeptoquark`) and all Gate `G2-Phase2` prerequisites ([`docs/research/G2_phase2_readiness_audit.md`](docs/research/G2_phase2_readiness_audit.md)) have passed independent verification; no scheduled autonomous sidecars or `rsi/auto/*` bots run without explicit operator activation.

Planned gated expansions once explicitly authorized (see [`docs/README.md`](docs/README.md) for full Council & Deep Research records):
- **Wave 1A — Asymmetric α-CROWN & SDP-CROWN Dual-Witness Generators:** Off-kernel Python/GPU optimizers synthesizing optimizable lower-slope $\alpha \in [0, 1]$ vectors and exact rational SDP dual multipliers $\lambda$ for `PhysProof`'s `AlphaCrown.lean` (`PP-0156`) and zero-Mathlib `SDPCrown/RatKernel.lean` (`PP-0036`, `PP-0155`).
- **Wave 1B — Gated Candidate Synthesis & Air-Gapped Attestation Receipts:** Producing structured `PPLE v1` search-episode traces verified exclusively by `PhysProof`'s Lean 4.36 kernel + `nanoda_lib 0.4.33` Wasm closures and signed post-merge in GitHub's reviewer-gated `engine-attest` Environment (zero signing keys ever present on synthesis or Colab hosts).
- **Wave 2 (MVW2) — Grammar-Bounded SMEFT/WET Multi-Experiment Falsification Workbench (`CNL-20261208-2E61`):** Pure-MIT native Windows 11 vertical slice (`BasisGen`, `wilson`, 4D/8D `flavio`, `pyhf`, `pdg`, `nautilus-sampler`, `anesthetic`, clean-room MDL) with Two-Repo SPDX Firewall and zero-Mathlib Class A Lean 4.36 certificates (`<5 MiB` `nanoda_lib` Wasm), sharing `CNL-20261208-15A8`'s single global compute/PR cap.

---

## Architecture & Zero-Trust Boundary

<!-- oled-neon:arch:start -->
<p align="center">
  <img src="docs/assets/forge-architecture.png" alt="PhysProof Forge Architecture — Untrusted GPU CEGIS & Exact Q4.11 CROWN BaB -> Gate-0 Anti-Goodhart Firewall -> Trusted PhysProof Lean 4.36 Kernel & nanoda_lib Wasm" width="100%" />
</p>
<!-- oled-neon:arch:end -->

Every artifact crossing from `physproof-forge` into `PhysProof` obeys a strict **three-zone separation of privilege**:

1. **Zone 1 — Untrusted Search & Synthesis (`physproof-forge/control/`):** Free to run PyTorch, CUDA, heuristics, and branch-and-bound refinement. Bugs here can only waste compute or produce a rejected candidate; they **cannot** create an unsound proof.
2. **Zone 2 — Gate 0 Anti-Goodhart Firewall (`physproof-forge/guards/` + `PhysProof` CI):** Inspects every proposed diff before kernel acceptance: rejects any edit touching `IMMUTABLE_PATHS`, verifies `statement_and_defs_sha256` across the transitive dependency cone so helper `def`s cannot be quietly weakened, and enforces `PhysProof`'s escape-hatch lexer (`check_lean_hygiene.py --vendor-audit`).
3. **Zone 3 — Trusted Verification Kernel & Air-Gapped Attestation (`PhysProof` + `nanoda_lib 0.4.33` + `physproof-live`):** Lean `v4.36.0` replays the emitted zero-Mathlib integer certificate (`0 sorry`, `0 native_decide`, `8` root linters, two-sided axiom & native-axiom confinement), `lean4export 3.1.0` exports standalone proof closures re-checked independently by upstream Rust `nanoda_lib 0.4.33` in-browser Wasm, and `physproof-live`'s air-gapped `engine-attest` workflow signs `PPLE v1` artifacts with Ed25519 verified natively at the Cloudflare Edge via WebCrypto.

---

## Technical Specification: Exact Q4.11 CROWN BaB

### 1. Fixed-Point Representation & Lean 4 `Int.ediv` Parity

All internal affine computations operate over exact arbitrary-precision Python `int` values representing dyadic rationals at internal scale $S = 2^{20} = 1{,}048{,}576$ (`Q_SCALE`), while neural network weights and biases are constrained to the signed **Q4.11** lattice with quantum $q = 2^9 / 2^{20} = 1 / 2048$ (`Q_WEIGHT_STEP = 512`, `Q11_SCALE = 2048`):

$$x_{\mathbb{R}} = \frac{x_{\mathbb{Z}}}{2^{20}}, \qquad w_{\mathbb{Z}} \in 512 \cdot \mathbb{Z} \cap [-32768 \cdot 512,\; 32767 \cdot 512]$$

Crucially, Python's floor division `a // s` (for $s > 0$) coincides identically with Lean 4's Euclidean division `Int.ediv` on all signed integers $a \in \mathbb{Z}$:

$$\mathrm{ediv\_floor}(a, s) = \left\lfloor \frac{a}{s} \right\rfloor = a \mathbin{\text{//}} s, \qquad \mathrm{ediv\_ceil}(a, s) = \left\lceil \frac{a}{s} \right\rceil = (a + s - 1) \mathbin{\text{//}} s$$

This eliminates sign-dependent truncation mismatch between Python and Lean 4's `Dyadic.lean`.

### 2. First-Order Outward-Rounded `Aff2` Arithmetic

Over any 2D state box $B = [x_{\text{lo}}, x_{\text{hi}}] \times [v_{\text{lo}}, v_{\text{hi}}]$ with center $(c_x, c_v)$ and half-radii $(r_x, r_v)$, an `Aff2` form $(a_0, a_x, a_v, e)$ with $e \ge 0$ certifies the exact real enclosure for all $(x, v) \in B$:

$$\left|\, f(x, v) - \frac{a_0 + a_x (x - c_x) + a_v (v - c_v)}{S} \,\right| \;\le\; \frac{e}{S}$$

Each elementary operator (`aff_scale`, `aff_mul`, `aff_sq`, fused `aff_dot`, `aff_clamp`) absorbs **both** nonlinear cross-terms and Euclidean integer-division rounding defects into the non-negative radius $e$ via:

$$\mathrm{aff\_rounding\_slack}(r_x, r_v) \;=\; 1 + \left\lceil \frac{r_x}{S} \right\rceil + \left\lceil \frac{r_v}{S} \right\rceil$$

### 3. Exact 3-Vertex `affReLU` Triangle Relaxation

For a pre-activation `Aff2` enclosure with certified bounds $[\mathrm{lo}, \mathrm{hi}]$:
- **Strictly active ($\mathrm{lo} \ge 0$):** exact identity $a$.
- **Strictly inactive ($\mathrm{hi} \le 0$):** exact zero $(0, 0, 0, 0)$.
- **Crossing ($\mathrm{lo} < 0 < \mathrm{hi}$):** computes integer chord slope $\lambda = \lfloor S \cdot \mathrm{hi} / (\mathrm{hi} - \mathrm{lo}) \rfloor$, midpoint intercept $\mu = \lfloor -\lambda \cdot \mathrm{lo} / (2 S) \rfloor$, and evaluates the exact maximum defect over all three vertices of the ReLU epigraph triangle $\{\mathrm{lo}, 0, \mathrm{hi}\}$:

$$e_{\mathrm{tri}} = \left\lceil \frac{\max\bigl(\,|\lambda\,\mathrm{lo} + S\mu|,\; |S\mu|,\; |S\,\mathrm{hi} - (\lambda\,\mathrm{hi} + S\mu)|\,\bigr)}{S} \right\rceil$$

Because $\mathrm{ReLU}$ is convex and piecewise-linear with kink at $0$, bounding the three vertices $\{\mathrm{lo}, 0, \mathrm{hi}\}$ soundly bounds the entire crossing interval (proved in `PhysProof.NeuralControl.affReLU_sound`).

### 4. Forced Dissipative Strang-Split ZOH Duffing Plant & Lyapunov Spec

The default benchmark stabilizes the unstable origin of the 2D double-well Duffing oscillator with gradient $\nabla V_{\text{pot}}(x) = 2x + 3x^2 + x^3$ under zero-order-hold (ZOH) neural control $u = \mathrm{clamp}(\mathrm{MLP}(x, v), -u_{\max}, u_{\max})$ and dissipative Strang velocity-Verlet propagation:

$$v_{1/2} = \gamma v - \tfrac{h}{2}\nabla V_{\text{pot}}(x) + \tfrac{h}{2} u, \qquad x' = x + h v_{1/2}, \qquad v' = \gamma v_{1/2} - \tfrac{h}{2}\nabla V_{\text{pot}}(x') + \tfrac{h}{2} u$$

Default certified parameters (`PP-0034`):
- Step size $h = 1/16 = 0.0625$, half-step $h/2 = 1/32$, damping factor $\gamma = 127/128 = 0.9921875$ (Jacobian determinant $\det D\Phi_h = \gamma^2 < 1$, respecting Liouville's theorem), saturation $u_{\max} = 4$.
- Verification domain $D = [-0.75, 0.75] \times [-1, 1]$, excluded target ball $B_r = [-0.0625, 0.0625]^2$, certified Lyapunov sublevel $\Omega_c = \{V \le 0.50\}$, strict decrease margin $\eta = 160 / 2^{20}$.
- Every leaf of the gap-free BSP `CertTree` is discharged as one of three kernel-verified predicates:
  1. **`.insideBall`** — $B \subseteq B_r$ (already inside the explicitly declared origin trap ball, proved forward-invariant into $\{V \le 1/64\}$ by `duffing_ball_trap_ok`);
  2. **`.outsideSublevel`** — $\mathrm{lower}(V(B)) > c$ (strictly outside the certified basin $\Omega_c$);
  3. **`.decrease`** — $\Phi_h(B) \subseteq D$ **and** $\mathrm{upper}(V(\Phi_h(B)) - V(B)) \le -\eta$ (forward invariance + strict Lyapunov descent).

### 5. Balanced 16-Shard Emission & Mandatory Pre-Emission Negative Controls

[`control/emit_lean_shards.py`](control/emit_lean_shards.py) greedily expands the largest-leaf internal split nodes until reaching `target_shards = 16` balanced subtrees, emitting:
- `Spec.lean` — integer parameters, Q4.11 weights, Lyapunov matrix $P$, and deterministic SHA-256 fingerprint;
- `Shard00.lean` … `Shard15.lean` — independent parallel zero-Mathlib `Init`-only `CertTree` proofs (`<= 200k` heartbeats each, zero `native_decide`);
- `Assembly.lean` & `Theorem.lean` — root assembly, representative Two-Plane `checkLeafPath` witness, exact tightest-leaf **1-LSB bias tamper rejection** (`PP-0148`), **passive $u \equiv 0$ failure** (`PP-0149`), and full `RealBridge` lift (`PP-0034`).

---

## Technical Specification: Gate 0 Anti-Goodhart Guards

[`guards/rsi_guard.py`](guards/rsi_guard.py) implements two zero-dependency, fail-closed barriers shared across local workflows and `PhysProof`'s blocking PR CI (`.github/workflows/hygiene-gate.yml`):

### 1. `IMMUTABLE_PATHS` Quarantine (`check-paths`)

Any diff touching a path matching the following rules fails with exit code `1`:
- **10 `GapCorrectness*` files** (`^PhysProof/Foundations/ItFromBit/GapCorrectness[^/]*\.lean$`) — protects the `>60 min` `.olean` rebuild cliff and the pinned `24` `native_decide` allowlist.
- **12 locked `PermanentSorryRegistry` frontier modules** (`Sun.lean`, `AwarenessBridge.lean`, `GaiaSimulation.lean`, `ChiangTest.lean`, `CompressionIntelligence.lean`, `GlobalWorkspace.lean`, `HonestGaps.lean`, `LanguageOfThought.lean`, `PvsNPCompiled.lean`, `SheafOfSorries.lean`, `TaoICM.lean`, `TegmarkIPAM.lean`).
- **TCB, Validation & Build Infrastructure:** `PhysProof/Validation/*`, `PhysProof/Util/*`, `PhysProof/Linter.lean`, `PhysProof/Axioms/LiveAxiomInventory.lean`, `TRUST.md`, `README.md`, `lean-toolchain`, `lakefile.*`, `lake-manifest.json`, `.github/*`.

### 2. Source-Level Transitive Dependency-Cone Pinning (`statement_and_defs_sha256`)

Hashing only a theorem's type signature is vulnerable to **upstream definition drift** (e.g., changing a helper predicate `def ValidSpec ... := True` in an imported module while leaving the theorem statement verbatim). `compute_statement_and_defs_pin` closes this vector for zero-Lean PR CI via a deterministic two-hash Merkle transcript (`schema: "physproof-rsi-pin/v2"`):

1. Strip Lean 4 line comments (`--`) and **arbitrarily nested** block comments (`/- ... -/`) while preserving string literals (`strip_lean_comments`).
2. Follow all local `PhysProof.*` imports transitively (`collect_transitive_modules`) and parse top-level declarations with namespace tracking.
3. Extract the target theorem's normalized signature up to its top-level `:=` (excluding its proof body) → **`statement_sha256`**.
4. Run a BFS over every project-local non-theorem helper declaration (`def`, `abbrev`, `structure`, `class`, `inductive`, `opaque`, `axiom`, `instance`), matching anonymous `instance` declarations, and all imported `macro`/`notation`/`elab`/`syntax` declarations.
5. Hash the canonical sorted transcript:
   ```text
   TARGET\0<file>\0<full_name>\0<normalized_sig>\n
   DEF\0<file>\0<kind>\0<full_name>\0<sha256(normalized_full)>\n
   ...
   ```
   → **`statement_and_defs_sha256`**.

**Property:** Refactoring or completing a theorem's proof body preserves both hashes; mutating the theorem signature **or** any reachable helper definition, anonymous instance, or syntax extension in the same file or any imported file fails closed with exact attribution of `mutated` / `removed` helper definitions.

### 3. Kernel-Level `lean4export 3.1.0` NDJSON Cone Pinning & Statement-Origin Separation (`guards/ndjson_pin.py`)

Source-text regex scanning enables fast zero-Lean GitHub Actions checks, but can miss subtle elaboration surfaces (`open scoped`, `attribute [instance]`, `mutual`, `variable` binders, namespace shadowing, escaped names). [`guards/ndjson_pin.py`](guards/ndjson_pin.py) (`schema: "physproof-ndjson-pin/v1"`) operates directly on the kernel-elaborated `lean4export 3.1.0` `.ndjson` / `.ndjson.gz` proof closure that `nanoda_lib 0.4.33` typechecks:

- **Linear `O(|V|)` ID-Invariant Merkle-DAG Hashing:** Structurally hashes every `Name`, `Level`, and `Expr` by content (invariant to `in`/`il`/`ie` table renumbering and cosmetic binder alpha-renaming, while preserving de Bruijn indices and `binderInfo`). Proof-body refactors preserve both `kernel_statement_sha256` and `kernel_statement_and_type_cone_sha256`.
- **Full Type-Cone & Recursor Pinning:** Hashes helper `def` types & bodies and full mutual `inductive` blocks including recursor reduction rules (`recs[].rules[].rhs`), catching forged recursors.
- **Proof-Trust & Statement-Origin Separation:** Traverses the full proof closure (`type` + `value`) to reject unauthorized axioms (`> {propext, Classical.choice, Quot.sound}`), `unsafe` declarations, `partial` definitions, and non-allowlisted `opaque` constants, and enforces project-scoped (`--project-root` + `--allow-statement-prefix`), global, or negative (`--forbid-statement-prefix`) statement-origin boundaries.

### 4. Single-Guard Mutation CI Gate (`guards/guard_mutation.py`)

Positive unit tests alone cannot catch an accidental deletion or weakening of a fail-closed guard. [`guards/guard_mutation.py`](guards/guard_mutation.py) (`schema: "physproof-guard-mutation/v1"`, blocking on both Ubuntu and Windows 11 in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) mirrors `physproof-system`'s hardware mutant gate for all 6 `guards/*.py` modules:

- Stages an isolated temporary copy (never modifying the working tree) and confirms unmodified baseline tests pass.
- Applies **21 cataloged single-guard weakening mutants** (`rsi_guard`, `ndjson_pin`, `spdx_audit`, `pple_receipt`, `blind_review`, `saturation`), requiring unique source anchors, clean `py_compile`, **positive control PASS** (prevents crashes/syntax errors masquerading as kills), and **negative control FAIL** (`21/21` `100%` kill rate required).

---

## CLI Reference & Reproducibility

### Installation

The exact integer verifier, shard emitter, and anti-Goodhart guards require **only Python ≥ 3.10 standard library** (zero third-party dependencies):

```bash
git clone https://github.com/mischa-thisness/physproof-forge.git
cd physproof-forge

# Verify Gate 0 anti-Goodhart guard suite (74/74 unit tests + 21/21 guard-mutation CI gate)
python -m unittest discover -s tests -v
python -m guards.guard_mutation --repo . --workers 4
```

For GPU/CPU PyTorch CEGIS training (`control/cegis_duffing.py`), install the optional `gpu` extra:

```bash
pip install -e ".[gpu,dev]"
```

### Synthesize, Verify & Emit Track 5B Duffing Certificates

```bash
# 1. Train Q4.11 width-8 ReLU Duffing controller + exact integer CROWN BaB certificate
python -m control.cegis_duffing --out out/duffing_cert.json

# 2. Independently verify the exact integer tree, SHA-256, passive u=0 failure,
#    1-LSB (-1/2048) bias tamper rejection, and active ReLU nonlinearity
python -m control.verify_cert out/duffing_cert.json

# 3. Emit 16 balanced zero-Mathlib Lean 4 shards + Canvas2D visualization JSON
python -m control.emit_lean_shards \
  --cert out/duffing_cert.json \
  --out-lean ../PhysProof/PhysProof/Targets/NeuralControl/DuffingCert \
  --out-web  ../physproof-live/public/control-cert.json \
  --shards 16
```

### Run Gate 0 Anti-Goodhart Guards (`guards/rsi_guard.py`)

```bash
# Check git diff against IMMUTABLE_PATHS quarantine (exit 1 on any hit)
python -m guards.rsi_guard check-paths \
  --repo ../PhysProof \
  --git-diff origin/main...HEAD

# Compute a transitive dependency-cone pin for a target theorem
python -m guards.rsi_guard pin \
  --repo ../PhysProof \
  --file PhysProof/Targets/NeuralControl/DuffingCert/Theorem.lean \
  --decl duffing_neural_zoh_practical_stability \
  --out out/pp0034.pin.json

# Fail closed if the theorem statement OR any upstream helper def drifted
python -m guards.rsi_guard verify-pin \
  --repo ../PhysProof \
  --pin out/pp0034.pin.json

# Compute & verify a kernel-level lean4export 3.1.0 NDJSON statement/type-cone pin + origin audit
python -m guards.ndjson_pin pin \
  --ndjson ../physproof-system/build/proofs/leanos_p61_prime.ndjson.gz \
  --decl PhysProofISA.ItsCrypto.p61_prime \
  --project-root PhysProofISA. \
  --allow-statement-prefix PhysProofISA. \
  --out out/p61_prime.ndjson-pin.json
python -m guards.ndjson_pin verify \
  --ndjson ../physproof-system/build/proofs/leanos_p61_prime.ndjson.gz \
  --pin out/p61_prime.ndjson-pin.json

# Run the Gate 0 single-guard mutation suite (21/21 mutants killed required)
python -m guards.guard_mutation --repo .
```

---

## Repository Layout

```text
physproof-forge/
├── control/
│   ├── q411_crown.py        # Pure-stdlib exact 2^20 Aff2 & Q4.11 CROWN BaB mirror of Lean 4
│   ├── cegis_duffing.py     # PyTorch GPU/CPU Quantize-Before-Verify CEGIS trainer
│   ├── emit_lean_shards.py  # Balanced 16-shard zero-Mathlib Lean 4 + Canvas2D JSON emitter
│   └── verify_cert.py       # Standalone exact tree, 1-LSB tamper & passive u=0 CLI verifier
├── guards/
│   ├── rsi_guard.py         # Gate G0-Sec IMMUTABLE_PATHS, TheoryCerts allowlist & v2 transitive SHA-256 pinning
│   ├── ndjson_pin.py        # Kernel-level lean4export 3.1.0 NDJSON Merkle-DAG cone pin, recursor & statement-origin auditor
│   ├── guard_mutation.py    # Pure-stdlib single-guard mutation CI verifier (21/21 fail-closed guard mutants)
│   ├── spdx_audit.py        # Gate G0-SPDX zero-dep pyproject, source firewall, transitive wheel & bundled-data auditor
│   ├── pple_receipt.py      # Split PPLE v1 binary encoder + Class-C trust_tier, first_unjustified_step & zero-PII receipt validator
│   ├── saturation.py        # Information-saturation early stoppers for Wave 2 trial ledgers & Wave 1A CEGIS loops
│   └── blind_review.py      # Fail-closed 3-mode blind failure-mode audit + clean-room reproduction promotion gate
├── wave2/
│   ├── grammar.py           # BasisGen v1.0.4 dim<=6 enumeration + exact Contract.lean anomaly/positivity mirror
│   ├── likelihood.py        # 4D WET wilson + 8-obs flavio + pyhf + PDG 2026 + post-hoc shimmed smelli mode audit
│   ├── occam.py             # 4-diagnostic Occam panel (nautilus vs dynesty, ±1-dec sweep, anesthetic d_G, MIT MDL)
│   ├── emit_theory_cert.py  # Pure-Init Class A Lean 4.36 emitter, nanoda_lib Wasm & edge.wasm runners, Verdict Card
│   └── run_mvw2_pilot.py    # End-to-end native Windows 11 MVW2 vertical slice pilot CLI
├── tests/
│   ├── test_q411_crown.py   # Exact Int.ediv, Aff2 enclosure & Q4.11 quantization tests
│   ├── test_rsi_guard.py    # Fail-closed quarantine, anonymous-instance/macro pin, allowlist & PPLE v1 tests
│   ├── test_ndjson_pin.py   # Kernel NDJSON ID-invariance, recursor forgery, axiom/unsafe/partial & origin separation tests
│   ├── test_guard_mutation.py # Guard-mutation positive controls, anchor uniqueness & survivor/false-kill meta-controls
│   ├── test_spdx_audit.py   # Fail-closed pyproject zero-dep, banned-package & source-firewall tests
│   ├── test_epistemic_guards.py # Fail-closed saturation stoppers, blind-review anti-collusion & receipt tests
│   └── test_wave2_grammar.py # 4 planted-truth negative controls & pure-Init Lean emitter tests
├── .github/workflows/ci.yml # Blocking Ubuntu + Windows 11 stdlib guard tests + transitive G0-SPDX CI
├── docs/
│   ├── README.md            # Public index of Executive Council records & Deep Research dossiers
│   ├── mvw2_pilot_verdict_card.md # Verified 1-screen Gate G1-MVW2 Human Verdict Card
│   ├── council/             # Scrubbed Executive Council Decision Records (CNL-20261208-2E61)
│   ├── research/            # Scrubbed Primary-Source Deep Research Dossiers (DR-20261208-D203)
│   └── assets/              # OLED × Google Neon hero, social preview, SVG/PNG icon & architecture schematic
├── pyproject.toml           # Package metadata (stdlib core; optional [gpu] & [dev] extras)
├── CITATION.cff             # Citation metadata
├── CHANGELOG.md             # Keep a Changelog 1.1.0 history
└── LICENSE                  # MIT License
```

---

## 4-Repository Verified Stack

`physproof-forge` is the **off-kernel synthesis & anti-Goodhart companion** to the 3-repository verified computing stack:

| Repository | Role | Trust Boundary | License |
| :--- | :--- | :--- | :---: |
| **`mischa-thisness/physproof-forge`** *(this repo)* | **Off-kernel GPU CEGIS, exact Q4.11 CROWN BaB certificate synthesis, 16-shard Lean emission & Gate-0 anti-Goodhart guards** | **Zero-Trust Producer + Pre-Kernel Quarantine** | **MIT** |
| [`mischa-thisness/PhysProof`](https://github.com/mischa-thisness/PhysProof) | Layer 6: Standalone Lean `v4.36.0` + Mathlib + TauCeti mathematical physics, neural control replay (`PP-0034`, `PP-0036`), 8 root linters & empirical omnibus | **Trusted Lean 4 Kernel + Compile-Time Gates** | CC0-1.0 |
| [`mischa-thisness/physproof-system`](https://github.com/mischa-thisness/physproof-system) | Layers 1–4: Zero-Mathlib RV64IMW ISA, Stage-3 Sv39 microkernel, Aeneas/rustc TV, 4-phase RTL & SKY130A GDSII silicon (`0` DRC / `0` LVS) | **Zero-Mathlib Kernel + Hardware Equiv** | MIT |
| [`mischa-thisness/physproof-live`](https://github.com/mischa-thisness/physproof-live) | Layers 5 & 7: 240Hz Rust Wasm + WebGPU observatory, `54` in-browser `nanoda_lib 0.4.33` proof closures & air-gapped Ed25519 `PPLE v1` attestation | **Independent Rust Kernel + Edge Verification** | MIT |

---

## Citation

If you use `physproof-forge`'s exact Q4.11 CROWN branch-and-bound certificate pipeline or transitive dependency-cone anti-Goodhart guards in your research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{physproof_forge_2026,
  author       = {Mischa},
  title        = {physproof-forge: Off-Kernel Neural Control CEGIS, Exact Q4.11 CROWN BaB Synthesis, and Gate-0 Anti-Goodhart Guards for PhysProof},
  year         = {2026},
  url          = {https://github.com/mischa-thisness/physproof-forge},
  license      = {MIT}
}
```

## License

Released under the [MIT License](LICENSE). Emitted pure-Lean certificate shards committed upstream into [`PhysProof`](https://github.com/mischa-thisness/PhysProof) are dedicated to the public domain under `CC0-1.0`.
