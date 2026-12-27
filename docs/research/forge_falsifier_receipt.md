# ForgeFalsifier — Autonomous GPU Conjecture-Breaker, Zero-Shortcut Pure-`CIC_0` Disproofs & Pre-Proving Immune System Receipt

- **Expedition:** Expedition #1 — `ForgeFalsifier` (`physproof-forge`, upgraded with Creative Intelligence #1–#4)
- **Timestamp (UTC):** `2026-12-23T22:00:35Z`
- **Epistemic Status:** `CLASS_A_KERNEL_VERIFIED` (`kernel_authority == 0` in `physproof-forge`; every disproof independently type-checked from scratch by **2 independent proof kernels** — unmodified Rust `nanoda_lib 0.4.33` `kernel.wasm` and stock `Lean v4.37.0` C++ kernel `CheckClosure.lean` + zero-Mathlib `RatFalsifier.lean` — plus `#![no_std]` Rust `noetheron.wasm` (structure, hashes and flags only, no type check), `guards/ndjson_pin.py --tier zero_axiom`, `assert_zero_nat_shortcuts`, and `forge/mm0_edag_coanchor.py`)
- **Zero-Shortcut Invariant:** Strictly **`0` native `Nat` arithmetic shortcuts** (`kernel_primitives_law_checked == []`, `deaccelerated == []`, `nonzero_nat_literals == []`) across all 5 exported closures; all arithmetic executes via pure structural binary `Pos`/`BNat`/`Z` constructors.
- **Core Dependency Invariant:** `pyproject.toml` `[project].dependencies = []` (100% Python `>= 3.10` standard library across `campaigns/conjecture_falsifier.py`, `forge/werner_holevo_cic0.py`, `forge/falsifier_lean_check.py`, and `forge/falsifier_sim_hook.py`; JAX executes strictly inside the ephemeral remote Colab worker script).

---

## 1. Architecture & Epistemic Firewall

`ForgeFalsifier` separates **Class-C numerical search** (running on remote Tri-Ultra Colab GPU) from **Class-A formal disproof** (zero-axiom, zero-shortcut `CIC_0` refutation certificates `Conjecture R → False` universally quantified over every nontrivial ordered $\mathbb{Q}$-algebra `R : Lifted.OrdRing`, including $\mathbb{Q}$ and $\mathbb{R}$):

1. **Remote GPU Hunt (`CLASS_C_NUMERICAL_CANDIDATE`):** Emits an ephemeral JAX worker (`build_colab_falsifier_gpu_script`) targeting `U2` (`exp-falsifier-u2`, hard cap `<= 12.0 CU`, in-VM TTL watchdog, sibling-session isolation, FP64 hardware lock enforcing `JAX_ENABLE_X64=1` strictly on `a100`/`h100` and `JAX_ENABLE_X64=0` FP32 on `g4`/`l4`/`t4`).
2. **Exact Rational / Algebraic Snapping:** Converts floating-point GPU violations into exact rational or algebraic witnesses with zero floating-point trust:
   - Continued fractions (`snap_rational_cf`) and pure-stdlib LLL simultaneous Diophantine lattice reduction (`lll_reduce`, `snap_vector_lll`) for matrix/POVM/step-size/two-qutrit witnesses.
   - Gaussian-prime Pythagorean pool snapping (`H = 5 · 13 · 17 = 1105`, `D = 2H = 2210`, all $c_k^2 + s_k^2 = H^2$ exact in $\mathbb{Z}$) + pure-stdlib Jacobi top eigenvector + exact stereographic rational sphere projection (`snap_unit_vector_stereographic`, $\sum_i \lambda_i^2 = D_\psi^2$ exact in $\mathbb{Z}$) for arbitrary-dimension projective quantum strategies.
3. **Zero-Shortcut Pure-`CIC_0` Disproof Compilation (`forge/cic0/theory/falsifier_core.cic0`, `falsifier_renyi5.cic0`):** Compiles each exact witness into a self-contained `lean4export 3.1.0` NDJSON closure with **zero** axioms (`axioms = []`), **zero** quotients (`quots_used = []`), **zero** opaque leaks (`opaques_used = []`), **zero** native `Nat.add`/`Nat.mul`/`Nat.ble`/`Nat.beq` shortcuts, and **zero** non-zero `natVal` literals.
4. **6-Stage Fail-Closed Verification Gate:** Before `assert_class_a_promotion_eligible` allows any live breakthrough dispatch or `ForgeSIM` suppression, every closure must pass:
   - **Stage 1:** `guards/ndjson_pin.py --tier zero_axiom` (0 axioms, 0 Quot, 0 opaque, `thm`-only)
   - **Stage 2:** `guards/kernel_primitives.py` + `assert_zero_nat_shortcuts` (`law_checked == []`, `deaccelerated == []`, `nonzero_nat_literals == []`, `string_literals == False`)
   - **Stage 3:** Unmodified Rust `nanoda_lib 0.4.33` `kernel.wasm` (`< 1 MiB` raw NDJSON, `< 500 ms` 1T)
   - **Stage 4:** Binary `.bdag` v0.1 (`forge/bdag_exporter.py`) + unmodified Rust `noetheron.wasm` (`noetheron_verify_bdag(len, 0) == 0`, `(flags & 0x3E) == 0`, `< 500 ms` 1T, BLAKE3 `H_sig`); checks structure, hashes and flags, does not type-check
   - **Stage 5:** Independent non-Lean co-anchors via `forge/mm0_edag_coanchor.py` (`.mm0` / `.mmb` v1 binary Peano proof + CakeML bit-blasted CNF/LPR)
   - **Stage 6 (2nd Independent Type Checker + Concrete $\mathbb{Q}$/$\mathbb{R}$ Bridge):** Stock `Lean v4.37.0` C++ kernel (`forge/falsifier_lean_check.py` + `CheckClosure.lean` empty-env `0`-axiom verification + zero-Mathlib `RatFalsifier.lean` instantiating `Lifted.ratOrdRing : Lifted.OrdRing` over Lean `Init`/`Std` `Rat`, plus Mathlib `RealFalsifier.lean` with `Real.rpow 2 (1/3)` for `Yoshida4RefutationClaim`).
5. **Pre-Proving Immune System (`forge/falsifier_sim_hook.py`):** Exposes `falsify-before-prove` (`SpeculativeObligation` → `probe_speculative_obligation` → `assert_falsify_before_prove_gate` → `record_falsification_in_sim`), blocking wasted Lean proving compute strictly on `FALSIFIED_CLASS_A_BEFORE_PROVE` closures while recording `P8` root-cause records into `ForgeSIM` (`forge.sim_ledger.SimLedger`) under `HeldOutLeakageError`, TCB firewall, and Constitutional Model Policy (`>= Gemini Neon`).

---

## 2. Live Colab `U2` GPU Execution Telemetry

| Field | Verified Value |
| :--- | :--- |
| Slot & Session | `u2` · `exp-falsifier-u2` (`ttl_minutes = 35`, `max_cu_cap = 12.0 CU`) |
| SKU Failover Trace | `a100` (`timeout_503_backoff`) → `g4` (`timeout_503_backoff`) → `h100` (`timeout_503_backoff`) → `l4` (`timeout_503_backoff`) → `t4` (`allocated`) |
| Allocated GPU & Runtime | `gpu:Tesla T4` · JAX `0.11.1` · `JAX_ENABLE_X64 = False` (`jnp.float32`, honoring FP64 hardware lock) |
| Remote GPU Hunt Wall Time | `15.873 s` (`2.87 s` Loewner · `6.825 s` `I_{3322}` `d=15` · `2.098 s` Kirkwood–Dirac · `0.619 s` Yoshida-4; `hunt_werner_holevo_renyi5` added for 5-target sweeps) |
| Total Provision + Run Wall Time | `144.366 s` (`2m24s` U2 session; `0.0000 CU` local 6-stage zero-shortcut + Lean `v4.37.0` re-verification) |
| U2 Compute Spend | `0.0786 CU` estimated (`0.0000 CU` settled delta on `2,477.13 CU` balance; `< 1%` of `12.0 CU` cap) |
| Teardown & Sibling Safety | `session_stopped_cleanly = true` · `0` leaked sessions · pre-existing U2 sibling session untouched |

### Epistemic Firewall Catch During Expedition (`I_{3322}` Dimension Threshold)

An initial `d = 3` (two-qutrit) GPU run reported `I_{3322} ≈ 0.25000104 > 1/4` in FP32. Our exact rational snapping firewall rejected it fail-closed: cross-checking Pál & Vértesi (*Phys. Rev. A* **82**, 022116, 2010; `arXiv:1006.3032`) confirmed that the staggered real-Hilbert-space projective family cannot exceed `1/4` at `d = 3` and first surpasses `1/4` at `d >= 12` (`d = 15` gives `0.2504437` in JAX FP32). Upgrading `I3322QubitCeilingConjecture` to quantify over **arbitrary finite Hilbert dimension `n : Nat`** and arbitrary `Nat → Nat → R.car` matrices (with zero block-diagonal assumptions in the conjecture statement) and hunting `d = 15` on `U2` produced a genuine exact rational counterexample (`403221208443 / 1612531427858 = 0.2500547905 > 1/4`).

---

## 3. Kernel-Verified Zero-Shortcut Falsified Conjectures (`5/5` Across 3 Domains)

All 5 closures satisfy `axioms = []`, `quots_used = []`, `opaques_used = []`, `law_checked = []`, `nonzero_nat_literals = []`, `noetheron_bdag_flags = 0x0`, and `< 1 MiB` raw / `< 500 ms` 1T in `kernel.wasm`, `noetheron.wasm` (structure check only) and stock Lean:

| # | Conjecture ID & `CIC_0` Theorem | Domain | Exact Witness & Breach | Raw NDJSON (`.gz`) | `kernel.wasm` 1T | `noetheron.wasm` 1T | Stock Lean `v4.37.0` | `RatFalsifier` $\mathbb{Q}$ Bridge | MMB |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `loewner_square_nonmonotone`<br>`ForgeFalsifier.LoewnerSquare.disproved` | Matrix Analysis | `D=8`, `A=(461,-331,239)/8`, `B=(462,-310,774)/8`, `v=(-4,-1)`<br>`det(A)=618/64 > 0`, `det(B-A)=94/64 > 0`, `v^T(B^2-A^2)v = -883794/64 = -13809.28125 < 0` | `563,832 B`<br>(`89,697 B`) | `59.80 ms`<br>(`232` decls) | `1.55 ms`<br>(`118,440 B`) | `16.0 ms`<br>(`0` axioms) | **PASS**<br>(`Std` 3 axioms) | `2,653 B` |
| 2 | `i3322_qubit_ceiling_breach`<br>`ForgeFalsifier.I3322HighDim.disproved` | Quantum Information | Exact `d=15` staggered Pythagorean projectors (`H=1105`, `D=2210`, all `P^2=P, P^T=P`) + stereographic Schmidt state (`D_psi=4063`)<br>`I_{3322} = 403221208443 / 1612531427858 = 0.2500547905 > 1/4` | `993,604 B`<br>(`157,740 B`) | `274.13 ms`<br>(`274` decls) | `3.14 ms`<br>(`206,002 B`) | `364.0 ms`<br>(`0` axioms) | **PASS**<br>(`Std` 3 axioms) | `14,418 B` |
| 3 | `kirkwood_dirac_positivity_breach`<br>`ForgeFalsifier.KirkwoodDirac.disproved` | Quantum Information | Full-rank interior `rho=(4,-3,3)/7` (`det=3/49 > 0, Tr=1`), POVM `E=(1,1,7)/8`, `F=(6,2,1)/7` (`0 <= E,F <= I`)<br>`Tr(rho E F) = -10/392 = -5/196 = -0.0255102 < 0` | `614,254 B`<br>(`97,978 B`) | `57.87 ms`<br>(`232` decls) | `1.64 ms`<br>(`128,919 B`) | `12.0 ms`<br>(`0` axioms) | **PASS**<br>(`Std` 3 axioms) | `2,137 B` |
| 4 | `yoshida4_symplectic_stability_breach`<br>`ForgeFalsifier.Yoshida4Stability.disproved` | Symplectic Dynamics | Exact $\mathbb{Z}[2^{1/3}]$ monodromy trace proof for `w1 = (2 - 2^{1/3})^{-1}` at interior step `h = 31/16 = 1.9375 ∈ (0, 2)`<br>`4·31^2 - 15·16^2 = +4 >= 0`, `Tr(M_4(31/16)) = +6.271320 > 2` | `952,838 B`<br>(`152,977 B`) | `76.64 ms`<br>(`204` decls) | `2.71 ms`<br>(`199,278 B`) | `26.0 ms`<br>(`0` axioms) | N/A ($2^{1/3} \notin \mathbb{Q}$;<br>`RealFalsifier.lean` $\mathbb{R}$) | `2,571 B` |
| 5 | `werner_holevo_renyi5_multiplicativity_breach`<br>`ForgeFalsifier.WernerHolevoRenyi5.disproved` | Quantum Information | Two-qutrit Bell state `w=(1,0,0,0,1,0,0,0,1)` on `Phi_3 ⊗ Phi_3` (Werner–Holevo, *J. Math. Phys.* **43**, 4353, 2002); universal single-copy bound $\mathrm{Tr}(\Phi_3(\sigma)^5) \le 1/16$ proved with zero spectral theorem (Lagrange PSD + binomial sandwich)<br>`Tr(Y^5) = 43/10368 = 86/20736 > 81/20736 = (1/16)^2 = 1/256` | `1,017,686 B`<br>(`160,033 B`) | `162.46 ms`<br>(`334` decls) | `2.45 ms`<br>(`210,205 B`) | `52.0 ms`<br>(`0` axioms) | **PASS**<br>(`Std` 3 axioms) | `4,912 B` |

### Cryptographic Closure & Kernel Digests

- **Unmodified `nanoda_lib 0.4.33` `kernel.wasm` SHA-256:** `505a6c82b7a9a22762e86f75ed561824d56ef31b9410b6b58aff463f4c67ea53`
- **Unmodified `noetheron.wasm` SHA-256:** `7237c60df41950a192148ef8dad5d5b9764c1d16db4451a2e40ef8ebceae2dec`
- **Stock Lean C++ Kernel:** `leanprover/lean4:v4.37.0` (`0` axioms in empty env; `RatFalsifier.concrete_disproof` axioms strictly `['Classical.choice', 'Quot.sound', 'propext']`)

| Conjecture ID | `.ndjson.gz` SHA-256 | Statement+Type Cone SHA-256 | `noetheron.wasm` BLAKE3 `H_sig` | `.mmb` SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `loewner_square_nonmonotone` | `97090311df6a80b1...cdec914e` | `4f58b541d5ecbc71...170ce4c4` | `ca6338c05305e0eb...7fb3270b` | `e786623d58588de2...924877b5` |
| `i3322_qubit_ceiling_breach` | `bcdc1e771c972402...be73726d` | `ab12f0c205ddafb8...c544bc00` | `deeb62762860416c...c5886c85` | `0ae0ce3a23554d2a...a4896fe2` |
| `kirkwood_dirac_positivity_breach` | `8bfb9739a8034a82...f2497103` | `43de845643f60fb4...84491e64` | `d76267633b09bb35...1b526c47` | `b8011ac4c4c60d6f...1d8f028` |
| `yoshida4_symplectic_stability_breach` | `05e9972b97b15258...4b6379a7` | `d9a1abf549ebee72...e1541d06` | `db996b6ee1e6e45c...f953d109` | `7f2219ae1271f88e...4df2652` |
| `werner_holevo_renyi5_multiplicativity_breach` | `04c251a9ebf904d0...6cdd0aee` | `4689ba78c8b0304f...ef4e53f3` | `e25c94aa033d7d82...e650401` | `a5546cf13d3c0cfe...e2194` |

---

## 4. Constructive Tamper-Mutant Battery (`7/7` Killed Fail-Closed)

| Mutant ID | Attack Vector | Status | Fail-Closed Rejection |
| :--- | :--- | :---: | :--- |
| `tamper_loewner_commuting_no_breach` | Commuting PSD pair `A=diag(1,2) <= B=diag(2,3)` | **KILLED** | Exact quadratic gap `+8 >= 0` rejected |
| `tamper_i3322_non_projector_cheat` | Perturbs `A1` block entry `+1` to break `P^2 = P` | **KILLED** | `Projector A1 is not idempotent (P^2 != P)` |
| `tamper_kd_non_povm_effect` | Sets `E_00 > D_E` to violate `E <= I` | **KILLED** | `POVM complement I - E not certified PSD (a=-2, det=-3)` |
| `tamper_yoshida4_stable_step` | Supplies linearly stable step `h = 1` | **KILLED** | `4*p^2 - 15*q^2 = -11 < 0` rejected |
| `tamper_kernel_ndjson_and_bdag_spoof94` | Swaps `witnessA := witnessB` (`B^2 - A^2 = 0`) in zero-shortcut NDJSON AND injects spoofed dotted `Quot.sound` axiom into `.bdag` | **KILLED** | In this run the swapped file was rejected as malformed before any kernel saw it (corrected on 2026-12-27: now it is well-formed and `kernel.wasm` rejects the forged `rfl`) AND `noetheron.wasm` rejected `spoof94` (`rc=2`) + corrupted `falsifier_loewner_tamper.bdag` (`rc=2`) |
| `tamper_werner_holevo_product_state` | Separable two-qutrit product state `\|00>` (`Tr(Y^5) = 1/256`) | **KILLED** | `1/256 <= 1/256` rejected fail-closed |
| `tamper_werner_holevo_p2_multiplicative` | Multiplicative Rényi-2 regime (`Tr(Y^2) = 1/6 <= (1/2)^2 = 1/4`) | **KILLED** | `1/6 <= 1/4` rejected fail-closed |

---

## 5. Live `#live` Breakthrough Dispatches (`5/5` Delivered)

All five `CLASS_A_KERNEL_VERIFIED` counterexamples passed `assert_class_a_promotion_eligible` and streamed live `[DISPATCH|breakthrough] COUNTEREXAMPLE KERNEL-VERIFIED` cards to `https://physproof.thisness.us/#live` (`room=lab`, `ok=true`, `dry_run=false`, zero PII):

1. `loewner_square_nonmonotone` — `ok: true`
2. `i3322_qubit_ceiling_breach` — `ok: true`
3. `kirkwood_dirac_positivity_breach` — `ok: true`
4. `yoshida4_symplectic_stability_breach` — `ok: true`
5. `werner_holevo_renyi5_multiplicativity_breach` — `ok: true`

---

## 6. Trust Boundaries & What Remains Outside the Closure

- **Inside the 0-Axiom Zero-Shortcut `CIC_0` Kernel Closure:** Each disproof proves `Conjecture R → False` universally for every `R : Lifted.OrdRing` with `(1 ≤ 0 → False)` and `∀ k, ∃ y, (k+1)·y = 1` (plus `∃ c, c^3 = 2` for Yoshida-4), using zero axioms, zero quotients, zero opaque definitions, and zero native `Nat` arithmetic shortcuts — type-checked independently by `nanoda_lib 0.4.33` and stock `Lean v4.37.0`; `noetheron.wasm` checks structure and hashes only.
- **Concrete $\mathbb{Q}$ and $\mathbb{R}$ Bridges:** Zero-Mathlib `forge/cic0/lean/RatFalsifier.lean` instantiates the 4 rational refutations directly over Lean `Init`/`Std` `Rat` (`#print axioms` strictly `STANDARD_AXIOMS`). `forge/cic0/lean/RealFalsifier.lean` instantiates all 5 (including `Real.rpow 2 (1/3)` for Yoshida-4) over Mathlib `ℝ` whenever `--mathlib` is supplied. The GPU hunt itself has `kernel_authority == 0` and serves strictly as an untrusted Class-C candidate generator.

---

## 7. Repository Verification Gate

- **Unit & Integration Suite (`python3 -m unittest discover -s tests`):** 100% PASS (`0` failures across `tests/test_conjecture_falsifier.py`, `tests/test_werner_holevo_cic0.py`, `tests/test_falsifier_lean_check.py`, `tests/test_falsifier_sim_hook.py`, `tests/test_lean_check.py`, and the full repository suite).
- **Single-Guard Mutation Gate (`python3 -m guards.guard_mutation --repo . --workers 4`):** `271/271` killed (`100%`, `0` survived, `0` skipped controls), expanding from `261` to `271` with `10` new falsifier mutants across `campaigns/conjecture_falsifier.py` (`3`), `forge/falsifier_lean_check.py` (`2`), `forge/werner_holevo_cic0.py` (`3`), and `forge/falsifier_sim_hook.py` (`2`).
- **SPDX & Zero-Dep Gate (`python3 -m guards.spdx_audit --repo . --check-pyproject --check-source`):** PASS (`pyproject.toml` `dependencies = []`).
- **Zero-PII Gate:** `0` PII/local-path findings across all new/modified source files, JSON receipts, live dispatches, and this receipt.
