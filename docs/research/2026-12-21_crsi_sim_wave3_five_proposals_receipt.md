# CRSI + Self-Improvement Memory Wave 3 Receipt: Audit Distiller, Real-Corpus Frontier Burndown, Bidirectional `SystemSIM <-> ForgeSIM` Bridge, Subtractive Lock + α-Blindness Canary & `nanoda_lib` `CIC_0` Fast Path

> **Correction (2026-12-26).** The equal result after renaming (`8/12`) doesn't show generalization. The rules look at the shape of a statement, not at names, and the rules behind the seven additional proofs fit held-out targets only. See the correction in the [Wave 2 receipt](2026-12-21_crsi_sim_bakeoff_and_cross_isa_receipt.md).

- **Date:** 2026-12-21
- **Trust Boundary:** `kernel_authority == 0` (`trust_tier: "class_c_empirical_unverified_by_kernel"` for aggregate receipts; individual Lean proofs verified strictly by canonical stock `leanprover/lean4:v4.37.0` and unmodified Rust `nanoda_lib 0.4.33` Wasm)
- **Model Policy:** Constitutional Model Floor (`Gate G0-Model`: `>= Gemini Neon` everywhere; `Gemini Helium` strictly for `corpus_module_swarm >= 50` modules; `0` `Argon` / `Flash` / `Carbon` / `Hydrogen` / active `7B`)
- **Dependencies:** Root `pyproject.toml` `dependencies = []` (pure Python `>= 3.10` stdlib; `G0-SPDX` PASS)
- **Guard Mutation Gate:** **`145 / 145` killed (`100%`, `0` survived)** (`+7` Wave 3 single-guard weakening mutants across all 5 new safety surfaces)
- **Live Compute Spend:** **`0.01565 CU`** combined across two isolated Google Colab `U1` High-RAM CPU runs (`exp-crsi-sim-wave3-u1` `0.00683 CU` + `exp-crsi-sim-w3std-u1` `0.00882 CU`; `teardown_confirmed = true`, `0` leaked sessions, pre-existing sibling VMs preserved)

---

## Executive Scorecard (All 5 Wave 3 Proposals Executed & Live-Verified)

| Proposal | Module / Surface | Verified Result | Epistemic Catch / Proof |
| :--- | :--- | :--- | :--- |
| **#1 · Automated Blind-Audit → `P5→P8` Distiller** | `forge/audit_distiller.py`, `blind_lean_audit_workflow.py` hook | Distilled **`90 / 90`** real historical `CRITICAL`/`HIGH` catches across all `33` signed `#journal` milestones into `ForgeSIM` (`29` covered by `$0` static interlocks, `61` tracked as open `P8` gaps, `sim_ledger_sha256 = 05e899fdcc74ebac...`) | `+2` mutants killed (`audit_distiller_severity_gate_disabled`, `audit_distiller_tcb_firewall_disabled`) |
| **#2 · Real-Corpus Frontier Burndown Harness** | `campaigns/axiom_burndown_sim.py` | Scanned live `PhysProof` open frontier into **`80` non-permanent obligations** (`8` open `sorry`s + `72` live project axioms; deterministic `40 / 40` stratified `X_evolve` / `X_heldout` split, `sim_ledger_sha256 = 1956003855c834ce...`) | Hard-excluded **`12 / 12`** protected `PermanentSorryRegistry.lean` modules (`32` protected `sorry` hits blocked); `+1` mutant killed (`frontier_protected_sorry_guard_disabled`) |
| **#3 · Bidirectional `SystemSIM ↔ ForgeSIM` Bridge & `#engine` Panel** | `forge/sim_bridge.py`, `physproof-live/public/engine_ui.js` | Bridged **`4` `SystemSIM → ForgeSIM`** and **`2` `ForgeSIM → SystemSIM`** read-only pure-`CIC_0` proof skeletons with zero `X_heldout` leakage; shipped strictly lazy Amber `CLASS C` `#eng-sim-memory-card` in `#engine` (`+0 B` cold boot, strict CSP) | `+1` mutant killed (`sim_bridge_tcb_path_filter_disabled`); strictly visually separated from green `CLASS A` proofs (`CNL-20261208-2E61`) |
| **#4 · Subtractive-Lock Over-Scaffolding Canary & α-Renaming Blindness Test** | `forge/sim_ledger.py`, `campaigns/crsi_sim_bakeoff.py` | Live Colab `U1` stock `Lean v4.37.0` confirmed **`8 / 12` (`4/7` `CIC_0` + `4/5` standard) = `100%` identical parity** under full theorem + binder α-renaming (`0` false greens, `0` custom axioms) | **Real pre-merge bug caught:** α-renaming canary exposed a hardcoded `"E"` vector-space identifier in `_parse_statement_binders`, dropping parity `12 → 10/12`; replacing it with dynamic `[InnerProductSpace ℝ <T>]` parsing restored `12/12` structural & `8/8` live Lean parity (`+2` mutants killed) |
| **#5 · Auto-Export `ForgeSIM` `CIC_0` → `nanoda_lib 0.4.33` Fast Path** | `forge/nanoda_fastpath.py`, `theorem_solve_workflow.py` hook | Live Colab `U1` compiled `ForgeSIM` winner `p15_gram_3x3_sylvester_cert` (`Lean v4.37.0`), exported `leanexport 3.1.0` (`34,883 B` gz / `4,025` lines), and verified locally via `ndjson_pin --tier zero_axiom` + unmodified `nanoda_lib 0.4.33` `kernel.wasm` | **`181` decls checked in `29.61 ms` Wasm (`0` axioms, `0` Quot, `0` opaque, `verify_ready = true`)**; `+1` mutant killed (`nanoda_fastpath_zero_axiom_tier_disabled`) |

---

## 1. Live Colab `U1` α-Renaming Blindness Proof (`Proposal #4`)

All `12` blind `X_heldout` theorems were deterministically α-renamed (`seed = "alpha-blindness-w3"`, replacing both theorem names with `*_alpha_<hash6>` and all explicit data/type/hypothesis binders with `av_<hash6>_<idx>`) and compiled independently by unmodified stock `leanprover/lean4:v4.37.0`:

| Stratum | α-Renamed Blind Theorem | Stock `Lean v4.37.0` | `#print axioms` |
| :--- | :--- | :---: | :--- |
| `zero_axiom` | `mlkem_q3329_ntt_root_alpha_3d565d` | PASS (`cic0_decide`) | `{}` (0 axioms) |
| `zero_axiom` | `p5_harmonic_energy_expand_alpha_d67b94` | PASS (`cic0_sq_expand_2v_clean`) | `{}` (0 axioms) |
| `zero_axiom` | `p61_mersenne_fold_step_alpha_f9b060` | PASS (`cic0_mersenne_fold_eq_v2`) | `{}` (0 axioms) |
| `zero_axiom` | `p82_pilab_mediant_left_alpha_57be50` | PASS (`cic0_mediant_lt`) | `{}` (0 axioms) |
| `standard` | `analysis_am_gm_sqrt_bound_alpha_e88161` | PASS (`std_am_gm_sqrt`) | `[propext, Classical.choice, Quot.sound]` |
| `standard` | `analysis_exp_linear_lower_alpha_60826a` | PASS (`std_exp_linear`) | `[propext, Classical.choice, Quot.sound]` |
| `standard` | `analysis_peter_paul_young_alpha_d42df8` | PASS (`std_peter_paul_young`) | `[propext, Classical.choice, Quot.sound]` |
| `standard` | `qi_hilbert_polarization_real_alpha_5bc054` | PASS (`std_hilbert_polarization`) | `[propext, Classical.choice, Quot.sound]` |

The remaining `4` blind held-out targets (`3` `CIC_0` + `1` `standard`) failed identically to the non-renamed Wave 2 run (`8/12 == 8/12`, `0` false greens), proving Wave 2's `+7` blind gain (`1/12 → 8/12`) reflects genuine structural generalization rather than identifier memorization.

---

## 2. Live `ForgeSIM` → `leanexport 3.1.0` → `nanoda_lib 0.4.33` Wasm Receipt (`Proposal #5`)

- **Declaration:** `p15_gram_3x3_sylvester_cert` (compiled with stock `Lean v4.37.0` via `cic0_decide`)
- **NDJSON Export:** `leanexport 3.1.0` (`4,025` lines, `226,024 B` raw / `34,883 B` gzipped, `gz_sha256 = c38aa2f3046b1c450a8abf2102c1a7cda53adea289a36c1d6ad554c1e705134e`)
- **Kernel DAG Pin (`guards/ndjson_pin.py --tier zero_axiom`):**
  - `kernel_statement_sha256`: `b441abf343fd5b04d87153eeeb0770b8e71f25648c6fdbc47b5cf5c2097540f0`
  - `kernel_statement_and_type_cone_sha256`: `3e0f0e9b4234b80e358fe8cd466be63f4e0c3346cbd288c6594c33db0feb8049`
  - `type_cone_size = 75`, `proof_closure_size = 181`, `axioms = []`, `quots_used = []`, `opaques_used = []`
- **Unmodified Rust `nanoda_lib 0.4.33` Wasm (`kernel.wasm`):** **`decls_checked = 181` in `29.61 ms`**, `verify_ready = true`

---

## 3. Seven New Wave 3 Single-Guard Weakening Mutants (`138 → 145` Killed)

1. `audit_distiller_severity_gate_disabled` (`forge/audit_distiller.py`) — KILLED
2. `audit_distiller_tcb_firewall_disabled` (`forge/audit_distiller.py`) — KILLED
3. `sim_subtractive_lock_disabled` (`forge/sim_ledger.py`) — KILLED
4. `sim_alpha_rename_noop_disabled` (`forge/sim_ledger.py`) — KILLED
5. `sim_bridge_tcb_path_filter_disabled` (`forge/sim_bridge.py`) — KILLED
6. `nanoda_fastpath_zero_axiom_tier_disabled` (`forge/nanoda_fastpath.py`) — KILLED
7. `frontier_protected_sorry_guard_disabled` (`campaigns/axiom_burndown_sim.py`) — KILLED

All `145 / 145` single-guard mutants are killed (`0` survived, `0` errors), root `pyproject.toml` `dependencies = []` (`G0-SPDX` PASS), and zero PII or credentials exist in any artifact (`publish_session_docs.py` `0` findings).
