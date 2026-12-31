# Trust Surface & Verification Contract (`physproof-forge`)

> **Schema:** `TRUST-SCHEMA-v1` · **Repo:** `mischa-thisness/physproof-forge` · **Layer:** Layer 6.5 (Zero-Trust Off-Kernel Synthesis, Exact Q4.11 CROWN BaB Replay & Gate-0 Anti-Goodhart Quarantine) · **Status:** `ACTIVE` · **License:** `MIT`

**PhysProof Forge** has **strictly zero authority inside any proof kernel**. Every neural controller, branch-and-bound certificate tree, UV/BSM candidate, empirical grounding witness, and formalization patch synthesized here is treated as untrusted until it clears Gate-0 anti-Goodhart guards, compiles inside the target Lean 4 kernel (`PhysProof` on `Lean v4.37.0` / `physproof-system` on `Lean v4.37.0`; `physproof-forge` dynamically resolves `PhysProof/lean-toolchain` with `leanprover/lean4:v4.37.0` fallback), passes blind 3-mode `/lean-audit`, and (for published closures across the `112` live browser-verifiable closures: `71` `PhysProof` + `41` `physproof-system`) passes independent Rust `nanoda_lib 0.4.33` Wasm verification.

---

## 1. Tier A — Constitutional Monotonic Safety Ratchets (Human-Ratified)

Automation (`--stamp-trust`) **never** edits or relaxes this block.

<!-- BEGIN TRUST-RATCHETS -->
| Ratchet Key | Op | Bound | Enforcing Gate |
| :--- | :---: | :---: | :--- |
| `kernel_authority` | `==` | `0` | Three-zone privilege separation (`CNL-20261208-15A8` & `CNL-20261208-2E61`) |
| `guard_mutants_killed` | `>=` | `66` | `python -m guards.guard_mutation --repo .` (100% kill rate required in Ubuntu CI) |
| `planted_z233_transpose_mutant_rejected` | `==` | `true` | Wave-3 DESI DR2 13-point BAO covariance transpose negative control (`docs/research/W3_campaign_receipts.md`) |
| `autonomous_rsi_default_enabled` | `==` | `false` | Autonomous `rsi/auto/*` loops remain disabled by default unless explicitly operator-activated |
| `copyleft_runtime_deps` | `==` | `0` | `guards/spdx_audit.py` (Gate `G0-SPDX` zero-dep stdlib core firewall) |
<!-- END TRUST-RATCHETS -->

---

## 2. Tier B — Machine-Stamped Inventory Pins

<!-- BEGIN TRUST-PINS -->
| Pin Key | Value | Primary Source |
| :--- | :--- | :--- |
| `pinned_sha` | `99860bc06296ef032f6d18410fd7861c470bb977` | `physproof-forge` `HEAD` |
| `core_runtime` | `Python >= 3.10 stdlib (0 third-party deps)` | `pyproject.toml` |
| `guard_mutants_killed` | `368` | `guards/guard_mutation.py` (`368/368` killed across `69` modules, incl. `.claude` worktree `skip_dirs` guards, Quantum Magic Wave 3 `kernel_proves_target`/`changed_builtins` & Strong-Duality `CIC_0` guards, ForgeFalsifier 5-conjecture & ForgeSIM hook guards, TauCeti source-guard/exact-meta/LOC-cap guards, Landauer erasure `CIC_0` guards, `DR-20261223-49DF` `ym_lattice_gribov_campaign.py` FP64/CU-cap/sibling-teardown guards, Quantum Magic Wave 2 exact RoM primal-dual guards, `PP-0260` `simplex_pcbm_emit.py` `PCA1`/Ed25519/VCG/ODE-margin/replay/PCC/TOPLOC/compiler0 guards, kernel primitives, closed-loop claims, `zero_axiom`, `prelude`, `CC-BY-4.0`, Kraft-MDL, MDL-596 canary, `Neon` model-policy, `ForgeSIM`, `P5->P8` interlock, audit-distiller, SIM-bridge, `nanoda_lib` fast-path, protected-sorry, Wave 3 CROWN-BaB partition, magic-farkas & PhysProof-Bench Wave 2 guards) |
| `guard_mutants_killed` | `346` | `guards/guard_mutation.py` (`346/346` killed across `66` modules, incl. `.claude` worktree `skip_dirs` guards, Quantum Magic Wave 3 `kernel_proves_target`/`changed_builtins` & Strong-Duality `CIC_0` guards, ForgeFalsifier 5-conjecture & ForgeSIM hook guards, TauCeti source-guard/exact-meta/LOC-cap guards, Landauer erasure `CIC_0` guards, `DR-20261223-49DF` `ym_lattice_gribov_campaign.py` FP64/CU-cap/sibling-teardown guards, Quantum Magic Wave 2 exact RoM primal-dual guards, `PP-0260` `simplex_pcbm_emit.py` `PCA1`/Ed25519/VCG/ODE-margin/replay/PCC/TOPLOC/compiler0 guards, kernel primitives, closed-loop claims, `zero_axiom`, `prelude`, `CC-BY-4.0`, Kraft-MDL, MDL-596 canary, `Neon` model-policy, `ForgeSIM`, `P5->P8` interlock, audit-distiller, SIM-bridge, `nanoda_lib` fast-path, protected-sorry, Wave 3 CROWN-BaB partition, magic-farkas & PhysProof-Bench Wave 2 guards) |
| `planted_z233_transpose_mutant_rejected` | `true` | `docs/research/W3_campaign_receipts.md` |
| `docs_count` | `38` | `physproof-forge/docs/**/*.md` |
| `duffing_certified_cells` | `592` | `PP-0034` (`16` zero-Mathlib Lean 4 shards) |
<!-- END TRUST-PINS -->

---

## 3. Three-Zone Separation of Privilege & Gate-0 Controls

| Zone / Gate | Mechanism | Guarantee | Primary Implementation |
| :--- | :--- | :--- | :--- |
| **Zone 1 — Untrusted Search & Synthesis** | PyTorch CEGIS, Q4.11 CROWN BaB, `alpha_crown_synth`, `sdp_crown_synth`, Wave-2/Wave-3 empirical harnesses | Bugs or solver hallucinations can waste compute or produce rejected candidates only; never mint a proof | `control/*.py`, `wave2/*.py`, `campaigns/*.py` |
| **Gate `G0-Sec` — `IMMUTABLE_PATHS` & Source Cone Pinning** | Case-insensitive, `..`-traversal-proof quarantine over `GapCorrectness*`, `PermanentSorryRegistry`, `Axioms/*`, `Validation/*`, `Linter.lean`, `TRUST.md`, `lakefile.*`, `.github/*` + transitive BFS `statement_and_defs_sha256` (`physproof-rsi-pin/v2`) | Blocks silent statement weakening, upstream helper `def` mutation, anonymous instance smuggling, and `prelude` header injection (`lean4#17202`) | `guards/rsi_guard.py` |
| **Gate `G0-Kernel` — `lean4export 3.1.0` NDJSON Cone Pinning** | Linear `O(\|V\|)` ID-invariant Merkle-DAG hashing of `Name`/`Level`/`Expr`, computational `def` bodies, mutual `inductive` recursor rules, statement-origin separation, and `--tier zero_axiom` (`CIC_0`) policy | Catches elaboration-level escapes invisible to source regexes (`open scoped`, shadowed names, forged recursors, unauthorized axioms/quots/opaques) | `guards/ndjson_pin.py` |
| **Gate `G0-Primitives` — Natively Computed Functions** | The kernel computes `Nat.add` and others by name; the guard has it prove the defining equations of nine of them on renamed copies first, and removes the special name of the other five. Names of `Nat` and `Bool` without the type itself are refused. Before `forge/nanoda_fastpath.py` uses a `kernel.wasm`, that build has to refuse a forged proof with `65,536` open variables | Blocks closures that redefine arithmetic and "prove" `False` without axioms, and kernel builds without overflow checks, which accept such proofs. Accepts all `127` live closures (2026-12-22, `docs/research/live_closures_primitive_guard.md`). Covers `forge/nanoda_fastpath.py` and `forge/lean_check.py`. The proof export of `physproof-system` runs a pinned copy (`scripts/arithmetic_gate.py` there). `physproof-live` has a check of its own since v0.19.26. An honest proof that needs `Nat.gcd` or bit operations on large numbers may still be rejected | `guards/kernel_primitives.py` |
| **Gate `G0-SPDX` — Supply-Chain, Dataset & Clean-Room Firewall** | Zero-dep `pyproject.toml` enforcement, transitive wheel/binary copyleft audit, 4-tier dataset/surface rules (`0 B` non-CC0 in `PhysProof`/R2), and fail-closed `CC-BY-4.0` / `arXiv:2612.15100` `anc/` clean-room guard (`DR-20261215-97B8`) | Blocks copyleft/NC contamination, unattributed raw archives, `CC-BY-4.0` code headers inside `CC0-1.0`/`MIT` sources, and `arXiv:2612.15100` `anc/` drops | `guards/spdx_audit.py`, `docs/attributions/{C2,C4,C5}_ATTRIBUTION.json` |
| **Gate `G0-Audit` — Blind 3-Mode `/lean-audit`, Spec Amendment Critic & Mutation CI** | Fail-closed blind failure-mode review (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`), proof-blind spec-amendment review with hash-chained logs, clean-room reproduction gate, order-invariant saturation stoppers, and single-guard mutation CI (`guard_mutation.py`) | Prevents claimant collusion, escalates spec weakenings, catches weakened guards via `368/368` deliberate guard-weakening mutants across `69` modules (`1,143` stdlib tests across `110` files), and enforces early stop on irreducible obstructions | `guards/blind_review.py`, `guards/saturation.py`, `guards/guard_mutation.py`, `guards/spec_amendment_critic.py` |
| **Gate `G0-Audit` — Blind 3-Mode `/lean-audit`, Spec Amendment Critic & Mutation CI** | Fail-closed blind failure-mode review (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`), proof-blind spec-amendment review with hash-chained logs, clean-room reproduction gate, order-invariant saturation stoppers, and single-guard mutation CI (`guard_mutation.py`) | Prevents claimant collusion, escalates spec weakenings, catches weakened guards via `334/334` deliberate guard-weakening mutants across `66` modules (`1,108` stdlib tests across `110` files), and enforces early stop on irreducible obstructions | `guards/blind_review.py`, `guards/saturation.py`, `guards/guard_mutation.py`, `guards/spec_amendment_critic.py` |
| **Class A vs Class C Quarantine & Wave-2/3 Mutant Receipts** | Split `PPLE v1` binary receipts (`guards/pple_receipt.py`) strictly separating **Class A** (kernel-verified Lean 4 + `nanoda_lib` Wasm, emerald) from **Class C** (unverified numerical/empirical diagnostics mandating `first_unjustified_step` & `saturation_state`, amber), plus mandatory planted-mutant rejection receipts (`1-LSB` bias tamper, passive `u ≡ 0`, and `planted_z233_transpose_mutant_rejected = true`) | Zero epistemic theater: empirical diagnostics and failed attempts can never masquerade as kernel-proved theorems, and statistical loaders fail closed on planted covariance transpositions | `guards/pple_receipt.py`, `docs/research/W2_campaign_receipts.md`, `docs/research/W3_campaign_receipts.md`, `docs/council/CNL-20261208-2E61_wave2_physproof_forge_charter.md` |
