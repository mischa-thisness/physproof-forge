# Tri-Ultra Surplus Compute & Dual-Host Discovery Architecture Across the PhysProof Stack and Verified Metal

> **As of:** 2026-12-17 · **Evidence Grade:** A · **Confidence:** 94% · **Mode:** hybrid (`repo` + `academic_api` + `telemetry`) · **Dossier ID:** `DR-20261217-28F2` (Rev 3 — Live Verified 3-Pool Colab Fleet, Shared Fleet Arbiter & Verified Metal Integration)

## Top-Line Summary

Live telemetry verification across three concurrent **High-Tier Cloud Compute ("20X")** pools (`U1`, `U2`, `U3`) and dual local workstations (**Blackwell `RTX 5090 Laptop GPU` `24 GB GDDR7` `175W` Native Extreme `0xE0` + `24`-Core CPU `64 GB RAM`** and **Apple Silicon High-Power Prover Node**) confirms **`9,994.17 CU` banked live (`U1 = 4,994.17 CU`, `U2 = 2,500.00 CU`, `U3 = 2,500.00 CU`)** with **`7,500.0 CU/month` (`~250.0 CU/day`)** recurring Colab entitlement, **`$300.00/month`** (`3 × $100/mo`) Google Developer Program Cloud credit capacity protected by automated **`$1.00` net-spend billing kill-switches**, **3× staggered weekly frontier AI token tanks**, and **`8–10 hours/day` of zero-marginal-cost local GPU/CPU execution**.

By isolating per-slot Application Default Credentials (`--auth adc`) alongside a **cross-project Shared Compute Fleet Arbiter** ([fleet_arbiter.py](../../campaigns/fleet_arbiter.py)) that coordinates fairly with sibling civic/environmental simulation workloads (`115.0 CU/day` guaranteed `PhysProof` + `Verified Metal` / `50.0 CU/day` guaranteed sibling simulation within a **`165.0 CU/day` sustainable** and **`220.0 CU/day` 90-day-FIFO harvest** envelope above a **`5,500.0 CU` 3-pool reserve floor**), the architecture converts expiring idle compute into kernel-verified Lean 4 theorems, exact `Q4.11` / `SDP`-CROWN control certificates, strict-`FP64` physics falsification receipts, and zero-OS **Proof-Carrying Bare-Metal (`.pcbm`)** artifacts in [`physproof-system/metal`](https://github.com/mischa-thisness/physproof-system/tree/main/metal) *(consolidated from `verified-metal`)*.

---

## Evidence Grade & Audit Methodology

| Metric | Verified Value | Primary Verification Basis |
| :--- | :--- | :--- |
| **Evidence Grade** | **Grade A** (`94%` confidence) | `41 / 45` (`91.1%`) direct primary reads across 5 repositories, `colab-cli v0.8.1` source (`auth.py` / `cli.py`), live 3-slot Colab & GCP telemetry probes, and 36 primary 2025–2026 `arXiv` Atom API records (`0` citation-laundering flags). |
| **3-Pool Colab Treasury** | **`9,994.17 CU` Banked · `7,500 CU/mo` Inflow** | All 3 slots live-authenticated (`U1`: `4,994.17 CU`, `U2`: `2,500.00 CU`, `U3`: `2,500.00 CU`) via isolated per-slot ADC credentials (`0` keyring contention, `0` logouts). |
| **5-Repository Audit** | **`PhysProof` + `system` + `forge` + `live` + `verified-metal`** | Direct source inspection across [`PhysProof`](https://github.com/mischa-thisness/PhysProof) (`Lean v4.36.0`), [`physproof-system`](https://github.com/mischa-thisness/physproof-system) (`Lean v4.37.0`), [`physproof-forge`](https://github.com/mischa-thisness/physproof-forge), [`physproof-live`](https://github.com/mischa-thisness/physproof-live), and [`physproof-system/metal`](https://github.com/mischa-thisness/physproof-system/tree/main/metal) *(consolidated from `verified-metal`)*. |
| **Gate-0 Guard Coverage** | **`77 / 77` Weakening Mutants Killed (`100%`)** | [guard_mutation.py](../../guards/guard_mutation.py) + [test_tri_ultra_and_arbiter.py](../../tests/test_tri_ultra_and_arbiter.py) verifying every 3-pool floor, FIFO-harvest gate, sibling fair-share lock, `FP64` `G4` block, `DeskPresence` preemption, and default-off autonomous synthesis guard. |

---

## Key Technical Findings

### 1. Verified Tri-Ultra + Dual-Host Native Extreme Compute Matrix

| Compute Tier | Live Verified Capacity | Governance & Safety Envelope | Hardware-Matched Discovery Workloads |
| :--- | :--- | :--- | :--- |
| **Blackwell `RTX 5090 Laptop` (`24 GB GDDR7`) + `24`-Core CPU (`64 GB DDR5`)** | `10,496` `SM 120` CUDA cores (`175W` Native Extreme `0xE0`), unified `FP32`/`INT32`, `1:64` `FP64` | `0.0 CU/hr` · Instant `DeskPresence` + `> 512 MiB` foreign-VRAM-PID preemption + cooperative sibling GPU lease ([fleet_arbiter.py](../../campaigns/fleet_arbiter.py)) | `Q4.11` & Polytope `α,β`/`SDP`-CROWN CEGIS ([alpha_crown_synth.py](../../control/alpha_crown_synth.py), [sdp_crown_synth.py](../../control/sdp_crown_synth.py)), `sbi v0.28.0` NPE calibration ([rtx5090_sbi_calibration.py](../../wave2/benchmarks/rtx5090_sbi_calibration.py)), 24-core differential `metal-smt` `QF_ABV`+`LRAT` fuzzing, RV64GC/AArch64 CEGIS superoptimization. |
| **Apple Silicon High-Power Prover Node** | Unified memory + High-Power multi-core sustained clocks | `0.0 CU/hr` · Lease-coordinated `refs/physproof-claims/*` non-overlapping cones | `PhysProof` (`Lean v4.36.0`) & `physproof-system` (`Lean v4.37.0`) Lake builds, `nanoda_lib 0.4.33` independent kernel verification, `Verified Metal` multi-target Rust/Wasm/QEMU verification. |
| **3× Google Colab High-Tier Pools (`U1` + `U2` + `U3`)** | **`9,994.17 CU` live** (`4,994.17` + `2,500.00` + `2,500.00`) + **`7,500.0 CU/mo`** recurring · Eligible for `H100`, `A100`, `G4 96GB`, `L4`, `T4`, `TPU v6e-1`, `CPU High-RAM` | **`165.0 CU/day` sustainable** · **`220.0 CU/day` FIFO-harvest** (`slot > 4,500 CU`) · **`5,500.0 CU` 3-pool floor** (`3,500` + `1,000` + `1,000`) · **`115 / 50 CU` cross-fleet fair-share** · In-VM TTL dead-man self-kill ([colab_runner.py](../../campaigns/colab_runner.py)) | **`A100`/`H100` (`11.77–14.50 CU/hr`, strict `FP64`):** `BlackJAX` cosmology (`C4`), LVK Kerr (`C2`), `CLASS`/`smelli` Wave-2 UV sweeps. **`G4 96GB` (`10.05 CU/hr`, `FP32`/`INT`):** Distributed `α,β`-CROWN BaB ([arXiv:2612.06067](https://arxiv.org/abs/2612.06067)). **`CPU High-RAM` (`0.26 CU/hr`):** Clean-room `TauCeti`/`Physlib` PR builds & QEMU `Trace2FSM` farms. |
| **3× GCP Developer Program Credit Pools (`U1` + `U2` + `U3`)** | **`3 × $100/mo = $300/mo`** (`12`-month stacking per grant) | Hard **`$1.00` net-spend `INCLUDE_ALL_CREDITS` budget + Gen2 `stop-billing-cap` billing-unlink kill-switch** ([provision_gcp_billing_killswitch.py](../../tools/provision_gcp_billing_killswitch.py)) | Free-tier Cloud Run Jobs (`240k vCPU-s/mo` per pool) + Spot Batch CPU bursts for million-clause `stage0-lrat-check` replay and `nanoda_lib` closure audits at `$0.00` net cash. |
| **3× Staggered Frontier AI Token Pools (`U1` + `U2` + `U3`)** | 3× Ultra-20X staggered weekly resets (Sat / Tue / Wed) + 6 nightly 5-hour burst windows | **`<= 2` concurrent `< 128K`-context LLM workers per slot** (`>= 90%` deterministic silicon/GPU compute ratio, [arXiv:2611.31027](https://arxiv.org/abs/2611.31027)) | Interactive & bounded-window Lean 4 proof synthesis, 54-cone Dossier v3 prose synthesis ([build_dossier_prepackets.py](../../tools/build_dossier_prepackets.py)), and blind 3-mode `/lean-audit` verification. |

---

### 2. Zero-Logout 3-Pool Colab Multiplexing & Cross-Fleet Fair-Share Arbitration

1. **Per-Slot ADC Isolation (`colab-cli v0.8.1`):** Default `--auth oauth2` shares a single OS keyring entry, hiding secondary Ultra pools. Routing each slot through isolated `--auth adc` credentials and per-slot session state unlocks concurrent multi-GPU execution across `U1`, `U2`, and `U3` with automatic cross-slot `HTTP 503` stockout failover (`u1 -> u2 -> u3`).
2. **90-Day FIFO Harvest Without Reserve Depletion:** Because Colab Compute Units expire 90 days after grant issuance (`FIFO`) and `U1` holds `4,994.17 CU`, capping daily fleet burn at legacy single-slot levels (`25 CU/day`) would forfeit the majority of monthly `7,500 CU/mo` inflow. [fleet_arbiter.py](../../campaigns/fleet_arbiter.py) enforces a **`165.0 CU/day` sustainable ceiling** (strictly below recurring inflow) and automatically unlocks **`220.0 CU/day` FIFO-Harvest Burst** only while at least one slot exceeds `4,500.0 CU`, bounded below by per-slot floors (`3,500 / 1,000 / 1,000 CU` = **`5,500.0 CU` hard fleet reserve**).
3. **Cooperative Sibling Fleet Coordination:** Shared daily ledger accounting (`bitflux-tri-ultra-shared-ledger/v1`) guarantees `115.0 CU/day` to `PhysProof + Verified Metal` and `50.0 CU/day` to the sibling Port Townsend idle-compute simulation (`DR-20261217-08E7`), blocks cross-tenant session termination (`SiblingSessionProtectionError`), and coordinates local `RTX 5090` time-slicing via a TTL-bounded cooperative GPU lease so sibling daemons yield cleanly at checkpoint boundaries.

---

### 3. Unifying `Verified Metal` (`.pcbm`) with `physproof-system` (`Lean v4.37.0` Pure-`CIC_0`) & `physproof-live`

1. **Closing the `VMP1` `VCG -> CNF` TCB Soundness Boundary (`P0 Security Catch`):**
   - Audit of `verified-metal` (`v0.3.0` + `VMP1` WIP) identified a critical zero-trust proof-carrying code boundary ([arXiv:2611.28704](https://arxiv.org/abs/2611.28704), [arXiv:2611.37210](https://arxiv.org/abs/2611.37210)): if an untrusted `.pcbm` bundle supplies its own `orig_clauses` (`cnf_bytes`) inside the `VMP1` proof container alongside CRC32 text/header bindings, an adversary could attach a trivial 2-clause UNSAT formula `[[1], [-1]]` + valid 1-step `LRAT` proof instead of the true Verification Condition CNF of `(.text, .manifest, .hcd)`.
   - **Fix:** Derive the Verification Condition CNF deterministically *inside* the `#![no_std]` `#![forbid(unsafe_code)]` Stage-0 TCB directly from the decoded RV64I `.text` instructions and `.manifest` bounds, cryptographically/structurally matching every clause before `stage0-lrat-check` admits execution into locked-PMP U-mode.
2. **Pure-`CIC_0` Kernel Formalization of `stage0-lrat-check` (`PhysProofSoC.Lrat0`):**
   - Formalizing Verified Metal's zero-heap linear-time RUP `LRAT` checker in [`physproof-system`](https://github.com/mischa-thisness/physproof-system) (`Lean v4.37.0` `silicon/PhysProofSoC/Lrat0.lean`) under **`--tier zero_axiom` (`CIC_0`: `0` axioms, `0` `Quot`, `0` `opaque`, `0` `ofReduceBool`)**—paired with constructively refuted tampered-hint and deleted-clause mutants—connects Verified Metal's `.pcbm` Stage-0 boot gate directly to `physproof-system`'s CMOS transistor (`SOC-014`) and RV64IMW microkernel stack.
3. **End-to-End Live Observatory Visibility (`https://physproof.thisness.us/`):**
   - Every `Verified Metal` and Tri-Ultra discovery track streams zero-PII verification receipts into [`physproof-live`](https://github.com/mischa-thisness/physproof-live) across `#engine` (`PPLE v1` episodes), `#soc` & `#os` (`.pcbm` Stage-0 `VCG+LRAT`, `Lrat0` `CIC_0`, RV64GC bare-metal monitor), `#lab` & `#lab/quest` (`metal-smt` `QF_ABV`+`LRAT` differential campaigns & `Trace2FSM` Active $L^*$ `.hcd` peripheral contracts), `#control` (`.pcbm` zero-OS `Q4.11` bare-metal controller target), `#docs` (6-repository Sanctuary & Remote MCP `physproof_read_source` `repo="metal"`), and `#live` (`main`, `soc`, `lean-os`, `lab`, `control`).

---

## Disconfirmation Skeptic & Counter-Evidence Audit

| Contradiction Tested | Finding | Enforced Engineering Resolution |
| :--- | :--- | :--- |
| **1. Legacy `25 CU/day` Cap vs. `7,500 CU/mo` 90-Day FIFO Expiry** | Single-slot `25 CU/day` cap leaves `> 85%` of 3-pool monthly CU inflow unspent to expire at 90 days. | Separate legacy single-campaign Lane-B caps ([colab_runner.py](../../campaigns/colab_runner.py)) from the 3-pool Shared Fleet Arbiter (`165.0 / 220.0 CU/day`, `5,500.0 CU` 3-pool reserve floor in [fleet_arbiter.py](../../campaigns/fleet_arbiter.py)). |
| **2. Aggregate AI Token Surplus vs. Single-Slot 5-Hour Burst `HTTP 429`** | Empirical 5-agent concurrent high-tier workflow fan-out on a single slot exhausted its 5-hour burst window (`HTTP 429`). | Cap per-slot concurrent LLM workers at `<= 2` (`MAX_PARALLEL_LLM_WORKERS_PER_SLOT = 2` in [nightly_orchestrator.py](../../campaigns/nightly_orchestrator.py)) and execute `>= 90%` of runtime in deterministic Python/Rust/Lean/GPU kernels. |
| **3. Blackwell `G4 96GB` / `RTX 5090` Throughput vs. `1:64` `FP64` Ratio** | Blackwell workstation/server GPUs have massive `FP32`/`INT32` throughput (`96 GB` VRAM on `G4`) but `1:64` `FP64` rate. | Enable `G4` & local `RTX 5090` for `Q4.11` integer/FP32 CROWN BaB, `sbi` neural proposals, and `metal-smt` screening while failing closed (`fp64_sku_forbidden:g4`) if `requires_fp64=True` (`A100`/`H100` or native IEEE-754 `CPU High-RAM` only). |
| **4. `VMP1` Embedded CNF vs. Zero-Trust Proof-Carrying Bare-Metal** | Carrying untrusted `orig_clauses` inside `VMP1` permits dummy-UNSAT CNF substitution unless `Stage-0` checks `VCG(.text, .manifest) == CNF`. | Deterministic in-TCB `VCG -> CNF` generation & verification inside `Verified Metal` `Stage-0` + negative forgery unit tests + pure-`CIC_0` `Lrat0.lean` soundness proof. |
| **5. Unattended Synthesis vs. `TRUST.md` `autonomous_rsi_default_enabled == false`** | Always-on unguarded RSI risks Goodhart reward hacking or silent spec drift (`CNL-20261208-15A8`). | Keep `AUTONOMOUS_RSI_DEFAULT_ENABLED = False` (`kernel_authority == 0`), require explicit bounded human arming (`<= 64` episodes, `<= 115 CU`), and quarantine all empirical outputs under `guards/pple_receipt.py`. |

---

## Primary Literature & Repository Provenance (`2025–2026`)

1. **Distributed Multi-GPU Neural Verification & Polytope Lyapunov Control:**
   - [arXiv:2612.06067](https://arxiv.org/abs/2612.06067) (2026) — Distributed multi-GPU `α,β`-CROWN dynamic branch-and-bound queue splitting.
   - [arXiv:2611.16003](https://arxiv.org/abs/2611.16003) (2026) — Fit-LRP tighter linear relaxation bounds over oblique polytopes.
   - [arXiv:2605.07757](https://arxiv.org/abs/2605.07757) (2026) — Formal neural controller synthesis for nonlinear physical dynamics.
2. **Zero-Trust Solver Certificates, Rust Verification & Machine-Code Semantics:**
   - [arXiv:2611.28704](https://arxiv.org/abs/2611.28704) (2026) — *Trusting Solvers Less*: end-to-end translation & proof checking for solver reductions.
   - [arXiv:2611.37210](https://arxiv.org/abs/2611.37210) (2026) — Composing SAT/LRAT and algebraic proof certificates inside Lean 4.
   - [arXiv:2612.05755](https://arxiv.org/abs/2612.05755) (2026) — Functional verification of safe Rust programs via Charon & Aeneas.
   - [arXiv:2611.18055](https://arxiv.org/abs/2611.18055) & [arXiv:2611.28436](https://arxiv.org/abs/2611.28436) (2026) — Mechanized `AArch64` and `x86-64` instruction semantics and constant-time verification.
   - [arXiv:2611.15091](https://arxiv.org/abs/2611.15091) (2026) — GPU-accelerated candidate screening paired with exact CDCL/LRAT verification.
3. **Active Automaton Learning & Physics Simulation-Based Inference:**
   - [arXiv:2512.07434](https://arxiv.org/abs/2512.07434) & [arXiv:2509.22215](https://arxiv.org/abs/2509.22215) (2025) — Interleaved Black-Box Checking (`BBC`) inside Active $L^*$ state-machine learning.
   - [arXiv:2612.25370](https://arxiv.org/abs/2612.25370) & [arXiv:2612.05582](https://arxiv.org/abs/2612.05582) (2026) — Differentiable experimental design (`IPM-BOED`) and focused test statistics for misspecified SBI.
   - [arXiv:2611.31027](https://arxiv.org/abs/2611.31027) (2026) — *ComputeWise*: eliminating saturated search waste in autonomous GPU discovery pipelines.
