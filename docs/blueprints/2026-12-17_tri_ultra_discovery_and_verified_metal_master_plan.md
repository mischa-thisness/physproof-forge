# Master Implementation Blueprint: Tri-Ultra & Dual-Host Native Extreme Discovery Engine (`PhysProof` + `Verified Metal`)

> **Date:** 2026-12-17 · **Status:** `APPROVED & ACTIVE` · **Paired Research Dossier:** [`DR-20261217-28F2`](../research/DR-20261217-28F2_tri_ultra_surplus_compute_physproof_verified_metal.md) · **Kernel Authority:** `0` (`TRUST-SCHEMA-v1`)

## 1. Executive Architecture

This blueprint operationalizes the **3× High-Tier Cloud Compute ("20X") pools (`U1`, `U2`, `U3` = `9,994.17 CU` banked + `7,500 CU/mo` inflow + `$300/mo` `$1.00`-kill-switched GCP credits + 3× staggered token tanks)** together with **Dual-Host Native Extreme local compute (`RTX 5090 24 GB` `0xE0` `175W` + Apple Silicon High-Power Mode)** across all five repositories of the verified stack—while coordinating fairly with the sibling **Port Townsend Idle Compute Protopia Simulation** (`DR-20261217-08E7`) and streaming all live progress to **[`https://physproof.thisness.us/`](https://physproof.thisness.us/)**.

```mermaid
flowchart LR
    subgraph Compute["Tri-Ultra + Dual-Host Native Extreme Fleet"]
        LocalWin["Blackwell RTX 5090 24GB (Native Extreme 0xE0 175W)\n• DeskPresence + 512 MiB Foreign-VRAM Preemption\n• Cooperative Sibling GPU Lease (<=21.5 / <=16.0 GiB)"]
        LocalMac["Apple Silicon High-Power Prover Node\n• Lean v4.36.0 & v4.37.0 Lake Builds\n• Rust/Wasm + nanoda_lib 0.4.33 + QEMU CI"]
        Colab3["3x Parallel High-Tier Colab Pools (U1 / U2 / U3)\n• 9,994 CU Banked · 7,500 CU/mo Inflow\n• 165 CU/d Sustainable · 220 CU/d FIFO-Harvest (>4,500 CU)\n• 5,500 CU 3-Pool Reserve Floor · 115 / 50 CU Fair-Share"]
        GCP3["3x GCP Dev Program Pools ($300/mo Capacity)\n• Hard $1.00 INCLUDE_ALL_CREDITS Net Cap\n• Gen2 stop-billing-cap Auto-Unlink Kill-Switch"]
    end

    subgraph Stack["Zero-Trust Verification & Discovery Targets"]
        Forge["physproof-forge (Layer 6.5, kernel_authority == 0)\n• fleet_arbiter.py + nightly_orchestrator.py (77/77 Mutants)\n• Q4.11 / Polytope alpha,beta / SDP-CROWN + Wave 2/3 FP64"]
        Metal["verified-metal (MIT, Zero 3P Cargo Deps)\n• In-TCB Stage-0 VCG->CNF + 392-LoC stage0-lrat-check\n• metal-smt QF_ABV+LRAT Fuzz + Trace2FSM Active L* .hcd"]
        System["physproof-system (Lean v4.37.0, Zero-Mathlib)\n• Pure-CIC_0 PhysProofSoC.Lrat0 (0 Axioms / 0 Quot)\n• RV64GC Stage-3 Microkernel & CMOS0 Silicon"]
        Phys["PhysProof (Lean v4.36.0, CC0-1.0)\n• GUT-PCI, Tier0-CIC0-Silicon, Control & TauCeti PRs"]
        Live["physproof-live (https://physproof.thisness.us/)\n• #engine · #soc · #os · #lab · #control · #docs · #live"]
    end

    LocalWin --> Forge
    LocalWin --> Metal
    LocalMac --> System
    LocalMac --> Phys
    Colab3 --> Forge
    Colab3 --> Phys
    GCP3 --> Metal
    Forge --> System
    Forge --> Phys
    Metal --> System
    Forge --> Live
    Metal --> Live
    System --> Live
    Phys --> Live
```

---

## 2. Ratified Governance & Coordination Contract

| Policy Dimension | Ratified Rule | Enforcing Implementation |
| :--- | :--- | :--- |
| **3-Pool Colab Daily Cap & 90-Day FIFO Harvest** | **`165.0 CU/day` sustainable** (`55.0 CU/slot/day`); **`220.0 CU/day` FIFO-harvest burst** active only when `max(slot_balance_cu) > 4,500.0 CU`; **`5,500.0 CU` 3-pool reserve floor** (`U1 >= 3,500.0`, `U2 >= 1,000.0`, `U3 >= 1,000.0`). | [fleet_arbiter.py](../../campaigns/fleet_arbiter.py) (`tri_ultra_total_reserve_floor_disabled`, `tri_ultra_per_slot_reserve_floor_disabled`, `tri_ultra_fifo_burst_without_4500_disabled`) |
| **Cross-Fleet Sibling Fair-Share (`PhysProof+Metal` vs. `PT Protopia`)** | Guaranteed daily reservations of **`115.0 CU/day`** (`physproof_verified_metal`) and **`50.0 CU/day`** (`pt_protopia`), mutual `SiblingSessionProtectionError` across `physproof*`/`exp-*`/`vm-*` and `pt-*`/`protopia-*`/`nb09*`/`nb10*`/`trailscan-*`, and idle work-stealing preserving `>= 20.0 CU` sibling buffer. | [fleet_arbiter.py](../../campaigns/fleet_arbiter.py) (`tri_ultra_pt_protopia_fair_share_starvation_disabled`, `tri_ultra_pt_protopia_sibling_stop_disabled`) & [colab_runner.py](../../campaigns/colab_runner.py) |
| **Dual-Host Native Extreme & `DeskPresence` Preemption** | Native Extreme `0xE0` (`175W`) on the `RTX 5090` node + High-Power Mode on the Apple Silicon node; instant preemption on `DeskPresence == PRESENT` or `> 512 MiB` foreign interactive VRAM PID; cooperative TTL GPU lease between sibling daemons. | [fleet_arbiter.py](../../campaigns/fleet_arbiter.py) (`local_gpu_desk_presence_preempt_disabled`) |
| **Hard `$1.00` GCP Net-Spend Kill-Switch** | Every linked GCP project deploys `<project>-1usd-net-cap` (`$1.00 INCLUDE_ALL_CREDITS`), `<project>-80usd-credit-warning` (`$80.00 EXCLUDE_ALL_CREDITS`), `billing-cap-alerts` Pub/Sub, and Gen2 `stop-billing-cap` (`$1.05 dryRun` verified) before running batch jobs. | [provision_gcp_billing_killswitch.py](../../tools/provision_gcp_billing_killswitch.py) |
| **Zero Kernel Authority & Default-Off Autonomous RSI** | `kernel_authority == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`, `<= 2` concurrent LLM workers/slot, `FP64` locked to `A100`/`H100` (`G4 96GB` enabled for `Q4.11`/`FP32`/SMT only), and strict Class-A vs. Class-C quarantine. | [nightly_orchestrator.py](../../campaigns/nightly_orchestrator.py), [pple_receipt.py](../../guards/pple_receipt.py), [TRUST.md](../../TRUST.md) |

---

## 3. Six Coordinated Discovery & Formalization Tracks

| Track | Compute Surface | Target Repository & Artifacts | Independent Verification Oracle | Observatory Section (`physproof.thisness.us`) |
| :--- | :--- | :--- | :--- | :--- |
| **`T1` — Verified Metal `Stage-0` `VCG->CNF` + `LRAT` & `Lrat0` `CIC_0`** | Apple Silicon High-Power + Local CPU | `verified-metal` (`stage0-lrat-check`, `vm-isa-rv64`, `vm-stage0`) + `physproof-system` (`silicon/PhysProofSoC/Lrat0.lean`) | Bare-metal `qemu-system-riscv64` Stage-0 boot + forged-CNF rejection + `Lean v4.37.0` `--tier zero_axiom` (`0` axioms, `0` `Quot`) | `#soc`, `#os`, `#engine`, `#live` (`room=soc`, `room=lean-os`) |
| **`T2` — Differential `metal-smt` `QF_ABV`+`LRAT` & `Trace2FSM` `.hcd`** | Local `RTX 5090` / `24C` + Colab `L4` + GCP Spot | `verified-metal` (`crates/metal-smt`, `crates/vm-trace-learn`, `crates/vmt-format`) | `100%` `stage0-lrat-check` UNSAT proof replay + `HCD1`/`VMT1` bounded conformance | `#lab`, `#lab/quest`, `#soc`, `#live` (`room=lab`) |
| **`T3` — High-DOF `Q4.11` Polytope/SDP-CROWN & `.pcbm` Bare-Metal Control** | Local `RTX 5090` + Colab `G4 96GB` (`U1`/`U2`) | `physproof-forge/control/*` -> `PhysProof` (`PP-0034`, `PP-0036`, `PP-0155`, `PP-0156`) + `.pcbm` controller bundle | Exact `Int64` `Q4.11` Lean 4 kernel replay + `1-LSB` tamper rejection + `stage0-vcg` `.pcbm` gate | `#control`, `#engine`, `#live` (`room=control`) |
| **`T4` — Lease-Coordinated `PhysProof` Cones & `TauCeti`/`Physlib` PRs** | Apple Silicon High-Power + Colab `CPU High-RAM` (`U1`/`U2`/`U3`) | `PhysProof` (`GUT-PCI`, `Tier0-CIC0-Silicon`, `54`-cone Dossier v3, `export_tauceti_pr.py` clean-room PRs) | `Lean v4.36.0` kernel + `9` root linters + `nanoda_lib 0.4.33` Wasm + 20-gate `verify_dossiers.py` | `#index`, `#graph`, `#docs`, `#live` (`room=main`) |
| **`T5` — Strict-`FP64` `BlackJAX` Cosmology (`C4`), LVK Kerr (`C2`) & UV Sweeps** | Colab `A100` / `H100` (`JAX_ENABLE_X64=1`) across `U1`/`U2`/`U3` | `physproof-forge/campaigns/{c2_lvk_kerr_area,c4_jax_cosmology}.py` & `wave2/*` | Two-sampler drift gate (`<= 1.5 nats`), planted transpose/area-violation negative controls, Class-C receipt quarantine | `#lab`, `#lab/quest`, `#engine`, `#live` (`room=lab`) |
| **`T6` — RV64GC CEGIS Superoptimization & `CMOS0`/`Lrat0` Silicon Spine** | Local `RTX 5090` + Colab `L4` (`U2`/`U3`) | `physproof-system` (`os/scripts/rv64_cegis_superopt.py`, `silicon/PhysProofSoC/*`) | `Lean v4.37.0` equivalence proof + `check_trust_surface.py` + `17/17` hardware mutants | `#os`, `#soc`, `#live` (`room=lean-os`, `room=soc`) |

---

## 4. Full Observatory Integration Matrix (`https://physproof.thisness.us/`)

1. **6-Repository Reading Sanctuary & Remote MCP (`#docs` + `physproof_read_source` / `physproof_docs_catalog`):**
   - Register `metal` (`mischa-thisness/verified-metal`, `MIT`) alongside `physproof`, `system`, `live`, `forge`, and `quantuminfo` so both human readers (`?src=...&repo=metal`) and AI agents (`physproof_read_source(repo="metal", path=...)`) can inspect `Verified Metal` contracts (`TRUST.md`, `docs/ARCHITECTURE.md`, `docs/SMT_SOLVER_PLAN.md`, `docs/TRACE2FSM_PLAN.md`, `docs/HARDWARE_90PCT.md`), [`DR-20261217-28F2`](../research/DR-20261217-28F2_tri_ultra_surplus_compute_physproof_verified_metal.md), and this Master Blueprint directly in the Sanctuary.
2. **Engine (`#engine`):** Surface Ed25519-signed `PPLE v1` telemetry together with the 6-track Tri-Ultra + `Verified Metal` synthesis matrix, keeping **Class A** (kernel-proved Lean 4 / `nanoda_lib` / pure-`CIC_0` `Lrat0`) visually and cryptographically separated from **Class C** (empirical/off-kernel discovery candidates).
3. **Silicon & Bare-Metal OS (`#soc` & `#os`):** Integrate `Verified Metal` Proof-Carrying Bare-Metal (`.pcbm`), the `392`-LoC zero-heap `stage0-lrat-check` + in-TCB `VCG -> CNF` verifier, pure-`CIC_0` `PhysProofSoC.Lrat0`, and RV64GC locked-PMP M-mode Stage-0 boot evidence alongside `CMOS0` (`SOC-001..SOC-014`) and `PhysProofOS`.
4. **Experimental & Verification Lab (`#lab` & `#lab/quest`):** Surface Tri-Ultra (`9,994 CU` + PT Protopia coordinated pool) empirical physics campaigns alongside `Verified Metal` `metal-smt` `QF_ABV`+`LRAT` differential verification and `Trace2FSM` Active $L^*$ `.hcd` hardware conformance (`VirtioNet`, `NvmeQueue`, `AppleDcpDart`).
5. **Certified Neural Control (`#control`):** Connect exact `Q4.11` (`PP-0034`), `α`-CROWN (`PP-0156`), and `SDP`-CROWN (`PP-0036`, `PP-0155`) Lyapunov/barrier synthesis to the **Verified Metal `.pcbm` Zero-OS Bare-Metal Control Target** (WCET-bounded, zero-heap, locked-PMP/IOMMU actuator loops) and Tri-Ultra `G4 96GB` higher-DOF discovery queue.
6. **Live Feed & Epistemic Chronicle (`#live` & `#journal`):** Stream real-time zero-PII `Verified Metal`, `physproof-system` `Lrat0`, and Tri-Ultra campaign dispatches across `main`, `soc`, `lean-os`, `lab`, `control`, and `engine` rooms via `verified-metal/scripts/emit_physproof_live.py` and `physproof-live/scripts/emit_session_dispatch.py`.

---

## 5. Mandatory Verification Gates

```bash
# 1. physproof-forge (Zero-Dep Stdlib Core, 77/77 Mutants, SPDX & Zero-PII)
python -m unittest discover -s tests -v
python -m guards.guard_mutation --repo . --workers 4
python -m guards.spdx_audit --repo . --check-pyproject --check-source

# 2. verified-metal (Zero 3P Cargo Deps, In-TCB VCG->CNF + LRAT, Forged-CNF Rejection & QEMU Boot)
npm run verify

# 3. physproof-system (Lean v4.37.0 Pure-CIC_0 Lrat0, 0 Axioms / 0 Quot / 0 Opaque)
lake build
python scripts/check_trust_surface.py
```
