# Comprehensive Empirical A/B Benchmark: Stock `leanprover/lean4:v4.37.0` vs `vjeux/slean:v4.37.0-slean.1.7.0`

**As of `2026-12-20`** · **Compute:** Dedicated Isolated Google Colab High-RAM CPU VM (`AMD EPYC 7B12`, `8` vCPUs, `50.99 GiB` RAM, Linux `6.6.159+`, `vm.max_map_count = 65,530`) · **Burn:** `0.22 CU` (High-RAM CPU, VM cleanly torn down to `0.00 CU/hr`) · **Corpora:** [`PhysProof`](https://github.com/mischa-thisness/PhysProof/blob/main/TRUST.md) (`a5072911`) & [`physproof-system`](https://github.com/mischa-thisness/physproof-system/blob/main/TRUST.md) (`73a50f6b`)

> [!IMPORTANT]
> **Executive Verdict — `GO` for Off-Kernel Inner-Loop & Forge REPL (`L6.5`); `NO-GO` for Canonical `lean-toolchain` TCB Replacement (`L1–L6`).**
> Across 12 controlled tests (including 4-pass alternating `Stock → slean → slean → Stock` ABBA cold builds with `SLEAN_PROOF_CACHE=0`, `SLEAN_LAKE_SHARE=0`, `SLEAN_CDN=0`), **`vjeux/slean:v4.37.0-slean.1.7.0`** delivered **`1.51×–3.37×` cold compilation speedups**, **`12.03×` faster `PhysProof` warm no-op builds**, **`14.73×` faster full-Mathlib import with a `33.89×` VMA collapse (`56,626 → 1,671` VMAs)**, and **`11.78×` faster 8-seed tactic probing at `5.92×` lower RAM (`22.63 GiB → 3.82 GiB`)**, while achieving **100% cross-verification acceptance under stock `leanprover/lean4:v4.37.0` `leanchecker`** and **killing `4/4` adversarial epistemic mutants (`0` false greens)**.

---

## 1. Recommended Dual-Speed Architecture

```mermaid
flowchart LR
    subgraph OffKernel["Off-Kernel Fast Inner Loop (vjeux/slean v4.37.0-slean.1.7.0)"]
        REPL["slean repl (Shared Mathlib Env)<br/>35 ms median/seed · 3.8 GiB RAM (-83%)"]
        FastColab["physproof-colab --slean<br/>1.5x–3.3x Cold Build · 1,671 Mathlib VMAs (-97%)"]
        LocalLSP["17 GiB ARM64 Workstation<br/>Single-File Checks & LSP Daemon"]
    end

    subgraph CanonicalTCB["Canonical Verification & Publication TCB (Unchanged)"]
        Stock["Stock leanprover/lean4:v4.37.0<br/>RootGates (9 Linters) + 10 Shard Gates"]
        Export["lean4export 3.1.0 + ndjson_pin.py"]
        Arena["Hardened nanoda_lib (kernel.wasm)<br/>+ con-ron --verified + 4 Non-Lean Co-Anchors"]
    end

    REPL -->|"Candidate .lean Proof"| FastColab
    LocalLSP -->|"Candidate .lean Edit"| FastColab
    FastColab -->|"Pre-Push / CI Gate"| Stock
    Stock --> Export --> Arena
```

---

## 2. Master Benchmark Scorecard (12 Empirical Dimensions)

| # | Benchmark Suite / Workload | Stock `v4.37.0` | `slean 1.7.0` | Delta / Speedup | Verdict |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Core Toolchain Files (`~/.elan/toolchains/`)** | `90,635` files (`3.47 GiB`) | `2,693` files (`3.75 GiB`) | **`33.66×` fewer files** | PASS |
| **2** | **Mathlib Build Dir (`.lake/packages/mathlib`)** | `132,155` files (`6.71 GiB`) | `20` files (`2.47 GiB` `.slean` pack) | **`6,608×` fewer files · `-63.2%` disk** | PASS |
| **3** | **Full `import Mathlib` (`9,211` mods) + `fun_prop`** | `81.17 s` · **`56,626` VMAs** (`86.4%` cap) | `5.51 s` · **`1,671` VMAs** (`2.55%` cap) | **`14.73×` faster · `33.89×` fewer VMAs** | **BREAKTHROUGH** |
| **4** | **`physproof-system` Full Cold ABBA (`isa+silicon+os`)** | `221.11 s` (`570.9 s` CPU · `3,512` VMAs) | `82.04 s` (`pack=1`) / **`77.77 s` (`pack=0`)** | **`2.70×–2.84×` faster · `1.96×` less CPU** | PASS (`0` err) |
| **5** | **`PhysProofOS` Cold ABBA (`Stage3Sv39Ipc` + 13 roots)** | `159.15 s` (`5.27 GiB` tree RSS) | `48.25 s` (`3.58 GiB` tree RSS) | **`3.30×` faster · `-32.0%` RAM** | PASS (`0` err) |
| **6** | **`PhysProof.QuantumInfo` 15-Module Cold ABBA** | `85.28 s` (`8.43 GiB` tree RSS) | `49.39 s` (`5.60 GiB` tree RSS) | **`1.73×` faster · `-33.6%` RAM** | PASS (`100%` warn parity) |
| **7** | **`GapCorrectness` 15-Module Symbolic-BF Reflection** | `138.27 s` (`5.44 GiB` · `13,360` VMAs) | `91.32 s` (`3.57 GiB` · `5,414` VMAs) | **`1.51×` faster · `-34.3%` RAM** | PASS (`0` err) |
| **8** | **`TauCeti` + `DeepMindCoreGates` (`9,460` jobs, 9 linters)** | **`>421.21 s` (TIMEOUT @ `9421/9460`)** (`13.68 GiB`) | **`322.91 s` (COMPLETE)** (`11.18 GiB`) | **`>1.30×` faster · `-18.3%` RAM · `0` lint err** | **PASS (9/9 linters)** |
| **9** | **Full `PhysProof` Warm No-Op `lake build`** | `2.213 s` | `0.184 s` (`slean-plan.build`) | **`12.03×` faster** | PASS |
| **10** | **`VonNeumann.lean` Tail-Theorem Incremental Edit** | `6.684 s` | `5.030 s` | **`1.33×` faster** | PASS |
| **11** | **`8`-Seed `/theorem-solve` Parallel Tactic Fan-Out** | `4.10 s` (`8` procs · **`22.63 GiB` RAM**) | **`0.348 s` warm** (`35.3 ms` med · **`3.82 GiB` RAM**) | **`11.78×` faster batch · `5.92×` less RAM** | **FORGE UNLOCK** |
| **12** | **`PhysProofISA` `379 MiB` (`7.40M`-line) NDJSON Check** | `91.48 s` (`stock leanchecker`) | `37.73 s` (`slean leanchecker`) | **`2.42×` faster independent NbE check** | PASS (`rc=0` both) |

---

## 3. Deep-Dive Findings by Layer

### 3.1 Zero-Mathlib Core (`physproof-system` L1–L4) — Alternating 4-Pass ABBA + `SLEAN_PACK=0`

All runs executed on fresh `/tmp` clones with `.lake/build` and `.lake/config` wiped, background daemons killed, and `SLEAN_PROOF_CACHE=0` / `SLEAN_LAKE_SHARE=0`:

| Pass | Toolchain & Mode | `isa` Wall | `silicon` Wall | `os` Wall | Total Wall | Total CPU | Peak VMAs | `.lake/build` Footprint | `os` No-Op |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | Stock `v4.37.0` | `21.78 s` | `37.92 s` | `162.44 s` | **`222.14 s`** | `570.21 s` | `3,507` | `256` files / `191.03 MiB` | `173 ms` |
| `A2` | `slean 1.7.0` (`pack=1`) | `14.83 s` | `18.95 s` | `49.11 s` | **`82.90 s`** | `293.62 s` | `669` | `112` files / `103.04 MiB` | `38 ms` |
| `A3` | `slean 1.7.0` (`pack=1`) | `14.97 s` | `18.81 s` | `47.38 s` | **`81.17 s`** | `289.29 s` | `683` | `112` files / `103.04 MiB` | `34 ms` |
| `A4` | Stock `v4.37.0` | `23.10 s` | `41.12 s` | `155.85 s` | **`220.08 s`** | `571.67 s` | `3,512` | `256` files / `191.03 MiB` | `147 ms` |
| `A5` | `slean 1.7.0` (`pack=0`) | **`13.99 s`** | **`17.67 s`** | **`46.12 s`** | **`77.77 s`** | **`282.93 s`** | **`644`** | `304` files / `200.21 MiB` | **`33 ms`** |

- **Heaviest Module Speedups:** `PhysProofOS.Stage3Sv39Ipc` dropped from **`162 s / 155 s` → `48 s / 46 s` (`3.37×` faster)**; `PhysProofSoC.RefinementProof` dropped from **`25 s / 28 s` → `11 s / 10 s` (`2.52×` faster)**; `PhysProofOS.Microkernel` dropped from **`11 s / 12 s` → `5.3 s / 4.0 s` (`2.47×` faster)**; `PhysProofISA.Stage3Isa` dropped from **`6.3 s / 6.6 s` → `1.9 s / 1.8 s` (`3.49×` faster)**.
- **`SLEAN_PACK=0` Surprise:** Running `slean` with `SLEAN_PACK=0` (emitting standard `.olean`/`.ilean` files compatible with downstream tooling) was actually **`5.2%` faster (`77.77 s` vs `82.04 s`)** on 31-module zero-Mathlib builds because it skips final `.slean` pack merging.

### 3.2 Mathlib-Heavy `PhysProof` L6 & Linux `vm.max_map_count = 65530` VMA Relief

- **Solving the Linux 65,530-VMA Cliff:** Under stock Lean `v4.37.0` (which splits each module into `.olean`, `.olean.server`, `.olean.private`, `.ir`, and `.ir.sig`), importing full `Mathlib` maps **`56,626` VMAs (`86.4%` of Linux's `65,530` kernel limit)** and takes **`81.17 s`**. Under `slean 1.7.0` with [`slean-cdn` `v4.37.0-pk2.2`](https://github.com/vjeux/slean-cdn/releases), Mathlib's `132,155` build files collapse to **1 pointer-free `.slean` pack (`2.47 GiB`) + 19 JSON metadata files**, cutting `import Mathlib` + `fun_prop` to **`5.51 s` (`14.73×` faster)** and **`1,671` VMAs (`33.89×` reduction / `-97.05%`)**.
- **Per-Module Quantum Information Speedups (`PhysProof.QuantumInfo` ABBA):**
  - `TraceDistance`: `16.0 s / 15.0 s` → **`3.6 s / 3.5 s` (`4.37×` faster)**
  - `DPI` (`2,100+` LOC operator/matrix inequalities): `29.0 s / 29.0 s` → **`8.6 s / 7.9 s` (`3.52×` faster)**
  - `SSA` (Strong Subadditivity): `5.5 s / 5.3 s` → **`2.1 s / 2.1 s` (`2.57×` faster)**
  - `HermitianMat` (`1,800` LOC): `17.0 s / 17.0 s` → **`7.4 s / 7.7 s` (`2.25×` faster)**
  - `VonNeumann`: `6.5 s / 5.8 s` → **`3.7 s / 3.5 s` (`1.71×` faster)**
  - Whole-tree peak RSS dropped **`33.6%` (`8,636 MiB → 5,731 MiB`)** even when reading stock `.olean` Mathlib files, because `slean`'s forked `lean --lake-worker` pool shares imported Mathlib pages across parallel workers.

### 3.3 `physproof-forge` `/theorem-solve` Multi-Seed REPL Unlock (17 GiB Workstation Safe)

Fanning out **8 parallel proof-seed probes** importing `PhysProof.QuantumInfo.VonNeumann`:
- **Stock 8-Process `lake env lean`:** **`4.10 s`** wall, `25.86 s` CPU, **`22.63 GiB` (`23,171 MiB`) peak tree RSS** — **exceeding a `17 GiB` RAM developer laptop**.
- **`slean` Built-In `lake env lean repl` (Shared Environment + Snapshot Rollback `env: 0`):**
  - Cold one-time import: `3.96 s`; **all 8 proof seeds checked in `348 ms` total (`43.5 ms` mean / `35.3 ms` median per seed; `11.3 ms` fastest)** at **`3.82 GiB` (`3,915 MiB`) peak RSS (`5.92×` less RAM / `-83.1%`)**.
  - On a typical 64-seed `/theorem-solve` campaign, shared `slean repl` cuts probing wall time from `~33 s` to `~6.7 s` (incl. cold import) or `~2.3 s` (warm) while staying inside `< 4 GiB` RAM.

---

## 4. Cross-Kernel Interoperability & Epistemic Soundness Audit

Every epistemic contract in `TRUST.md` and `RootGates.lean` was tested directly:

1. **Stock `leanchecker --fresh` Cross-Verification of `slean` `.olean`s:** Stock `leanprover/lean4:v4.37.0` `leanchecker --fresh PhysProofOS` re-verified every `.olean` produced by `slean 1.7.0` (`SLEAN_PACK=0`) across `PhysProofISA` and `PhysProofOS` in `173.22 s` with **`rc = 0` (`0` errors)**.
2. **Stock `leanchecker --from-export` Cross-Verification of `slean` NDJSON Exports:** `slean` `leanexport PhysProofISA` emitted a `379.17 MiB` (`7,399,775`-line) `3.1.0` NDJSON closure in `16.55 s`; **both** stock `leanchecker --from-export` (`91.48 s`, `rc = 0`) and `slean` `leanchecker --from-export` (`37.73 s`, `rc = 0`, **`2.42×` faster**) accepted every declaration.
3. **All 9 Custom + Batteries Root Linters (`DeepMindCoreGates`):** `slean 1.7.0` ran `vacuousDecl`, `sorryInDef`, `barePropField`, `impossibleInstance`, `synTaut`, `checkUnivs`, `universeBumpWitness`, unsuppressable `tierZeroHygiene`, and `unusedPhysicsHyp` + `#probe_headline_premises` across `1,494` project declarations (`+ 1,989` auto-generated) with **`0` errors**.
4. **Exact Auto-Generated Declaration Count Parity (`RootGates.lean` Pin Test):** On our 4-module `PhysProof` slice, both Stock `v4.37.0` and `slean 1.7.0` reported the exact same count to the single declaration: `Found 1 error in 520 declarations (plus 825 automatically generated ones) in PhysProof with 1 linters` (`exact_match = true`).
5. **Lean `v4.37.0` `module`-System Boundary Parity:** Both rejected illegal `import all` of a non-`module` target from a `module` file with identical diagnostics (`cannot import non-'module' ... from 'module'`).
6. **`4/4` Adversarial Negative-Control Soundness Mutants Killed (`0` False Greens):**
   - `M1_sorryInDef` (`def badDef : Nat := sorry`): **Rejected identically** by Stock & `slean`.
   - `M2_unusedPhysicsHyp_guard_msgs` (unused `Prop` hypothesis `hGap : delta > 0` under `#guard_msgs`): **Rejected identically** by Stock & `slean` (confirming `slean`'s `?m.N` ID normalization never masks count or warning regressions).
   - `M3_tier0_cic0_classical_smuggle` (`Classical.choice` in `assert_zero_axioms`): **Rejected identically** by Stock & `slean`.
   - `M4_forged_ndjson_unknown_field` (malformed NDJSON record in `leanchecker --from-export`): **Rejected** by both Stock & `slean`.

---

## 5. Caveats & Guardrails Surfaced During Live Testing

> [!WARNING]
> Keep these 4 empirical caveats in mind when wiring `slean` into our tooling:
> 1. **`--slean-version` Metadata Quirk:** `elan run vjeux/slean:v4.37.0-slean.1.7.0 lean --slean-version` currently prints `slean 0.0.0` in the prebuilt Linux release binary; scripts should pin and log the `elan` toolchain tag + `SHA256SUMS` digest (`7f3e7495...`) rather than relying on `--slean-version` output.
> 2. **Single-Process Mapped RSS on `.slean` CDN Packs:** Because `slean-cdn` maps the `2.47 GiB` pointer-free `mathlib.slean` pack in place, single-process RSS on full `import Mathlib` is `10.63 GiB` vs `5.08 GiB` stock (still well inside a `17 GiB` workstation and Colab's `51 GiB`, and multi-process `lake build` whole-tree RSS is `33%–83%` *lower* than stock).
> 3. **`.slean` vs `.olean` Artifact Coupling (`SLEAN_PACK`):** Default `SLEAN_PACK=1` omits `.olean`/`.ilean` files on disk. Any run feeding `.olean`-reading scripts (`extract_physproof.py` or stock `leanchecker --fresh`) must either set `SLEAN_PACK=0` or let stock `leanprover/lean4:v4.37.0` perform the final canonical build.
> 4. **Documented Kernel Edge-Case Divergences (`DIFFERENCES.md`):** Because `slean-kernel` eta-expands `Prop` structures (`And.rec`) before WHNF and approximates `maxHeartbeats`, **never** merge a commit verified solely by `slean` without a final stock `leanprover/lean4:v4.37.0` + `nanoda_lib` / `con-ron` pass.

---

## 6. Shipped Off-Kernel Integration (`physproof-colab` & `physproof-forge`)

1. **`physproof-colab` Opt-In `--slean` Accelerator:** Added `--slean`, `--slean-tag`, `--slean-pack {0,1}`, and `--verify-stock` across `start`, `build`, and `check` (installing `SHA256SUMS`-verified `vjeux/slean:v4.37.0-slean.1.7.0` on the Colab VM without editing `lean-toolchain`, suppressing implicit `.olean` cache uploads on off-kernel-only runs, and automatically enforcing `--verify-stock` canonical `leanprover/lean4:v4.37.0` verification whenever `--save-cache` is requested).
2. **`physproof-forge` Shared-REPL Seed Prober ([`forge/slean_repl_prober.py`](../../forge/slean_repl_prober.py)):** Shipped zero-dependency stdlib `python -m forge.slean_repl_prober` (`kernel_authority == 0`, `trust_class == "C_off_kernel_probe"`) evaluating `/theorem-solve` candidate seeds inside one persistent `slean repl` session (`~35 ms` median/seed at `3.82 GiB` shared RAM vs `22.63 GiB` 8-process fan-out) with automatic child-env `#print axioms` checks for both `standard` and Stratum-0 `zero_axiom` (`CIC_0`) tiers.
3. **ARM64 / `x86_64` Local `elan` Toolchain Coexistence:** Installed `SHA256SUMS`-verified `vjeux/slean:v4.37.0-slean.1.7.0` into `elan` for rapid local single-file and REPL checks while keeping every repository's `lean-toolchain` pinned strictly to canonical `leanprover/lean4:v4.37.0`.
