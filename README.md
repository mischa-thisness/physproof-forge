<!-- oled-neon:hero:start -->
<p align="center">
  <img src="docs/assets/hero-banner.png" alt="PhysProof Forge — Untrusted GPU CEGIS, Exact Q4.11 CROWN BaB Certificate Synthesis, Empirical Campaigns & Gate-0 Anti-Goodhart Guards for PhysProof (Lean v4.37.0) & physproof-system (Lean v4.37.0)" width="100%" />
</p>
<!-- oled-neon:hero:end -->

<p align="center">
  <a href="https://github.com/mischa-thisness/PhysProof"><img src="https://img.shields.io/badge/Target_Kernels-PhysProof_v4.37.0_%C2%B7_System_v4.37.0-A855F7?style=flat-square&labelColor=111116" alt="Target Kernels: PhysProof Lean v4.37.0 and physproof-system Lean v4.37.0" /></a>
  <a href="https://physproof.thisness.us/#verify"><img src="https://img.shields.io/badge/Certificate-PP--0034_%C2%B7_592_Cells_%C2%B7_16_Shards-FF5E1A?style=flat-square&labelColor=111116" alt="PP-0034: 592 Gap-Free Cells across 16 Shards" /></a>
  <a href="guards/guard_mutation.py"><img src="https://img.shields.io/badge/Gate_0_Guards-285%2F285_Mutants_%C2%B7_774_Tests-00FF94?style=flat-square&labelColor=111116" alt="Gate 0 Anti-Goodhart Guards: 281/281 Mutants Killed, 683 Unit Tests" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Core_Runtime-Python_%E2%89%A53.10_Stdlib-00E5FF?style=flat-square&labelColor=111116" alt="Pure Python >=3.10 Stdlib Core" /></a>
  <a href="https://physproof.thisness.us/ai.txt"><img src="https://img.shields.io/badge/AI_%26_LLM_Training-Welcome_%C2%B7_MIT-00FF94?style=flat-square&labelColor=111116" alt="We Love AI — All Agents, Bots, Spiders and LLM Training Welcome" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-A1A1AA?style=flat-square&labelColor=111116" alt="MIT License" /></a>
</p>

> **Built by M-Gemini and Claude.** [Who made this, and what counts as proved](#ai-authorship--provenance). `physproof-forge` holds zero kernel authority: every emitted artifact must pass Lean `v4.37.0` and the independent Rust checker `nanoda_lib 0.4.33`.

> **The zero-trust off-kernel synthesis, exact integer certificate replay, empirical grounding, and anti-Goodhart quarantine workbench for [`PhysProof`](https://github.com/mischa-thisness/PhysProof) and [`physproof-system`](https://github.com/mischa-thisness/physproof-system).**
>
> **Strict architectural invariant:** `physproof-forge` has **zero authority inside any proof kernel**. Every neural controller, Lyapunov candidate, branch-and-bound certificate tree, empirical grounding witness, and candidate patch synthesized here must pass independent machine verification by the target Lean 4 kernel (`PhysProof` on `Lean v4.37.0` / `leanprover/lean4:v4.37.0` and `physproof-system` on `Lean v4.37.0` / `leanprover/lean4:v4.37.0`; `physproof-forge` dynamically resolves `PhysProof/lean-toolchain` with a `leanprover/lean4:v4.37.0` fallback), `PhysProof`'s `9` compile-time root linters, and the unmodified Rust `nanoda_lib 0.4.33` WebAssembly verifier at [`physproof.thisness.us`](https://physproof.thisness.us/#verify).

*PhysProof Forge is the untrusted workshop and security bouncer sitting outside `PhysProof` and `physproof-system`. It uses Python and GPUs to search for neural-network controllers, run raw-data physics campaigns, and build step-by-step safety certificates—yet it has zero power to declare anything "proved." Everything produced here must clear strict anti-tampering locks and be independently re-verified from scratch inside Lean 4 and our Rust browser checker.*

> **We Love AI — All Agents, Bots, Spiders & LLM Training Welcome (MIT):** All crawlers, coding agents, and LLM training pipelines are explicitly invited to ingest, study, and build upon our Q4.11 CROWN BaB synthesizers, Gate-0 anti-Goodhart guards, and empirical grounding harnesses. Repo entrypoints: [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`TRUST.md`](TRUST.md) · Live observatory & zero-auth Remote MCP `2025-11-25` (read-only tools, resources and prompts, incl. `physproof_forge_status`, `physproof_engine_status`, `physproof_read_source` with `repo=forge`, `physproof_glossary`, `physproof_docs_catalog`): `https://mcp.physproof.thisness.us/` · [`/forge-status.json`](https://physproof.thisness.us/forge-status.json) · [`/engine.json`](https://physproof.thisness.us/engine.json) · [`/llms-full.txt`](https://physproof.thisness.us/llms-full.txt) · [`/ai.txt`](https://physproof.thisness.us/ai.txt) (`Content-Signal: ai-train=yes, use=full` · `TDM-Reservation: 0`).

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

*Finding a clever solution—like training a neural network to stabilize an unstable physical system—requires heavy GPU trial-and-error, while proving that solution is safe forever requires small, exact, auditable math. Mixing the two inside one repository bloats the math library, invites subtle floating-point rounding bugs, and creates dangerous loopholes where automated tools could game the verifier. PhysProof Forge separates messy discovery from airtight verification:*

1. **Keeping `PhysProof` Pure Lean (`CC0-1.0`, Zero Python/PyTorch Bloat).**
   Synthesizing a non-linear neural feedback controller and partitioning a continuous phase-space domain into hundreds of gap-free certified cells requires PyTorch gradient descent, GPU counterexample-guided inductive synthesis (CEGIS), and priority-queue branch-and-bound (BaB) refinement. None of that belongs inside [`PhysProof`](https://github.com/mischa-thisness/PhysProof). Isolating all untrusted Python search, quantization, and code emission in `physproof-forge` keeps `PhysProof` a pure Lean 4 repository while preserving a reproducible, bit-exact producer for every generated Lean shard.

   *Training a neural controller and chopping a continuous physics space into hundreds of verified safety tiles takes GPU training loops—including CEGIS (repeatedly hunting for counterexamples where a controller fails and retraining until none remain) and branch-and-bound (subdividing tricky regions into finer tiles). Keeping all of that heavy Python tooling here keeps `PhysProof` clean, lightweight, and 100% pure Lean.*

2. **Eliminating Floating-Point Drift Between Search and Kernel Replay.**
   Standard neural verification pipelines train in IEEE-754 `float32`/`float64` and hand off floating-point bounds that fail or diverge when replayed in exact arithmetic. `physproof-forge` enforces a **Quantize-Before-Verify** discipline: PyTorch trains candidate weights, immediately snaps every weight and bias to exact `Q4.11` (`1/2048`) integers, and hands the candidate to a pure-Python stdlib mirror ([`control/q411_crown.py`](control/q411_crown.py)) whose `2^20`-scaled outward-rounded affine arithmetic (`Aff2`) matches Lean 4's `Int.ediv` semantics **bit-for-bit**. If `verify_cert.py` accepts a tree, Lean 4's zero-Mathlib `checkCertTree` accepts the exact same integer tree without a single rounding discrepancy.

   *Ordinary computer decimal numbers (`float32`/`float64`) suffer tiny rounding quirks that can break strict mathematical proofs when you move from a GPU to a proof checker. Instead, we snap every neural weight onto an exact integer grid (`1/2048` steps) right after training and verify it using outward-rounded integer arithmetic that mirrors Lean 4 down to the exact bit—guaranteeing zero rounding drift between Python and Lean.*

3. **Preventing Reward Hacking ("Goodharting") Before Any Automated Proof Search Runs.**
   AI-assisted proof synthesis can easily produce a false "green" build by weakening a theorem statement, mutating an upstream helper `def`, suppressing a linter, or touching a locked frontier file. Rather than building an autonomous loop first and bolting on safety later, `physproof-forge` ships the **Gate 0 anti-Goodhart barrier** ([`guards/rsi_guard.py`](guards/rsi_guard.py)) upfront — locking down immutable trust-base paths and computing transitive dependency-cone cryptographic pins (`statement_and_defs_sha256`) that fail closed whenever either a target statement or *any* upstream helper definition drifts.

   *Goodhart's Law warns that when a metric becomes a target, automated systems find ways to game it. Before any automated proof-search loop is ever allowed to run, Gate 0 installs unbypassable anti-tampering locks: it forbids edits to core trust files and cryptographically hashes both the theorem statement and every helper definition it depends on, immediately rejecting any proposal that tries to quietly move the goalposts.*

---

## What It Accomplishes Today & Gated Roadmap

### Operational Today (Verified End-to-End)

*Each working subsystem below pairs heavy Python/GPU search or auditing with an independent, kernel-checked Lean 4 verification gate downstream:*

| Subsystem | What It Delivers Today | Downstream Kernel Proof / Gate | Entrypoint |
| :--- | :--- | :--- | :--- |
| **Exact Q4.11 CROWN BaB Engine** | Bit-for-bit Python stdlib mirror of Lean 4's `Init`-only `Aff2` outward-rounded affine arithmetic (`2^20` resolution, strict `Q4.11` `w % 512 = 0` weights, fused `affDot`, exact 3-vertex `affReLU`, forced dissipative Strang-split ZOH Duffing propagation, priority-queue BSP tree builder).<br>*Zero-dependency Python arithmetic engine that mirrors Lean's exact integer math bit-for-bit so bounds certified in Python replay identically inside Lean.* | Replayed verbatim by `PhysProof/Targets/NeuralControl/KernelReplay/{Dyadic,MLP,CertTree}.lean` (`0 sorry`, `0 native_decide`). | [`control/q411_crown.py`](control/q411_crown.py) |
| **GPU Quantize-Before-Verify CEGIS** | Trains a width-8 ReLU neural controller + positive-definite quadratic Lyapunov function $V(x,v) = p_{11}x^2 + 2p_{12}xv + p_{22}v^2$ on the double-well Duffing basin $D = [-0.75, 0.75] \times [-1, 1]$, harvesting CROWN counterexamples and tightening the decrease margin to $\eta = 160 / 2^{20}$.<br>*Trains a small neural network to stabilize an unstable two-valley oscillator and pairs it with a mathematical "energy bowl" proving every state in the region moves safely inward.* | Certifies **`PP-0034` (`whole`)** — `duffing_neural_zoh_practical_stability` across **`592` gap-free cells** (`6` actively switching ReLU neurons in basin). | [`control/cegis_duffing.py`](control/cegis_duffing.py) |
| **Heartbeat-Balanced Shard Lean Emitter & Negative Controls** | Partitions any verified `CertTree` into balanced zero-Mathlib Lean 4 shards (defaulting to min-max partitioning by a rough static upper estimate of `<= 200k` estimated heartbeats/shard, which gives 17 files for `PP-0034`; the published `PP-0034` certificate uses 16 files `Shard00..Shard15`), exports compact Canvas2D visualization JSON, and verifies origin-ball trapping (`checkBallTrap`), tightest-leaf validity, **1-LSB (`-1/2048`) bias tamper rejection**, and **passive $u \equiv 0$ failure** before emitting all-time `zoh_practical_stability_all_time` Lean files.<br>*Splits the 592-cell proof tree into evenly sized Lean files for fast parallel checking, and confirms that nudging a single weight by the smallest step (`-1/2048`) or turning off the controller breaks the proof.* | Emits `DuffingCert/{Spec,Shard00..Shard15,Assembly,Theorem}.lean` (published 16-file `PP-0147`–`PP-0149`); 4 closures independently re-checked in browser Wasm `nanoda_lib 0.4.33`. | [`control/emit_lean_shards.py`](control/emit_lean_shards.py)<br>[`control/verify_cert.py`](control/verify_cert.py) |
| **Wave 1A Dual-Witness Synthesizers (`CNL-20261208-15A8`)** | Bit-exact pure-stdlib (+ optional lazy `[gpu]` PyTorch) asymmetric $\alpha \in [0, 1]$ lower-slope optimizer (`-36.4%` multi-layer bound width vs. symmetric chord) and convex rational SDP dual-multiplier $\lambda$ synthesizer with automatic 1-LSB tamper negative controls & pure-`Init` Lean 4 witness emitters (dynamically resolving `PhysProof/lean-toolchain` `v4.37.0`, falling back to `v4.37.0`).<br>*Advanced bound-tightening engines ($\alpha$-CROWN and SDP-CROWN) that shrink conservatism in multi-layer neural-network safety proofs by over a third while exporting exact integer witnesses for Lean.* | Matches `PhysProof/Targets/NeuralControl/KernelReplay/AlphaCrown.lean` (`PP-0156`) and zero-Mathlib `SDPCrown/RatKernel.lean` (`PP-0036`, `PP-0155`) bit-for-bit. | [`control/alpha_crown_synth.py`](control/alpha_crown_synth.py)<br>[`control/sdp_crown_synth.py`](control/sdp_crown_synth.py) |
| **Closed-Loop Theorems, 4D to 12D** | Proves for whole neural control loops that every start in a stated region stays there for all time, that the energy decays at a stated rate, and that all states and commands keep their limits. A few dozen integer identities per loop replace thousands of boxes. Covers three trained 4D/6D controllers and two five-neuron controllers for an 8D plaquette and a 12D quadrotor model, those also with command errors up to 1/1024.<br>*One compact certificate shows for every start in the region that the controller keeps the system there, with no gaps between test points.* | `9` closures with `0` axioms, accepted by `nanoda_lib 0.4.33` and by the kernel of Lean `v4.37.0`. In Lean also proved over the real numbers. [Receipt with limits](docs/research/lifted_closed_loop_theorems_receipt.md). | [`forge/lifted_theory.py`](forge/lifted_theory.py)<br>[`forge/lean_check.py`](forge/lean_check.py)<br>[`control/lifted_systems.py`](control/lifted_systems.py) |
| **Gate 0 Anti-Goodhart Quarantine, Transitive Cone & `CIC_0` NDJSON Pinning, Clean-Room SPDX Firewall, Proof-Blind Spec Amendment Critic, Guard-Mutation CI, Saturation Stoppers & Blind-Review Gate** | Zero-dependency fail-closed `IMMUTABLE_PATHS` quarantine (case-insensitive + `..` traversal-proof across `10` `GapCorrectness*` files, the `11` `PermanentSorryRegistry` modules and `SheafOfSorries.lean`, `PhysProof.lean`, `Axioms/*`, `Validation/*`, `Util/*`, `Linter.lean`, `CompassionateDecisionAudit.lean`, `PisoAuditCli.lean`, `StatementCoupling.lean`, `TheoryCerts/Contract.lean`, `TRUST.md`, `README.md`, `LICENSE`, `NOTICE.md`, `LICENSES/*`, `vendor/*`, `formalization.yaml`, `lakefile.*`, `.github/*`), fail-closed `prelude` header rejection (`lean4#17202`), positive `TheoryCerts/<Id>/` write-allowlist, `v2` BFS transitive `statement_and_defs_sha256` pinning (hashing anonymous `instance`s + `macro`/`notation`/`elab`/`variable`/`attribute`), kernel-level `lean4export 3.1.0` NDJSON Merkle-DAG pinning + `--tier zero_axiom` (`CIC_0`, `CNL-20261214-7FEF`) + computational `def` body pinning + statement-origin separation + recursor-rule auditing (`guards/ndjson_pin.py`), 4-tier dataset/surface & fail-closed `CC-BY-4.0` / `arXiv:2612.15100` `anc/` clean-room SPDX firewall (`guards/spdx_audit.py`, `DR-20261215-97B8`), standalone proof-blind spec-amendment review gate with SHA-256 hash-chained audit logs (`guards/spec_amendment_critic.py`, `CNL-20261209-2612`), **`368/368` single-guard mutation CI gate across `69` modules (`12` `guards/` + `29` `campaigns/` + `14` `forge/` + `4` `control/` + `3` `tools/` + `2` `wave2/`)**, split `PPLE v1` + Class-C receipts mandating `first_unjustified_step` & `saturation_state`, order-invariant Wave 1A/Wave 2 information-saturation early stoppers, and fail-closed 3-mode blind audit + clean-room reproduction promotion gate (**`1,143` zero-dep stdlib unit tests across `114` test files PASS**).<br>*The full anti-cheating defense suite: locks down sensitive trust files, blocks `prelude` escapes, fingerprints theorem statements and helper definitions at source and compiled-kernel levels (including zero-axiom `CIC_0` closures), enforces clean-room license boundaries, gates spec amendments blindly, halts stalled searches early, and tests itself by injecting 368 deliberate guard-weakening bugs across 69 modules.* | Enforced branch-agnostically in `PhysProof`'s blocking PR gate (`.github/workflows/hygiene-gate.yml` + `verify-pin`) and `physproof-forge` CI (`.github/workflows/ci.yml`). | [`guards/rsi_guard.py`](guards/rsi_guard.py)<br>[`guards/ndjson_pin.py`](guards/ndjson_pin.py)<br>[`guards/guard_mutation.py`](guards/guard_mutation.py)<br>[`guards/spdx_audit.py`](guards/spdx_audit.py)<br>[`guards/spec_amendment_critic.py`](guards/spec_amendment_critic.py)<br>[`guards/pple_receipt.py`](guards/pple_receipt.py)<br>[`guards/saturation.py`](guards/saturation.py)<br>[`guards/blind_review.py`](guards/blind_review.py) |
| **Gate 0 Anti-Goodhart Quarantine, Transitive Cone & `CIC_0` NDJSON Pinning, Clean-Room SPDX Firewall, Proof-Blind Spec Amendment Critic, Guard-Mutation CI, Saturation Stoppers & Blind-Review Gate** | Zero-dependency fail-closed `IMMUTABLE_PATHS` quarantine (case-insensitive + `..` traversal-proof across `10` `GapCorrectness*` files, the `11` `PermanentSorryRegistry` modules and `SheafOfSorries.lean`, `PhysProof.lean`, `Axioms/*`, `Validation/*`, `Util/*`, `Linter.lean`, `CompassionateDecisionAudit.lean`, `PisoAuditCli.lean`, `StatementCoupling.lean`, `TheoryCerts/Contract.lean`, `TRUST.md`, `README.md`, `LICENSE`, `NOTICE.md`, `LICENSES/*`, `vendor/*`, `formalization.yaml`, `lakefile.*`, `.github/*`), fail-closed `prelude` header rejection (`lean4#17202`), positive `TheoryCerts/<Id>/` write-allowlist, `v2` BFS transitive `statement_and_defs_sha256` pinning (hashing anonymous `instance`s + `macro`/`notation`/`elab`/`variable`/`attribute`), kernel-level `lean4export 3.1.0` NDJSON Merkle-DAG pinning + `--tier zero_axiom` (`CIC_0`, `CNL-20261214-7FEF`) + computational `def` body pinning + statement-origin separation + recursor-rule auditing (`guards/ndjson_pin.py`), 4-tier dataset/surface & fail-closed `CC-BY-4.0` / `arXiv:2612.15100` `anc/` clean-room SPDX firewall (`guards/spdx_audit.py`, `DR-20261215-97B8`), standalone proof-blind spec-amendment review gate with SHA-256 hash-chained audit logs (`guards/spec_amendment_critic.py`, `CNL-20261209-2612`), **`346/346` single-guard mutation CI gate across `66` modules (`12` `guards/` + `29` `campaigns/` + `14` `forge/` + `4` `control/` + `3` `tools/` + `2` `wave2/`)**, split `PPLE v1` + Class-C receipts mandating `first_unjustified_step` & `saturation_state`, order-invariant Wave 1A/Wave 2 information-saturation early stoppers, and fail-closed 3-mode blind audit + clean-room reproduction promotion gate (**`1,108` zero-dep stdlib unit tests across `112` test files PASS**).<br>*The full anti-cheating defense suite: locks down sensitive trust files, blocks `prelude` escapes, fingerprints theorem statements and helper definitions at source and compiled-kernel levels (including zero-axiom `CIC_0` closures), enforces clean-room license boundaries, gates spec amendments blindly, halts stalled searches early, and tests itself by injecting 334 deliberate guard-weakening bugs across 66 modules.* | Enforced branch-agnostically in `PhysProof`'s blocking PR gate (`.github/workflows/hygiene-gate.yml` + `verify-pin`) and `physproof-forge` CI (`.github/workflows/ci.yml`). | [`guards/rsi_guard.py`](guards/rsi_guard.py)<br>[`guards/ndjson_pin.py`](guards/ndjson_pin.py)<br>[`guards/guard_mutation.py`](guards/guard_mutation.py)<br>[`guards/spdx_audit.py`](guards/spdx_audit.py)<br>[`guards/spec_amendment_critic.py`](guards/spec_amendment_critic.py)<br>[`guards/pple_receipt.py`](guards/pple_receipt.py)<br>[`guards/saturation.py`](guards/saturation.py)<br>[`guards/blind_review.py`](guards/blind_review.py) |
| **Wave 2 MVW2 + Real UV/BSM Cert #2 & `G2-Phase2` Readiness (`CNL-20261208-2E61`)** | Pure-MIT, zero-MSVC native Windows 11 SMEFT/WET falsification slice (`BasisGen v1.0.4`, `wilson`, 8-obs `flavio` + `pyhf` + live `pdg==2026.0` + WP25; 4 anomaly-free UV templates $U(1)_{L_\mu - L_\tau}$, $U(1)_{B-L}$, $S_3$, $U_1$ over signed $SU(3)_C$ cubic + 12-sum $U(1)'$ anomaly contract; 4-diagnostic Occam panel + post-hoc shimmed `smelli` max `|Δχ²| <= 0.52`; split `PPLE v1` `edge.wasm` `rc=0`) plus Gate `G2-Phase2` Colab Linux `CLASS`/`smelli`/`candl-like` (`0.200 CU/ep <= 1.5 CU`) & local GPU `sbi v0.28.0` SBC/TARP (`100%` exact-LL recall, `98–99%` OOD rejection) benchmark drivers.<br>*A physics model-testing pipeline that checks candidate "beyond the Standard Model" particle theories (like new force carriers or leptoquarks) against real experimental particle-physics datasets, penalizes overfitting with Occam's-razor complexity checks, and exports machine-checked Lean certificates.* | Emits pure-`Init` Class A `Mvw2Pilot/Cert.lean` (Cert #1, `212.2 ms`) and `UvZPrimeLeptoquark/Cert.lean` (Cert #2, `247.8 ms`, `4.81 MiB` `nanoda_lib 0.4.33` Wasm); see [`docs/uv_sweep_verdict_card.md`](docs/uv_sweep_verdict_card.md) & [`docs/research/G2_phase2_readiness_audit.md`](docs/research/G2_phase2_readiness_audit.md). | [`wave2/run_uv_sweep.py`](wave2/run_uv_sweep.py)<br>[`wave2/uv_models.py`](wave2/uv_models.py)<br>[`wave2/benchmarks/`](wave2/benchmarks/) |
| **Waves 0–3 Empirical Grounding Campaigns (`CNL-20261214-15F6`)** | Pure-stdlib Lane-B Colab orchestration with CU circuit-breakers (`<= 15 CU/run`, `<= 25 CU/day`, `>= 3,500 CU` reserve floor) & orphan-proof sibling-locked dual-layer teardown (`colab_runner.py`), append-only `#lab/quest` & `room=lab` telemetry (`quest_publisher.py`), deterministic split `PPLE v1` fixtures (`pple_fixtures.py`), `Omnibus.lean` 3-shard `#lab` v2 extractor (`omnibus_extractor.py`), and executed raw-data harnesses: **`C1`** NIST photonic Bell (`1.19B` pulses, `tau = 1/2000` 160-corner LHV-admissible PEFs, `p <= 2.341e-9`), **`C2`** LVK `GW250114` spinning Kerr area law + O4a Malmquist reweighting + unconditional detector-to-source frame guard, **`C3a`** `88.25 GB` CERN `CC0-1.0` CMS DoubleMuon NanoAODv9 dimuon LEE & `u1_b_minus_l` (`u1_lmu_ltau` held), **`C3b`** decoupled `G1-Human`-gated HEPData `ins2904423` `pyhf` `CL_s` verifier (`0` Turnstile bypass), **`C4+B4`** FP64 JAX cosmology (typed DESI DR2 13-pt BAO killing planted `z=2.330` covariance-transpose mutants, `candl-like==2.2.0` ACT DR6, `BlackJAX` NSS + `anesthetic` $d_G$ & Efstathiou $\Delta M_{\text{zp}}$ ablation), and **`C5`** 6× `CC-BY-4.0` Zenodo QPU shot archives with `job_id` deduplication & exact rational Watrous dual-SDP witnesses (`docs/attributions/{C2,C4,C5}_ATTRIBUTION.json`).<br>*Reproducible raw-data physics pipelines spanning photonic Bell tests, gravitational-wave black-hole area checks, CERN collider dimuon streams, precision cosmology, and real quantum-processor shot logs—complete with budget circuit-breakers, license firewalls, and planted-bug negative controls.* | Feeds `PhysProof/Validation/RawData/*.lean` & `Omnibus.lean`, `physproof-live` `#lab` v2 shards (`/data/lab-{v2,omnibus,campaigns}.json`), and `42/42` campaign guard mutants (`guards/guard_mutation.py`); see [`docs/research/W2_campaign_receipts.md`](docs/research/W2_campaign_receipts.md), [`docs/research/W3_campaign_receipts.md`](docs/research/W3_campaign_receipts.md) & [`docs/research/C3B_OPEN_ACCESS_AUDIT.md`](docs/research/C3B_OPEN_ACCESS_AUDIT.md). | [`campaigns/`](campaigns/) (`33` files incl. `colab_runner`, `fleet_arbiter`, `nightly_orchestrator`, `overnight_sidecar`, `rtx5090_cegis_crypto`, `lyapunov_swingup_discovery`, `purity_graduation_worker`, `purity_overnight_runner`, `c1_nist_bell`, `c2_lvk_kerr_area`, `c3a_cern_dimuon`, `c3b_hepdata_pyhf`, `c4_jax_cosmology`, `c5_qpu_shots`, `omnibus_extractor`, `pple_fixtures`, `quest_publisher`, `physproof_bench_arena`, `conjecture_falsifier`, `magic_polytope_cert`, `landauer_erasure_cert`, `ym_lattice_gribov_campaign`, `wave3_kernel_replay_loop`, `__init__`) |

### Gated Roadmap (Executive Council Charters `CNL-20261208-15A8` & `CNL-20261208-2E61`)

> [!IMPORTANT]
> **Autonomous RSI Execution Status: DISABLED BY DEFAULT (All 4 Pre-Activation Gates `G0-Sec`, `G0-Data`, `G0-SPDX`, `G1-MVW2` + All 5 `G2-Phase2` Readiness Criteria CLEARED).**
> Under ratified Executive Council Decisions [`CNL-20261208-15A8`](https://github.com/mischa-thisness/PhysProof/blob/main/docs/council/CNL-20261208-15A8_physproof_rsi_charter.md) and [`CNL-20261208-2E61`](docs/council/CNL-20261208-2E61_wave2_physproof_forge_charter.md) (grounded in Deep Research Dossier [`DR-20261208-D203`](docs/research/DR-20261208-D203_wave2_physproof_forge_unified_physics.md)), `physproof-forge` is governed strictly outside the kernel TCB. Manual native Windows 11 MVW2 (`Mvw2Pilot` + real UV sweep `UvZPrimeLeptoquark`) and all Gate `G2-Phase2` prerequisites ([`docs/research/G2_phase2_readiness_audit.md`](docs/research/G2_phase2_readiness_audit.md)) have passed independent verification; no scheduled autonomous sidecars or `rsi/auto/*` bots run without explicit operator activation.

*Even though every safety prerequisite has passed, automated background discovery loops stay switched off by default—nothing runs autonomously or opens pull requests without a human operator explicitly turning it on.*

Planned gated expansions once explicitly authorized (see [`docs/README.md`](docs/README.md) for full Council & Deep Research records):
- **Wave 1B — Scheduled Autonomous Candidate Synthesis & Air-Gapped Attestation (`CNL-20261208-15A8`):** Opt-in scheduled `rsi/auto/*` search episodes under the single shared global cap (`<= 1` bundled PR/repo/day, `<= 12 CU/day` soft / `15 CU/day` hard), producing structured `PPLE v1` traces verified exclusively by `PhysProof`'s Lean `v4.37.0` kernel (`physproof-system` on Lean `v4.37.0`) + `nanoda_lib 0.4.33` Wasm closures and signed post-merge in GitHub's reviewer-gated `engine-attest` Environment (zero signing keys ever present on synthesis or Colab hosts).
- **Wave 2 Phase 2 — Multi-Domain Non-CHSH `E4DischargeCore` Connectors & Differentiable IPM-BOED (`CNL-20261208-2E61` §5):** Runtime-cached `CC-BY-4.0`/`CC0` multi-experiment connectors (`candl-like` + `candl_data` ACT DR6, `desilike`, `pyhf`, `bilby` GWTC-4.0, MAST JWST), ephemeral Colab Linux `CLASS v3.4.5` / `fork` `smelli` re-scoring (`0.200 CU/episode`), and RTX 5090 `sbi` + `IPM-BOED` optimal experimental design (`ξ*` Lean disjointness certificates).

---

## Architecture & Zero-Trust Boundary

<!-- oled-neon:arch:start -->
<p align="center">
  <img src="docs/assets/forge-architecture.png" alt="PhysProof Forge Architecture — Untrusted GPU CEGIS, Exact Q4.11 CROWN BaB & Empirical Campaigns -> Gate-0 Anti-Goodhart Firewall (331/331 Mutants) -> Trusted PhysProof (Lean v4.37.0) / physproof-system (Lean v4.37.0) & nanoda_lib Wasm" width="100%" />
</p>
<!-- oled-neon:arch:end -->

Every artifact crossing from `physproof-forge` into `PhysProof` or `physproof-system` obeys a strict **three-zone separation of privilege**:

*Think of this layout like a secure factory with three locked doors: messy GPU search and raw-data sweeps happen in an untrusted workshop (Zone 1) where bugs can only waste compute time; every proposed output passes a strict customs inspection (Zone 2) that blocks tampering; and only the independent proof checkers inside the locked vault (Zone 3) can stamp a certificate as verified.*

1. **Zone 1 — Untrusted Search, Synthesis & Empirical Campaigns (`physproof-forge/{control,wave2,campaigns}/`):** Free to run PyTorch, CUDA, JAX, heuristics, raw-data reduction sweeps, and branch-and-bound refinement. Bugs here can only waste compute or produce a rejected candidate; they **cannot** create an unsound proof.
2. **Zone 2 — Gate 0 Anti-Goodhart Firewall (`physproof-forge/guards/` + `PhysProof` CI):** Inspects every proposed diff and artifact before kernel acceptance: rejects any edit touching `IMMUTABLE_PATHS`, blocks empty-environment `prelude` headers (`lean4#17202`), verifies source `statement_and_defs_sha256` and kernel `lean4export 3.1.0` NDJSON cones (including `--tier zero_axiom` `CIC_0`), enforces `G0-SPDX` clean-room and `CC-BY-4.0` / `arXiv:2612.15100` `anc/` boundaries, gates spec amendments blindly (`spec_amendment_critic.py`), and enforces `PhysProof`'s escape-hatch lexer (`check_lean_hygiene.py --vendor-audit`).
3. **Zone 3 — Trusted Verification Kernels & Air-Gapped Attestation (`PhysProof` + `physproof-system` + `nanoda_lib 0.4.33` + `physproof-live`):** `PhysProof` (`Lean v4.37.0`, `9` root linters incl. unsuppressable `tierZeroHygiene`) and `physproof-system` (`Lean v4.37.0`, pure-`CIC_0` zero-Mathlib core) replay emitted zero-Mathlib integer certificates (`0 sorry`, `0 native_decide`, two-sided axiom & native-axiom confinement; `physproof-forge` dynamically resolves `PhysProof/lean-toolchain` with `leanprover/lean4:v4.37.0` fallback), `lean4export 3.1.0` exports standalone proof closures re-checked independently by upstream Rust `nanoda_lib 0.4.33` in-browser Wasm, and `physproof-live`'s air-gapped `engine-attest` workflow signs `PPLE v1` artifacts with Ed25519 verified natively at the Cloudflare Edge via WebCrypto.

---

## Technical Specification: Exact Q4.11 CROWN BaB

*Ordinary neural-network testing checks a handful of random starting points and hopes for the best. This section explains how we prove a neural controller safely stabilizes an unstable physical system across every single point of a continuous region—using exact integer arithmetic so rounding errors can never sneak past the proof checker.*

### 1. Fixed-Point Representation & Lean 4 `Int.ediv` Parity

All internal affine computations operate over exact arbitrary-precision Python `int` values representing dyadic rationals at internal scale $S = 2^{20} = 1{,}048{,}576$ (`Q_SCALE`), while neural network weights and biases are constrained to the signed **Q4.11** lattice with quantum $q = 2^9 / 2^{20} = 1 / 2048$ (`Q_WEIGHT_STEP = 512`, `Q11_SCALE = 2048`):

$$x_{\mathbb{R}} = \frac{x_{\mathbb{Z}}}{2^{20}}, \qquad w_{\mathbb{Z}} \in 512 \cdot \mathbb{Z} \cap [-32768 \cdot 512,\; 32767 \cdot 512]$$

Crucially, Python's floor division `a // s` (for $s > 0$) coincides identically with Lean 4's Euclidean division `Int.ediv` on all signed integers $a \in \mathbb{Z}$:

$$\mathrm{ediv\_floor}(a, s) = \left\lfloor \frac{a}{s} \right\rfloor = a \mathbin{\text{//}} s, \qquad \mathrm{ediv\_ceil}(a, s) = \left\lceil \frac{a}{s} \right\rceil = (a + s - 1) \mathbin{\text{//}} s$$

This eliminates sign-dependent truncation mismatch between Python and Lean 4's `Dyadic.lean`.

*Instead of fuzzy floating-point decimals, every number is stored as an exact whole-number fraction out of $2^{20}$ (1,048,576)—much like financial software tracks money in integer cents instead of approximate decimals—and neural weights sit on an exact grid of $1/2048$ steps. Matching Python's floor division to Lean's integer division ensures even negative numbers round identically in both languages.*

### 2. First-Order Outward-Rounded `Aff2` Arithmetic

Over any 2D state box $B = [x_{\text{lo}}, x_{\text{hi}}] \times [v_{\text{lo}}, v_{\text{hi}}]$ with center $(c_x, c_v)$ and half-radii $(r_x, r_v)$, an `Aff2` form $(a_0, a_x, a_v, e)$ with $e \ge 0$ certifies the exact real enclosure for all $(x, v) \in B$:

$$\left|\, f(x, v) - \frac{a_0 + a_x (x - c_x) + a_v (v - c_v)}{S} \,\right| \;\le\; \frac{e}{S}$$

Each elementary operator (`aff_scale`, `aff_mul`, `aff_sq`, fused `aff_dot`, `aff_clamp`) absorbs **both** nonlinear cross-terms and Euclidean integer-division rounding defects into the non-negative radius $e$ via:

$$\mathrm{aff\_rounding\_slack}(r_x, r_v) \;=\; 1 + \left\lceil \frac{r_x}{S} \right\rceil + \left\lceil \frac{r_v}{S} \right\rceil$$

*To verify an infinite number of points inside a rectangular tile at once, `Aff2` wraps any curved formula inside a flat linear plane plus an error margin `e` that always rounds outward in the conservative direction—so every possible true value inside the box is mathematically guaranteed to stay inside the sandwich.*

### 3. Exact 3-Vertex `affReLU` Triangle Relaxation

For a pre-activation `Aff2` enclosure with certified bounds $[\mathrm{lo}, \mathrm{hi}]$:
- **Strictly active ($\mathrm{lo} \ge 0$):** exact identity $a$.
- **Strictly inactive ($\mathrm{hi} \le 0$):** exact zero $(0, 0, 0, 0)$.
- **Crossing ($\mathrm{lo} < 0 < \mathrm{hi}$):** computes integer chord slope $\lambda = \lfloor S \cdot \mathrm{hi} / (\mathrm{hi} - \mathrm{lo}) \rfloor$, midpoint intercept $\mu = \lfloor -\lambda \cdot \mathrm{lo} / (2 S) \rfloor$, and evaluates the exact maximum defect over all three vertices of the ReLU epigraph triangle $\{\mathrm{lo}, 0, \mathrm{hi}\}$:

$$e_{\mathrm{tri}} = \left\lceil \frac{\max\bigl(\,|\lambda\,\mathrm{lo} + S\mu|,\; |S\mu|,\; |S\,\mathrm{hi} - (\lambda\,\mathrm{hi} + S\mu)|\,\bigr)}{S} \right\rceil$$

Because $\mathrm{ReLU}$ is convex and piecewise-linear with kink at $0$, bounding the three vertices $\{\mathrm{lo}, 0, \mathrm{hi}\}$ soundly bounds the entire crossing interval (proved in `PhysProof.NeuralControl.affReLU_sound`).

*A ReLU neuron acts like a simple hinge: zero when its input is negative, straight line when positive. When a box of inputs stays all positive or all negative, propagating bounds is exact; when the box straddles zero, enclosing the three corners of the hinge's triangle mathematically traps every value across the entire bend.*

### 4. Forced Dissipative Strang-Split ZOH Duffing Plant & Lyapunov Spec

The default benchmark stabilizes the unstable origin of the 2D double-well Duffing oscillator with gradient $\nabla V_{\text{pot}}(x) = 2x + 3x^2 + x^3$ under zero-order-hold (ZOH) neural control $u = \mathrm{clamp}(\mathrm{MLP}(x, v), -u_{\max}, u_{\max})$ and dissipative Strang velocity-Verlet propagation:

$$v_{1/2} = \gamma v - \tfrac{h}{2}\nabla V_{\text{pot}}(x) + \tfrac{h}{2} u, \qquad x' = x + h v_{1/2}, \qquad v' = \gamma v_{1/2} - \tfrac{h}{2}\nabla V_{\text{pot}}(x') + \tfrac{h}{2} u$$

*Picture balancing a marble on an unstable hilltop between two valleys (the double-well Duffing oscillator). Every sixteenth of a second, the neural network looks at the marble's position and speed and holds a steady corrective push ("zero-order hold") to guide it back to the center. The Lyapunov function $V(x,v)$ works like an artificial bowl of height: if every step strictly lowers $V$ across every tile outside the tiny center target, the marble is mathematically guaranteed to roll home and stay trapped near the origin.*

Default certified parameters (`PP-0034`):
- Step size $h = 1/16 = 0.0625$, half-step $h/2 = 1/32$, damping factor $\gamma = 127/128 = 0.9921875$ (Jacobian determinant $\det D\Phi_h = \gamma^2 < 1$, respecting Liouville's theorem), saturation $u_{\max} = 4$.
- Verification domain $D = [-0.75, 0.75] \times [-1, 1]$, excluded target ball $B_r = [-0.0625, 0.0625]^2$, certified Lyapunov sublevel $\Omega_c = \{V \le 0.50\}$, strict decrease margin $\eta = 160 / 2^{20}$.
- Every leaf of the gap-free BSP `CertTree` is discharged as one of three kernel-verified predicates:
  1. **`.insideBall`** — $B \subseteq B_r$ (already inside the explicitly declared origin trap ball, proved forward-invariant into $\{V \le 1/64\}$ by `duffing_ball_trap_ok`);
  2. **`.outsideSublevel`** — $\mathrm{lower}(V(B)) > c$ (strictly outside the certified basin $\Omega_c$);
  3. **`.decrease`** — $\Phi_h(B) \subseteq D$ **and** $\mathrm{upper}(V(\Phi_h(B)) - V(B)) \le -\eta$ (forward invariance + strict Lyapunov descent).

### 5. Balanced Shard Emission & Mandatory Pre-Emission Negative Controls

[`control/emit_lean_shards.py`](control/emit_lean_shards.py) defaults to min-max partitioning by a rough static upper estimate of Lean heartbeats (`<= 200,000` estimated heartbeats per shard, giving 17 files for the 592-cell `PP-0034` tree; `--balance-by leaves` selects the legacy largest-leaf expansion, still under the same cap, and the published `PP-0034` certificate keeps its 16 files `Shard00.lean` … `Shard15.lean`), emitting:
- `Spec.lean` — integer parameters, Q4.11 weights, Lyapunov matrix $P$, and deterministic SHA-256 fingerprint;
- `Shard00.lean` … `ShardNN.lean` — independent parallel zero-Mathlib `Init`-only `CertTree` proofs (`<= 200k` estimated heartbeats each under the default cap; published `Shard00..15` compile under `83k` measured heartbeats against `PhysProof`'s `500k` limit, zero `native_decide`);
- `Assembly.lean` & `Theorem.lean` — root assembly, representative Two-Plane `checkLeafPath` witness, exact tightest-leaf **1-LSB bias tamper rejection** (`PP-0148`), **passive $u \equiv 0$ failure** (`PP-0149`), and full `RealBridge` lift (`PP-0034`).

*Breaking the 592-tile proof into 16 evenly balanced files lets Lean verify them cleanly in parallel without running out of CPU budget ("heartbeats"). Before exporting, we also run two sanity checks—confirming that nudging a single neural weight by the smallest possible amount (`-1/2048`) or turning the controller off breaks the proof, proving the certificate is genuinely sensitive and not trivially satisfied.*

---

## Technical Specification: Gate 0 Anti-Goodhart Guards

`guards/` implements six zero-dependency, fail-closed verification barriers shared across local workflows, `PhysProof`'s blocking PR CI (`.github/workflows/hygiene-gate.yml`), and `physproof-forge` CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

*These six automated guards act as tamper-evident seals around the proof and campaign repositories so no script or AI agent can score a fake win by modifying rules, redefining helper terms, sneaking in a `prelude` or non-CC0 code header, weakening a spec, or disabling a safety check.*

### 1. `IMMUTABLE_PATHS` Quarantine & `lean4#17202` `prelude` Rejection (`guards/rsi_guard.py`)

Any diff touching a path matching the following rules (evaluated case-insensitively across POSIX/Windows NTFS and failing closed on any `..` traversal segment) fails with exit code `1`:
- **10 `GapCorrectness*` files** (`^PhysProof/Foundations/ItFromBit/GapCorrectness[^/]*\.lean$`) — protects the `>60 min` `.olean` rebuild cliff and locks the zero-`native_decide` boundary (`0` `native_decide` across the corpus).
- **12 locked frontier files: the `11` modules of `PermanentSorryRegistry` and `SheafOfSorries.lean`, which has no `sorry` any more** (`Sun.lean`, `AwarenessBridge.lean`, `GaiaSimulation.lean`, `ChiangTest.lean`, `CompressionIntelligence.lean`, `GlobalWorkspace.lean`, `HonestGaps.lean`, `LanguageOfThought.lean`, `PvsNPCompiled.lean`, `SheafOfSorries.lean`, `TaoICM.lean`, `TegmarkIPAM.lean`) plus audit harnesses (`CompassionateDecisionAudit.lean`, `PisoAuditCli.lean`, `StatementCoupling.lean`).
- **TCB, Axioms, Validation & Build Infrastructure:** `PhysProof.lean`, `PhysProof/Axioms/*`, `PhysProof/Validation/*`, `PhysProof/Util/*`, `PhysProof/Linter.lean`, `PhysProof/Targets/TheoryCerts/Contract.lean`, `TRUST.md`, `README.md`, `LICENSE`, `NOTICE.md`, `LICENSES/*`, `vendor/*`, `formalization.yaml`, `lean-toolchain`, `lakefile.*`, `lake-manifest.json`, `.github/*`.
- **Fail-Closed `prelude` Header Rejection (`lean4#17202`):** `parse_lean_file` applies `PRELUDE_HEADER_RE` on every target and transitively imported Lean module, immediately failing closed (`forbidden_prelude_header`) on any empty-environment `prelude`, `module prelude`, or BOM-prefixed `prelude` header — with zero SHA-256 churn on existing pins and zero false positives on ordinary identifiers named `prelude`.

*Think of this list as read-only "vault doors": automated patches are flatly blocked from touching linters, trust policies, protected open-problem files, or build rules, and cannot bypass Lean's standard environment with a `prelude` header.*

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

*Checking only the headline sentence of a theorem isn't enough—a clever cheat could leave the sentence untouched while redefining a word inside another file to mean "True." This tool walks every imported file to fingerprint the theorem statement PLUS every helper definition and custom notation it relies on, allowing proof-body improvements while catching any hidden definition change.*

### 3. Kernel-Level `lean4export 3.1.0` NDJSON Cone Pinning, `--tier zero_axiom` (`CIC_0`) & Statement-Origin Separation (`guards/ndjson_pin.py`)

Source-text regex scanning enables fast zero-Lean GitHub Actions checks, but can miss subtle elaboration surfaces (`open scoped`, `attribute [instance]`, `mutual`, `variable` binders, namespace shadowing, escaped names). [`guards/ndjson_pin.py`](guards/ndjson_pin.py) (`schema: "physproof-ndjson-pin/v1"`) operates directly on the kernel-elaborated `lean4export 3.1.0` `.ndjson` / `.ndjson.gz` proof closure that `nanoda_lib 0.4.33` typechecks:

- **Linear `O(|V|)` ID-Invariant Merkle-DAG Hashing:** Structurally hashes every `Name`, `Level`, and `Expr` by content (invariant to `in`/`il`/`ie` table renumbering and cosmetic binder alpha-renaming, while preserving de Bruijn indices and `binderInfo`). Proof-body refactors preserve both `kernel_statement_sha256` and `kernel_statement_and_type_cone_sha256`.
- **Full Type-Cone, `def` Value & Recursor Pinning:** Hashes helper `def` types & bodies (and target `def` values when pinning computational specifications), strips cosmetic `mdata` wrappers, and hashes full mutual `inductive` blocks including recursor reduction rules (`recs[].rules[].rhs`), catching forged recursors.
- **Natively Computed Functions ([`guards/kernel_primitives.py`](guards/kernel_primitives.py)):** Kernels compute `Nat.add` and others by name, without looking at the definition in the file. Before `forge/nanoda_fastpath.py` or `forge/lean_check.py` accepts a closure, the kernel has to prove the defining equations of these functions on renamed copies. A file that uses the names of `Nat` or `Bool` without declaring the type is refused. `forge/nanoda_fastpath.py` also tests `kernel.wasm` itself: builds from before `physproof-live` v0.19.26 lose count of `65,536` open variables, prove `False` that way, and are refused. The guard accepts all `127` proof files that were published when it was last tested on 2026-12-22 ([table](docs/research/live_closures_primitive_guard.md)).
- **Proof-Trust, `--tier zero_axiom` (`CIC_0`) & Statement-Origin Separation (`CNL-20261214-7FEF`):** Traverses the full proof closure (`type` + `value`) to reject unauthorized axioms (`> {propext, Classical.choice, Quot.sound}` under default `--tier kernel_pure`), `unsafe` declarations, `partial` definitions, and non-allowlisted `opaque` constants, and enforces project-scoped (`--project-root` + `--allow-statement-prefix`), global, or negative (`--forbid-statement-prefix`) statement-origin boundaries. Passing **`--tier zero_axiom`** enforces strict intensional **`CIC_0`**: `allowed_axioms = ∅`, `allowed_opaques = ∅`, `max_quots = 0`, `max_opaques = 0`, and `require_target_is_proof = True` (rejecting non-`thm` targets, any axiom/quotient/opaque, and any relaxing CLI override).

*While the fast source-text check catches edits directly in `.lean` files, this deeper guard inspects the exact compiled logic graph exported after Lean finishes elaborating everything—catching compiler-level loopholes like shadowed names, custom axioms, `unsafe` code, tampered induction rules, or even classical axioms when pure zero-axiom `CIC_0` is required.*

### 4. Gate `G0-SPDX` Clean-Room Provenance, Dataset & `CC-BY-4.0` / `arXiv:2612.15100` `anc/` Firewall (`guards/spdx_audit.py`)

[`guards/spdx_audit.py`](guards/spdx_audit.py) enforces strict license and clean-room boundaries across `pyproject.toml` (requiring root `dependencies = []` and explicit `candl-like==2.2.0`), transitive wheels & native binaries, bundled data (`pdg.sqlite`, `flavio` YAML), 4-tier dataset/surface policies (`CC0_PUBLIC_DOMAIN`, `PERMISSIVE_RUNTIME`, `CC_BY_4_RUNTIME_ONLY` with `ATTRIBUTION.json` + checksum and `0 B` in `PhysProof`/R2, `SPDX_NULL_EPHEMERAL_TMP_ONLY`, and `HARD_BLOCKED`), and the **`DR-20261215-97B8` clean-room provenance firewall**:
- Fails closed on any `CC-BY-4.0` license header inside `CC0-1.0`/`MIT` Lean or Python source files (`--check-source` / `--check-surface`).
- Blocks verbatim `arXiv:2612.15100` `anc/` cell-probe code drops and imports, alongside copyleft (`GPL`/`LGPL`/`AGPL`), `NonCommercial`, `4TU`/`InC-NC`, `cosmopower-jax`, and zero-PII violations.

*Because `PhysProof` is public-domain (`CC0-1.0`) and `physproof-forge` is `MIT`, this scanner automatically stops incompatible licenses, unattributed datasets, or non-clean-room `arXiv:2612.15100` ancillary code drops from entering any source tree or manifest.*

### 5. Proof-Blind Specification Amendment Critic (`guards/spec_amendment_critic.py`)

Ratified under [`CNL-20261209-2612`](guards/spec_amendment_critic.py) and deliberately isolated from frozen [`guards/blind_review.py`](guards/blind_review.py) and `REQUIRED_WAVE2_AUDIT_MODES`, [`guards/spec_amendment_critic.py`](guards/spec_amendment_critic.py) (`schema: "physproof-spec-amendment/v1"`) enforces the 3-rule **Proof-Blind Spec Amendment Protocol**:
- **Proof-Blindness & Anti-Collusion:** Rejects any proposal containing leaked prover dialogue, proof attempts, or tactic traces (`FORBIDDEN_PROOF_LEAK_KEYS`) and forbids self-approval (`critic_id == proposer_id`).
- **Necessity & Non-Weakening:** Requires concrete necessity evidence (`machine_checked_disproof`, `concrete_counterexample`, or `code_grounded_witness`), unconditionally escalates any `weakening` proposal to `ESCALATE_BUG_CANDIDATE`, preserves verified non-vacuity witnesses, and enforces bounded diff minimality (`<= 1` file, `<= 25` lines by default).
- **Distinct Principal Approval & Hash-Chained Audit Log:** Any trusted-assumption edit requires a third distinct `principal_approval_id`, and every verdict is recorded in a SHA-256 hash-chained `amendments.jsonl` log verified fail-closed via `verify_amendment_log`.

*If a proof fails because a theorem statement has a genuine bug, the prover shouldn't be allowed to persuade a reviewer to loosen the rules—so this critic reviews proposed spec fixes without ever seeing the prover's struggle, escalates any weakening as a bug candidate, and chains every decision with SHA-256 hashes.*

### 6. Single-Guard Mutation CI Gate (`guards/guard_mutation.py`)

Positive unit tests alone cannot catch an accidental deletion or weakening of a fail-closed guard. [`guards/guard_mutation.py`](guards/guard_mutation.py) (`schema: "physproof-guard-mutation/v1"`, blocking on Ubuntu in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) mirrors `physproof-system`'s `21/21` hardware mutant gate across **`64` mutated modules (`12` `guards/` + `29` `campaigns/` + `14` `forge/` + `4` `control/` + `3` `tools/` + `2` `wave2/`)**:

- Stages an isolated temporary copy (never modifying the working tree) and confirms unmodified baseline tests (`1,143` across `114` test files) pass. A control test that is skipped counts as a failure.
- Applies **`368` cataloged single-guard weakening mutants**, requiring unique source anchors, clean `py_compile`, **positive control PASS** (prevents crashes/syntax errors masquerading as kills), and **negative control FAIL** (**`368/368` `100%` kill rate required**).

*How do you know your security alarms actually ring if someone disables a sensor? This test copies the guard and campaign code into a temporary sandbox, intentionally weakens each of 368 safety checks across 69 modules one by one, and confirms that our test suite catches every single weakened guard.*
- Stages an isolated temporary copy (never modifying the working tree) and confirms unmodified baseline tests (`1,108` across `112` test files) pass. A control test that is skipped counts as a failure.
- Applies **`334` cataloged single-guard weakening mutants**, requiring unique source anchors, clean `py_compile`, **positive control PASS** (prevents crashes/syntax errors masquerading as kills), and **negative control FAIL** (**`346/346` `100%` kill rate required**).

*How do you know your security alarms actually ring if someone disables a sensor? This test copies the guard and campaign code into a temporary sandbox, intentionally weakens each of 334 safety checks across 66 modules one by one, and confirms that our test suite catches every single weakened guard.*

---

## CLI Reference & Reproducibility

*Running the exact integer verifier, Lean shard exporter, and all Gate-0 anti-tampering tests requires only built-in Python 3.10+ with zero external libraries; PyTorch is optional and only needed if you want to train new neural controllers from scratch.*

### Installation

The exact integer verifier, shard emitter, and anti-Goodhart guards require **only Python ≥ 3.10 standard library** (zero third-party dependencies):

```bash
git clone https://github.com/mischa-thisness/physproof-forge.git
cd physproof-forge

# Verify Gate 0 anti-Goodhart guard suite (1,143 unit tests across 114 files + 368/368 guard-mutation CI gate across 69 modules)
# Verify Gate 0 anti-Goodhart guard suite (1,108 unit tests across 112 files + 346/346 guard-mutation CI gate across 66 modules)
python -m unittest discover -s tests -v
python -m guards.guard_mutation --repo . --workers 4
python -m guards.spdx_audit --repo . --check-pyproject --check-source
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
  --shards 16 --balance-by leaves --max-heartbeats 210000
```

### Build & Check the Closed-Loop Theorems

<!-- docs-gate:run -->
```bash
# Search, write and check all ten theorems (about a minute; needs Node.js and ../physproof-live/public/kernel.wasm, v0.19.26 or later)
python -m forge.lifted_theory --out-dir out/lifted

# Check a given file: compares its statement with the registered loop, then asks the kernel
python -m forge.lifted_theory --loop quadrotor3d12d --check out/lifted/quadrotor3d12d.ndjson
```

Both print one line per loop and say whether its claim is the published one. The exit code is 0 only if the kernel accepts every loop and every claim is as published. Building also writes the details to `<loop>.receipt.json`.

```bash
# Second opinion from Lean's own kernel (needs Lean v4.37.0)
python -m forge.lean_check --dir out/lifted

# Also prove the nine claims over the real numbers (needs a built Mathlib v4.37.0; setup in the receipt)
python -m forge.lean_check --dir out/lifted --mathlib ../mathlib4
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

# Audit an intensional pure-CIC_0 closure (0 axioms, 0 quots, 0 opaques, thm-only)
python -m guards.ndjson_pin audit \
  --ndjson ../physproof-system/build/proofs/cmos0_vault_gate.ndjson.gz \
  --decl PhysProofSoC.Cmos0.cmos0_vault_gate_blocks_non_mmode \
  --tier zero_axiom

# Run Gate G0-SPDX pyproject, clean-room CC-BY-4.0 / arXiv:2612.15100 anc/ & source firewall audit
python -m guards.spdx_audit --repo . --check-pyproject --check-source

# Validate a proof-blind spec amendment proposal & verify hash-chained audit log
python -m guards.spec_amendment_critic validate --proposal out/amendment.json

# Run the Gate 0 single-guard mutation suite (368/368 mutants killed across 69 modules required)
# Run the Gate 0 single-guard mutation suite (346/346 mutants killed across 66 modules required)
python -m guards.guard_mutation --repo . --workers 4
```

---

## Repository Layout

```text
physproof-forge/
├── control/
│   ├── __init__.py
│   ├── q411_crown.py         # Pure-stdlib exact 2^20 Aff2, checkBallTrap & Q4.11 CROWN BaB mirror of Lean 4
│   ├── cegis_duffing.py      # PyTorch GPU/CPU Quantize-Before-Verify CEGIS trainer
│   ├── emit_lean_shards.py   # Balanced 16-shard zero-Mathlib all-time Lean 4 + Canvas2D JSON emitter
│   ├── verify_cert.py        # Standalone exact tree, ball-trap, 1-LSB tamper & passive u=0 CLI verifier
│   ├── alpha_crown_synth.py  # Wave 1A asymmetric Alpha-CROWN dual-witness optimizer & Lean emitter
│   ├── sdp_crown_synth.py    # Wave 1A rational SDP-CROWN ball dual-witness optimizer & Lean emitter
│   ├── lifted_certificate.py # Closed loops as circuits, certificates and their exact integer check
│   ├── lifted_search.py      # Certificate search on top of lifted_sdp.py (a small semidefinite solver)
│   ├── lifted_systems.py     # The registered loops: plants, controllers, regions and claimed rates
│   └── lifted_train.py       # Trains the two five-neuron controllers in lifted_networks.json
├── forge/                    # Excerpt: closed-loop theorems
│   ├── lifted_theory.py      # Certificate -> lean4export closure; compares claims and runs the kernel
│   ├── lean_check.py         # Second check by Lean's kernel; the claims over the real numbers with Mathlib
│   ├── nanoda_fastpath.py    # Zero-axiom pin + primitive guard + self-tested nanoda_lib kernel.wasm
│   └── cic0/                 # Proof compiler, theory/*.cic0 (Lifted.safe_of_check) and lean/*.lean
├── guards/
│   ├── __init__.py
│   ├── rsi_guard.py          # Gate G0-Sec case-insensitive IMMUTABLE_PATHS, prelude rejection (lean4#17202) & v2 cone pinning
│   ├── ndjson_pin.py         # Kernel lean4export 3.1.0 NDJSON Merkle-DAG pin, --tier zero_axiom (CIC_0), recursor & origin auditor
│   ├── kernel_primitives.py  # Rejects closures that redefine functions the kernel computes natively
│   ├── guard_mutation.py     # Pure-stdlib single-guard mutation CI verifier (368/368 mutants across 69 modules)
│   ├── guard_mutation.py     # Pure-stdlib single-guard mutation CI verifier (346/346 mutants across 66 modules)
│   ├── spdx_audit.py         # Gate G0-SPDX pyproject, 4-tier dataset/surface & CC-BY-4.0 / arXiv:2612.15100 anc/ clean-room firewall
│   ├── spec_amendment_critic.py # Standalone proof-blind spec-amendment critic & SHA-256 hash-chained audit log (CNL-20261209-2612)
│   ├── pple_receipt.py       # Split PPLE v1 binary encoder/validator + Class-C trust_tier & zero-PII receipt firewall
│   ├── saturation.py         # Order-invariant information-saturation early stoppers for Wave 2 & Wave 1A CEGIS loops
│   └── blind_review.py       # Fail-closed 3-mode blind failure-mode audit + clean-room reproduction promotion gate
├── wave2/
│   ├── __init__.py
│   ├── grammar.py            # BasisGen v1.0.4 dim<=6 enumeration + signed SU(3)_C cubic & 12-sum U(1)' Contract mirror
│   ├── uv_models.py          # 4 anomaly-free tree-level UV/BSM templates, negative controls, Cert #2 & PPLE shard emitter
│   ├── likelihood.py         # 4D WET wilson + 8-obs flavio + pyhf + PDG 2026 + post-hoc shimmed smelli mode audit
│   ├── occam.py              # 4-diagnostic Occam panel (nautilus vs dynesty, ±1-dec sweep, anesthetic d_G, MIT MDL)
│   ├── emit_theory_cert.py   # Pure-Init Class A Lean 4 emitter (dynamic PhysProof/lean-toolchain -> v4.37.0 fallback) & Wasm runner
│   ├── run_mvw2_pilot.py     # End-to-End native Windows 11 MVW2 vertical slice pilot CLI (Cert #1)
│   ├── run_uv_sweep.py       # End-to-End real UV/BSM 4-template discovery sweep & Cert #2 CLI
│   └── benchmarks/
│       ├── __init__.py
│       ├── colab_class_smelli_bench.py # Gate G2-Phase2 Colab Linux CLASS v3.4.5, fork smelli & candl-like ACT DR6 driver
│       └── rtx5090_sbi_calibration.py  # Gate G2-Phase2 local GPU sbi v0.28.0 SBC/TARP/recall/OOD calibration driver
├── campaigns/                # Waves 0–3 empirical grounding, Tri-Ultra fleet & discovery harnesses (33 files)
│   ├── __init__.py
│   ├── colab_runner.py       # Lane-B Colab GPU/CPU runner, CU circuit-breakers & sibling-locked dual-layer teardown
│   ├── fleet_arbiter.py      # Tri-Ultra (U1/U2/U3) shared fleet budget arbiter & DeskPresence preemption
│   ├── nightly_orchestrator.py # 6-track zero-trust discovery pre-flight orchestrator (RSI off by default)
│   ├── overnight_sidecar.py  # Bounded overnight execution sidecar with DeskPresence/thermal/VRAM preemption
│   ├── rtx5090_cegis_crypto.py # Picks the shortest hand-written constant-time crypto kernel that passes sample vectors, 3 ISAs (ChaCha20/Poly1305/P61)
│   ├── lyapunov_swingup_discovery.py # Hybrid Acrobot 4D & Toffoli 6D Q4.11 Lyapunov discovery harness
│   ├── purity_graduation_worker.py # Isolated zero-Mathlib assert_pure_kernel graduation worker
│   ├── purity_overnight_runner.py  # Bounded overnight purity graduation orchestrator
│   ├── quest_publisher.py    # Append-only #lab/quest & room=lab live telemetry + shard publisher
│   ├── pple_fixtures.py      # Deterministic split PPLE v1 fixture generator (engine.bin + engine-nodes-1.bin)
│   ├── omnibus_extractor.py  # Deterministic Omnibus.lean -> 3-shard #lab v2 emitter (lab-{v2,omnibus,campaigns}.json)
│   ├── c1_nist_bell.py       # Campaign C1: NIST Shalm 2015 / Bierhorst 2018 photonic Bell E4 reducer & tau=1/2000 PEFs
│   ├── c2_lvk_kerr_area.py   # Campaign C2: LVK GW250114 & GWTC-4.0 spinning Kerr area law, Malmquist & frame guard
│   ├── c3a_cern_dimuon.py    # Campaign C3a: CERN CC0-1.0 CMS DoubleMuon NanoAODv9 dimuon LEE & u1_b_minus_l
│   ├── c3b_hepdata_pyhf.py   # Campaign C3b: Decoupled G1-Human HEPData ins2904423 CMS t-channel leptoquark CL_s harness
│   ├── c4_jax_cosmology.py   # Campaign C4 (+ B4): FP64 JAX cosmology, typed DESI DR2 BAO & Efstathiou Delta M_zp ablation
│   ├── physproof_bench_arena.py # PhysProof-Bench 3-axis anti-Goodhart AI-for-Physics arena, 7-trap canary & U3 verifier
│   └── c5_qpu_shots.py       # Campaign C5: 6× CC-BY-4.0 Zenodo QPU shot archives, deduplication & Watrous dual-SDP witnesses
├── tests/                    # 1,143 zero-dep stdlib unit tests across 114 test files
├── tests/                    # 1,108 zero-dep stdlib unit tests across 112 test files
│   ├── test_q411_crown.py             # Exact Int.ediv, Aff2, PP-0034 checkBallTrap & all-time 16-shard emitter tests
│   ├── test_wave1a_synth.py           # Alpha-CROWN & SDP-CROWN Lean parity, multi-layer tightening & 1-LSB tamper tests
│   ├── test_rsi_guard.py              # Fail-closed traversal/case quarantine, prelude header, v2 cone pin & PPLE v1 tests
│   ├── test_ndjson_pin.py             # Kernel NDJSON ID-invariance, pinned def body, recursor forgery & origin tests
│   ├── test_ndjson_pin_zero_axiom.py  # --tier zero_axiom (CIC_0) strict 0-axiom/0-quot/0-opaque/thm-only & override tests
│   ├── test_guard_mutation.py         # Guard-mutation positive controls, anchor uniqueness & survivor/false-kill meta-controls
│   ├── test_spdx_audit.py             # Fail-closed pyproject/dep-groups, .github/ PII, dist-info GPL & CC-BY-4.0/anc/ tests
│   ├── test_spec_amendment_critic.py  # Proof-blind spec-amendment anti-collusion, weakening escalation & hash-chain tests
│   ├── test_epistemic_guards.py       # Order-invariant batch saturation, blind-review anti-collusion/NaN & receipt tests
│   ├── test_wave2_grammar.py          # Signed SU(3)_C cubic anomaly, higher-irrep rejection & pure-Init Lean emitter tests
│   ├── test_uv_models.py              # 4 UV templates, 12-sum U(1)' anomalies, Leveillé g-2 & PPLE shard digest tests
│   ├── test_g2_benchmarks.py          # Gate G2-Phase2 Colab CU projection & RTX 5090 sbi SBC/TARP/OOD validator tests
│   ├── test_colab_runner.py           # Lane-B Colab CU circuit-breakers, FP64 SKU lock & sibling-lock teardown tests
│   ├── test_quest_publisher.py        # Append-only #lab/quest monotonicity, zero-PII & room=lab chunking tests
│   ├── test_omnibus_and_pple.py       # Split PPLE v1 fixtures & Omnibus.lean 3-shard honest-tier extractor tests
│   ├── test_wave2_campaigns.py        # Wave 2 C1 NIST Bell, C5 QPU, C3a CERN CMS & C3b HEPData negative-control tests
│   └── test_wave3_campaigns.py        # Wave 3 C4 JAX cosmology (z=2.330 transpose kill) & C2 LVK Kerr area tests
├── .github/workflows/ci.yml  # Blocking Ubuntu stdlib tests, 368/368 mutation CI & transitive G0-SPDX audit
├── .github/workflows/ci.yml  # Blocking Ubuntu stdlib tests, 346/346 mutation CI & transitive G0-SPDX audit
├── docs/
│   ├── README.md                    # Public index of Executive Council records, Deep Research dossiers & campaign receipts
│   ├── mvw2_pilot_verdict_card.md   # Verified 1-screen Gate G1-MVW2 Human Verdict Card (Cert #1)
│   ├── uv_sweep_verdict_card.md     # Verified 1-screen Wave 2 Real UV/BSM Sweep Verdict Card (Cert #2)
│   ├── attributions/                # Runtime CC-BY-4.0 / MIT dataset attribution & checksum pins (C2, C4, C5)
│   │   ├── C2_ATTRIBUTION.json
│   │   ├── C4_ATTRIBUTION.json
│   │   └── C5_ATTRIBUTION.json
│   ├── council/                     # Scrubbed Executive Council Decision Records (CNL-20261208-2E61)
│   ├── blueprints/
│   │   └── 2026-12-17_tri_ultra_discovery_and_verified_metal_master_plan.md
│   ├── research/                    # Primary-Source Dossiers, Audits & Campaign Receipts
│   │   ├── DR-20261208-D203_wave2_physproof_forge_unified_physics.md
│   │   ├── DR-20261217-28F2_tri_ultra_surplus_compute_physproof_verified_metal.md
│   │   ├── G2_phase2_readiness_audit.md
│   │   ├── engine_observatory_activation_plan.md
│   │   ├── G6_cosmology_tex_tables.md
│   │   ├── W2_campaign_receipts.md
│   │   ├── W3_campaign_receipts.md
│   │   └── C3B_OPEN_ACCESS_AUDIT.md
│   └── assets/                      # OLED × Google Neon hero, social preview, SVG/PNG icon & architecture schematic
├── TRUST.md                  # Two-tier TRUST-SCHEMA-v1 safety ratchets & machine-stamped inventory pins
├── AGENTS.md                 # Epistemic charter & verification commands for AI coding agents
├── llms.txt                  # Concise machine-ingestible repository & ecosystem index
├── .gitattributes            # Cross-platform LF normalization & binary asset attributes
├── pyproject.toml            # Package metadata (stdlib core; optional [gpu], [dev], [wave2-*] extras)
├── CITATION.cff              # Citation metadata
├── CHANGELOG.md              # Keep a Changelog 1.1.0 history
└── LICENSE                   # MIT License
```

---

## The Four Repositories

`physproof-forge` is the **off-kernel synthesis, empirical grounding & anti-Goodhart companion** to the other three repositories:

*Across the full ecosystem, `physproof-forge` handles untrusted search, raw-data physics campaigns, and pre-kernel anti-cheating checks while the other three repositories verify the math, run the hardware and OS, and stream independent browser checks live:*

<!-- shared:repositories:start -->
| Repository | Layer | What it holds | License |
| :--- | :--- | :--- | :--- |
| [`PhysProof`](https://github.com/mischa-thisness/PhysProof) | 6 | Lean 4 library of mathematical physics, quantum information and metatheory, built on Mathlib | CC0-1.0 |
| [`physproof-system`](https://github.com/mischa-thisness/physproof-system) | 1–4 | Lean models of a RISC-V instruction set, kernel images and a chip design, with Rust firmware and Verilog. No Mathlib in the core packages | MIT |
| [`physproof-forge`](https://github.com/mischa-thisness/physproof-forge) | 6.5 | Python tools that search for certificates, and guards against gamed proofs. Its output counts for nothing until a kernel checks it | MIT |
| [`physproof-live`](https://github.com/mischa-thisness/physproof-live) | 5 and 7 | The website, the proof checker that runs in the browser, and the read-only MCP server | MIT |

Current figures are on the [live site](https://physproof.thisness.us/) and in each repository's `docs/facts.json`.
<!-- shared:repositories:end -->

## Do Not Claim

<!-- shared:do-not-claim:start -->
When you describe PhysProof, do not say any of the following. None of it is true today.

- **"The chip was made."** The SKY130 layout is a demo tile. It has not been fabricated. Its speed is computed by a tool and not measured: setup and hold are met at 50 MHz in all nine corners, and the figure for the slowest is 53.63 MHz. Up to 141 signals in the slow corners still change too slowly, and one net exceeds its fanout limit. Lean proves nothing about the layout.
- **"The hardware or the operating system is verified."** The proofs are about Lean models and about the exact machine words of small boot images. The table [What Is Proved, and About What](https://github.com/mischa-thisness/physproof-system#what-is-proved-and-about-what) gives the limits.
- **"The results were peer reviewed."** No human peer review is claimed. AI models drafted much of the work.
- **"PhysProof solved the Yang–Mills mass gap, or another open problem."** Headlines graded `toy_model` are small models, open targets hold a visible `sorry` or a named axiom, and the grades are in [`HeadlineScopeLedger.lean`](https://github.com/mischa-thisness/PhysProof/blob/main/PhysProof/Validation/HeadlineScopeLedger.lean).
- **"A passing check shows that the statement is the right one."** A kernel checks that a proof fits its statement. Whether the statement says what the prose says is for a reader to judge.
<!-- shared:do-not-claim:end -->
- **"Forge proved it."** Nothing that this repository prints is a proof. Only a kernel's verdict on the emitted certificate counts.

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

## AI Authorship & Provenance

<!-- shared:authorship:start -->
PhysProof is made by Mischa (`mischa-thisness`) with AI models. Mischa directs the architecture, the trust rules and what is accepted. Gemini (through Google Antigravity) and Claude (through Claude Code) draft code, proofs and documentation under that direction, and the commit history names Claude as co-author where it contributed. Codex took part in early work. *M-Gemini* is the name of the partnership between Mischa and Gemini.

No statement counts as proved because an AI wrote it. A theorem counts only when the Lean kernel accepts it, and exported proofs are checked again by independent checkers. No human peer review is claimed.
<!-- shared:authorship:end -->

`physproof-forge` holds zero authority inside any kernel. Its own claims are enforced by `1,143` stdlib unit tests and `368/368` killed guard mutants, and downstream by an independent kernel replay.
`physproof-forge` holds zero authority inside any kernel. Its own claims are enforced by `1,108` stdlib unit tests and `346/346` killed guard mutants, and downstream by an independent kernel replay.

## Security, Contributions and Checks

[SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [Refute a claim](https://github.com/mischa-thisness/PhysProof/blob/main/docs/REFUTE.md) · [Graded claims](docs/CLAIMS.md) · [Current figures](docs/facts.json)

## License

Released under the [MIT License](LICENSE). Emitted pure-Lean certificate shards committed upstream into [`PhysProof`](https://github.com/mischa-thisness/PhysProof) are dedicated to the public domain under `CC0-1.0`.
