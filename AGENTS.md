# PhysProof Forge — Agent Charter (`mischa-thisness/physproof-forge`)

Layer 6.5 zero-trust off-kernel synthesis, exact `Q4.11` CROWN BaB certificate replay, Waves 0–3 empirical grounding campaigns, and Gate-0 anti-Goodhart guard workbench for [`PhysProof`](https://github.com/mischa-thisness/PhysProof) (`Lean v4.37.0`) and [`physproof-system`](https://github.com/mischa-thisness/physproof-system) (`Lean v4.37.0`), made by Mischa with Gemini and Claude (AI stays strictly outside every formal kernel TCB).

- **Public Repo (`MIT`):** `https://github.com/mischa-thisness/physproof-forge` · **Trust Contract:** [`TRUST.md`](TRUST.md) · **Machine Index:** [`llms.txt`](llms.txt) · **Live Observatory:** `https://physproof.thisness.us/`
- **Toolchain Resolution:** Both `PhysProof` and `physproof-system` run on `leanprover/lean4:v4.37.0`, and `physproof-forge` (`wave2/emit_theory_cert.py`) dynamically resolves `PhysProof/lean-toolchain` with a `leanprover/lean4:v4.37.0` fallback. Never hardcode stale `Lean v4.36.0` pins.

## 1. Non-Negotiable Architectural & Epistemic Invariants
- **Strictly Zero Kernel Authority (`kernel_authority == 0`):** `physproof-forge` never mints a verified proof. Every emitted controller, certificate tree, UV/BSM witness, empirical reduction, or patch is untrusted until independently checked by the target Lean `v4.37.0` kernel, `PhysProof`'s `9` root linters, and Rust `nanoda_lib 0.4.33` Wasm.
- **Zero-Dependency Stdlib Core (`pyproject.toml`):** Root `[project].dependencies` MUST remain `[]` (Python `>= 3.10` standard library only across `guards/`, core `control/`, `campaigns/`, and `tests/`). Heavy solvers belong strictly inside optional extras (`[gpu]`, `[dev]`, `[wave2-mvw2]`, `[wave2-smelli-audit]`). Never introduce banned copyleft/collision packages (`candl`, `autoeft`, `camb`, `cobaya`, `ultranest`, `cosmopower*`, `nocompiler`, `SpecFloat.lean`, etc.).
- **Gate-0 Guard Integrity & Frozen Surfaces:**
  - Never weaken `guards/rsi_guard.py` (`IMMUTABLE_PATHS`, `..`-traversal checks, `lean4#17202` `PRELUDE_HEADER_RE`, or `v2` transitive cone pinning), `guards/ndjson_pin.py` (`--tier zero_axiom` `CIC_0` 0-axiom/0-quot/0-opaque/`thm`-only enforcement, computational `def` body & recursor-rule hashing), or `guards/spdx_audit.py` (4-tier dataset/surface firewall & `DR-20261215-97B8` `CC-BY-4.0` / `arXiv:2612.15100` `anc/` clean-room provenance checks).
  - Keep `guards/blind_review.py` and `REQUIRED_WAVE2_AUDIT_MODES` frozen; keep spec-amendment review isolated in standalone `guards/spec_amendment_critic.py` (`CNL-20261209-2612`).
  - Never relax Tier-A safety ratchets in `TRUST.md` (`<!-- BEGIN TRUST-RATCHETS --> ... <!-- END TRUST-RATCHETS -->`).
- **Class A vs. Class C Quarantine & Autonomous RSI Off by Default:** Never present unverified Class-C numerical/empirical diagnostics as Class-A kernel-proved theorems (`guards/pple_receipt.py` mandates `first_unjustified_step` and `saturation_state`). Keep autonomous `rsi/auto/*` synthesis loops disabled by default (`autonomous_rsi_default_enabled == false`).
<!-- shared:model-policy:start -->
- **Constitutional Model Policy (`M#11633`, amended by `M#11687`/`M#11692` & 2026-12-22 Carbon Research / Neon-XHigh Amendment):** **Claude** works here directly, on equal footing with `Gemini Neon`: it may implement, audit, commit, and push to `origin` and `zima` without a Neon hand-off, under the same invariants, blind-audit rules, and verification gate as everyone else. For Gemini runs:
  1. **Swarms, coding, proving and audits (`run_scope="standard"`)** MUST run on **`Gemini Neon`**, defaulting to **`Gemini Neon (XHigh)`** (`High`, `Medium`, `Low`, `Orchestrator (Neon)` also allowed).
  2. **Research, `/deep-research` and reconnaissance (`run_scope="research"`)** may use **`Gemini Carbon`** (`High` default, `Medium`, `Low`, `Orchestrator (Carbon)`), strictly for research, exploration and planning.
  3. **Broad all-module corpus sweeps (`run_scope="corpus_module_swarm"`, `target_module_count >= 50`)** may use **`Gemini Helium`** (`High`/`XHigh`), and nothing else may.
  - **`Argon`**, **`Flash`** (`flash`, `flash_lite`) and **`Hydrogen`** are banned in every scope (`0` exceptions).
<!-- shared:model-policy:end -->
<!-- shared:cloud-compute:start -->
- **Cloud-Allowance-First Compute Directive (2027-01-01; Antigravity & Claude):** Always exhaust the full included/prepaid cloud compute allowance across the maintainer's private compute pools (`U1`, `U2`, `U3`) before using local workstation CPU or GPU compute for Lean builds, proof sweeps, GPU/ML/numerical campaigns, solvers, simulations, or other heavy compute:
  1. **Colab first (`U1`/`U2`/`U3`):** Route CPU High-RAM, GPU (`T4`/`L4`/`G4`/`A100`/`H100`), and TPU workloads to the included Google Colab compute-unit allowance first, prioritizing soonest-expiring units (per the maintainer's private `bitflux` budget ledger).
  2. **Prepaid GCP credits second:** When Colab capacity is unsuitable or full, use Spot GCE VMs covered strictly by existing prepaid/monthly GCP credits while keeping a safe zero-overdraft reserve.
  3. **Local fallback only:** Fall back to local workstation compute only after available included cloud allowance is exhausted (or at its zero-overdraft reserve), all cloud slots are full/unavailable/halted (`HALTED`), or for trivial/inherently local tasks (git operations, small edits, quick local unit/hygiene checks, or local UI/browser checks).
  - **Hard stop unchanged:** Never incur paid out-of-pocket spend, overdraft, extra unit purchases, or billable APIs beyond included credits without Mischa's explicit approval; verify VM teardown and zero leftover sessions after every run.
<!-- shared:cloud-compute:end -->
- **Standing Permission to Publish (Mischa, 27 December 2026; for Claude and Gemini, in `PhysProof`, `physproof-live`, `physproof-system` and `physproof-forge`):**
  - **Allowed without asking, once all other checks pass:** committing, pushing to `main`, merging pull requests, closing and reopening a pull request, deploying `physproof.thisness.us`, and setting the `tcb-override` label, with a comment that names the commit and the protected files. Tell Mischa afterwards what went live.
  - **Still ask Mischa first:** before setting the label if a check, a limit or a list of accepted warnings gets looser; before spending money; before anything that can't be undone; and before changing what PhysProof claims or aims for.
  - **Not covered:** changing or skipping the checks themselves.
  - **Before every push to `main`:** look for the other agent's new work on the `main` branches and on the coordination board, keep to the landing order there, and never overwrite that work.
- **Here (`guards/model_policy.py`):** the `standard` scope covers every `physproof-forge` orchestration, `ForgeSIM` proposer or selector, prover swarm, CEGIS or CROWN synthesis, and blind review. The guard rejects `Gemini Carbon` in `standard` and `corpus_module_swarm`, unverified `"inherit"` defaults, and active `7B` open-weights provers (`SUB_NEON_OPEN_WEIGHTS_DISABLED = True`) in every scope.
- **Documents:** `python ../physproof-live/scripts/docs_gate.py check` compares figures with `docs/facts.json`, strong hardware words with `docs/CLAIMS.md`, and shared texts with `physproof-live/docs/shared/`. After a change, run it with `write` first.
- **Lane-B Colab & Campaign Discipline (`campaigns/`):** Enforce CU circuit-breakers (`<= 15.0 CU/run`, `<= 25.0 CU/day`, `>= 3,500.00 CU` treasury floor), FP64 `JAX_ENABLE_X64=1` SKU routing (`a100`/`h100` only; never `t4`/`l4`/`g4`/`tpu-v6e`), sibling-lock teardown (never stop foreign/sibling sessions), zero Turnstile/CAPTCHAs bypasses (`C3b` stays `G1-Human` gated), `0 B` non-CC0 raw archives in `PhysProof` or public R2, and attribution manifests in `docs/attributions/`.
- **Shared Compute Pools (`U1` / `U2` / `U3`):** Cloud runs use the maintainer's private compute pools, named in this repository only by the anonymized labels `U1`, `U2`, and `U3`. Account details, balances, expiry dates, and billing setup stay in the maintainer's private `bitflux` configuration; never copy them into this repository. Check the remaining budget there before any high-burn job, never enable paid overdraft, and respect the hard net-spend cap on every pool.
  - **Universal `physproof-live` Telemetry:** Every cloud compute run (whether executed on `U1`, `U2`, or `U3`) MUST stream zero-PII hardware/CU/progress telemetry (tagged with anonymized `compute_pool: "U1"|"U2"|"U3"` only — never emails/paths) to `https://physproof.thisness.us/` via `physproof-live/scripts/compute_telem.py` (`colab-exec --slot ...` / `colab-watch --all-physproof`) or `physproof-colab --slot ...`. Use one of them per run: with two senders the site shows the same run twice.
  - **News:** A finished campaign belongs in the journal of `physproof-live` (`chronicle/milestones.json`, with a `feed` part in plain words). Its card in the live feed then appears by itself: do not post a second one. All commands: `physproof-live/AGENTS.md`, "Live Feed, Journal and Graph".

## 2. Repository Hygiene & Zero-PII Hard Stop
- **Zero PII / Zero Secrets:** Never commit surnames, personal emails, local home paths, workstation hostnames, private/Tailscale IPs, or bearer/API tokens in code, docs, fixtures, or receipts.
- **A GitHub Release Is Permanent:** Zenodo turns every published GitHub release of this repository, also a pre-release, into a public record with a DOI, and after 30 days a record goes only for a serious reason. So publish a release only for a version that Mischa wants archived. A plain tag or a draft release makes no record. `.zenodo.json` describes the record, and `docs_gate.py check` holds its author, title and licence to `CITATION.cff`.
- **Maintain `CHANGELOG.md`:** Document notable guard, campaign, emitter, or documentation changes under `## [Unreleased]` (Keep a Changelog 1.1.0).
- **Mutation Coverage:** Whenever adding a new fail-closed guard check in `guards/` or `campaigns/`, add both a positive + negative unit test in `tests/` and a corresponding single-guard weakening mutant in `guards/guard_mutation.py`.

## 3. Mandatory Verification Gate
Run all three zero-dependency checks before finalizing any change:
```bash
python -m unittest discover -s tests -v                         # Expect: 1,725 tests across 139 test files PASS
# The same tests, several files at a time (as in CI): python tools/run_tests.py
python -m guards.guard_mutation --repo . --workers 4            # Expect: 688/688 killed (0 survived) across 89 modules
python -m guards.spdx_audit --repo . --check-pyproject --check-source
```
