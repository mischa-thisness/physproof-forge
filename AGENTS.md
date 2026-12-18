# PhysProof Forge — Agent Charter (`mischa-thisness/physproof-forge`)

Layer 6.5 zero-trust off-kernel synthesis, exact `Q4.11` CROWN BaB certificate replay, Waves 0–3 empirical grounding campaigns, and Gate-0 anti-Goodhart guard workbench for [`PhysProof`](https://github.com/mischa-thisness/PhysProof) (`Lean v4.36.0`) and [`physproof-system`](https://github.com/mischa-thisness/physproof-system) (`Lean v4.37.0`).

- **Public Repo (`MIT`):** `https://github.com/mischa-thisness/physproof-forge` · **Trust Contract:** [`TRUST.md`](TRUST.md) · **Machine Index:** [`llms.txt`](llms.txt) · **Live Observatory:** `https://physproof.thisness.us/`
- **Toolchain Resolution:** `PhysProof` is pinned to `leanprover/lean4:v4.36.0`, `physproof-system` is pinned to `leanprover/lean4:v4.37.0`, and `physproof-forge` (`wave2/emit_theory_cert.py`) dynamically resolves `PhysProof/lean-toolchain` with a `leanprover/lean4:v4.37.0` fallback. Never hardcode `PhysProof` as `Lean v4.37.0`.

## 1. Non-Negotiable Architectural & Epistemic Invariants
- **Strictly Zero Kernel Authority (`kernel_authority == 0`):** `physproof-forge` never mints a verified proof. Every emitted controller, certificate tree, UV/BSM witness, empirical reduction, or patch is untrusted until independently checked by the target Lean 4 kernel, `PhysProof`'s `9` root linters, and Rust `nanoda_lib 0.4.33` Wasm (`96` live closures: `57` `PhysProof` + `39` `physproof-system`).
- **Zero-Dependency Stdlib Core (`pyproject.toml`):** Root `[project].dependencies` MUST remain `[]` (Python `>= 3.10` standard library only across `guards/`, core `control/`, `campaigns/`, and `tests/`). Heavy solvers belong strictly inside optional extras (`[gpu]`, `[dev]`, `[wave2-mvw2]`, `[wave2-smelli-audit]`). Never introduce banned copyleft/collision packages (`candl`, `autoeft`, `camb`, `cobaya`, `ultranest`, `cosmopower*`, `nocompiler`, `SpecFloat.lean`, etc.).
- **Gate-0 Guard Integrity & Frozen Surfaces:**
  - Never weaken `guards/rsi_guard.py` (`IMMUTABLE_PATHS`, `..`-traversal checks, `lean4#17202` `PRELUDE_HEADER_RE`, or `v2` transitive cone pinning), `guards/ndjson_pin.py` (`--tier zero_axiom` `CIC_0` 0-axiom/0-quot/0-opaque/`thm`-only enforcement, computational `def` body & recursor-rule hashing), or `guards/spdx_audit.py` (4-tier dataset/surface firewall & `DR-20261215-97B8` `CC-BY-4.0` / `arXiv:2612.15100` `anc/` clean-room provenance checks).
  - Keep `guards/blind_review.py` and `REQUIRED_WAVE2_AUDIT_MODES` frozen; keep spec-amendment review isolated in standalone `guards/spec_amendment_critic.py` (`CNL-20261209-2612`).
  - Never relax Tier-A safety ratchets in `TRUST.md` (`<!-- BEGIN TRUST-RATCHETS --> ... <!-- END TRUST-RATCHETS -->`).
- **Class A vs. Class C Quarantine & Autonomous RSI Off by Default:** Never present unverified Class-C numerical/empirical diagnostics as Class-A kernel-proved theorems (`guards/pple_receipt.py` mandates `first_unjustified_step` and `saturation_state`). Keep autonomous `rsi/auto/*` synthesis loops disabled by default (`autonomous_rsi_default_enabled == false`).
- **Lane-B Colab & Campaign Discipline (`campaigns/`):** Enforce CU circuit-breakers (`<= 15.0 CU/run`, `<= 25.0 CU/day`, `>= 3,500.00 CU` treasury floor), FP64 `JAX_ENABLE_X64=1` SKU routing (`a100`/`h100` only; never `t4`/`l4`/`g4`/`tpu-v6e`), sibling-lock teardown (never stop foreign/sibling sessions), zero Turnstile/CAPTCHAs bypasses (`C3b` stays `G1-Human` gated), `0 B` non-CC0 raw archives in `PhysProof` or public R2, and attribution manifests in `docs/attributions/`.
- **Full Tri-Ultra Compute Pool Access (`U1` / `U2` / `U3` via Bitflux):** `physproof-forge` has full access to **all three Google AI Ultra 20X subscriptions (`U1`, `U2`, `U3`)** orchestrated by the **`bitflux`** plugin (`bitflux_cloud` MCP & `~/.config/bitflux/`):
  - **AI Tokens:** `3×` Google AI Ultra 20X quota pools (`U1`, `U2`, `U3`, `useAiCredits = false` hard `$0` overdraft cap).
  - **Google Colab GPU/TPU/CPU Compute Units:** `3×` Google Colab AI Ultra pools (**`9,988+ CU` live across `U1` + `U2` + `U3`**, `7,500 CU/mo` [`250 CU/day`] combined monthly inflow with 90-day oldest-first rollover; eligible for `H100`, `G4 RTX PRO 6000 96GB`, `A100`, `L4`, `T4`, `TPU v6e-1`, `CPU High-RAM`), addressable concurrently without signing out `U1` via `bitflux-colab --slot u1|u2|u3|auto` (zero-flag auto-stream to `physproof-live`). Read `~/.config/bitflux/surplus_budget.json` (zero-PII) and prioritize `--slot u1` first while `U1`'s oldest `~2,490 CU` tranche approaches 90-day expiry (`2027-01-21`), then burst 3× parallel GPU swarms across `u1`/`u2`/`u3`. Always check `cloud_credits` before launching high-burn GPU jobs.
  - **Google Cloud (`gcloud`) Credits (`3/3` Active Billing):** `3×` `$100/mo` Developer Program Premium GCP credit pools (**`$300/mo` combined live capacity**, `$222+` verified remaining across named `gcloud` configs `default`, `ultra-secondary`, and `ultra-tertiary`), each armed with a `$1.00` hard net-spend kill-switch (`stop-billing-cap`), BigQuery billing export, private uniform-access GCS artifact cache buckets (fast `.olean` / dataset caches into Colab), Vertex AI Batch/Gemini/Embeddings API (`aiplatform`), Spot GCE VMs (`compute`), and Cloud Run Jobs (`run`). Strictly respect the hard `$1.00` net cash cap on all three pools.
  - **Universal `physproof-live` Telemetry:** Every cloud compute run (whether executed on `U1`, `U2`, or `U3`) MUST stream zero-PII hardware/CU/progress telemetry (tagged with anonymized `compute_pool: "U1"|"U2"|"U3"` only — never emails/paths) to `https://physproof.thisness.us/` via `physproof-live/scripts/compute_telem.py` (`colab-exec --slot ...` / `colab-watch --all-physproof`) or `physproof-colab --slot ...`.

## 2. Repository Hygiene & Zero-PII Hard Stop
- **Zero PII / Zero Secrets:** Never commit surnames, personal emails, local home paths, workstation hostnames, private/Tailscale IPs, or bearer/API tokens in code, docs, fixtures, or receipts.
- **Maintain `CHANGELOG.md`:** Document notable guard, campaign, emitter, or documentation changes under `## [Unreleased]` (Keep a Changelog 1.1.0).
- **Mutation Coverage:** Whenever adding a new fail-closed guard check in `guards/` or `campaigns/`, add both a positive + negative unit test in `tests/` and a corresponding single-guard weakening mutant in `guards/guard_mutation.py`.

## 3. Mandatory Verification Gate
Run all three zero-dependency checks before finalizing any change:
```bash
python -m unittest discover -s tests -v                         # Expect: 150/150 PASS across 17 test files
python -m guards.guard_mutation --repo . --workers 4            # Expect: 69/69 killed (0 survived) across 16 modules
python -m guards.spdx_audit --repo . --check-pyproject --check-source
```
