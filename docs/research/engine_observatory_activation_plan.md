# Autonomous Engine Observatory (`#engine`) Activation Plan (`PPLE v1` Stage-2 Rollout)

**Date:** 2026-12-09  
**Governing Charters:** `CNL-20261208-15A8` (`P0-C` Split `PPLE v1` & Air-Gapped `engine-attest`) · `CNL-20261208-2E61` (Class A vs. Class C Epistemic Separation)  
**Target Surface:** `https://physproof.thisness.us/#engine` (`GET /engine.bin` & `GET /engine-nodes-<epoch>.bin`)

---

## 1. Current State & Root-Cause Diagnosis

`https://physproof.thisness.us/#engine` currently displays **`AWAITING FIRST ATTESTED engine.bin`** because `GET /engine.bin` returns `HTTP 404` (`awaiting_attested_pple_v1`) from Cloudflare R2 (`physproof-live-corpus` object key `engine/engine.bin`).

Live cross-repository inspection confirmed that ~95% of the Stage-2 pipeline is already deployed and operational:
1. **Frontend & Edge Wasm Ready (`physproof-live`):** `public/engine_ui.js`, bare-metal `#![no_std]` `edge.wasm::validate_pple`, and `src/worker.ts` WebCrypto `crypto.subtle.verify('Ed25519', ...)` ingest (`PUT /`) are live in production with `+0 B` cold-boot impact.
2. **Air-Gapped GitHub Environment Ready:** Protected Environment `engine-attest` (`required_reviewers` + `branch_policy`, zero Lean binaries) is configured on `mischa-thisness/physproof-live` with `ENGINE_ATTEST_ED25519_PRIVKEY`, `PHYSPROOF_SYNC_TOKEN`, and `PHYSPROOF_SYNC_URL`.
3. **Dry-Run Attestation Verified:** GitHub Actions Run `48244116110` validated and Ed25519-signed the 6-episode Wave 2 `PPLE v1` rolling index (`fixtures/pple_v1_wave2_dry_run_engine.bin`, `1,119 B`, derived public key `cb554d2ca0ddd3336c6149e243d0e0ffa1a07cc1c3d6668060f90871b3ec4313`), stopping intentionally at `dry_run: true` (`r2_published: false`).
4. **Blocking Bug Uncovered Before First `dry_run: false` Publish:**
   - `physproof-live/.github/workflows/engine-attest.yml` (lines 231–232) derives `X-PhysProof-File` from `path.basename(process.env.PPLE_PATH)`:
     ```js
     const baseName = path.basename(process.env.PPLE_PATH);
     const targetFile = baseName === 'engine.bin' ? 'engine/engine.bin' : `engine/${baseName}`;
     ```
   - For `fixtures/pple_v1_wave2_dry_run_engine.bin`, `targetFile` evaluates to `engine/pple_v1_wave2_dry_run_engine.bin`, which `src/worker.ts` (lines 2717–2718) rejects with **`HTTP 400 {"error":"invalid_file_param"}`** because the Worker strictly accepts only `engine/engine.bin` (`kind = 0`) or `engine/engine-nodes-<epoch>.bin` (`kind = 1`).
   - Additionally, `engine-attest.yml` currently processes only a single file path per dispatch, whereas `#engine`'s episode drill-down (`loadEpochShard(epochId)` in `public/engine_ui.js:630–677`) lazy-loads `/engine-nodes-1.bin` (`kind = 1`).

---

## 2. Four-Step Activation Sequence

| Step | Target Repo | Objective | Blocking Gate / Verification |
| :---: | :--- | :--- | :--- |
| **Step 1** | `physproof-live` | Fix header-driven R2 target derivation (`kind=0` -> `engine/engine.bin`, `kind=1` -> `engine/engine-nodes-<epoch>.bin`) and support comma-separated multi-artifact attestation (`engine.bin` + `engine-nodes-1.bin`) in `.github/workflows/engine-attest.yml`. | `tests/gate0_pple_and_hardening.test.mjs` PASS + `dry_run=true` workflow dispatch PASS |
| **Step 2** | `physproof-live` | Pin the 32-byte raw Ed25519 verification public key (`ENGINE_ATTEST_PUBKEY = cb554d2ca0ddd3336c6149e243d0e0ffa1a07cc1c3d6668060f90871b3ec4313`) in `wrangler.jsonc` `vars` so `src/worker.ts:2720` verifies `X-PhysProof-Ed25519-Sig` deterministically without `503 engine_attest_pubkey_not_configured`. | `physproof-live` CI deploy green + public-key pin test PASS |
| **Step 3** | `PhysProof` -> `physproof-forge` -> `physproof-live` | Commit and push the active Wave 2 `Contract.lean` / `Cert.lean` updates to `PhysProof/main`, regenerate split `PPLE v1` `fixtures/engine.bin` (`kind=0`, 6 episodes, 6 MAP-Elites cells) + `fixtures/engine-nodes-1.bin` (`kind=1`, Epoch-1 search-tree DAG) bound to the immutable `PhysProof` `main` SHA, and commit both fixtures to `physproof-live/fixtures/` (outside `public/`, keeping cold boot `+0 B`). | `edge.wasm::validate_pple == 0` on both binaries + `scripts/privacy_scan.py` `0` hits |
| **Step 4** | `physproof-live` (`engine-attest`) | Dispatch `engine-attest.yml` with `physproof_sha=<40-char SHA>`, `pple_artifact_path=fixtures/engine.bin,fixtures/engine-nodes-1.bin`, and `dry_run=false`; approve the `engine-attest` Environment reviewer prompt. | `GET /engine.bin` & `GET /engine-nodes-1.bin` return `HTTP 200` with `X-PhysProof-Ed25519-Sig` & `X-PhysProof-CRC32`; `#engine` live |

---

## 3. Step 1 Technical Specification (`physproof-live/.github/workflows/engine-attest.yml`)

### Wire-Format Target Mapping (`docs/PPLE_V1_SPEC.md` & `src/worker.ts:2716–2742`)
After `edge.wasm::validate_pple(payload.length) === 0` succeeds on a buffer `payload` (`>= 68` bytes, little-endian):
- Bytes `0..4`: `"PPLE"` (`0x50 0x50 0x4C 0x45`)
- Bytes `4..6`: `u16 version` (`1`)
- Bytes `6..8`: `u16 kind` (`0` = rolling index, `1` = lazy epoch node shard)
- When `kind === 0`: canonical R2 target key MUST be `'engine/engine.bin'` (regardless of local fixture filename, e.g. `fixtures/pple_v1_wave2_dry_run_engine.bin` or `fixtures/engine.bin`).
- When `kind === 1`: bytes `12..16` store `u32 epoch_id`; canonical R2 target key MUST be `` `engine/engine-nodes-${epochId}.bin` `` (matching `/^engine\/engine-nodes-[0-9]{1,8}\.bin$/` and `expectedKind === 1` in `src/worker.ts:2718, 2739`).

### Multi-Artifact Batch Support
- Allow `inputs.pple_artifact_path` to accept a comma-separated list of workspace-relative paths (e.g. `fixtures/engine.bin,fixtures/engine-nodes-1.bin`), rejecting `..` traversal or absolute paths.
- Validate every artifact via `edge.wasm::validate_pple`, derive its canonical `targetFile` from its verified `PPLE v1` header (`kind` and `epoch_id`), reject duplicate `targetFile` collisions within one batch, sign each artifact with `ENGINE_ATTEST_ED25519_PRIVKEY`, self-verify with `crypto.verify`, record an `artifacts: [...]` array (preserving backward-compatible top-level summary fields when 1 artifact is supplied) in `engine-attest-receipt.json`, and `PUT` each artifact sequentially when `DRY_RUN !== 'true'`.

---

## 4. Operational Governance Note (Post-Activation Cadence)

Publishing `engine.bin` and `engine-nodes-1.bin` transitions `#engine` from `AWAITING FIRST ATTESTED engine.bin` to `ED25519 ATTESTED · R2` while preserving strict visual separation between green **`KERNEL VERIFIED · nanoda_lib 0.4.33`** Class A certificates and amber **`CLASS C EMPIRICAL · UNVERIFIED BY KERNEL`** trials. Per `CNL-20261208-15A8` and `CNL-20261208-2E61`, scheduled background `rsi/auto/*` loops remain **off by default** until explicitly activated by the human operator under the shared global cap (`<= 1` bundled PR/repo/day, `<= 12 CU/day` soft / `15 CU/day` hard).
