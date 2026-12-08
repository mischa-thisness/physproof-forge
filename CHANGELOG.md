# Changelog

All notable changes to **physproof-forge** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Gate 0 P0-B Anti-Goodhart Guards (`guards/rsi_guard.py`, `tests/test_rsi_guard.py`):**
  - Added `IMMUTABLE_PATHS` quarantine checker (`check-paths`) protecting the `10` `GapCorrectness*` files, `12` locked `PermanentSorryRegistry` modules, `PhysProof/Validation/*`, `PhysProof/Util/*`, `PhysProof/Linter.lean`, `PhysProof/Axioms/LiveAxiomInventory.lean`, `TRUST.md`, `README.md`, `lakefile.*`, `lake-manifest.json`, `lean-toolchain`, and `.github/*`.
  - Added transitive dependency-cone `statement_and_defs_sha256` pinning & fail-closed verification (`pin`, `verify-pin`) hashing target theorem signatures together with every reachable upstream project helper `def`/`abbrev`/`structure`/`class`/`inductive`/`opaque`/`axiom`/`instance` across local imports.

## [0.1.0] - 2026-12-07

### Added
- Initial MIT release following PhysProof Executive Council Gate G3 PASS (`592`-cell Q4.11 width-8 ReLU Duffing neural ZOH certificate).
- `control/q411_crown.py`: Exact bit-for-bit Python mirror of `PhysProof.Targets.NeuralControl.KernelReplay.{Dyadic,MLP,CertTree}` (`2^20` internal `Aff2` affine arithmetic with Q4.11 `1/2048` weights, fused `affDot`, 3-vertex `affReLU`, ball-aligned adaptive BSP `CertTree` search, passive `u = 0` verifier, and 1-LSB perturbation tester).
- `control/cegis_duffing.py`: GPU PyTorch Quantize-Before-Verify CEGIS loop for dissipative Strang-split ZOH 2D double-well Duffing control with opt-in `<= 0.2 Hz` diff-skipped `room=control` streaming (`UNVERIFIED / CANDIDATE` badge until kernel verified).
- `control/emit_lean_shards.py`: Balanced pure-Lean shard emitter (`Spec.lean`, `Shard00..ShardK.lean`, `Assembly.lean`, `Theorem.lean`) and compact Canvas2D R2 replay exporter (`duffing-cert.json`).
- `control/verify_cert.py` & `tests/test_q411_crown.py`: Standalone verifier and zero-dependency stdlib unit tests covering Lean `Int.ediv` parity, `Aff2` soundness, and tree sharding.
