# physproof-forge

Untrusted GPU certificate synthesis & branch-and-bound (BaB) search engine for **[PhysProof](https://github.com/mischa-thisness/PhysProof)** (Track 5B — Verified Neural ZOH Control).

## Architecture & Trust Boundary

`physproof-forge` is intentionally isolated from [`PhysProof`](https://github.com/mischa-thisness/PhysProof) (100% pure Lean 4, CC0-1.0) and [`physproof-system`](https://github.com/mischa-thisness/physproof-system) (zero-Mathlib ISA/SoC core). **Zero Python, PyTorch, or CUDA ever enters the Lean repositories.**

Everything synthesized here is treated as **untrusted candidate data** until independently discharged inside Lean 4's kernel (`PhysProof.Targets.NeuralControl.KernelReplay.*`, zero `sorry`, zero `native_decide`, strictly `{propext, Classical.choice, Quot.sound}`) and independently checked by [`nanoda_lib`](https://github.com/ammkrn/nanoda_lib).

```text
PyTorch GPU CEGIS (untrusted)
  └─ Quantize weights strictly to Q4.11 (w % 512 == 0 in 2^-20 units)
       └─ Exact integer Aff2 CROWN Branch-and-Bound (gap-free BSP CertTree)
            └─ Emit 16 zero-Mathlib Lean 4 shards + Assembly + Theorem
                 └─ Lean 4 kernel + lean4export 3.1.0 + nanoda_lib 0.4.33
                      ├─ Plane 1: Full 592-cell tree verified (133 KB .ndjson.gz)
                      └─ Plane 2: Instant browser Wasm spot-check (< 70 ms)
```

## Components

- `control/q411_crown.py` — Bit-identical Python mirror of `PhysProof.Targets.NeuralControl.KernelReplay.{Dyadic,MLP,CertTree}` (`2^20` outward-rounded `Aff2` affine intervals, fused `affDot`, exact 3-vertex `affReLU`, forced dissipative Strang-split ZOH Duffing step) plus ball-aligned adaptive BSP `CertTree` search, passive `u = 0` check, and 1-LSB perturbation tester.
- `control/cegis_duffing.py` — GPU PyTorch Quantize-Before-Verify CEGIS loop for the dissipative ZOH 2D double-well Duffing oscillator ($\det D\Phi_h = \gamma^2 < 1$, respecting Liouville's theorem), with optional opt-in `<= 0.2 Hz` diff-skipped telemetry to `room=control` (disabled by default; requires explicit `--stream-url` and `PHYSPROOF_STREAM_TOKEN`).
- `control/emit_lean_shards.py` — Balanced frontier sharder emitting `Spec.lean`, `Shard00.lean`..`ShardK.lean`, `Assembly.lean`, `Theorem.lean`, and compact Canvas2D replay JSON (`duffing-cert.json`).
- `control/verify_cert.py` — Standalone verification CLI checking exact integer `Aff2` replay, SHA-256 weight digest, ReLU switching activity, passive `u = 0` failure, and 1-LSB weight/bias tamper rejection.

## Quick Start

```bash
# Run unit tests (zero PyTorch required)
python -m unittest discover -s tests -v

# Verify a synthesized certificate JSON
python -m control.verify_cert path/to/duffing_cert.json

# Run GPU CEGIS synthesis (requires PyTorch)
python -m control.cegis_duffing --out duffing_cert.json

# Emit balanced pure-Lean shards into a PhysProof checkout
python -m control.emit_lean_shards duffing_cert.json ../PhysProof/PhysProof/Targets/NeuralControl/DuffingCert --shards 16
```

## License

MIT — see [LICENSE](LICENSE).
