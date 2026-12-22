#!/usr/bin/env python3
"""Auto-Export `ForgeSIM` Pure-`CIC_0` Winners Directly Through `nanoda_lib 0.4.33` (`#verify`-Ready).

Pure Python >= 3.10 standard-library module (`schema: "physproof-nanoda-fastpath/v1"`,
`KERNEL_AUTHORITY == 0`):
  1. Verifies any exported `lean4export 3.1.0` `.ndjson.gz` closure against
     `guards.ndjson_pin.audit_closure(..., tier="zero_axiom")` (strictly 0 axioms,
     0 Quot, 0 opaque, `thm`-only, exact `kernel_statement_and_type_cone_sha256`).
  2. Runs unmodified Rust `nanoda_lib 0.4.33` (`physproof-live/public/kernel.wasm` via
     Node WebAssembly runtime) directly on the decompressed NDJSON bytes to independently
     typecheck every declaration and confirm `standard_axioms_only == True` and `axioms == []`.
  3. Emits a zero-PII, `#verify`-ready `physproof-nanoda-fastpath/v1` receipt with exact
     `gz_bytes`, `raw_bytes`, `gz_sha256`, `decls_checked`, `wasm_elapsed_ms`, and
     `kernel_statement_and_type_cone_sha256`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

from guards.ndjson_pin import audit_closure
from guards.pple_receipt import assert_zero_pii

SCHEMA_NANODA_FASTPATH = "physproof-nanoda-fastpath/v1"
KERNEL_AUTHORITY = 0
REQUIRED_CIC0_TIER = "zero_axiom"

_NODE_NANODA_RUNNER = r"""
const fs = require('node:fs');
const zlib = require('node:zlib');

(async () => {
  const [wasmPath, ndjsonGzPath, targetDecl] = process.argv.slice(1);
  const wasmBytes = fs.readFileSync(wasmPath);
  const gzBytes = fs.readFileSync(ndjsonGzPath);
  const rawBytes = ndjsonGzPath.endsWith('.gz') ? zlib.gunzipSync(gzBytes) : gzBytes;
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: { on_progress: () => {} },
  });
  const { memory, alloc, dealloc, verify_ndjson } = instance.exports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  const tBytes = enc.encode(targetDecl);
  const inPtr = alloc(rawBytes.length);
  const tPtr = alloc(Math.max(1, tBytes.length));
  new Uint8Array(memory.buffer, inPtr, rawBytes.length).set(rawBytes);
  new Uint8Array(memory.buffer, tPtr, tBytes.length).set(tBytes);
  const t0 = performance.now();
  const packed = verify_ndjson(inPtr, rawBytes.length, tPtr, tBytes.length);
  const elapsedMs = performance.now() - t0;
  const outPtr = Number(packed >> 32n);
  const outLen = Number(packed & 0xffffffffn);
  const report = JSON.parse(dec.decode(new Uint8Array(memory.buffer, outPtr, outLen).slice()));
  dealloc(inPtr, rawBytes.length);
  dealloc(tPtr, Math.max(1, tBytes.length));
  dealloc(outPtr, outLen);
  process.stdout.write(JSON.stringify({
    report,
    gz_bytes: gzBytes.length,
    raw_bytes: rawBytes.length,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
  }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


class NanodaFastPathError(ValueError):
    """Fail-closed exception when a CIC_0 closure fails ndjson_pin or nanoda_lib verification."""


def resolve_default_kernel_wasm(forge_repo: Path | None = None) -> Path | None:
    """Locate `physproof-live/public/kernel.wasm` in sibling workspaces."""
    base = (forge_repo or Path(__file__).resolve().parent.parent).resolve()
    candidates = [
        base.parent / "physproof-live" / "public" / "kernel.wasm",
        Path.home() / "Projects" / "physproof-live" / "public" / "kernel.wasm",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def verify_cic0_closure_with_nanoda(
    ndjson_path: Path,
    target_decl: str,
    *,
    kernel_wasm_path: Path | None = None,
    tier: str = REQUIRED_CIC0_TIER,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Run strict `ndjson_pin --tier zero_axiom` + unmodified `nanoda_lib 0.4.33` Wasm check."""
    if tier != REQUIRED_CIC0_TIER:
        raise NanodaFastPathError(
            f"CIC_0 nanoda fast-path requires tier={REQUIRED_CIC0_TIER!r} (got {tier!r})."
        )
    if not ndjson_path.is_file():
        raise NanodaFastPathError(f"NDJSON closure file not found: {ndjson_path}")
    decl = str(target_decl or "").strip()
    if not decl:
        raise NanodaFastPathError("target_decl must be a non-empty Lean declaration name.")

    # Stage 1: Kernel-level NDJSON DAG pin & pure-CIC_0 zero-axiom policy check
    pin_report = audit_closure(ndjson_path, decl, tier=tier)
    if not pin_report.get("policy_ok"):
        raise NanodaFastPathError(
            f"ndjson_pin --tier {tier} REJECTED {decl}: {pin_report.get('policy_violations')}"
        )
    if pin_report.get("axioms_used") or pin_report.get("quots_used") or pin_report.get("opaques_used"):
        raise NanodaFastPathError(
            f"Pure-CIC_0 violation for {decl}: axioms={pin_report.get('axioms_used')} "
            f"quots={pin_report.get('quots_used')} opaques={pin_report.get('opaques_used')}"
        )

    # Stage 2: Unmodified nanoda_lib 0.4.33 Wasm independent typecheck
    wasm_p = kernel_wasm_path or resolve_default_kernel_wasm()
    if wasm_p is None or not wasm_p.is_file():
        raise NanodaFastPathError("Unable to locate unmodified nanoda_lib kernel.wasm.")
    node_bin = shutil.which("node")
    if not node_bin:
        raise NanodaFastPathError("Node.js runtime not found in PATH for nanoda_lib kernel.wasm execution.")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [node_bin, "-e", _NODE_NANODA_RUNNER, str(wasm_p), str(ndjson_path), decl],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise NanodaFastPathError(
            f"nanoda_lib kernel.wasm invocation failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
        )
    wasm_out = json.loads(proc.stdout)
    rep = wasm_out.get("report") or {}
    if not rep.get("ok") or not rep.get("target_found") or not rep.get("target_is_proof"):
        raise NanodaFastPathError(f"nanoda_lib kernel REJECTED {decl}: {rep}")
    if rep.get("axioms"):
        raise NanodaFastPathError(
            f"nanoda_lib kernel detected non-empty axioms for pure-CIC_0 {decl}: {rep.get('axioms')}"
        )

    gz_sha256 = hashlib.sha256(ndjson_path.read_bytes()).hexdigest()
    receipt: dict[str, Any] = {
        "schema": SCHEMA_NANODA_FASTPATH,
        "kernel_authority": KERNEL_AUTHORITY,
        "verify_ready": True,
        "decl": decl,
        "tier": tier,
        "export_format_version": str(pin_report.get("export_format_version") or "3.1.0"),
        "lean_version": str(pin_report.get("lean_version") or "4.37.0"),
        "nanoda_version": "0.4.33",
        "gz_bytes": int(wasm_out.get("gz_bytes", 0)),
        "raw_bytes": int(wasm_out.get("raw_bytes", 0)),
        "gz_sha256": gz_sha256,
        "kernel_statement_sha256": str(pin_report.get("kernel_statement_sha256") or ""),
        "kernel_statement_and_type_cone_sha256": str(
            pin_report.get("kernel_statement_and_type_cone_sha256") or ""
        ),
        "type_cone_size": int(pin_report.get("type_cone_size", 0)),
        "proof_closure_size": int(pin_report.get("proof_closure_size", 0)),
        "decls_checked": int(rep.get("decls_checked", 0)),
        "axioms": list(rep.get("axioms") or []),
        "quots_used": list(pin_report.get("quots_used") or []),
        "opaques_used": list(pin_report.get("opaques_used") or []),
        "wasm_elapsed_ms": float(wasm_out.get("wasm_elapsed_ms", 0.0)),
        "wall_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="nanoda_fastpath_receipt")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify a pure-CIC_0 NDJSON closure via ndjson_pin --tier zero_axiom + nanoda_lib kernel.wasm."
    )
    ap.add_argument("--ndjson", required=True, help="Path to lean4export 3.1.0 .ndjson or .ndjson.gz closure")
    ap.add_argument("--decl", required=True, help="Fully qualified Lean theorem name")
    ap.add_argument("--kernel-wasm", default="", help="Optional path to nanoda_lib kernel.wasm")
    ap.add_argument("--out", default="", help="Optional path to write JSON receipt")
    args = ap.parse_args(argv)

    rec = verify_cic0_closure_with_nanoda(
        Path(args.ndjson),
        args.decl,
        kernel_wasm_path=Path(args.kernel_wasm) if args.kernel_wasm else None,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
