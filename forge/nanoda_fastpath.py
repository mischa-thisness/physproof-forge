#!/usr/bin/env python3
"""Auto-Export `ForgeSIM` Pure-`CIC_0` Winners Directly Through `nanoda_lib 0.4.33` (`#verify`-Ready).

Pure Python >= 3.10 standard-library module (`schema: "physproof-nanoda-fastpath/v1"`,
`KERNEL_AUTHORITY == 0`):
  1. Verifies any exported `lean4export 3.1.0` `.ndjson.gz` closure against
     `guards.ndjson_pin.audit_closure(..., tier="zero_axiom")` (strictly 0 axioms,
     0 Quot, 0 opaque, `thm`-only, exact `kernel_statement_and_type_cone_sha256`).
  2. Checks with `guards.kernel_primitives` that the functions the kernel computes natively
     (`Nat.add`, `Nat.mul`, ...) and the literals mean what the kernel assumes. Without this a
     closure can redefine `Nat.add` and "prove" `False` without any axiom.
  3. Tests the kernel itself. Older builds of `kernel.wasm` have no overflow checks and prove
     `False` with 65,536 open variables, which no look at a closure can rule out. Such a build is
     refused, whatever the closure is.
  4. Runs unmodified Rust `nanoda_lib 0.4.33` (`physproof-live/public/kernel.wasm` via
     Node WebAssembly runtime) on the equations of those functions and then on the audited
     closure itself, to independently typecheck every declaration and confirm `axioms == []`.
  5. Emits a zero-PII, `#verify`-ready `physproof-nanoda-fastpath/v1` receipt with exact
     `gz_bytes`, `raw_bytes`, `gz_sha256`, `checked_sha256` (the bytes the kernel saw),
     `decls_checked`, `wasm_elapsed_ms`, and `kernel_statement_and_type_cone_sha256`.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any, Sequence

from guards.kernel_primitives import counting_probe, prepare_primitive_audit
from guards.ndjson_pin import audit_closure
from guards.pple_receipt import assert_zero_pii

SCHEMA_NANODA_FASTPATH = "physproof-nanoda-fastpath/v1"
KERNEL_AUTHORITY = 0
REQUIRED_CIC0_TIER = "zero_axiom"
# What reading a file that is no export may raise
UNREADABLE = (ValueError, LookupError, TypeError, AttributeError, RecursionError)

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


class KernelRefusal(NanodaFastPathError):
    """The kernel does not accept a proof. If it crashes or does not answer, that says nothing about the proof."""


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


def locate_kernel(kernel_wasm_path: Path | None = None) -> tuple[str, Path]:
    """Node.js and a `kernel.wasm` that passes the self-test, or an error that says what is wrong."""
    wasm_p = kernel_wasm_path or resolve_default_kernel_wasm()
    if wasm_p is None or not wasm_p.is_file():
        raise NanodaFastPathError("Unable to locate unmodified nanoda_lib kernel.wasm.")
    node_bin = shutil.which("node")
    if not node_bin:
        raise NanodaFastPathError("Node.js runtime not found in PATH for nanoda_lib kernel.wasm execution.")
    _self_test(node_bin, wasm_p, hashlib.sha256(wasm_p.read_bytes()).hexdigest())
    return node_bin, wasm_p


@lru_cache(maxsize=None)
def _self_test(node_bin: str, wasm_p: Path, sha256: str) -> None:
    """Does this build notice when it runs out of numbers for its variables? Asked once per process and content."""

    def accepts(honest: bool) -> bool:
        try:
            _run_kernel(node_bin, wasm_p, *counting_probe(honest))
        except KernelRefusal:
            return False
        except NanodaFastPathError as exc:
            raise NanodaFastPathError(f"{wasm_p.name} does not finish its self-test: {exc}") from exc
        return True

    if accepts(honest=False):
        raise NanodaFastPathError(
            f"{wasm_p.name} accepts a forged proof: this build loses count of its variables, so it can prove anything. "
            "The build in physproof-live has overflow checks since v0.19.26; --kernel-wasm takes the path of another one."
        )
    if not accepts(honest=True):
        raise NanodaFastPathError(f"{wasm_p.name} refuses an honest proof in its self-test, so its answers mean nothing")


def run_nanoda_kernel(text: str, decl: str, kernel_wasm_path: Path | None = None, timeout_s: int = 60) -> dict[str, Any]:
    """Typecheck every declaration of an NDJSON closure with `kernel.wasm`; raise unless `decl` is proved axiom-free."""
    return _run_kernel(*locate_kernel(kernel_wasm_path), text, decl, timeout_s)


def _run_kernel(node_bin: str, wasm_p: Path, text: str, decl: str, timeout_s: int = 60) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pp-nanoda-") as td:
        closure = Path(td) / "closure.ndjson"
        closure.write_text(text, encoding="utf-8", newline="\n")
        try:
            proc = subprocess.run(
                [node_bin, "-e", _NODE_NANODA_RUNNER, str(wasm_p), str(closure), decl],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise NanodaFastPathError(f"nanoda_lib kernel.wasm gave no answer about {decl} in {timeout_s} s") from exc
    if proc.returncode != 0:  # a wrong proof makes the kernel abort; the first line says as much as there is
        reason = (proc.stderr or proc.stdout).strip().partition("\n")[0]
        error = KernelRefusal if reason == "RuntimeError: unreachable" else NanodaFastPathError
        raise error(f"nanoda_lib kernel.wasm REJECTED {decl} (rc={proc.returncode}): {reason[:400]}")
    wasm_out = json.loads(proc.stdout)
    rep = wasm_out.get("report") or {}
    if not rep.get("ok") or not rep.get("target_found") or not rep.get("target_is_proof"):
        raise KernelRefusal(f"nanoda_lib kernel REJECTED {decl}: {rep}")
    if rep.get("axioms"):
        raise KernelRefusal(
            f"nanoda_lib kernel detected non-empty axioms for pure-CIC_0 {decl}: {rep.get('axioms')}"
        )
    return wasm_out


def read_closure_file(path: Path) -> tuple[bytes, str]:
    """A `.ndjson` or `.ndjson.gz` file: its bytes as stored, and its text."""
    try:
        stored = path.read_bytes()
    except OSError as exc:
        raise NanodaFastPathError(f"cannot read {path.name}: {exc.strerror}") from exc
    try:
        return stored, (gzip.decompress(stored) if path.suffix == ".gz" else stored).decode("utf-8")
    except (OSError, EOFError, zlib.error) as exc:
        raise NanodaFastPathError(f"{path.name} is not a gzip file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise NanodaFastPathError(f"{path.name} is not a text file: {exc}") from exc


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
    decl = str(target_decl or "").strip()
    if not decl:
        raise NanodaFastPathError("target_decl must be a non-empty Lean declaration name.")
    if "«" in decl or "»" in decl:
        raise NanodaFastPathError(f"{decl}: ndjson_pin and the kernel read quoted names differently.")

    # The file is read once: every stage has to judge the same bytes
    gz, text = read_closure_file(ndjson_path)

    # Stage 1: Kernel-level NDJSON DAG pin & pure-CIC_0 zero-axiom policy check
    try:
        pin_report = audit_closure(text.split("\n"), decl, tier=tier)
    except UNREADABLE as exc:
        raise NanodaFastPathError(f"{ndjson_path.name}: ndjson_pin finds no readable {decl}: {exc}"[:400]) from exc
    if not pin_report.get("policy_ok"):
        raise NanodaFastPathError(
            f"ndjson_pin --tier {tier} REJECTED {decl}: {pin_report.get('policy_violations')}"
        )
    if pin_report.get("axioms_used") or pin_report.get("quots_used") or pin_report.get("opaques_used"):
        raise NanodaFastPathError(
            f"Pure-CIC_0 violation for {decl}: axioms={pin_report.get('axioms_used')} "
            f"quots={pin_report.get('quots_used')} opaques={pin_report.get('opaques_used')}"
        )

    # Stage 2: the kernel computes some functions natively by name; make sure this file means the same
    primitives = prepare_primitive_audit(text)
    if primitives.violations:
        raise NanodaFastPathError(f"kernel primitives REJECTED {decl}: {primitives.violations}")

    # Stage 3: Unmodified nanoda_lib 0.4.33 Wasm independent typecheck
    _, wasm_p = locate_kernel(kernel_wasm_path)
    t0 = time.perf_counter()
    for suspects, part, theorems in (
        (primitives.law_checked, primitives.audit_text, primitives.audit_targets),
        ("the string functions", primitives.string_text, primitives.string_targets),
    ):
        if not part:
            continue
        try:  # one run checks every declaration of the part
            run_nanoda_kernel(part, theorems[-1], wasm_p, timeout_s)
        except NanodaFastPathError as exc:
            raise NanodaFastPathError(f"{decl}: the kernel does not confirm the definitions of {suspects}: {exc}") from exc
    try:
        wasm_out = run_nanoda_kernel(primitives.kernel_text, decl, wasm_p, timeout_s)
    except NanodaFastPathError as exc:
        slow = primitives.deaccelerated
        hint = f" (without native arithmetic for {', '.join(slow)}, which an honest proof may need)" if slow else ""
        raise NanodaFastPathError(f"{exc}{hint}") from exc
    rep = wasm_out["report"]

    receipt: dict[str, Any] = {
        "schema": SCHEMA_NANODA_FASTPATH,
        "kernel_authority": KERNEL_AUTHORITY,
        "verify_ready": True,
        "decl": decl,
        "tier": tier,
        "export_format_version": str(pin_report.get("export_format_version") or "3.1.0"),
        "lean_version": str(pin_report.get("lean_version") or "unknown"),
        "nanoda_version": "0.4.33",
        "kernel_wasm_sha256": hashlib.sha256(wasm_p.read_bytes()).hexdigest(),
        "gz_bytes": len(gz),
        "raw_bytes": len(text.encode("utf-8")),
        "gz_sha256": hashlib.sha256(gz).hexdigest(),
        "checked_sha256": hashlib.sha256(primitives.kernel_text.encode("utf-8")).hexdigest(),
        "primitives": primitives.report(),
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
        description="Verify a pure-CIC_0 NDJSON closure: ndjson_pin --tier zero_axiom, then the equations of "
        "natively computed functions and the closure itself in nanoda_lib kernel.wasm."
    )
    ap.add_argument("--ndjson", required=True, help="Path to lean4export 3.1.0 .ndjson or .ndjson.gz closure")
    ap.add_argument("--decl", required=True, help="Fully qualified Lean theorem name")
    ap.add_argument("--kernel-wasm", default="", help="Optional path to nanoda_lib kernel.wasm")
    ap.add_argument("--out", default="", help="Optional path to write JSON receipt")
    args = ap.parse_args(argv)

    try:
        rec = verify_cic0_closure_with_nanoda(
            Path(args.ndjson),
            args.decl,
            kernel_wasm_path=Path(args.kernel_wasm) if args.kernel_wasm else None,
        )
    except NanodaFastPathError as exc:
        print(f"REJECTED {exc}", file=sys.stderr)
        return 1
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
