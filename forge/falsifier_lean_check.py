#!/usr/bin/env python3
"""Third independent kernel check for `ForgeFalsifier` closures: stock Lean v4.37.0 + concrete Q/R bridge.

Complements unmodified Rust `nanoda_lib 0.4.33` (`kernel.wasm`) and `noetheron.wasm` by handing
each compiled `lean4export 3.1.0` NDJSON disproof closure directly to Lean v4.37.0's C++ kernel:

1. Runs `guards/kernel_primitives.py::prepare_primitive_audit` to verify that any natively
   accelerated `Nat.*` primitives satisfy their canonical defining equations (failing closed on
   violations or string literals, and cleanly supporting zero-shortcut closures with empty
   `audit_targets`).
2. Compiles `ClosureReader.olean` in an isolated temporary directory and runs `CheckClosure.lean`
   on both the primitive-equation audit (when non-empty) and the target closure in a completely
   empty Lean v4.37.0 kernel environment (zero axioms, zero `Bool.true.{u}` universe polymorphism).
3. When `check_rat=True`, runs zero-Mathlib `RatFalsifier.lean` to instantiate the universal
   `Lifted.OrdRing` refutation directly over Lean `Init`/`Std` `Rat`, proving
   `RatFalsifier.concrete_disproof : <Conjecture> Lifted.ratOrdRing → False` and verifying that
   `#print axioms RatFalsifier.concrete_disproof` depends strictly on `STANDARD_AXIOMS`.
4. When `mathlib_dir` is supplied, compiles `OrdRing.olean` and runs `RealFalsifier.lean` over
   Mathlib `ℝ` (including `exists_cbrt_two` for `Yoshida4RefutationClaim`).

100% Python >= 3.10 standard library only, ``KERNEL_AUTHORITY == 0``, zero PII.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from forge.lean_check import (
    LEAN_DIR,
    LEAN_VERSION,
    STANDARD_AXIOMS,
    LeanCheckError,
    locate_lean,
    mathlib_folders,
)
from guards.kernel_primitives import prepare_primitive_audit
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_FALSIFIER_LEAN_CHECK = "physproof-falsifier-lean-check/v1"
TIMEOUT_S = 300
REAL_POW_OLEAN = Path("Mathlib") / "Analysis" / "SpecialFunctions" / "Pow" / "Real.olean"


class FalsifierLeanCheckError(ValueError):
    """Fail-closed error raised when Lean v4.37.0 or concrete Q/R bridge verification fails."""


def assert_lean_v437_verdict_clean(verdict: dict[str, Any], expected_decl: str) -> None:
    """Fail-closed guard validating a stock Lean v4.37.0 empty-env & concrete bridge verdict."""
    if not isinstance(verdict, dict):
        raise FalsifierLeanCheckError(f"Lean verdict must be a dict, got {type(verdict).__name__}")
    if verdict.get("accepted") is not True:
        raise FalsifierLeanCheckError(
            f"Lean kernel REJECTED {expected_decl}: {verdict.get('reason', 'accepted is not True')}"
        )
    lean_ver = verdict.get("lean") if "lean" in verdict else verdict.get("lean_version")
    if lean_ver != LEAN_VERSION or ("lean_version" in verdict and verdict.get("lean_version") != LEAN_VERSION):
        raise FalsifierLeanCheckError(
            f"Unexpected Lean version {lean_ver!r} (expected pinned {LEAN_VERSION!r})"
        )
    axioms = verdict.get("axioms")
    if not isinstance(axioms, list) or axioms != []:
        raise FalsifierLeanCheckError(
            f"Empty-environment Lean closure must have 0 axioms, got {axioms!r}"
        )
    bool_u = verdict.get("bool_universe_parameters")
    if isinstance(bool_u, bool) or bool_u not in (0, None):
        raise FalsifierLeanCheckError(
            f"lean4#17202 violation: bool_universe_parameters={bool_u!r} (expected 0 or None)"
        )
    if verdict.get("theorem") != expected_decl:
        raise FalsifierLeanCheckError(
            f"Theorem mismatch: Lean verified {verdict.get('theorem')!r}, expected {expected_decl!r}"
        )
    constants = verdict.get("constants")
    if isinstance(constants, bool) or not isinstance(constants, int) or int(constants) <= 0:
        raise FalsifierLeanCheckError(
            f"Invalid kernel constant count: {constants!r} (expected positive int)"
        )
    if "rat_axioms" in verdict and verdict["rat_axioms"] is not None:
        rat_axioms = verdict["rat_axioms"]
        if not isinstance(rat_axioms, (list, tuple)) or not all(isinstance(a, str) for a in rat_axioms):
            raise FalsifierLeanCheckError(f"Malformed rat_axioms list: {rat_axioms!r}")
        bad_rat = sorted(set(rat_axioms) - STANDARD_AXIOMS)
        if bad_rat:
            raise FalsifierLeanCheckError(
                f"Concrete Rat bridge depends on non-standard axioms: {bad_rat}"
            )
    if "real_axioms" in verdict and verdict["real_axioms"] is not None:
        real_axioms = verdict["real_axioms"]
        if not isinstance(real_axioms, (list, tuple)) or not all(isinstance(a, str) for a in real_axioms):
            raise FalsifierLeanCheckError(f"Malformed real_axioms list: {real_axioms!r}")
        bad_real = sorted(set(real_axioms) - STANDARD_AXIOMS)
        if bad_real:
            raise FalsifierLeanCheckError(
                f"Concrete Real bridge depends on non-standard axioms: {bad_real}"
            )


def _run_lean(
    lean: Path,
    lean_paths: Sequence[Path],
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    path_str = os.pathsep.join(str(p) for p in lean_paths)
    try:
        proc = subprocess.run(
            [str(lean), *args],
            env={**os.environ, "LEAN_PATH": path_str, **(env or {})},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            timeout=TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FalsifierLeanCheckError(f"Lean v{LEAN_VERSION} timed out after {TIMEOUT_S} s") from exc
    except OSError as exc:
        raise FalsifierLeanCheckError(f"Failed to execute Lean binary: {exc}") from exc
    return proc.returncode, proc.stdout


def _parse_print_axioms(output: str, decl_name: str) -> list[str]:
    escaped = re.escape(f"'{decl_name}'")
    no_ax = re.findall(rf"^{escaped} does not depend on any axioms\s*$", output, re.M)
    with_ax = re.findall(rf"^{escaped} depends on axioms: \[([^\]]*)\]", output, re.M)
    if len(no_ax) + len(with_ax) != 1:
        raise FalsifierLeanCheckError(
            f"Could not parse #print axioms output for {decl_name}: {output[:400]}"
        )
    if no_ax:
        return []
    return sorted(a.strip() for a in with_ax[0].split(",") if a.strip())


def _run_check_closure(
    lean: Path,
    lean_paths: Sequence[Path],
    targets: Sequence[tuple[Path, str]],
) -> list[dict[str, Any]]:
    cli_args = ["--run", str(LEAN_DIR / "CheckClosure.lean")]
    for path, decl in targets:
        cli_args.extend([str(path), decl])
    code, out = _run_lean(lean, lean_paths, cli_args)
    try:
        verdicts = [json.loads(line) for line in out.split("\n") if line.strip()]
    except ValueError as exc:
        raise FalsifierLeanCheckError(
            f"CheckClosure.lean produced non-JSON output (code {code}): {out[:400]}"
        ) from exc
    if not verdicts:
        raise FalsifierLeanCheckError(f"CheckClosure.lean returned no verdicts (code {code}): {out[:400]}")
    for v in verdicts:
        if not isinstance(v, dict) or v.get("accepted") is not True:
            thm = v.get("theorem") if isinstance(v, dict) else "<unknown>"
            reason = v.get("reason") if isinstance(v, dict) else str(v)
            raise FalsifierLeanCheckError(f"Lean kernel REJECTED {thm}: {reason}"[:600])
    if code != 0 or len(verdicts) != len(targets):
        raise FalsifierLeanCheckError(
            f"CheckClosure.lean stopped with code {code} ({len(verdicts)} of {len(targets)} verdicts)"
        )
    for verdict, (_, expected_decl) in zip(verdicts, targets):
        assert_lean_v437_verdict_clean(verdict, expected_decl)
    return verdicts


def _resolve_mathlib_libs(mathlib_dir: Path) -> list[Path]:
    try:
        libs = mathlib_folders(mathlib_dir.resolve())
    except LeanCheckError as exc:
        raise FalsifierLeanCheckError(str(exc)) from exc
    built = mathlib_dir.resolve() / ".lake" / "build" / "lib" / "lean"
    if not (built / REAL_POW_OLEAN).is_file():
        raise FalsifierLeanCheckError(
            "Mathlib Pow/Real is not built there (lake exe cache get Mathlib/Analysis/SpecialFunctions/Pow/Real.lean)"
        )
    return libs


def verify_falsifier_closure_with_lean(
    ndjson_text: str,
    decl_name: str,
    *,
    check_rat: bool = False,
    lean_bin: Path | None = None,
    mathlib_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify a pure-`CIC_0` falsifier NDJSON closure with stock Lean v4.37.0 and optional Q/R bridges."""
    if not decl_name or not decl_name.strip():
        raise FalsifierLeanCheckError("decl_name must be a non-empty Lean declaration name")

    # Stage 1: Primitive equation audit (fail closed on redefined Nat/Bool or string literals)
    primitives = prepare_primitive_audit(ndjson_text)
    if primitives.violations:
        raise FalsifierLeanCheckError(f"kernel primitives REJECTED {decl_name}: {primitives.violations}")
    if primitives.string_text:
        raise FalsifierLeanCheckError(f"{decl_name}: closures with string literals are not accepted")

    try:
        lean = locate_lean(lean_bin)
    except LeanCheckError as exc:
        raise FalsifierLeanCheckError(str(exc)) from exc

    mathlib_libs = _resolve_mathlib_libs(mathlib_dir) if mathlib_dir is not None else []

    with tempfile.TemporaryDirectory(prefix="pp-falsifier-lean-") as td:
        build_dir = Path(td)
        lean_paths = [*mathlib_libs, build_dir]

        # Compile ClosureReader.olean (and OrdRing.olean when Mathlib is requested)
        modules = ["ClosureReader"] + (["OrdRing"] if mathlib_libs else [])
        for mod in modules:
            code, out = _run_lean(
                lean,
                lean_paths,
                [f"--root={LEAN_DIR}", "-o", str(build_dir / f"{mod}.olean"), str(LEAN_DIR / f"{mod}.lean")],
            )
            if code != 0:
                raise FalsifierLeanCheckError(f"Lean v{LEAN_VERSION} failed to compile {mod}.lean: {out[:400]}")

        closure_path = build_dir / "closure.ndjson"
        closure_path.write_text(primitives.kernel_text, encoding="utf-8", newline="\n")

        # Stage 2: Empty-environment CheckClosure.lean (audit equations if any + target closure)
        targets: list[tuple[Path, str]] = []
        if primitives.audit_targets:
            audit_path = build_dir / "audit.ndjson"
            audit_path.write_text(primitives.audit_text, encoding="utf-8", newline="\n")
            targets.append((audit_path, primitives.audit_targets[-1]))
        targets.append((closure_path, decl_name))

        verdicts = _run_check_closure(lean, lean_paths, targets)
        if primitives.audit_targets:
            audit_verdict, proof_verdict = verdicts[0], verdicts[1]
            audit_equations = int(audit_verdict.get("theorems", 0))
        else:
            proof_verdict = verdicts[0]
            audit_equations = 0

        # Stage 3 (optional): Zero-Mathlib concrete Rat instantiation via RatFalsifier.lean
        rat_bridge_verified = False
        rat_axioms: list[str] | None = None
        if check_rat:
            code, out = _run_lean(
                lean,
                [build_dir],
                [str(LEAN_DIR / "RatFalsifier.lean")],
                env={"FALSIFIER_FILE": str(closure_path), "FALSIFIER_DECL": decl_name},
            )
            if code != 0:
                raise FalsifierLeanCheckError(
                    f"RatFalsifier.lean REJECTED {decl_name} (code {code}): {out[:500]}"
                )
            rat_axioms = _parse_print_axioms(out, "RatFalsifier.concrete_disproof")
            bad_rat = sorted(set(rat_axioms) - STANDARD_AXIOMS)
            if bad_rat:
                raise FalsifierLeanCheckError(
                    f"RatFalsifier.concrete_disproof assumes non-standard axioms: {bad_rat}"
                )
            rat_bridge_verified = True

        # Stage 4 (optional): Mathlib ℝ instantiation via RealFalsifier.lean
        real_bridge_verified = False
        real_axioms: list[str] | None = None
        if mathlib_libs:
            stmt_str = str(proof_verdict.get("statement", ""))
            real_mode = "yoshida4" if ("Yoshida4" in decl_name or "Yoshida4RefutationClaim" in stmt_str) else "ordring"
            code, out = _run_lean(
                lean,
                lean_paths,
                [str(LEAN_DIR / "RealFalsifier.lean")],
                env={
                    "FALSIFIER_FILE": str(closure_path),
                    "FALSIFIER_DECL": decl_name,
                    "FALSIFIER_MODE": real_mode,
                },
            )
            if code != 0:
                raise FalsifierLeanCheckError(
                    f"RealFalsifier.lean REJECTED {decl_name} (code {code}): {out[:500]}"
                )
            real_axioms = _parse_print_axioms(out, "RealFalsifier.concrete_disproof")
            bad_real = sorted(set(real_axioms) - STANDARD_AXIOMS)
            if bad_real:
                raise FalsifierLeanCheckError(
                    f"RealFalsifier.concrete_disproof assumes non-standard axioms: {bad_real}"
                )
            real_bridge_verified = True

    receipt: dict[str, Any] = {
        "schema": SCHEMA_FALSIFIER_LEAN_CHECK,
        "kernel_authority": KERNEL_AUTHORITY,
        "lean": str(proof_verdict["lean"]),
        "lean_version": str(proof_verdict["lean"]),
        "lean_commit": str(proof_verdict.get("lean_commit", "")),
        "accepted": True,
        "axioms": list(proof_verdict["axioms"]),
        "bool_universe_parameters": proof_verdict["bool_universe_parameters"],
        "kernel_ms": int(proof_verdict["kernel_ms"]),
        "records": int(proof_verdict["records"]),
        "constants": int(proof_verdict["constants"]),
        "theorems": int(proof_verdict["theorems"]),
        "theorem": str(proof_verdict["theorem"]),
        "statement": str(proof_verdict["statement"]),
        "checked_sha256": hashlib.sha256(primitives.kernel_text.encode("utf-8")).hexdigest(),
        "arithmetic_equations": audit_equations,
        "primitive_law_checked": list(primitives.law_checked),
        "rat_bridge_verified": rat_bridge_verified,
        "rat_axioms": rat_axioms,
        "real_bridge_verified": real_bridge_verified,
        "real_axioms": real_axioms,
    }
    assert_lean_v437_verdict_clean(receipt, decl_name)
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="falsifier_lean_check_receipt")
    return receipt


def _read_closure_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify a ForgeFalsifier CIC_0 NDJSON closure with stock Lean v4.37.0 and optional Q/R bridges."
    )
    ap.add_argument("--closure", required=True, help="Path to .ndjson or .ndjson.gz closure file")
    ap.add_argument("--decl", required=True, help="Target Lean refutation declaration name")
    ap.add_argument("--check-rat", action="store_true", help="Also run zero-Mathlib RatFalsifier.lean bridge")
    ap.add_argument("--lean", default="", help=f"Path to pinned Lean v{LEAN_VERSION} executable")
    ap.add_argument("--mathlib", default="", help=f"Path to built Mathlib v{LEAN_VERSION} checkout for ℝ bridge")
    args = ap.parse_args(argv)

    try:
        ndjson_text = _read_closure_text(Path(args.closure))
        receipt = verify_falsifier_closure_with_lean(
            ndjson_text,
            args.decl,
            check_rat=bool(args.check_rat),
            lean_bin=Path(args.lean) if args.lean else None,
            mathlib_dir=Path(args.mathlib).resolve() if args.mathlib else None,
        )
    except (FalsifierLeanCheckError, OSError, UnicodeDecodeError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
