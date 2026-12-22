#!/usr/bin/env python3
"""A second opinion on the closed-loop theorems, from the kernel of Lean v4.37.0.

``forge/lifted_theory.py`` writes the proof files and has ``nanoda_lib`` check them. This module
gives the same files to Lean's own kernel, a separate implementation in C++:

    python -m forge.lean_check --dir out/lifted                  # needs Lean v4.37.0
    python -m forge.lean_check --dir out/lifted --mathlib PATH   # also over the real numbers

First each file is compared with the registered loop, as for ``nanoda_lib``. Lean then checks every
declaration of the file in an environment that starts out empty (``cic0/lean/CheckClosure.lean``).
Before that it checks the equations of ``Nat.add`` and the other functions that its kernel computes
natively, by name. It needs this no less than ``nanoda_lib``: a file with a fake ``Nat.add`` gets
false equations past Lean's kernel, too.

With a built Mathlib v4.37.0 the file is also loaded on top of Mathlib (``cic0/lean/RealLoops.lean``).
There it is checked against Lean's own ``Nat``, and its theorem is applied to the real numbers.

Standard library only, ``KERNEL_AUTHORITY == 0``: this module starts Lean and reports what it says.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from control.lifted_certificate import LiftedSystem
from control.lifted_systems import CERTIFIED_LOOPS
from forge.lifted_theory import LOOPS, PIN, PUBLISHED, ClaimMismatch, _one_line, compare_with_claim, theorem_name
from forge.nanoda_fastpath import NanodaFastPathError, read_closure_file
from guards.kernel_primitives import prepare_primitive_audit
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_LEAN_CHECK = "physproof-lean-check/v1"
LEAN_VERSION = "4.37.0"
LEAN_DIR = Path(__file__).resolve().parent / "cic0" / "lean"
TOOLCHAIN = Path(".elan") / "toolchains" / f"leanprover--lean4---v{LEAN_VERSION}" / "bin"
REAL_NUMBERS = Path("Mathlib") / "Basic" / "Real" / "Basic.olean"  # all that OrdRing.lean imports
# The axioms of Lean itself. Mathlib's real numbers need them; `sorryAx` or a new one must not appear.
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
TIMEOUT_S = 300


class LeanCheckError(ValueError):
    """Lean is missing, gave no usable answer, or does not accept a file."""


def lean_version(lean: Path) -> str:
    try:
        out = subprocess.run([str(lean), "--version"], capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = re.search(r"version ([^,\s]+)", out)
    return found.group(1) if found else ""


def locate_lean(given: Optional[Path] = None) -> Path:
    """The ``lean`` program of exactly the pinned version, as installed by elan or found in PATH."""
    in_path = shutil.which("lean")
    name = "lean.exe" if os.name == "nt" else "lean"
    candidates = [given] if given else [Path.home() / TOOLCHAIN / name, *([Path(in_path)] if in_path else [])]
    for lean in candidates:
        if lean_version(lean) == LEAN_VERSION:
            return lean
    raise LeanCheckError(f"no Lean {LEAN_VERSION} found (elan toolchain install leanprover/lean4:v{LEAN_VERSION})")


def mathlib_folders(mathlib: Path) -> List[Path]:
    """The folders with the compiled modules of a Mathlib checkout and of its dependencies."""
    built = Path(".lake") / "build" / "lib" / "lean"
    if not (mathlib / built / REAL_NUMBERS).is_file():
        raise LeanCheckError("Mathlib is not built there (lake exe cache get Mathlib/Basic/Real/Basic.lean)")
    toolchain = (mathlib / "lean-toolchain").read_text(encoding="utf-8").strip()
    if toolchain != f"leanprover/lean4:v{LEAN_VERSION}":
        raise LeanCheckError(f"this Mathlib belongs to {toolchain}")
    return [mathlib / built] + sorted(p for p in (mathlib / ".lake" / "packages").glob(f"*/{built.as_posix()}") if p.is_dir())


class LeanRunner:
    """Lean with the modules of ``cic0/lean``, compiled into a temporary folder."""

    def __init__(self, lean: Path, build: Path, mathlib: Optional[Path] = None):
        self.lean, self.build = lean, build
        self.libraries = mathlib_folders(mathlib) if mathlib else []
        for module in ["ClosureReader"] + (["OrdRing"] if mathlib else []):
            code, out = self.run(f"--root={LEAN_DIR}", "-o", str(build / f"{module}.olean"), str(LEAN_DIR / f"{module}.lean"))
            if code != 0:
                raise LeanCheckError(f"Lean does not compile {module}.lean: {out[:400]}")

    def run(self, *args: str, env: Optional[Mapping[str, str]] = None) -> tuple[int, str]:
        path = os.pathsep.join(str(p) for p in [*self.libraries, self.build])
        try:
            proc = subprocess.run(
                [str(self.lean), *args], env={**os.environ, "LEAN_PATH": path, **(env or {})}, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", timeout=TIMEOUT_S, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LeanCheckError(f"Lean gave no answer in {TIMEOUT_S} s") from exc
        return proc.returncode, proc.stdout

    def check(self, files: Sequence[tuple[Path, str]]) -> List[Dict[str, Any]]:
        """Check complete closures, each in an empty environment. Raises unless all are accepted."""
        args = [str(x) for pair in files for x in pair]
        code, out = self.run("--run", str(LEAN_DIR / "CheckClosure.lean"), *args)
        try:
            verdicts = [json.loads(line) for line in out.split("\n") if line.strip()]
            refused = [v for v in verdicts if v["accepted"] is not True]
        except (ValueError, LookupError, TypeError) as exc:
            raise LeanCheckError(f"Lean stopped with code {code}: {out[:400]}") from exc
        if refused:
            raise LeanCheckError(f"Lean's kernel REJECTED {refused[0].get('theorem')}: {refused[0].get('reason')}"[:600])
        if code != 0 or [v.get("theorem") for v in verdicts] != [theorem for _, theorem in files]:
            raise LeanCheckError(f"Lean stopped with code {code} after {len(verdicts)} of {len(files)} files")
        for v in verdicts:
            # None: a file without Bool
            if v.get("axioms") != [] or v.get("bool_universe_parameters") not in (0, None) or v.get("lean") != LEAN_VERSION:
                raise LeanCheckError(f"unexpected answer about {v['theorem']}: {json.dumps(v)[:400]}")
        return verdicts

    def real_theorem_axioms(self, path: Path) -> List[str]:
        """Prove the claim of ``<loop>.ndjson`` over the real numbers; the axioms of that theorem."""
        code, out = self.run(str(LEAN_DIR / "RealLoops.lean"), env={"LIFTED_FILE": str(path)})
        name = re.escape(f"'RealLoops.{path.stem}'")
        found = re.findall(rf"^{name} depends on axioms: \[([^\]]*)\]", out, re.M)
        if code != 0 or len(found) != 1:
            raise LeanCheckError(f"no theorem about the real numbers (code {code}): {out[:400]}")
        axioms = sorted(a.strip() for a in found[0].split(","))
        if not set(axioms) <= STANDARD_AXIOMS:
            raise LeanCheckError(f"the theorem about the real numbers assumes {sorted(set(axioms) - STANDARD_AXIOMS)}")
        return axioms


def check_file(runner: LeanRunner, path: Path, loop: str, system: Optional[LiftedSystem] = None) -> Dict[str, Any]:
    """Does Lean accept this file, and does it prove the claim about ``loop``? A receipt, or an error."""
    text = read_closure_file(path)[1]
    claim = compare_with_claim(text, system or CERTIFIED_LOOPS[loop](), loop)
    primitives = prepare_primitive_audit(text)
    if primitives.violations:
        raise LeanCheckError(f"kernel primitives REJECTED {loop}: {primitives.violations}")
    if primitives.string_text:  # Lean would have to check this, too, but ClosureReader.lean cannot read strings
        raise LeanCheckError(f"{loop}: files with string literals are not accepted")
    with tempfile.TemporaryDirectory(prefix="pp-lean-") as td:
        audit, closure = Path(td) / "audit.ndjson", Path(td) / f"{loop}.ndjson"
        audit.write_text(primitives.audit_text, encoding="utf-8", newline="\n")
        closure.write_text(primitives.kernel_text, encoding="utf-8", newline="\n")
        equations, proof = runner.check([(audit, primitives.audit_targets[-1]), (closure, theorem_name(loop))])
        if proof["statement"] != f"Lifted.Claim {LOOPS}.{loop}.system":
            raise LeanCheckError(f"{loop}: Lean reads another statement: {proof['statement'][:200]}")
        real = {"theorem": f"RealLoops.{loop}", "axioms": runner.real_theorem_axioms(closure)} if runner.libraries else None
    receipt = {
        "schema": SCHEMA_LEAN_CHECK,
        "kernel_authority": KERNEL_AUTHORITY,
        "loop": loop,
        **{key: proof[key] for key in (
            "lean", "lean_commit", "theorem", "statement", "axioms", "constants", "theorems", "bool_universe_parameters", "kernel_ms",
        )},
        "checked_sha256": hashlib.sha256(primitives.kernel_text.encode("utf-8")).hexdigest(),
        "arithmetic_equations": equations["theorems"],
        PIN: claim[PIN],
        "real_numbers": real,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="lean_check_receipt")
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check the closed-loop theorems with Lean's own kernel.")
    ap.add_argument("--dir", default="out/lifted", help="folder with the files of python -m forge.lifted_theory")
    ap.add_argument("--loop", default="all", choices=["all", *CERTIFIED_LOOPS])
    ap.add_argument("--lean", default="", help=f"the lean program of version {LEAN_VERSION}")
    ap.add_argument("--mathlib", default="", help=f"a built Mathlib v{LEAN_VERSION}, to prove the claims over the real numbers")
    args = ap.parse_args(argv)
    loops = list(CERTIFIED_LOOPS) if args.loop == "all" else [args.loop]
    folder, good = Path(args.dir), 0
    with tempfile.TemporaryDirectory(prefix="pp-lean-build-") as build:
        try:
            runner = LeanRunner(
                locate_lean(Path(args.lean) if args.lean else None), Path(build), Path(args.mathlib).resolve() if args.mathlib else None
            )
        except (LeanCheckError, OSError) as exc:
            ap.error(str(exc))
        print(f"{'loop':<24}{'Lean kernel':<18}{'fingerprint':<18}{'published claim':<18}real numbers", flush=True)
        with ProcessPoolExecutor(min(len(loops), os.cpu_count() or 1)) as pool:
            jobs = {loop: pool.submit(check_file, runner, folder / f"{loop}.ndjson", loop) for loop in loops}
            for loop, job in jobs.items():
                details = folder / f"{loop}.lean_check.json"
                details.unlink(missing_ok=True)  # it would describe an older check
                try:
                    receipt = job.result()
                except (ClaimMismatch, LeanCheckError, NanodaFastPathError) as exc:
                    print(f"{loop:<24}REJECTED  {_one_line(exc)}", file=sys.stderr, flush=True)
                    continue
                details.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
                same = receipt[PIN] == PUBLISHED.get(loop)
                good += same
                real = f"proved ({', '.join(receipt['real_numbers']['axioms'])})" if receipt["real_numbers"] else "not checked"
                verdict = f"accepted ({receipt['kernel_ms'] / 1000:.1f} s)"
                print(f"{loop:<24}{verdict:<18}{receipt[PIN][:16]:<18}{'yes' if same else 'NO':<18}{real}", flush=True)
    print(f"Accepted by Lean {LEAN_VERSION} without axioms, with the published claim: {good} of {len(loops)}.")
    return 0 if good == len(loops) else 1


if __name__ == "__main__":
    raise SystemExit(main())
