#!/usr/bin/env python3
"""Turn a lifted certificate into a Lean kernel theorem about the closed loop.

``forge/cic0/theory/*.cic0`` proves once and for all, without axioms,

    Lifted.safe_of_check : for all S C, check S C = true -> Claim S

This module compiles that theory, writes a concrete system and certificate next to it as
plain data, and states ``Claim system``. The proof is ``safe_of_check system certificate rfl``:
to accept it, the kernel has to run the checker itself.

A kernel only says that a file proves what the file states. Whether that is the claim about
*our* loop is a separate question, and one that a file with the right theorem name but typed-in
numbers fails. ``check_loop_file`` therefore writes the statement again from the registered
loop, compares it with the file, and only then asks the kernel.

    python -m forge.lifted_theory --loop quadrotor3d12d --out-dir out     # search, write, check
    python -m forge.lifted_theory --loop quadrotor3d12d --check FILE      # check a given file

Both print one line per loop. The exit code is 0 only if the kernel accepts every loop and each
claim is the published one.

Standard library only, ``KERNEL_AUTHORITY == 0``: the output is a ``lean4export`` file that
means nothing until an independent kernel accepts it (``forge/nanoda_fastpath.py``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from control.lifted_certificate import Certificate, LiftedSystem, Op, Proof, Row, Step, Term, balanced
from control.lifted_search import SearchFailure, find_certificate
from control.lifted_systems import CERTIFIED_LOOPS
from forge.cic0.core import L1, Decl, Env, Expr, app, const, lit
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.nanoda_fastpath import (
    UNREADABLE, NanodaFastPathError, locate_kernel, read_closure_file, verify_cic0_closure_with_nanoda,
)
from guards.ndjson_pin import audit_closure, compare_challenge_closures, parse_ndjson_lines

KERNEL_AUTHORITY = 0
THEORY_DIR = Path(__file__).resolve().parent / "cic0" / "theory"
THEORY_FILES = ("base", "algebra", "system", "forms", "checker", "soundness")
THEOREM = "Lifted.safe_of_check"
LOOPS = "Lifted.Loops"
PIN = "kernel_statement_and_type_cone_sha256"

# The claims of docs/research/lifted_closed_loop_theorems_receipt.md. A changed weight, plant constant,
# region, limit, rate or definition changes a fingerprint; a different proof of the same claim does not.
PUBLISHED = {
    "quadrotor6d": "a65e886ef17cafcc1ddbe540e90f7b03d5a7b92165e8e2018c0087669ae46aec",
    "symplectic4d": "e471df01823bf321e63c262afd810fa30d7e7ad1eaaefffc076a26aaf7bd4d7c",
    "lindblad2q4d": "a8899c9df177ae8be074a862b5e6c13f42bd5509e5d3600bda02438d1ac178f9",
    "cartpole4d": "cdd808848d92c6a6aae5bdc2499b01d19f96ef0cda55ecf0bc3e6f16a1a9a08d",
    "plaquette4q8d": "5224ff087f21788d5b9aaafaba499c81b9813586bef1a3cc68b0c792c1b9fefb",
    "plaquette4q8d_robust": "871a4d5a29c25483c348e571e08402a4928722495c9d1bd3eb5b7b44cdef05cd",
    "plaquette4q8d_strict": "568985e05daa2734138f6c066f3371ca6411a298207c007671c049a3038586f8",
    "quadrotor3d12d": "3ac8167e63c7ea3ae251f4f517a9719cfbb9e7e95a161ca30d6b78359845b5e1",
    "quadrotor3d12d_robust": "e51ecc7e3fbe009d4e19460835aed0660eaff3e1b0c2c540a37a74c652253f7e",
    "quadrotor3d12d_strict": "73d2842bb7fb9f2dbc7ada77069c4cee8fdd0e21ce46b4fef1b83e30841172d7",
}


@lru_cache(maxsize=1)
def compiled_theory() -> Elaborator:
    """Elaborate the theory files (about a second); shared by all certificates of a run."""
    el = Elaborator()
    for name in THEORY_FILES:
        el.load((THEORY_DIR / f"{name}.cic0").read_text(encoding="utf-8"))
    return el


# ---------------------------------------------------------------------------
# Python data -> kernel terms
# ---------------------------------------------------------------------------
def _c(name: str, *args: Expr) -> Expr:
    return app(const(f"Lifted.{name}"), *args)


def _pair(v: int) -> List[Expr]:
    """An integer as (positive part, negative part)."""
    return [lit(max(v, 0)), lit(max(-v, 0))]


def _list(kind: str, items: Sequence[Expr]) -> Expr:
    t = _c(f"{kind}.nil")
    for x in reversed(items):
        t = _c(f"{kind}.cons", x, t)
    return t


def row_term(row: Row) -> Expr:
    t = _c("Row.nil")
    for i, v in reversed(row):
        t = _c("Row.cons", lit(i), *_pair(v), t)
    return t


def op_term(op: Op) -> Expr:
    if op.kind == "relu":
        return _c("Op.relu", row_term(op.a))
    if op.kind == "mul":
        return _c("Op.mul", row_term(op.a), row_term(op.b))
    return _c("Op.inp", *_pair(op.lo), *_pair(op.hi))


def system_term(s: LiftedSystem) -> Expr:
    rows = lambda rs: _list("Rows", [row_term(r) for r in rs])
    return _c(
        "Sys.mk", lit(s.n), lit(s.e), _list("Ops", [op_term(o) for o in s.ops]), rows(s.out), rows(s.p),
        lit(s.c), lit(s.eps), lit(s.rn), lit(s.m), rows(s.safe),
    )


def _pf(t: Term) -> Expr:
    kind = t[0]
    if kind == "sq":
        return _c("Pf.sq", lit(t[1]), row_term(t[2]))
    if kind == "ez":
        return _c("Pf.ez", *_pair(t[1]), lit(t[2]))
    return _c(f"Pf.{kind}", *(lit(v) for v in t[1:]))


def proof_term(p: Proof) -> Expr:
    body = balanced([_pf(t) for t in p.terms], lambda a, b: _c("Pf.add", a, b), _c("Pf.nil"))
    return _c("Prf.mk", lit(p.k), lit(p.b), lit(p.w), body)


def step_term(s: Step) -> Expr:
    if s.kind == "lin":
        return _c("Step.lin", row_term(s.g), proof_term(s.proofs[0]))
    return _c("Step.rng", lit(s.i), *_pair(s.lo), *_pair(s.hi), *(proof_term(p) for p in s.proofs))


def certificate_term(c: Certificate) -> Expr:
    return _c(
        "Cert.mk", _list("Steps", [step_term(s) for s in c.steps]), proof_term(c.main),
        _list("Prfs", [proof_term(p) for p in c.safe]),
    )


def theorem_name(loop: str) -> str:
    return f"{LOOPS}.{loop}.safe"


def _with_system(system: LiftedSystem, loop: Optional[str]) -> tuple[Env, str]:
    theory = compiled_theory().env
    env = Env(dict(theory.decls), list(theory.order), dict(theory.implicit))
    base = f"{LOOPS}.{loop or system.name}"
    env.add(Decl("def", f"{base}.system", (), const("Lifted.Sys"), system_term(system), height=1))
    return env, base


def export_certificate(system: LiftedSystem, cert: Certificate, loop: Optional[str] = None) -> str:
    """The complete ``lean4export`` closure of ``Claim system``. The kernel does all checking."""
    env, base = _with_system(system, loop)
    env.add(Decl("def", f"{base}.certificate", (), const("Lifted.Cert"), certificate_term(cert), height=1))
    s, c = const(f"{base}.system"), const(f"{base}.certificate")
    accepted = app(const("Eq.refl", [L1]), const("Bool"), const("Bool.true"))
    env.add(Decl("thm", f"{base}.safe", (), _c("Claim", s), _c("safe_of_check", s, c, accepted)))
    return export_closure(env, [f"{base}.safe"])


def export_claim(system: LiftedSystem, loop: Optional[str] = None) -> str:
    """Only the statement (as an ``axiom`` record, for comparison; never evidence of anything)."""
    env, base = _with_system(system, loop)
    env.add(Decl("axiom", f"{base}.safe", (), _c("Claim", const(f"{base}.system"))))
    return export_closure(env, [f"{base}.safe"])


def statement_pin(system: LiftedSystem, loop: Optional[str] = None) -> str:
    """Fingerprint of the claim and of every definition it uses. It does not depend on the proof."""
    empty = Certificate((), Proof(0, 0, 0, ()), ())
    text = export_certificate(system, empty, loop)
    return audit_closure(text.split("\n"), theorem_name(loop or system.name), tier="zero_axiom")[PIN]


def export_theory() -> str:
    """The closure of the general theorem alone."""
    return export_closure(compiled_theory().env, [THEOREM])


# ---------------------------------------------------------------------------
# Building and checking the registered loops
# ---------------------------------------------------------------------------
class ClaimMismatch(ValueError):
    """The file proves something else than the claim about the registered loop."""


def compare_with_claim(text: str, system: LiftedSystem, loop: str) -> Dict[str, Any]:
    """Compare the statement of a closure, and all definitions it uses, with the registered loop."""
    claim = parse_ndjson_lines(export_claim(system, loop).split("\n"))
    try:
        given = parse_ndjson_lines(text.split("\n"))
    except UNREADABLE as exc:
        raise ClaimMismatch(f"{loop}: not a lean4export closure: {exc}"[:400]) from exc
    ok, report = compare_challenge_closures(claim, given, theorem_name(loop), tier="zero_axiom")
    if not ok:
        raise ClaimMismatch(f"{loop}: {report['errors']}")
    return report


def check_loop_file(path: Path, loop: str, system: Optional[LiftedSystem] = None, kernel_wasm: Optional[Path] = None) -> Dict[str, Any]:
    """Does this file prove the claim about ``loop``? Returns the kernel receipt or raises."""
    text = read_closure_file(Path(path))[1]
    claim = compare_with_claim(text, system or CERTIFIED_LOOPS[loop](), loop)
    receipt = verify_cic0_closure_with_nanoda(Path(path), theorem_name(loop), kernel_wasm_path=kernel_wasm)
    if receipt[PIN] != claim[PIN]:
        raise ClaimMismatch(f"{loop}: the file changed while it was being checked")
    return receipt


def build_loop(loop: str, out_dir: Path, kernel_wasm: Optional[Path] = None) -> Dict[str, Any]:
    """Search a certificate, write it as a theorem, and have the kernel check the file.

    If the kernel accepts it, the details are written next to it as ``<loop>.receipt.json``."""
    path = Path(out_dir) / f"{loop}.ndjson"
    details = path.with_suffix(".receipt.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    details.unlink(missing_ok=True)  # it would describe an older file
    t0 = time.perf_counter()
    system = CERTIFIED_LOOPS[loop]()
    cert = find_certificate(system)
    t1 = time.perf_counter()
    path.write_text(export_certificate(system, cert, loop), encoding="utf-8", newline="\n")
    receipt = check_loop_file(path, loop, system, kernel_wasm)
    identities = 1 + len(cert.safe) + sum(len(step.proofs) for step in cert.steps)
    receipt = {"loop": loop, "file": path.name, "search_s": round(t1 - t0, 1), "integer_identities": identities, **receipt}
    details.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


def _one_line(message: object) -> str:
    """A message can quote the checked file, and a line break in it must not look like another result."""
    return "".join(c if c.isprintable() else " " for c in str(message))


def print_results(results: Dict[str, Callable[[], Dict[str, Any]]]) -> bool:
    """One line per loop as soon as its receipt is there. True if all are accepted and as published."""
    print(f"{'loop':<24}{'kernel':<18}{'fingerprint':<18}published claim", flush=True)
    accepted = published = 0
    for loop, receipt_of in results.items():
        try:
            receipt = receipt_of()
        except (ClaimMismatch, NanodaFastPathError, SearchFailure) as exc:
            print(f"{loop:<24}REJECTED  {_one_line(exc)}", file=sys.stderr, flush=True)
            continue
        same = receipt[PIN] == PUBLISHED.get(loop)
        accepted, published = accepted + 1, published + same
        verdict = f"accepted ({receipt['wasm_elapsed_ms'] / 1000:.1f} s)"
        print(f"{loop:<24}{verdict:<18}{receipt[PIN][:16]:<18}{'yes' if same else 'NO'}", flush=True)
    total = len(results)
    print(f"Accepted without axioms: {accepted} of {total}. Same claim as published: {published} of {total}.", flush=True)
    if published < accepted:
        print("NO means: a loop or the theory in this checkout differs from the published one.", file=sys.stderr)
    return accepted == published == total


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Kernel-checked safety theorems for the registered closed loops.")
    ap.add_argument("--loop", default="all", choices=["all", *CERTIFIED_LOOPS])
    ap.add_argument("--check", default="", help="check this .ndjson file against the claim instead of building one")
    ap.add_argument("--out-dir", default="out/lifted", help="folder for the proof files and their receipts")
    ap.add_argument("--kernel-wasm", default="")
    args = ap.parse_args(argv)
    wasm = Path(args.kernel_wasm) if args.kernel_wasm else None
    if args.check:
        if args.loop == "all":
            ap.error("--check needs --loop NAME")
        check = partial(check_loop_file, Path(args.check), args.loop, kernel_wasm=wasm)
        return 0 if print_results({args.loop: check}) else 1
    try:
        locate_kernel(wasm)  # better now than after the search
    except NanodaFastPathError as exc:
        ap.error(str(exc))
    loops = list(CERTIFIED_LOOPS) if args.loop == "all" else [args.loop]
    print("Searching, writing and checking the proofs. This can take a minute.", flush=True)
    with ProcessPoolExecutor(len(loops)) as pool:
        jobs = {loop: pool.submit(build_loop, loop, Path(args.out_dir), wasm) for loop in loops}
        ok = print_results({loop: job.result for loop, job in jobs.items()})
    print(f"Proofs (.ndjson) and details (.receipt.json): {args.out_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
