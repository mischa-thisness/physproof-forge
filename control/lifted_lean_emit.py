#!/usr/bin/env python3
"""Deterministic stdlib emitter turning a lifted system and certificate into Lean 4 data.

Generates plain Lean 4 definitions (`Lifted.Sys` and `Lifted.Cert`) matching the exact types
of ``forge/cic0/theory/`` and ``forge/cic0/lean/CartPoleClosedLoop.lean``. Strictly standard
library only, zero floating point, and ``KERNEL_AUTHORITY == 0``: emitted data has zero proof
authority until Lean v4.37.0's kernel evaluates ``Lifted.check system cert = true``.
"""
from __future__ import annotations

from typing import List, Sequence

from control.lifted_certificate import (
    Certificate,
    LiftedSystem,
    Op,
    Proof,
    Row,
    Step,
    Term,
    balanced,
    explain_check,
)

KERNEL_AUTHORITY = 0


def _pair(v: int) -> str:
    return f"{max(v, 0)} {max(-v, 0)}"


def format_row(row: Row) -> str:
    out = "Row.nil"
    for i, v in reversed(row):
        out = f"(Row.cons {i} {_pair(v)} {out})"
    return out


def format_rows(rows: Sequence[Row], indent: str = "  ") -> str:
    if not rows:
        return "Rows.nil"
    lines = []
    for r in rows:
        lines.append(f"{indent}(Rows.cons {format_row(r)}")
    return "\n".join(lines) + f"\n{indent}Rows.nil" + ")" * len(rows)


def format_op(op: Op) -> str:
    if op.kind == "relu":
        return f"(Op.relu {format_row(op.a)})"
    if op.kind == "mul":
        return f"(Op.mul {format_row(op.a)} {format_row(op.b)})"
    return f"(Op.inp {_pair(op.lo)} {_pair(op.hi)})"


def format_ops(ops: Sequence[Op], indent: str = "  ") -> str:
    if not ops:
        return "Ops.nil"
    lines = [f"{indent}(Ops.cons {format_op(o)}" for o in ops]
    return "\n".join(lines) + f"\n{indent}Ops.nil" + ")" * len(ops)


def format_term(t: Term) -> str:
    kind = t[0]
    if kind == "sq":
        return f"(Pf.sq {t[1]} {format_row(t[2])})"
    if kind == "ez":
        return f"(Pf.ez {_pair(t[1])} {t[2]})"
    if kind == "gg":
        return f"(Pf.gg {t[1]} {t[2]} {t[3]})"
    if kind == "hh":
        return f"(Pf.hh {t[1]} {t[2]})"
    raise ValueError(f"unknown term kind {kind!r}")


def format_pf_balanced(terms: Sequence[Term]) -> str:
    if not terms:
        return "Pf.nil"
    items = [format_term(t) for t in terms]
    return balanced(items, lambda a, b: f"(Pf.add {a} {b})", "Pf.nil")


def emit_sys_lean(system: LiftedSystem, name: str = "cartpoleSys") -> str:
    """Emit a deterministic Lean 4 `def <name> : Lifted.Sys`."""
    if system.n <= 0 or len(system.out) != system.n or len(system.p) != system.n:
        raise ValueError(
            f"invalid LiftedSystem dimensions: n={system.n}, len(out)={len(system.out)}, len(p)={len(system.p)}"
        )
    parts = [
        f"def {name} : Sys where",
        f"  n := {system.n}",
        f"  e := {system.e}",
        "  ops :=",
        format_ops(system.ops, "    "),
        "  next :=",
        format_rows(system.out, "    "),
        "  P :=",
        format_rows(system.p, "    "),
        f"  c := {system.c}",
        f"  eps := {system.eps}",
        f"  rn := {system.rn}",
        f"  m := {system.m}",
        "  safe :=",
        format_rows(system.safe, "    "),
    ]
    return "\n".join(parts) + "\n"


def _emit_prf_defs(prefix: str, proof: Proof, chunk_size: int = 32) -> tuple[List[str], str]:
    """Emit a `Prf` using balanced chunk helpers to keep Lean elaboration shallow and fast."""
    if len(proof.terms) <= chunk_size:
        body = format_pf_balanced(proof.terms)
        return [f"private def {prefix} : Prf := ⟨{proof.k}, {proof.b}, {proof.w}, {body}⟩"], prefix
    decls: List[str] = []
    chunk_names: List[str] = []
    for idx in range(0, len(proof.terms), chunk_size):
        cname = f"{prefix}_c{idx // chunk_size}"
        chunk_body = format_pf_balanced(proof.terms[idx : idx + chunk_size])
        decls.append(f"private def {cname} : Pf := {chunk_body}")
        chunk_names.append(cname)
    combined = balanced(chunk_names, lambda a, b: f"(Pf.add {a} {b})", "Pf.nil")
    decls.append(f"private def {prefix} : Prf := ⟨{proof.k}, {proof.b}, {proof.w}, {combined}⟩")
    return decls, prefix


def emit_cert_lean(system: LiftedSystem, cert: Certificate, prefix: str = "cartpole") -> str:
    """Emit a deterministic Lean 4 `def <prefix>Cert : Lifted.Cert` after checking it locally."""
    errors = explain_check(system, cert)
    if errors:
        raise ValueError(f"refusing to emit invalid certificate: {errors}")
    decls: List[str] = []
    step_names: List[str] = []
    for idx, step in enumerate(cert.steps):
        if step.kind == "lin":
            p_decls, p_name = _emit_prf_defs(f"{prefix}Step{idx}P", step.proofs[0])
            decls.extend(p_decls)
            sname = f"{prefix}Step{idx}"
            decls.append(f"private def {sname} : Step := Step.lin {format_row(step.g)} {p_name}")
            step_names.append(sname)
        elif step.kind == "rng":
            p1_decls, p1_name = _emit_prf_defs(f"{prefix}Step{idx}P1", step.proofs[0])
            p2_decls, p2_name = _emit_prf_defs(f"{prefix}Step{idx}P2", step.proofs[1])
            decls.extend(p1_decls)
            decls.extend(p2_decls)
            sname = f"{prefix}Step{idx}"
            decls.append(
                f"private def {sname} : Step := Step.rng {step.i} {_pair(step.lo)} {_pair(step.hi)} {p1_name} {p2_name}"
            )
            step_names.append(sname)
        else:
            raise ValueError(f"unknown step kind {step.kind!r}")

    steps_expr = "Steps.nil"
    for sname in reversed(step_names):
        steps_expr = f"(Steps.cons {sname} {steps_expr})"

    main_decls, main_name = _emit_prf_defs(f"{prefix}MainPrf", cert.main)
    decls.extend(main_decls)

    safe_names: List[str] = []
    for idx, sp in enumerate(cert.safe):
        s_decls, s_name = _emit_prf_defs(f"{prefix}Safe{idx}Prf", sp)
        decls.extend(s_decls)
        safe_names.append(s_name)

    safe_expr = "Prfs.nil"
    for s_name in reversed(safe_names):
        safe_expr = f"(Prfs.cons {s_name} {safe_expr})"

    decls.append(f"def {prefix}Cert : Cert := ⟨{steps_expr}, {main_name}, {safe_expr}⟩")
    return "\n".join(decls) + "\n"
