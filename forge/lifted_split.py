#!/usr/bin/env python3
"""Split-per-identity pure-CIC_0 certificate export and 3-axis browser verification.

Standard library only (`KERNEL_AUTHORITY == 0`). Leaves `forge/cic0/theory/*.cic0` and
`THEORY_PIN` completely unchanged.

For large lifted certificates whose monolithic `Lifted.safe_of_check` `.ndjson` proof exceeds
the browser verifier limits (`<= 25 MiB` raw, `<= 256 MB` single-threaded RAM, `<= 5,000 ms`
single-threaded verify), this module splits a certificate into:

  1. One standalone zero-axiom `.ndjson` file per quadratic identity (`id_step_*`, `id_main`,
     `id_safe_*`), each proving `Exists (fun p : Lifted.Prf => Lifted.proves ... p = Bool.true)`
     for ONLY that single identity (without carrying any other identity's `Prf` AST);
  2. One tiny zero-axiom `assembly.ndjson` file (~150-250 KB, `< 50 ms` verify) proving
     `Prop_0 -> ... -> Prop_{K-1} -> Lifted.Claim S` directly from `Lifted.safe_of_check`
     using `Lifted.band` and `Exists` elimination, with ZERO big-integer `fval` evaluation.

Fail-closed verification (`verify_split_bundle`) checks every identity file and `assembly.ndjson`
against recomputed statement pins (`compare_challenge_closures`) and unmodified `nanoda_lib`
`kernel.wasm`, and reports exact 3-axis browser compliance metrics.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from control.lifted_certificate import Certificate, LiftedSystem, Proof, Row, Step
from forge.cic0.core import L0, L1, Decl, Env, Expr, app, bvar, const, lam, lit, pi
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.lifted_theory import (
    LOOPS,
    PIN,
    ClaimMismatch,
    _c,
    _pair,
    compiled_theory,
    proof_term,
    row_term,
    statement_pin,
    system_term,
)
from forge.nanoda_fastpath import (
    UNREADABLE,
    NanodaFastPathError,
    locate_kernel,
    read_closure_file,
    verify_cic0_closure_with_nanoda,
)
from guards.ndjson_pin import compare_challenge_closures, parse_ndjson_lines
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_SPLIT_MANIFEST = "physproof-lifted-split-manifest/v1"
SCHEMA_SPLIT_RECEIPT = "physproof-lifted-split-receipt/v1"

# Browser single-threaded verification 3-axis limits (Charter / physproof-system AGENTS.md).
BROWSER_MAX_RAW_BYTES: int = 25 * 1024 * 1024  # 25 MiB
BROWSER_MAX_RAM_MB: float = 256.0              # 256 MB 1T peak RSS
BROWSER_MAX_VERIFY_MS: float = 5000.0          # 5,000 ms 1T verify

_SPLIT_HELPERS_CIC0 = """
namespace Lifted

theorem split_band_intro (a b : Bool) (ha : a = Bool.true) (hb : b = Bool.true) : band a b = Bool.true :=
  Eq.trans (congrArg (fun (x : Bool) => band x b) ha) hb

theorem split_exists_elim (P : Prf → Prop) (Q : Prop) (h : Exists P) (k : ∀ (p : Prf), P p → Q) : Q :=
  induction h with | intro w hw => k w hw

end Lifted
"""

_NODE_NANODA_RSS_RUNNER = r"""
const fs = require('node:fs');
const zlib = require('node:zlib');

(async () => {
  const [wasmPath, ndjsonPath, targetDecl] = process.argv.slice(1);
  const wasmBytes = fs.readFileSync(wasmPath);
  const rawStored = fs.readFileSync(ndjsonPath);
  const rawBytes = ndjsonPath.endsWith('.gz') ? zlib.gunzipSync(rawStored) : rawStored;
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
  const wasmMemMb = Math.round((memory.buffer.byteLength / (1024 * 1024)) * 100) / 100;
  const outPtr = Number(packed >> 32n);
  const outLen = Number(packed & 0xffffffffn);
  const report = JSON.parse(dec.decode(new Uint8Array(memory.buffer, outPtr, outLen).slice()));
  dealloc(inPtr, rawBytes.length);
  dealloc(tPtr, Math.max(1, tBytes.length));
  dealloc(outPtr, outLen);
  const rssMb = Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100;
  process.stdout.write(JSON.stringify({
    report,
    raw_bytes: rawBytes.length,
    stored_bytes: rawStored.length,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
    wasm_linear_mem_mb: wasmMemMb,
    process_rss_mb: rssMb,
  }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


class SplitBundleError(ClaimMismatch):
    """Fail-closed error when a split-per-identity certificate bundle is inconsistent or invalid."""


@dataclass(frozen=True)
class StepSkeleton:
    """Only the fact-side metadata of a certificate step (no `Prf` payload)."""

    kind: str
    g: Row = ()
    i: int = 0
    lo: int = 0
    hi: int = 0


def step_skeletons(cert: Certificate) -> Tuple[StepSkeleton, ...]:
    return tuple(StepSkeleton(s.kind, s.g, s.i, s.lo, s.hi) for s in cert.steps)


@lru_cache(maxsize=1)
def _compiled_split_theory() -> Env:
    """Clone `compiled_theory()` and elaborate the 2 tiny zero-axiom split helper lemmas."""
    base_env = compiled_theory().env
    el = Elaborator()
    el.env = Env(dict(base_env.decls), list(base_env.order), dict(base_env.implicit))
    el.load(_SPLIT_HELPERS_CIC0)
    return el.env


def _clone_env() -> Env:
    src = _compiled_split_theory()
    return Env(dict(src.decls), list(src.order), dict(src.implicit))


def _eq_bool_true(lhs: Expr) -> Expr:
    return app(const("Eq", [L1]), const("Bool"), lhs, const("Bool.true"))


def _refl_true() -> Expr:
    return app(const("Eq.refl", [L1]), const("Bool"), const("Bool.true"))


def _exists_prf(one: Expr, facts_expr: Expr, target_expr: Expr) -> Tuple[Expr, Expr]:
    """Return `(pred, Exists.{1} Lifted.Prf pred)` for `∃ p, proves one facts target p = true`."""
    proves_body = _eq_bool_true(_c("proves", one, facts_expr, target_expr, bvar(0)))
    pred = lam("p", const("Lifted.Prf"), proves_body)
    ex = app(const("Exists", [L1]), const("Lifted.Prf"), pred)
    return pred, ex


def _step_add_reduced(n_lit: Expr, facts_const: Expr, sk: StepSkeleton) -> Expr:
    """Exact iota-reduced `Lifted.stepAdd n F step` (independent of step's `Prf` fields)."""
    if sk.kind == "lin":
        return _c("Facts.cons", _c("Fact.ge", row_term(sk.g)), facts_const)
    f_at = _c("fnth", facts_const, lit(sk.i))
    lp, ln = _pair(sk.lo)
    hp, hn = _pair(sk.hi)
    f_abv = _c("Fact.ge", _c("above", n_lit, _c("va", f_at), lp, ln))
    f_blw = _c("Fact.ge", _c("below", n_lit, _c("va", f_at), hp, hn))
    f_sec = _c("Fact.qge", _c("sector", _c("vw", f_at), _c("vb", f_at), lp, ln, hp, hn))
    return _c("Facts.cons", f_abv, _c("Facts.cons", f_blw, _c("Facts.cons", f_sec, facts_const)))


def _add_shared_facts_chain(
    env: Env,
    system: LiftedSystem,
    skeletons: Sequence[StepSkeleton],
    base: str,
    up_to_stage: int,
) -> Tuple[Expr, List[Expr]]:
    """Declare `{base}.system` and `{base}.facts_0 .. facts_{up_to_stage}` cleanly."""
    s_name = f"{base}.system"
    env.add(Decl("def", s_name, (), const("Lifted.Sys"), system_term(system), height=1))
    s_ref = const(s_name)
    n_lit = lit(system.n)
    e_lit = lit(system.e)
    ops_ref = _c("Sys.ops", s_ref) if "Lifted.Sys.ops" in env.decls else None
    # Use the exact projection `opsFacts S.n S.e S.ops (Nat.succ S.n) (base S)` via `S` fields:
    # `Sys` is a structure, so `Lifted.Sys.ops` may not exist; use `system_term`'s field directly
    # via `Lifted.opsFacts n e ops (Nat.succ n) (Lifted.base S)` or `Lifted.opsFacts` on `proj`!
    from forge.cic0.core import proj

    s_n = proj("Lifted.Sys", 0, s_ref)
    s_e = proj("Lifted.Sys", 1, s_ref)
    s_ops = proj("Lifted.Sys", 2, s_ref)
    f0_expr = _c("opsFacts", s_n, s_e, s_ops, app(const("Nat.succ"), s_n), _c("base", s_ref))
    f0_name = f"{base}.facts_0"
    env.add(Decl("def", f0_name, (), const("Lifted.Facts"), f0_expr, height=2))
    facts_refs: List[Expr] = [const(f0_name)]
    for k in range(up_to_stage):
        fk_next_name = f"{base}.facts_{k + 1}"
        fk_next_expr = _step_add_reduced(s_n, facts_refs[k], skeletons[k])
        env.add(Decl("def", fk_next_name, (), const("Lifted.Facts"), fk_next_expr, height=3 + k))
        facts_refs.append(const(fk_next_name))
    return s_ref, facts_refs


@dataclass(frozen=True)
class IdentitySpec:
    """Descriptor for one split identity theorem in a certificate."""

    key: str
    kind: str  # "step_lin" | "step_rng_lo" | "step_rng_hi" | "main" | "safe"
    stage: int
    theorem_name: str
    target_builder: Any  # Callable[[Expr, Expr], Expr] taking (s_ref, facts_ref) -> Form


def _identity_specs(system: LiftedSystem, skeletons: Sequence[StepSkeleton], base: str) -> List[IdentitySpec]:
    from forge.cic0.core import proj

    specs: List[IdentitySpec] = []
    for k, sk in enumerate(skeletons):
        if sk.kind == "lin":
            g_row = row_term(sk.g)
            specs.append(
                IdentitySpec(
                    key=f"step_{k}",
                    kind="step_lin",
                    stage=k,
                    theorem_name=f"{base}.id_step_{k}",
                    target_builder=lambda s_ref, _f, g=g_row: _c("sym", g, _c("unitRow", proj("Lifted.Sys", 0, s_ref))),
                )
            )
        else:
            lp, ln = _pair(sk.lo)
            hp, hn = _pair(sk.hi)
            i_lit = lit(sk.i)
            specs.append(
                IdentitySpec(
                    key=f"step_{k}_lo",
                    kind="step_rng_lo",
                    stage=k,
                    theorem_name=f"{base}.id_step_{k}_lo",
                    target_builder=lambda s_ref, f_ref, ii=i_lit, a=lp, b=ln: _c(
                        "sym",
                        _c("above", proj("Lifted.Sys", 0, s_ref), _c("va", _c("fnth", f_ref, ii)), a, b),
                        _c("unitRow", proj("Lifted.Sys", 0, s_ref)),
                    ),
                )
            )
            specs.append(
                IdentitySpec(
                    key=f"step_{k}_hi",
                    kind="step_rng_hi",
                    stage=k,
                    theorem_name=f"{base}.id_step_{k}_hi",
                    target_builder=lambda s_ref, f_ref, ii=i_lit, a=hp, b=hn: _c(
                        "sym",
                        _c("below", proj("Lifted.Sys", 0, s_ref), _c("va", _c("fnth", f_ref, ii)), a, b),
                        _c("unitRow", proj("Lifted.Sys", 0, s_ref)),
                    ),
                )
            )

    final_stage = len(skeletons)
    specs.append(
        IdentitySpec(
            key="main",
            kind="main",
            stage=final_stage,
            theorem_name=f"{base}.id_main",
            target_builder=lambda s_ref, _f: _c("target", s_ref),
        )
    )
    for j, safe_row in enumerate(system.safe):
        r_term = row_term(safe_row)
        specs.append(
            IdentitySpec(
                key=f"safe_{j}",
                kind="safe",
                stage=final_stage,
                theorem_name=f"{base}.id_safe_{j}",
                target_builder=lambda s_ref, _f, r=r_term: _c("sym", r, _c("unitRow", proj("Lifted.Sys", 0, s_ref))),
            )
        )
    return specs


def _proofs_in_spec_order(cert: Certificate) -> List[Proof]:
    out: List[Proof] = []
    for step in cert.steps:
        out.extend(step.proofs)
    out.append(cert.main)
    out.extend(cert.safe)
    return out


def _export_single_identity(
    system: LiftedSystem,
    skeletons: Sequence[StepSkeleton],
    spec: IdentitySpec,
    proof: Optional[Proof],
    base: str,
) -> str:
    """Export one standalone zero-axiom identity closure (or its claim axiom if `proof is None`)."""
    from forge.cic0.core import proj

    env = _clone_env()
    s_ref, facts_refs = _add_shared_facts_chain(env, system, skeletons, base, spec.stage)
    one = _c("unitRow", proj("Lifted.Sys", 0, s_ref))
    f_ref = facts_refs[spec.stage]
    tgt = spec.target_builder(s_ref, f_ref)
    pred, ex_ty = _exists_prf(one, f_ref, tgt)
    if proof is None:
        env.add(Decl("axiom", spec.theorem_name, (), ex_ty))
    else:
        prf_name = f"{base}.prf_{spec.key}"
        env.add(Decl("def", prf_name, (), const("Lifted.Prf"), proof_term(proof), height=1))
        val = app(const("Exists.intro", [L1]), const("Lifted.Prf"), pred, const(prf_name), _refl_true())
        env.add(Decl("thm", spec.theorem_name, (), ex_ty, val))
    return export_closure(env, [spec.theorem_name])


def _export_assembly(
    system: LiftedSystem,
    skeletons: Sequence[StepSkeleton],
    specs: Sequence[IdentitySpec],
    base: str,
    *,
    claim_only: bool = False,
) -> str:
    """Export the schematic zero-axiom `assembly.ndjson` deriving `Lifted.Claim S` from all parts."""
    from forge.cic0.core import proj

    env = _clone_env()
    final_stage = len(skeletons)
    s_ref, facts_refs = _add_shared_facts_chain(env, system, skeletons, base, final_stage)
    s_n = proj("Lifted.Sys", 0, s_ref)
    one = _c("unitRow", s_n)

    preds: List[Expr] = []
    ex_tys: List[Expr] = []
    proves_exprs_at_p: List[Tuple[Expr, Expr]] = []
    for sp in specs:
        f_ref = facts_refs[sp.stage]
        tgt = sp.target_builder(s_ref, f_ref)
        pred, ex_ty = _exists_prf(one, f_ref, tgt)
        preds.append(pred)
        ex_tys.append(ex_ty)
        proves_exprs_at_p.append((f_ref, tgt))

    # Theorem type: Prop_0 -> Prop_1 -> ... -> Prop_{K-1} -> Lifted.Claim S
    claim_ty = _c("Claim", s_ref)
    asm_ty = claim_ty
    for idx in range(len(specs) - 1, -1, -1):
        asm_ty = pi(f"h_{specs[idx].key}", ex_tys[idx], asm_ty)

    asm_name = f"{base}.safe_from_parts"
    if claim_only:
        env.add(Decl("axiom", asm_name, (), asm_ty))
        return export_closure(env, [asm_name])

    # Build proof term from inside out.
    # Inside all K outer lambdas (h_0..h_{K-1}) and K nested split_exists_elim callbacks
    # (each introducing p_i : Lifted.Prf, hp_i : proves one F_i T_i p_i = Bool.true):
    # Total binders inside the innermost body:
    #   outer: h_0 (depth 0), ..., h_{K-1} (depth K-1)
    #   inner: p_0 (depth K), hp_0 (depth K+1), ..., p_{K-1} (depth 3K-2), hp_{K-1} (depth 3K-1)
    # Total depth = 3K. So at depth 3K:
    #   p_i has de Bruijn index: (3K - 1) - (K + 2*i) = 2K - 1 - 2*i
    #   hp_i has de Bruijn index: (3K - 1) - (K + 2*i + 1) = 2K - 2 - 2*i
    k_total = len(specs)
    p_var = lambda i: bvar(2 * k_total - 1 - 2 * i)
    hp_var = lambda i: bvar(2 * k_total - 2 - 2 * i)

    def band_intro(a_expr: Expr, b_expr: Expr, ha_expr: Expr, hb_expr: Expr) -> Expr:
        return _c("split_band_intro", a_expr, b_expr, ha_expr, hb_expr)

    # Assemble Steps term and stepsOk proof using p_var / hp_var.
    cursor = 0
    step_terms: List[Expr] = []
    step_ok_exprs: List[Expr] = []
    step_ok_proofs: List[Expr] = []
    for k, sk in enumerate(skeletons):
        f_ref = facts_refs[k]
        if sk.kind == "lin":
            st = _c("Step.lin", row_term(sk.g), p_var(cursor))
            st_ok = _c("stepOk", s_n, f_ref, st)
            st_pf = hp_var(cursor)
            cursor += 1
        else:
            lp, ln = _pair(sk.lo)
            hp, hn = _pair(sk.hi)
            p_lo_v = p_var(cursor)
            hp_lo_v = hp_var(cursor)
            p_hi_v = p_var(cursor + 1)
            hp_hi_v = hp_var(cursor + 1)
            st = _c("Step.rng", lit(sk.i), lp, ln, hp, hn, p_lo_v, p_hi_v)
            st_ok = _c("stepOk", s_n, f_ref, st)
            b_lo = _c("proves", one, f_ref, proves_exprs_at_p[cursor][1], p_lo_v)
            b_hi = _c("proves", one, f_ref, proves_exprs_at_p[cursor + 1][1], p_hi_v)
            st_pf = band_intro(b_lo, b_hi, hp_lo_v, hp_hi_v)
            cursor += 2
        step_terms.append(st)
        step_ok_exprs.append(st_ok)
        step_ok_proofs.append(st_pf)

    steps_list = _c("Steps.nil")
    for st in reversed(step_terms):
        steps_list = _c("Steps.cons", st, steps_list)

    # Build stepsOk proof from tail to head.
    # For Steps.nil: stepsOk n Steps.nil F = Bool.true by Eq.refl.
    rem_steps = _c("Steps.nil")
    steps_ok_pf = _refl_true()
    steps_ok_term = _c("stepsOk", s_n, rem_steps, facts_refs[final_stage])
    for k in range(len(skeletons) - 1, -1, -1):
        rem_steps = _c("Steps.cons", step_terms[k], rem_steps)
        steps_ok_pf = band_intro(step_ok_exprs[k], steps_ok_term, step_ok_proofs[k], steps_ok_pf)
        steps_ok_term = _c("stepsOk", s_n, rem_steps, facts_refs[k])

    main_idx = cursor
    p_main_v = p_var(main_idx)
    hp_main_v = hp_var(main_idx)
    cursor += 1

    safe_indices = list(range(cursor, cursor + len(system.safe)))
    safe_prfs_list = _c("Prfs.nil")
    for s_idx in reversed(safe_indices):
        safe_prfs_list = _c("Prfs.cons", p_var(s_idx), safe_prfs_list)

    # Build safeOk proof from tail to head.
    f_final = facts_refs[final_stage]
    rem_rows = _c("Rows.nil")
    rem_prfs = _c("Prfs.nil")
    safe_ok_pf = _refl_true()
    safe_ok_term = _c("safeOk", s_n, f_final, rem_rows, rem_prfs)
    for j in range(len(system.safe) - 1, -1, -1):
        s_idx = safe_indices[j]
        row_t = row_term(system.safe[j])
        rem_rows = _c("Rows.cons", row_t, rem_rows)
        rem_prfs = _c("Prfs.cons", p_var(s_idx), rem_prfs)
        b_safe = _c("proves", one, f_final, proves_exprs_at_p[s_idx][1], p_var(s_idx))
        safe_ok_pf = band_intro(b_safe, safe_ok_term, hp_var(s_idx), safe_ok_pf)
        safe_ok_term = _c("safeOk", s_n, f_final, rem_rows, rem_prfs)

    cert_var = _c("Cert.mk", steps_list, p_main_v, safe_prfs_list)

    # Chain the 7 top-level `band`s of `Lifted.check S cert_var`.
    s_rn = proj("Lifted.Sys", 7, s_ref)
    s_m = proj("Lifted.Sys", 8, s_ref)
    s_eps = proj("Lifted.Sys", 6, s_ref)
    s_c = proj("Lifted.Sys", 5, s_ref)
    s_ops = proj("Lifted.Sys", 2, s_ref)
    s_p = proj("Lifted.Sys", 4, s_ref)

    b1 = app(const("Nat.ble"), s_rn, app(const("Nat.pow"), lit(2), s_m))
    b2 = app(const("Nat.ble"), s_eps, s_c)
    b3 = _c("opsbound", s_ops, app(const("Nat.succ"), s_n))
    b4 = _c("pbound", s_n, s_p, lit(0))
    b5 = steps_ok_term
    b6 = _c("proves", one, f_final, _c("target", s_ref), p_main_v)
    b7 = safe_ok_term

    pf_67 = band_intro(b6, b7, hp_main_v, safe_ok_pf)
    t_67 = _c("band", b6, b7)
    pf_567 = band_intro(b5, t_67, steps_ok_pf, pf_67)
    t_567 = _c("band", b5, t_67)
    pf_4567 = band_intro(b4, t_567, _refl_true(), pf_567)
    t_4567 = _c("band", b4, t_567)
    pf_34567 = band_intro(b3, t_4567, _refl_true(), pf_4567)
    t_34567 = _c("band", b3, t_4567)
    pf_234567 = band_intro(b2, t_34567, _refl_true(), pf_34567)
    t_234567 = _c("band", b2, t_34567)
    check_pf = band_intro(b1, t_234567, _refl_true(), pf_234567)

    body: Expr = _c("safe_of_check", s_ref, cert_var, check_pf)

    # Wrap in K nested `split_exists_elim` from i = K-1 down to 0.
    # At step i (right before wrapping i), the current binder depth is K + 2*i.
    # So outer hypothesis h_i (bound at depth i) has de Bruijn index: (K + 2*i - 1) - i = K + i - 1.
    for i in range(k_total - 1, -1, -1):
        h_i_var = bvar(k_total + i - 1)
        f_i, tgt_i = proves_exprs_at_p[i]
        hp_ty = _eq_bool_true(_c("proves", one, f_i, tgt_i, bvar(0)))
        cont = lam(f"p_{i}", const("Lifted.Prf"), lam(f"hp_{i}", hp_ty, body))
        body = _c("split_exists_elim", preds[i], claim_ty, h_i_var, cont)

    # Wrap in K outer lambdas h_0 .. h_{K-1}.
    for i in range(k_total - 1, -1, -1):
        body = lam(f"h_{specs[i].key}", ex_tys[i], body)

    env.add(Decl("thm", asm_name, (), asm_ty, body))
    return export_closure(env, [asm_name])


def export_split_certificate(
    system: LiftedSystem,
    cert: Certificate,
    loop: Optional[str] = None,
) -> Dict[str, Any]:
    """Export one pure-CIC_0 `.ndjson` per identity plus schematic `assembly.ndjson`."""
    loop_name = loop or system.name
    base = f"{LOOPS}.{loop_name}"
    skeletons = step_skeletons(cert)
    specs = _identity_specs(system, skeletons, base)
    proofs = _proofs_in_spec_order(cert)
    if len(proofs) != len(specs):
        raise ValueError(f"Certificate has {len(proofs)} proofs but expected {len(specs)} identities")

    files: Dict[str, str] = {}
    identities: List[Dict[str, Any]] = []
    for sp, prf in zip(specs, proofs):
        fname = f"id_{sp.key}.ndjson"
        text = _export_single_identity(system, skeletons, sp, prf, base)
        files[fname] = text
        identities.append(
            {
                "key": sp.key,
                "kind": sp.kind,
                "stage": sp.stage,
                "file": fname,
                "theorem": sp.theorem_name,
                "raw_bytes": len(text.encode("utf-8")),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )

    asm_text = _export_assembly(system, skeletons, specs, base, claim_only=False)
    files["assembly.ndjson"] = asm_text
    manifest = {
        "schema": SCHEMA_SPLIT_MANIFEST,
        "kernel_authority": KERNEL_AUTHORITY,
        "loop": loop_name,
        "claim_pin": statement_pin(system, loop_name),
        "assembly_file": "assembly.ndjson",
        "assembly_theorem": f"{base}.safe_from_parts",
        "assembly_raw_bytes": len(asm_text.encode("utf-8")),
        "assembly_sha256": hashlib.sha256(asm_text.encode("utf-8")).hexdigest(),
        "step_skeletons": [
            {"kind": sk.kind, "g": [list(p) for p in sk.g], "i": sk.i, "lo": sk.lo, "hi": sk.hi}
            for sk in skeletons
        ],
        "identities": identities,
    }
    return {"manifest": manifest, "files": files}


def write_split_bundle(
    out_dir: Path,
    system: LiftedSystem,
    cert: Certificate,
    loop: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a complete split-per-identity certificate bundle to `out_dir`."""
    bundle = export_split_certificate(system, cert, loop)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fname, text in bundle["files"].items():
        (out / fname).write_text(text, encoding="utf-8", newline="\n")
    (out / "manifest.json").write_text(
        json.dumps(bundle["manifest"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return bundle["manifest"]


def measure_nanoda_3axis(
    ndjson_path: Path,
    target_decl: str,
    *,
    kernel_wasm_path: Optional[Path] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Measure exact raw bytes, 1T verify time (ms), and Wasm/process memory (MB) in `kernel.wasm`."""
    node_bin, wasm_p = locate_kernel(kernel_wasm_path)
    try:
        proc = subprocess.run(
            [node_bin, "-e", _NODE_NANODA_RSS_RUNNER, str(wasm_p), str(ndjson_path), target_decl],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise NanodaFastPathError(f"kernel.wasm timed out on {target_decl} after {timeout_s}s") from exc
    if proc.returncode != 0:
        reason = (proc.stderr or proc.stdout).strip().partition("\n")[0]
        raise NanodaFastPathError(f"kernel.wasm rejected {target_decl}: {reason[:300]}")
    data = json.loads(proc.stdout)
    rep = data.get("report") or {}
    if not rep.get("ok") or not rep.get("target_found") or not rep.get("target_is_proof") or rep.get("axioms"):
        raise NanodaFastPathError(f"kernel.wasm did not verify axiom-free {target_decl}: {rep}")
    return {
        "raw_bytes": int(data["raw_bytes"]),
        "wasm_elapsed_ms": float(data["wasm_elapsed_ms"]),
        "wasm_linear_mem_mb": float(data["wasm_linear_mem_mb"]),
        "process_rss_mb": float(data["process_rss_mb"]),
        "decls_checked": int(rep.get("decls_checked", 0)),
        "axioms": list(rep.get("axioms") or []),
    }


def check_browser_3axis_limits(
    *,
    raw_bytes: int,
    ram_mb: float,
    verify_ms: float,
) -> Tuple[bool, List[str]]:
    """Evaluate browser 3-axis limits: `<= 25 MiB` raw, `<= 256 MB` RAM, `<= 5,000 ms` 1T verify."""
    violations: List[str] = []
    if raw_bytes > BROWSER_MAX_RAW_BYTES:
        violations.append(f"raw_bytes_exceeded:{raw_bytes}>{BROWSER_MAX_RAW_BYTES}")
    if ram_mb > BROWSER_MAX_RAM_MB:
        violations.append(f"ram_mb_exceeded:{ram_mb:.2f}>{BROWSER_MAX_RAM_MB:.1f}")
    if verify_ms > BROWSER_MAX_VERIFY_MS:
        violations.append(f"verify_ms_exceeded:{verify_ms:.2f}>{BROWSER_MAX_VERIFY_MS:.1f}")
    return len(violations) == 0, violations


def verify_split_bundle_consistency(
    bundle_dir: Path,
    system: LiftedSystem,
    loop: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed structural & statement-cone check of a split bundle (no kernel required)."""
    bdir = Path(bundle_dir)
    manifest_p = bdir / "manifest.json"
    if not manifest_p.is_file():
        raise SplitBundleError("split bundle missing manifest.json")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_SPLIT_MANIFEST:
        raise SplitBundleError(f"unexpected split manifest schema: {manifest.get('schema')!r}")

    loop_name = loop or system.name
    base = f"{LOOPS}.{loop_name}"
    if manifest.get("loop") != loop_name:
        raise SplitBundleError(f"split manifest loop {manifest.get('loop')!r} != {loop_name!r}")

    expected_claim_pin = statement_pin(system, loop_name)
    if manifest.get("claim_pin") != expected_claim_pin:
        raise SplitBundleError("split manifest claim_pin does not match registered system")

    raw_skels = manifest.get("step_skeletons")
    if not isinstance(raw_skels, list):
        raise SplitBundleError("split manifest missing step_skeletons list")
    skeletons = tuple(
        StepSkeleton(
            kind=str(s["kind"]),
            g=tuple((int(i), int(v)) for i, v in s.get("g", ())),
            i=int(s.get("i", 0)),
            lo=int(s.get("lo", 0)),
            hi=int(s.get("hi", 0)),
        )
        for s in raw_skels
    )
    specs = _identity_specs(system, skeletons, base)
    ident_entries = manifest.get("identities")
    if not isinstance(ident_entries, list) or len(ident_entries) != len(specs):
        raise SplitBundleError(
            f"split manifest has {len(ident_entries) if isinstance(ident_entries, list) else -1} "
            f"identities, expected {len(specs)}"
        )

    # 1. Verify assembly statement & full type cone (locks S, facts chain, and all K hypotheses).
    asm_file = bdir / str(manifest.get("assembly_file", "assembly.ndjson"))
    if not asm_file.is_file():
        raise SplitBundleError(f"missing assembly file {asm_file.name}")
    _, asm_text = read_closure_file(asm_file)
    expected_asm_claim = parse_ndjson_lines(
        _export_assembly(system, skeletons, specs, base, claim_only=True).split("\n")
    )
    try:
        given_asm = parse_ndjson_lines(asm_text.split("\n"))
    except UNREADABLE as exc:
        raise SplitBundleError(f"unreadable assembly closure: {exc}"[:300]) from exc
    asm_thm = f"{base}.safe_from_parts"
    ok_asm, rep_asm = compare_challenge_closures(expected_asm_claim, given_asm, asm_thm, tier="zero_axiom")
    if not ok_asm:
        raise SplitBundleError(f"assembly claim mismatch: {rep_asm['errors']}")

    # 2. Verify every single identity file matches its exact hypothesis in assembly.
    verified_ids: List[Dict[str, Any]] = []
    for sp, entry in zip(specs, ident_entries):
        if entry.get("key") != sp.key or entry.get("theorem") != sp.theorem_name:
            raise SplitBundleError(f"identity entry mismatch at {sp.key!r}: {entry}")
        id_file = bdir / str(entry.get("file", ""))
        if not id_file.is_file():
            raise SplitBundleError(f"missing identity file for {sp.key!r}")
        _, id_text = read_closure_file(id_file)
        expected_id_claim = parse_ndjson_lines(
            _export_single_identity(system, skeletons, sp, None, base).split("\n")
        )
        try:
            given_id = parse_ndjson_lines(id_text.split("\n"))
        except UNREADABLE as exc:
            raise SplitBundleError(f"unreadable identity closure {sp.key}: {exc}"[:300]) from exc
        ok_id, rep_id = compare_challenge_closures(expected_id_claim, given_id, sp.theorem_name, tier="zero_axiom")
        if not ok_id:
            raise SplitBundleError(f"identity {sp.key} statement mismatch: {rep_id['errors']}")
        verified_ids.append(
            {
                "key": sp.key,
                "kind": sp.kind,
                "file": id_file.name,
                "theorem": sp.theorem_name,
                "raw_bytes": len(id_text.encode("utf-8")),
                PIN: rep_id[PIN],
            }
        )

    return {
        "loop": loop_name,
        "claim_pin": expected_claim_pin,
        "assembly_file": asm_file.name,
        "assembly_theorem": asm_thm,
        "assembly_pin": rep_asm[PIN],
        "identity_count": len(verified_ids),
        "identities": verified_ids,
    }


def verify_split_bundle_with_nanoda(
    bundle_dir: Path,
    system: LiftedSystem,
    loop: Optional[str] = None,
    *,
    kernel_wasm_path: Optional[Path] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Full fail-closed verification of a split bundle: consistency + nanoda_lib + 3-axis limits."""
    t0 = time.perf_counter()
    bdir = Path(bundle_dir)
    cons = verify_split_bundle_consistency(bdir, system, loop)

    asm_path = bdir / cons["assembly_file"]
    asm_rec = verify_cic0_closure_with_nanoda(
        asm_path, cons["assembly_theorem"], kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
    )
    if asm_rec[PIN] != cons["assembly_pin"]:
        raise SplitBundleError("assembly file changed during kernel verification")
    asm_3axis = measure_nanoda_3axis(
        asm_path, cons["assembly_theorem"], kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
    )
    asm_ok, asm_viols = check_browser_3axis_limits(
        raw_bytes=asm_3axis["raw_bytes"],
        ram_mb=asm_3axis["wasm_linear_mem_mb"],
        verify_ms=asm_3axis["wasm_elapsed_ms"],
    )

    id_results: List[Dict[str, Any]] = []
    max_raw = asm_3axis["raw_bytes"]
    max_wasm_mem = asm_3axis["wasm_linear_mem_mb"]
    max_rss = asm_3axis["process_rss_mb"]
    max_ms = asm_3axis["wasm_elapsed_ms"]
    total_ms = asm_3axis["wasm_elapsed_ms"]
    main_ms = 0.0
    all_browser_ok = asm_ok
    browser_violations: List[str] = [f"assembly:{v}" for v in asm_viols]

    for entry in cons["identities"]:
        id_path = bdir / entry["file"]
        rec = verify_cic0_closure_with_nanoda(
            id_path, entry["theorem"], kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
        )
        if rec[PIN] != entry[PIN]:
            raise SplitBundleError(f"identity {entry['key']} changed during kernel verification")
        m3 = measure_nanoda_3axis(
            id_path, entry["theorem"], kernel_wasm_path=kernel_wasm_path, timeout_s=timeout_s
        )
        ok_b, viols_b = check_browser_3axis_limits(
            raw_bytes=m3["raw_bytes"],
            ram_mb=m3["wasm_linear_mem_mb"],
            verify_ms=m3["wasm_elapsed_ms"],
        )
        if not ok_b:
            all_browser_ok = False
            browser_violations.extend(f"{entry['key']}:{v}" for v in viols_b)
        max_raw = max(max_raw, m3["raw_bytes"])
        max_wasm_mem = max(max_wasm_mem, m3["wasm_linear_mem_mb"])
        max_rss = max(max_rss, m3["process_rss_mb"])
        max_ms = max(max_ms, m3["wasm_elapsed_ms"])
        total_ms += m3["wasm_elapsed_ms"]
        if entry["key"] == "main":
            main_ms = m3["wasm_elapsed_ms"]
        id_results.append(
            {
                "key": entry["key"],
                "kind": entry["kind"],
                "raw_bytes": m3["raw_bytes"],
                "wasm_elapsed_ms": m3["wasm_elapsed_ms"],
                "wasm_linear_mem_mb": m3["wasm_linear_mem_mb"],
                "process_rss_mb": m3["process_rss_mb"],
                "axioms": rec["axioms"],
                "browser_3axis_ok": ok_b,
            }
        )

    receipt = {
        "schema": SCHEMA_SPLIT_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "loop": cons["loop"],
        "claim_pin": cons["claim_pin"],
        "identity_count": cons["identity_count"],
        "all_zero_axiom": all(r["axioms"] == [] for r in id_results) and asm_rec["axioms"] == [],
        "assembly_raw_bytes": asm_3axis["raw_bytes"],
        "assembly_wasm_ms": asm_3axis["wasm_elapsed_ms"],
        "assembly_wasm_mem_mb": asm_3axis["wasm_linear_mem_mb"],
        "main_wasm_ms": round(main_ms, 2),
        "max_file_raw_bytes": max_raw,
        "max_file_wasm_ms": round(max_ms, 2),
        "max_file_wasm_mem_mb": round(max_wasm_mem, 2),
        "max_file_process_rss_mb": round(max_rss, 2),
        "sum_wasm_ms": round(total_ms, 2),
        "browser_3axis_ok": all_browser_ok,
        "browser_violations": browser_violations,
        "wall_s": round(time.perf_counter() - t0, 2),
        "identities": id_results,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="lifted_split_receipt")
    return receipt
