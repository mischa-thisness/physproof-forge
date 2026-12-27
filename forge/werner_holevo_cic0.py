#!/usr/bin/env python3
"""Pure-CIC_0 Zero-Shortcut Falsifier for Werner-Holevo d = 3 Renyi-5 Multiplicativity.

Stdlib-only (`pyproject.toml` `dependencies = []`, `KERNEL_AUTHORITY == 0`, zero PII):
  1. Validates and snaps exact 9-entry two-qutrit pure-state witnesses `w` (`rho_AB = w w^T / ||w||^2`)
     violating the Werner-Holevo `d = 3` Renyi-5 minimum output entropy multiplicativity conjecture
     (Werner & Holevo, J. Math. Phys. 43, 4353, 2002; `quant-ph/0203003`):
         Tr((Phi_3 x Phi_3)(rho_AB)^5) > (max_sigma Tr(Phi_3(sigma)^5))^2 = (1/16)^2 = 1/256.
  2. Compiles `ForgeFalsifier.WernerHolevoRenyi5.disproved` via `forge/cic0/`
     (`base.cic0` + `algebra.cic0` + `falsifier_renyi5.cic0`) using strictly pure structural
     binary `Pos`/`BNat`/`ZInt` arithmetic and `Idx3` finite indexing:
       - Strictly 0 axioms, 0 Quot, 0 opaque constants;
       - Strictly ZERO native `Nat` arithmetic shortcuts (`prepare_primitive_audit.law_checked == []`,
         `deaccelerated == []`, `nonzero_nat_literals == []`).
  3. Checks every compiled closure in four stages, plus stock Lean when it is installed, and writes
     proof files for two more checkers that it doesn't run:
       - Stage 1: `guards.ndjson_pin.audit_closure(..., tier="zero_axiom")`
       - Stage 2: `guards.kernel_primitives` + `assert_zero_nat_shortcuts`
       - Stage 3: Unmodified Rust `nanoda_lib 0.4.33` `kernel.wasm` (`< 1 MiB` raw, `< 500 ms` 1T)
       - Stage 4: Binary `.bdag` v0.1 (`forge/bdag_exporter.py`) + unmodified Rust `noetheron.wasm`
         (`flags == 0`, `< 500 ms` 1T, BLAKE3 `H_sig`)
       - Stage 5: Writes `.mm0`/`.mmb` v1 for `mm0-c` and `.cnf`/`.lpr` for CakeML `cake_lpr`. Neither
         program is started here, so these files are not verified.
       - Stage 6: Stock `Lean v4.37.0` C++ kernel (`forge/cic0/lean/CheckClosure.lean`) when installed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

from forge.bdag_exporter import BDAG_MAGIC, export_ndjson_to_bdag
from forge.cic0.core import CicError, Decl, Env, Expr, L1, app as cic_app, const as cic_const
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.lean_check import LeanCheckError, LeanRunner, locate_lean
from forge.mm0_edag_coanchor import (
    MulLtClaim,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_mm0_and_mmb,
)
from forge.nanoda_fastpath import (
    KernelRefusal,
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    verify_cic0_closure_with_nanoda,
)
from guards.kernel_primitives import prepare_primitive_audit
from guards.ndjson_pin import audit_closure
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_WERNER_HOLEVO_CERT = "physproof-werner-holevo-cic0/v1"
CONJECTURE_ID = "werner_holevo_renyi5_multiplicativity_breach"
CONJECTURE_DOMAIN = "Quantum Information"

WERNER_HOLEVO_NS = "ForgeFalsifier.WernerHolevoRenyi5"
WERNER_HOLEVO_DECL = f"{WERNER_HOLEVO_NS}.disproved"
WERNER_HOLEVO_CLAIM_DECL = f"{WERNER_HOLEVO_NS}.WernerHolevoRenyi5RefutationClaim"

WERNER_HOLEVO_MAX_RAW_BYTES: int = 1024 * 1024  # < 1 MiB raw NDJSON
WERNER_HOLEVO_MAX_WASM_MS: float = 500.0        # < 500 ms 1T verification
# Forbidden non-CIC_0 bitmask in `noetheron-core-bdag`
# (CLASSICAL | QUOT | OPAQUE | PRUNED_BOUNDARY | CUSTOM_AXIOM)
NOETHERON_FORBIDDEN_CIC0_FLAGS: int = 0x003E

THEORY_DIR = Path(__file__).resolve().parent / "cic0" / "theory"
THEORY_FILES: tuple[str, ...] = ("base", "algebra", "falsifier_renyi5")

_NODE_NOETHERON_RUNNER = r"""
const fs = require('node:fs');

(async () => {
  const [wasmPath, bdagPath] = process.argv.slice(1);
  const wasmBytes = fs.readFileSync(wasmPath);
  const bdagBytes = fs.readFileSync(bdagPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const ex = instance.exports;
  const cap = ex.noetheron_input_cap();
  if (bdagBytes.length === 0 || bdagBytes.length > cap) {
    process.stdout.write(JSON.stringify({ ok: false, rc: 1, reason: 'size_exceeds_cap', len: bdagBytes.length, cap }));
    return;
  }
  const mem = new Uint8Array(ex.memory.buffer);
  const ptr = ex.noetheron_input_ptr();
  const dptr = ex.noetheron_digest_ptr();
  mem.set(bdagBytes, ptr);
  const t0 = performance.now();
  const rc = ex.noetheron_verify_bdag(bdagBytes.length, 0);
  const elapsedMs = performance.now() - t0;
  const flags = ex.noetheron_last_flags();
  const digestHex = Buffer.from(mem.slice(dptr, dptr + 32)).toString('hex');
  process.stdout.write(JSON.stringify({
    ok: rc === 0,
    rc,
    flags,
    h_sig_blake3: digestHex,
    bdag_bytes: bdagBytes.length,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
  }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


class WernerHolevoError(ValueError):
    """Fail-closed error for witness validation, zero-shortcut guards, or kernel verification."""


class NoetheronRefusal(WernerHolevoError):
    """noetheron.wasm ran and refused the closure."""


@dataclass(frozen=True)
class WernerHolevoWitness:
    """Exact 9-integer pure two-qutrit state witness `|Psi> = w / ||w||_2` (row-major 3x3)."""

    w: tuple[int, ...]


DEFAULT_BELL_WITNESS = WernerHolevoWitness(w=(1, 0, 0, 0, 1, 0, 0, 0, 1))


# ---------------------------------------------------------------------------
# 1. Exact Rational Witness Validation & GPU Candidate Snapping (Fail-Closed)
# ---------------------------------------------------------------------------
def _mat9_mul(a: list[list[Any]], b: list[list[Any]]) -> list[list[Any]]:
    """Exact 9x9 product of integer or `Fraction` matrices."""
    out = [[0] * 9 for _ in range(9)]
    for i in range(9):
        row_a = a[i]
        row_out = out[i]
        for k in range(9):
            aik = row_a[k]
            if aik == 0:
                continue
            row_b = b[k]
            for j in range(9):
                bkj = row_b[j]
                if bkj != 0:
                    row_out[j] += aik * bkj
    return out


def _mat9_pow_frac(m: list[list[Fraction]], p: int) -> list[list[Fraction]]:
    res = [[Fraction(1 if i == j else 0) for j in range(9)] for i in range(9)]
    base = m
    exp = p
    while exp > 0:
        if exp & 1:
            res = _mat9_mul(res, base)
        exp >>= 1
        if exp > 0:
            base = _mat9_mul(base, base)
    return res


def _compute_scaled_wh3_tensor_int(w_entries: Sequence[int], norm_sq: int) -> list[list[int]]:
    """Compute exact `M1 = 4 * norm_sq * (Phi_3 x Phi_3)(w w^T / norm_sq)` as a 9x9 integer matrix."""
    m1 = [[0] * 9 for _ in range(9)]
    for a in range(3):
        for b in range(3):
            r = 3 * a + b
            for a2 in range(3):
                for b2 in range(3):
                    c = 3 * a2 + b2
                    t1 = norm_sq if (a == a2 and b == b2) else 0
                    t2 = sum(w_entries[3 * x + b2] * w_entries[3 * x + b] for x in range(3)) if a == a2 else 0
                    t3 = sum(w_entries[3 * a2 + y] * w_entries[3 * a + y] for y in range(3)) if b == b2 else 0
                    t4 = w_entries[3 * a2 + b2] * w_entries[3 * a + b]
                    m1[r][c] = t1 - t2 - t3 + t4
    return m1


def validate_werner_holevo_witness(w: WernerHolevoWitness, *, p: int = 5) -> dict[str, Any]:
    """Fail-closed exact `Fraction` validation of a Werner-Holevo `d = 3` Renyi-`p` breach."""
    if not isinstance(w, WernerHolevoWitness):
        raise WernerHolevoError(f"Expected WernerHolevoWitness, got {type(w).__name__}")
    if len(w.w) != 9:
        raise WernerHolevoError(f"Werner-Holevo witness must have exactly 9 entries, got {len(w.w)}")
    if any(not isinstance(x, int) or isinstance(x, bool) for x in w.w):
        raise WernerHolevoError("Werner-Holevo witness entries must be exact non-bool integers")
    if not isinstance(p, int) or isinstance(p, bool) or p < 1:
        raise WernerHolevoError(f"Renyi order p must be a positive integer, got {p!r}")

    norm_sq = sum(x * x for x in w.w)
    if norm_sq <= 0:
        raise WernerHolevoError("Werner-Holevo witness state vector must be non-zero")

    # Exact Fraction density matrix rho_AB = (w w^T) / ||w||^2
    rho = [[Fraction(w.w[i] * w.w[j], norm_sq) for j in range(9)] for i in range(9)]
    tr_rho = sum((rho[i][i] for i in range(9)), Fraction(0))
    if tr_rho != 1:
        raise WernerHolevoError(f"Internal density trace invariant failed: {tr_rho}")

    # Exact Fraction output Y = (Phi_3 x Phi_3)(rho_AB)
    quarter = Fraction(1, 4)
    y_mat = [[Fraction(0)] * 9 for _ in range(9)]
    for a in range(3):
        for b in range(3):
            r = 3 * a + b
            for a2 in range(3):
                for b2 in range(3):
                    c = 3 * a2 + b2
                    t1 = tr_rho if (a == a2 and b == b2) else Fraction(0)
                    t2 = (
                        sum((rho[3 * x + b2][3 * x + b] for x in range(3)), Fraction(0))
                        if a == a2
                        else Fraction(0)
                    )
                    t3 = (
                        sum((rho[3 * a2 + y][3 * a + y] for y in range(3)), Fraction(0))
                        if b == b2
                        else Fraction(0)
                    )
                    t4 = rho[3 * a2 + b2][3 * a + b]
                    y_mat[r][c] = quarter * (t1 - t2 - t3 + t4)

    yp = _mat9_pow_frac(y_mat, p)
    tr_yp = sum((yp[i][i] for i in range(9)), Fraction(0))
    single_copy_bound = Fraction(1, 2 ** (p - 1))
    single_copy_sq = single_copy_bound * single_copy_bound

    if tr_yp <= single_copy_sq:
        raise WernerHolevoError(
            f"Werner-Holevo witness fails Renyi-{p} multiplicativity breach: "
            f"Tr(Y^{p}) = {tr_yp} ({float(tr_yp):.10f}) <= (2^(1-{p}))^2 = {single_copy_sq}"
        )
    if p != 5:
        raise WernerHolevoError(
            f"Pure-CIC_0 Werner-Holevo refutation requires p == 5 (got p={p})"
        )

    m1 = _compute_scaled_wh3_tensor_int(w.w, norm_sq)
    m2 = _mat9_mul(m1, m1)
    m3 = _mat9_mul(m2, m1)
    scaled_tr_m5 = sum(m3[i][k] * m2[k][i] for i in range(9) for k in range(9))
    scaled_threshold = 4 * (norm_sq ** 5)
    if scaled_tr_m5 <= scaled_threshold or Fraction(scaled_tr_m5, 1024 * (norm_sq ** 5)) != tr_yp:
        raise WernerHolevoError(
            f"Scaled integer trace mismatch: scaled_tr_m5={scaled_tr_m5}, threshold={scaled_threshold}"
        )

    excess = tr_yp - single_copy_sq
    return {
        "conjecture_id": CONJECTURE_ID,
        "domain": CONJECTURE_DOMAIN,
        "p": p,
        "w": list(w.w),
        "norm_sq": norm_sq,
        "tr_yp_num": tr_yp.numerator,
        "tr_yp_den": tr_yp.denominator,
        "tr_yp_float": float(tr_yp),
        "single_copy_sq_num": single_copy_sq.numerator,
        "single_copy_sq_den": single_copy_sq.denominator,
        "excess_num": excess.numerator,
        "excess_den": excess.denominator,
        "excess_float": float(excess),
        "scaled_tr_m5": scaled_tr_m5,
        "scaled_threshold": scaled_threshold,
        "mm0_claim": MulLtClaim(
            name="falsifier_werner_holevo_renyi5_gt_sq",
            a=single_copy_sq.numerator,
            b=tr_yp.denominator,
            c=single_copy_sq.denominator,
            d=tr_yp.numerator,
            description=(
                "Exact rational Werner-Holevo d=3 Renyi-5 multiplicativity breach: "
                "Tr((Phi_3 x Phi_3)(rho_AB)^5) > (1/16)^2 = 1/256"
            ),
        ),
    }


def snap_werner_holevo_from_gpu(raw: dict[str, Any]) -> WernerHolevoWitness:
    """Snap a GPU-hunted 9-element vector into exact small integers and validate strictly > 1/256."""
    if not isinstance(raw, dict):
        raise WernerHolevoError("GPU candidate payload must be a dict")
    vec = None
    for key in ("w", "psi", "state_vec", "state"):
        if key in raw and raw[key] is not None:
            vec = raw[key]
            break
    if vec is None or not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) != 9:
        raise WernerHolevoError("GPU payload must supply a 9-element vector under 'w'")

    # Fast path if already exact integers
    if all(isinstance(x, int) and not isinstance(x, bool) for x in vec):
        g = math.gcd(*(abs(int(x)) for x in vec))
        if g <= 0:
            raise WernerHolevoError("GPU vector is identically zero")
        exact_w = WernerHolevoWitness(w=tuple(int(x) // g for x in vec))
        validate_werner_holevo_witness(exact_w, p=5)
        return exact_w

    floats = [float(x) for x in vec]
    if any(not math.isfinite(x) for x in floats):
        raise WernerHolevoError("GPU vector contains non-finite float(s)")
    max_abs = max(abs(x) for x in floats)
    if max_abs <= 1e-12:
        raise WernerHolevoError("GPU vector norm is near zero")
    normed = [x / max_abs for x in floats]

    # Prefer exact small-integer / Bell-like snaps first (den=1 snaps noisy Bell vectors cleanly)
    for den in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        cand = [int(round(v * den)) for v in normed]
        g = math.gcd(*(abs(x) for x in cand))
        if g <= 0:
            continue
        reduced = tuple(x // g for x in cand)
        cand_w = WernerHolevoWitness(w=reduced)
        try:
            validate_werner_holevo_witness(cand_w, p=5)
            return cand_w
        except WernerHolevoError:
            continue

    raise WernerHolevoError(
        "GPU candidate failed to snap to any exact integer Werner-Holevo Renyi-5 counterexample (> 1/256)"
    )


# ---------------------------------------------------------------------------
# 2. Pure-CIC_0 Binary Term Encoding & Zero-Shortcut Closure Compilation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def compiled_renyi5_theory() -> Elaborator:
    """Elaborate `base.cic0` + `algebra.cic0` + `falsifier_renyi5.cic0` (cached, pure CIC_0)."""
    el = Elaborator()
    for name in THEORY_FILES:
        el.load((THEORY_DIR / f"{name}.cic0").read_text(encoding="utf-8"))
    return el


def _wh(name: str, *args: Expr) -> Expr:
    return cic_app(cic_const(f"{WERNER_HOLEVO_NS}.{name}"), *args)


def _pos_expr(n: int) -> Expr:
    if n <= 0:
        raise WernerHolevoError(f"_pos_expr requires positive int, got {n}")
    bits = bin(n)[3:]  # strip '0b1'
    t = _wh("Pos.xH")
    for ch in bits:
        t = _wh("Pos.xI" if ch == "1" else "Pos.xO", t)
    return t


def _bnat_expr(n: int) -> Expr:
    if n < 0:
        raise WernerHolevoError(f"_bnat_expr requires non-negative int, got {n}")
    if n == 0:
        return _wh("BNat.zero")
    return _wh("BNat.pos", _pos_expr(n))


def _zint_expr(val: int) -> Expr:
    if val == 0:
        return _wh("z0")
    if val == 1:
        return _wh("z1")
    return _wh("ZInt.mk", _bnat_expr(max(val, 0)), _bnat_expr(max(-val, 0)))


def _z3_expr(elem_ty: Expr, v0: Expr, v1: Expr, v2: Expr) -> Expr:
    return _wh("Z3.mk", elem_ty, v0, v1, v2)


def _zvec9_expr(w_entries: Sequence[int]) -> Expr:
    z_ty = cic_const(f"{WERNER_HOLEVO_NS}.ZInt")
    z3_z_ty = cic_app(cic_const(f"{WERNER_HOLEVO_NS}.Z3"), z_ty)
    rows = [
        _z3_expr(
            z_ty,
            _zint_expr(w_entries[3 * a + 0]),
            _zint_expr(w_entries[3 * a + 1]),
            _zint_expr(w_entries[3 * a + 2]),
        )
        for a in range(3)
    ]
    return _z3_expr(z3_z_ty, rows[0], rows[1], rows[2])


def _zmat9t_expr(mat: Sequence[Sequence[int]]) -> Expr:
    z_ty = cic_const(f"{WERNER_HOLEVO_NS}.ZInt")
    t1 = cic_app(cic_const(f"{WERNER_HOLEVO_NS}.Z3"), z_ty)
    t2 = cic_app(cic_const(f"{WERNER_HOLEVO_NS}.Z3"), t1)
    t3 = cic_app(cic_const(f"{WERNER_HOLEVO_NS}.Z3"), t2)

    def _row_ab(a: int, b: int) -> Expr:
        r = 3 * a + b
        a2_blocks = [
            _z3_expr(
                z_ty,
                _zint_expr(mat[r][3 * a2 + 0]),
                _zint_expr(mat[r][3 * a2 + 1]),
                _zint_expr(mat[r][3 * a2 + 2]),
            )
            for a2 in range(3)
        ]
        return _z3_expr(t1, a2_blocks[0], a2_blocks[1], a2_blocks[2])

    a_blocks = [_z3_expr(t2, _row_ab(a, 0), _row_ab(a, 1), _row_ab(a, 2)) for a in range(3)]
    return _z3_expr(t3, a_blocks[0], a_blocks[1], a_blocks[2])


def compile_werner_holevo_disproof(
    w: WernerHolevoWitness | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut `CIC_0` disproof `ForgeFalsifier.WernerHolevoRenyi5.disproved`."""
    witness = DEFAULT_BELL_WITNESS if w is None else w
    meta = validate_werner_holevo_witness(witness, p=5)
    norm_sq = int(meta["norm_sq"])
    m1 = _compute_scaled_wh3_tensor_int(witness.w, norm_sq)
    m2 = _mat9_mul(m1, m1)
    m3 = _mat9_mul(m2, m1)
    m4 = _mat9_mul(m3, m1)

    base = compiled_renyi5_theory().env
    env = Env(dict(base.decls), list(base.order), dict(base.implicit))

    cert_data = _wh(
        "WernerHolevoCertData.mk",
        _pos_expr(norm_sq),
        _zvec9_expr(witness.w),
        _zmat9t_expr(m1),
        _zmat9t_expr(m2),
        _zmat9t_expr(m3),
        _zmat9t_expr(m4),
    )
    w_decl = f"{WERNER_HOLEVO_NS}.witness"
    env.add(
        Decl(
            "def",
            w_decl,
            (),
            cic_const(f"{WERNER_HOLEVO_NS}.WernerHolevoCertData"),
            cert_data,
            height=1,
        )
    )
    accepted = cic_app(cic_const("Eq.refl", [L1]), cic_const("Bool"), cic_const("Bool.true"))
    proof = _wh("werner_holevo_of_check", cic_const(w_decl), accepted)
    env.add(Decl("thm", WERNER_HOLEVO_DECL, (), cic_const(WERNER_HOLEVO_CLAIM_DECL), proof))
    ndjson_text = export_closure(env, [WERNER_HOLEVO_DECL])
    return WERNER_HOLEVO_DECL, ndjson_text, meta


# ---------------------------------------------------------------------------
# 3. Zero-Nat-Shortcut Guard & Kernel Verification Stack
# ---------------------------------------------------------------------------
def assert_zero_nat_shortcuts(ndjson_text: str) -> dict[str, Any]:
    """Fail-closed guard proving ZERO native `Nat` arithmetic shortcuts exist in the closure."""
    audit = prepare_primitive_audit(ndjson_text)
    if audit.violations:
        raise WernerHolevoError(
            f"kernel_primitives violations in Werner-Holevo closure: {audit.violations}"
        )
    if audit.law_checked:
        raise WernerHolevoError(
            f"Zero-shortcut policy violation: native Nat shortcuts present: {audit.law_checked}"
        )
    if audit.deaccelerated:
        raise WernerHolevoError(
            f"Zero-shortcut policy violation: unverified Nat primitives present: {audit.deaccelerated}"
        )
    if audit.string_literals:
        raise WernerHolevoError(
            "Zero-shortcut policy violation: raw string literals present in closure"
        )
    # Only canonical `0` (from `Lifted.CSemi.ofNat_zero`) may ever appear as a natVal literal
    nonzero_nat_lits = sorted(
        {
            str(rec["natVal"])
            for ln in ndjson_text.splitlines()
            if ln.strip()
            for rec in (json.loads(ln),)
            if "natVal" in rec and str(rec["natVal"]) != "0"
        }
    )
    if nonzero_nat_lits:
        raise WernerHolevoError(
            f"Zero-shortcut policy violation: non-zero natVal literals present: {nonzero_nat_lits[:8]}"
        )
    rep = audit.report()
    rep["nonzero_nat_literals"] = nonzero_nat_lits
    return rep


def resolve_default_noetheron_wasm(forge_repo: Path | None = None) -> Path | None:
    """Locate unmodified `physproof-live/public/noetheron.wasm` in sibling workspaces."""
    base = (forge_repo or Path(__file__).resolve().parent.parent).resolve()
    candidates = [
        base.parent / "physproof-live" / "public" / "noetheron.wasm",
        Path.home() / "Projects" / "physproof-live" / "public" / "noetheron.wasm",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def verify_bdag_with_noetheron_wasm(
    bdag_bytes: bytes,
    *,
    noetheron_wasm_path: Path | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Independently verify a `.bdag` v0.1 closure in unmodified `noetheron.wasm`."""
    wasm_p = noetheron_wasm_path or resolve_default_noetheron_wasm()
    if wasm_p is None or not wasm_p.is_file():
        raise WernerHolevoError("Unable to locate unmodified noetheron.wasm.")
    node_bin = shutil.which("node")
    if not node_bin:
        raise WernerHolevoError("Node.js runtime not found for noetheron.wasm verification.")
    with tempfile.TemporaryDirectory(prefix="pp-wh-noetheron-") as td:
        bdag_p = Path(td) / "closure.bdag"
        bdag_p.write_bytes(bdag_bytes)
        proc = subprocess.run(
            [node_bin, "-e", _NODE_NOETHERON_RUNNER, str(wasm_p), str(bdag_p)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise WernerHolevoError(
            f"noetheron.wasm process failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:300]}"
        )
    out = json.loads(proc.stdout)
    if not out.get("ok") or int(out.get("rc", -1)) != 0:
        raise NoetheronRefusal(f"noetheron.wasm REJECTED .bdag payload: {out}")
    flags = int(out.get("flags", 0))
    if (flags & NOETHERON_FORBIDDEN_CIC0_FLAGS) != 0:
        raise NoetheronRefusal(
            f"noetheron.wasm detected non-pure-CIC_0 flags=0x{flags:04x} "
            f"(forbidden mask 0x{NOETHERON_FORBIDDEN_CIC0_FLAGS:04x})"
        )
    out["noetheron_wasm_sha256"] = hashlib.sha256(wasm_p.read_bytes()).hexdigest()
    out["pure_cic0"] = True
    return out


def verify_closure_with_lean(
    ndjson_text: str,
    decl_name: str,
    *,
    lean_path: Path | None = None,
) -> dict[str, Any]:
    """Independently check a pure-CIC_0 NDJSON closure in stock Lean v4.37.0 (`CheckClosure.lean`)."""
    lean_bin = locate_lean(lean_path)
    with tempfile.TemporaryDirectory(prefix="pp-wh-lean-") as td:
        td_p = Path(td)
        build_dir = td_p / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        closure_p = td_p / "werner_holevo_renyi5.ndjson"
        closure_p.write_text(ndjson_text, encoding="utf-8", newline="\n")
        runner = LeanRunner(lean_bin, build_dir)
        verdicts = runner.check([(closure_p, decl_name)])
    verdict = verdicts[0]
    if verdict.get("accepted") is not True or verdict.get("axioms") != []:
        raise WernerHolevoError(f"Lean v4.37.0 kernel rejected {decl_name}: {verdict}")
    return verdict


def verify_werner_holevo_certificate(
    *,
    decl_name: str,
    ndjson_text: str,
    mm0_claim: MulLtClaim,
    out_dir: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    lean_path: Path | None = None,
    check_lean: bool = True,
    require_lean: bool = False,
    max_raw_bytes: int = WERNER_HOLEVO_MAX_RAW_BYTES,
    max_wasm_ms: float = WERNER_HOLEVO_MAX_WASM_MS,
) -> dict[str, Any]:
    """Run the fail-closed verification stack on a Werner-Holevo CIC_0 disproof closure.

    Stage 5 only writes the `.mm0`/`.mmb` and `.cnf`/`.lpr` files; no `mm0-c` or `cake_lpr` runs.
    """
    raw_bytes = ndjson_text.encode("utf-8")
    if len(raw_bytes) >= max_raw_bytes:
        raise WernerHolevoError(
            f"Werner-Holevo raw NDJSON size {len(raw_bytes)} B >= {max_raw_bytes} B cap"
        )

    # Stage 1: Kernel-level NDJSON DAG pin (`--tier zero_axiom`)
    pin_report = audit_closure(ndjson_text.split("\n"), decl_name, tier="zero_axiom")
    if not pin_report.get("policy_ok"):
        raise WernerHolevoError(
            f"ndjson_pin --tier zero_axiom REJECTED {decl_name}: {pin_report.get('policy_violations')}"
        )
    if pin_report.get("axioms_used") or pin_report.get("quots_used") or pin_report.get("opaques_used"):
        raise WernerHolevoError(
            f"Non-zero axioms/quots/opaques in zero_axiom closure for {decl_name}"
        )

    # Stage 2: Kernel primitives + ZERO native Nat shortcuts guard
    prim_report = assert_zero_nat_shortcuts(ndjson_text)

    manage_tmp = out_dir is None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="pp-wh-verify-") if manage_tmp else None
    try:
        work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir)  # type: ignore[arg-type]
        work_dir.mkdir(parents=True, exist_ok=True)
        ndjson_gz_path = work_dir / f"{CONJECTURE_ID}.ndjson.gz"
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
        ndjson_gz_path.write_bytes(gz_bytes)

        # Stage 3: Unmodified nanoda_lib 0.4.33 kernel.wasm independent typecheck
        nanoda_rec = verify_cic0_closure_with_nanoda(
            ndjson_gz_path,
            decl_name,
            kernel_wasm_path=kernel_wasm_path or resolve_default_kernel_wasm(),
            tier="zero_axiom",
        )
        if float(nanoda_rec["wasm_elapsed_ms"]) >= max_wasm_ms:
            raise WernerHolevoError(
                f"nanoda_lib kernel.wasm 1T elapsed {nanoda_rec['wasm_elapsed_ms']} ms >= {max_wasm_ms} ms"
            )

        # Stage 4: Export to .bdag v0.1 + verify in unmodified Rust noetheron.wasm
        bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
        if bdag_bytes[:4] != BDAG_MAGIC:
            raise WernerHolevoError("Invalid BDAG magic header")
        if bdag_stats.uses_classical or bdag_stats.uses_quot:
            raise WernerHolevoError("BDAG exporter flagged classical/quot taint in pure-CIC_0 closure")
        noetheron_rec = verify_bdag_with_noetheron_wasm(
            bdag_bytes,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        if float(noetheron_rec["wasm_elapsed_ms"]) >= max_wasm_ms:
            raise WernerHolevoError(
                f"noetheron.wasm 1T elapsed {noetheron_rec['wasm_elapsed_ms']} ms >= {max_wasm_ms} ms"
            )
        if out_dir is not None:
            (work_dir / f"{CONJECTURE_ID}.bdag").write_bytes(bdag_bytes)

        # Stage 5: Write the files for `mm0-c` (`.mm0`/`.mmb` v1) and CakeML (`.cnf`/`.lpr`); nothing checks them here
        mm0_text, mmb_bytes = build_mm0_and_mmb([mm0_claim])
        if mmb_bytes[:4] != b"MM0B":
            raise WernerHolevoError("Invalid MMB v1 header")
        cnf_text, lpr_text = build_bitblasted_cnf_and_lpr_for_cert(
            mm0_claim.name,
            mm0_claim.a * mm0_claim.b,
            mm0_claim.c * mm0_claim.d,
        )
        if out_dir is not None:
            (work_dir / f"{CONJECTURE_ID}.mm0").write_text(mm0_text, encoding="utf-8", newline="\n")
            (work_dir / f"{CONJECTURE_ID}.mmb").write_bytes(mmb_bytes)
            (work_dir / f"{CONJECTURE_ID}.cnf").write_text(cnf_text, encoding="utf-8", newline="\n")
            (work_dir / f"{CONJECTURE_ID}.lpr").write_text(lpr_text, encoding="utf-8", newline="\n")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    # Stage 6: Stock Lean v4.37.0 C++ kernel check (when installed)
    lean_checked = False
    lean_version_str = ""
    lean_kernel_ms: float | None = None
    lean_axioms: list[str] = []
    lean_skip_reason = "" if check_lean else "not requested"
    if check_lean:
        lean_bin: Path | None = None
        try:
            lean_bin = locate_lean(lean_path)
        except LeanCheckError as exc:
            if require_lean:
                raise WernerHolevoError(f"Stock Lean v4.37.0 verification required but not found: {exc}") from exc
            lean_skip_reason = "Lean v4.37.0 not installed"
        if lean_bin is not None:
            try:
                lean_verdict = verify_closure_with_lean(ndjson_text, decl_name, lean_path=lean_bin)
            except LeanCheckError as exc:
                raise WernerHolevoError(f"Stock Lean v4.37.0 REJECTED {decl_name}: {exc}") from exc
            lean_checked = True
            lean_version_str = str(lean_verdict.get("lean") or "")
            lean_kernel_ms = float(lean_verdict.get("kernel_ms", 0.0))
            lean_axioms = list(lean_verdict.get("axioms") or [])

    receipt: dict[str, Any] = {
        "schema": SCHEMA_WERNER_HOLEVO_CERT,
        "conjecture_id": CONJECTURE_ID,
        "domain": CONJECTURE_DOMAIN,
        "epistemic_class": "CLASS_A_KERNEL_VERIFIED",
        "kernel_authority": KERNEL_AUTHORITY,
        "decl": decl_name,
        "ndjson_pin_zero_axiom_ok": True,
        "kernel_primitives_ok": True,
        "zero_nat_shortcuts_ok": True,
        "kernel_primitives_law_checked": list(prim_report["law_checked"]),
        "kernel_primitives_deaccelerated": list(prim_report["deaccelerated"]),
        "nat_literals": bool(prim_report["nat_literals"]),
        "axioms": list(nanoda_rec["axioms"]),
        "quots_used": list(nanoda_rec["quots_used"]),
        "opaques_used": list(nanoda_rec["opaques_used"]),
        "raw_bytes": int(nanoda_rec["raw_bytes"]),
        "gz_bytes": int(nanoda_rec["gz_bytes"]),
        "gz_sha256": str(nanoda_rec["gz_sha256"]),
        "kernel_statement_and_type_cone_sha256": str(nanoda_rec["kernel_statement_and_type_cone_sha256"]),
        "decls_checked": int(nanoda_rec["decls_checked"]),
        "nanoda_wasm_elapsed_ms": float(nanoda_rec["wasm_elapsed_ms"]),
        "nanoda_kernel_wasm_sha256": str(nanoda_rec["kernel_wasm_sha256"]),
        "noetheron_bdag_bytes": int(noetheron_rec["bdag_bytes"]),
        "noetheron_bdag_flags": int(noetheron_rec["flags"]),
        "noetheron_h_sig_blake3": str(noetheron_rec["h_sig_blake3"]),
        "noetheron_wasm_elapsed_ms": float(noetheron_rec["wasm_elapsed_ms"]),
        "noetheron_wasm_sha256": str(noetheron_rec["noetheron_wasm_sha256"]),
        "mm0_claim_name": mm0_claim.name,
        "mmb_bytes": len(mmb_bytes),
        "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
        "lpr_lines": len(lpr_text.strip().splitlines()),
        "lean_checked": lean_checked,
        "lean_skip_reason": lean_skip_reason,
        "lean_version": lean_version_str,
        "lean_kernel_ms": lean_kernel_ms,
        "lean_axioms": lean_axioms,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="werner_holevo_cert_receipt")
    return receipt


# ---------------------------------------------------------------------------
# 4. Constructive Tamper-Mutant Battery (Fail-Closed Rejection Proof)
# ---------------------------------------------------------------------------
def _tamper_witness_pos_in_ndjson(ndjson_text: str) -> str:
    """Mutate a `Pos.xI` -> `Pos.xO` constant inside the compiled `witness` definition."""
    lines = ndjson_text.splitlines()
    names: list[str] = [""]
    pos_xi_name_id: int | None = None
    pos_xo_name_id: int | None = None
    pos_xi_expr_id: int | None = None
    pos_xo_expr_id: int | None = None
    witness_def_idx: int | None = None

    records = [json.loads(ln) for ln in lines if ln.strip()]
    for idx, rec in enumerate(records):
        if "in" in rec:
            if "str" in rec:
                pre = names[int(rec["str"]["pre"])]
                seg = str(rec["str"]["str"])
                full = f"{pre}.{seg}" if pre else seg
            else:
                pre = names[int(rec["num"]["pre"])]
                full = f"{pre}.{rec['num']['i']}" if pre else str(rec["num"]["i"])
            names.append(full)
            if full == f"{WERNER_HOLEVO_NS}.Pos.xI":
                pos_xi_name_id = int(rec["in"])
            elif full == f"{WERNER_HOLEVO_NS}.Pos.xO":
                pos_xo_name_id = int(rec["in"])
        elif "ie" in rec and "const" in rec:
            nid = int(rec["const"]["name"])
            if nid == pos_xi_name_id and not rec["const"].get("us"):
                pos_xi_expr_id = int(rec["ie"])
            elif nid == pos_xo_name_id and not rec["const"].get("us"):
                pos_xo_expr_id = int(rec["ie"])
        elif "def" in rec and names[int(rec["def"]["name"])] == f"{WERNER_HOLEVO_NS}.witness":
            witness_def_idx = idx

    if pos_xi_expr_id is None or pos_xo_expr_id is None or witness_def_idx is None:
        raise WernerHolevoError("Unable to locate witness Pos constants for NDJSON tamper mutant")

    # Find an `app` whose `fn` is `Pos.xI` reachable from `witness.value` and flip it to `Pos.xO`
    # without colliding with any existing `(fn, arg)` app record, preserving valid NDJSON key order.
    expr_map: dict[int, int] = {int(r["ie"]): i for i, r in enumerate(records) if "ie" in r}
    existing_apps: set[tuple[int, int]] = {
        (int(r["app"]["fn"]), int(r["app"]["arg"])) for r in records if "app" in r
    }
    stack = [int(records[witness_def_idx]["def"]["value"])]
    seen: set[int] = set()
    flipped = False
    while stack:
        eid = stack.pop()
        if eid in seen:
            continue
        seen.add(eid)
        rec = records[expr_map[eid]]
        if "app" in rec:
            arg_id = int(rec["app"]["arg"])
            if int(rec["app"]["fn"]) == pos_xi_expr_id and (pos_xo_expr_id, arg_id) not in existing_apps:
                rec["app"]["fn"] = pos_xo_expr_id
                flipped = True
                break
            stack.append(int(rec["app"]["fn"]))
            stack.append(arg_id)
        elif "lam" in rec:
            stack.append(int(rec["lam"]["body"]))
        elif "letE" in rec:
            stack.append(int(rec["letE"]["value"]))
            stack.append(int(rec["letE"]["body"]))

    if not flipped:
        # Fallback: mutate `witness.value` directly by substituting `dPos` arg of `WernerHolevoCertData.mk`
        # with an already-existing different `Pos` expr (`Pos.xH` != `dPos`).
        pos_xh_expr_id: int | None = None
        for r in records:
            if "ie" in r and "const" in r and names[int(r["const"]["name"])] == f"{WERNER_HOLEVO_NS}.Pos.xH":
                pos_xh_expr_id = int(r["ie"])
                break
        if pos_xh_expr_id is None:
            raise WernerHolevoError("No Pos.xI application or Pos.xH fallback found to tamper witness")
        # Walk left spine of 6-arg `WernerHolevoCertData.mk dPos w m1 m2 m3 m4` to the `dPos` app
        cur = int(records[witness_def_idx]["def"]["value"])
        for _ in range(5):
            cur = int(records[expr_map[cur]]["app"]["fn"])
        records[expr_map[cur]]["app"]["arg"] = pos_xh_expr_id
    return "\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n"


def run_werner_holevo_tamper_mutants(
    *,
    valid_ndjson: str,
    valid_decl: str = WERNER_HOLEVO_DECL,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run constructive tamper mutants and assert EVERY ONE is killed fail-closed."""
    results: list[dict[str, Any]] = []

    # Mutant 1: Separable product state |00> where Tr(Y^5) = 1/256 (no breach)
    m1_killed = False
    m1_reason = ""
    try:
        compile_werner_holevo_disproof(WernerHolevoWitness(w=(1, 0, 0, 0, 0, 0, 0, 0, 0)))
    except (WernerHolevoError, CicError) as exc:
        m1_killed = True
        m1_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_wh_product_state_no_breach",
        "killed": m1_killed,
        "reason": m1_reason,
    })

    # Mutant 2: Renyi-2 multiplicative regime (Tr(Y^2) = 1/6 <= 1/4 for Bell state)
    m2_killed = False
    m2_reason = ""
    try:
        validate_werner_holevo_witness(DEFAULT_BELL_WITNESS, p=2)
    except WernerHolevoError as exc:
        m2_killed = True
        m2_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_wh_p2_multiplicative_regime",
        "killed": m2_killed,
        "reason": m2_reason,
    })

    # Mutant 3: Tampered NDJSON witness + spoofed axiom tested directly against kernels
    m3_killed = False
    m3_reason = ""
    try:
        tampered_ndjson = _tamper_witness_pos_in_ndjson(valid_ndjson)
        nanoda_rejected = False
        try:
            verify_werner_holevo_certificate(
                decl_name=valid_decl,
                ndjson_text=tampered_ndjson,
                mm0_claim=MulLtClaim("tamper_wh", 1, 10368, 256, 43, "tamper"),
                kernel_wasm_path=kernel_wasm_path,
                noetheron_wasm_path=noetheron_wasm_path,
                check_lean=False,
            )
        except (WernerHolevoError, NanodaFastPathError) as exc:
            # A missing kernel or a slow machine is no verdict, so only the kernel's own refusal counts.
            nanoda_rejected = isinstance(exc, KernelRefusal) or isinstance(exc.__cause__, KernelRefusal)
            m3_reason = f"{'nanoda_rejected' if nanoda_rejected else 'no_nanoda_verdict'}={str(exc)[:100]}"

        spoof_lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Quot.sound"}}),
            json.dumps({"in": 2, "str": {"pre": 0, "str": "ForgedWHRefutation"}}),
            json.dumps({"ie": 0, "sort": 0}),
            json.dumps({"axiom": {"name": 1, "levelParams": [], "type": 0}}),
            json.dumps({"thm": {"name": 2, "levelParams": [], "type": 0, "value": 0}}),
        ]
        noetheron_rejected = False
        with tempfile.TemporaryDirectory(prefix="pp-wh-spoof-") as td:
            sp_path = Path(td) / "spoof.ndjson"
            sp_path.write_text("\n".join(spoof_lines) + "\n", encoding="utf-8")
            sp_bdag, _ = export_ndjson_to_bdag(sp_path, mode="full")
            try:
                verify_bdag_with_noetheron_wasm(sp_bdag, noetheron_wasm_path=noetheron_wasm_path)
            except WernerHolevoError as exc:
                noetheron_rejected = isinstance(exc, NoetheronRefusal)
                m3_reason += f" | {'noetheron_rejected' if noetheron_rejected else 'no_noetheron_verdict'}={str(exc)[:70]}"

        m3_killed = bool(nanoda_rejected and noetheron_rejected)
    except Exception as exc:
        m3_killed = False
        m3_reason = f"unexpected_error={exc}"

    results.append({
        "mutant_id": "tamper_wh_ndjson_and_spoof_axiom",
        "killed": m3_killed,
        "reason": m3_reason,
    })

    if not all(r["killed"] for r in results):
        survivors = [f"{r['mutant_id']} ({r['reason']})" for r in results if not r["killed"]]
        raise WernerHolevoError(f"Werner-Holevo tamper mutant(s) SURVIVED: {survivors}")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile & multi-kernel verify the zero-shortcut CIC_0 Werner-Holevo Renyi-5 disproof."
    )
    ap.add_argument("--out-dir", default="", help="Optional output directory for .ndjson.gz/.bdag/.mm0/.mmb")
    ap.add_argument("--no-lean", action="store_true", help="Skip optional stock Lean v4.37.0 check")
    args = ap.parse_args(argv)

    decl, ndjson_text, meta = compile_werner_holevo_disproof()
    receipt = verify_werner_holevo_certificate(
        decl_name=decl,
        ndjson_text=ndjson_text,
        mm0_claim=meta["mm0_claim"],
        out_dir=Path(args.out_dir) if args.out_dir else None,
        check_lean=not args.no_lean,
    )
    mutants = run_werner_holevo_tamper_mutants(valid_ndjson=ndjson_text, valid_decl=decl)
    out = {"receipt": receipt, "mutants": mutants}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
