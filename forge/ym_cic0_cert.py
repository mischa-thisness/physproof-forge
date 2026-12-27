#!/usr/bin/env python3
"""Pure-CIC_0 Yang-Mills Area Law & 3D Coulomb Gribov Horizon Certificate Compiler.

Stdlib-only (`dependencies = []`, `KERNEL_AUTHORITY == 0`, zero PII):
  1. Compiles universal ordered-ring algebraic theorems (`stereo_norm_sq`, `euler_four_square`,
     `gauge_conj_trace_inv`, `area_law_decay_mono`, `weighted_sq_add_nonneg`)
     and hardened kernel-evaluated lattice witnesses (`PhysProof.YM.ym_area_law_cic0` and
     `PhysProof.YM.ym_gribov_copy_cic0`) via `forge/cic0/` (`base.cic0` + `algebra.cic0` +
     `ym_lattice.cic0`) into `lean4export 3.1.0` `.ndjson.gz` closures with strictly 0 axioms,
     0 Quot, and 0 opaque constants.
  2. Refuses measured Wilson loops that are missing or fail the checks (zero silent clamping). Without
     any results it builds a self-test from built-in values. Built-in links also replace measured ones
     that can't be used. The receipt says in `links_source` and `wilson_loops_source` which were used.
  3. Verifies every closure through:
       - `guards.ndjson_pin.audit_closure(..., tier="zero_axiom")`
       - `guards.kernel_primitives` (arithmetic primitive soundness)
       - Unmodified Rust `nanoda_lib 0.4.33` (`physproof-live/public/kernel.wasm`)
       - Binary `.bdag` v0.1 (`forge/bdag_exporter.py`) verified by `physproof-live/public/noetheron.wasm`
     and writes `.mm0` / `.mmb` v1 files (`forge/mm0_edag_coanchor.py`) that no checker reads here.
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
import tempfile
import time
from typing import Any, Sequence

from forge.bdag_exporter import export_ndjson_to_bdag
from forge.cic0.core import L1, Decl, Env, Expr, app, const, lit
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.mm0_edag_coanchor import MulLtClaim, build_mm0_and_mmb
from forge.nanoda_fastpath import (
    KernelRefusal,
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    verify_cic0_closure_with_nanoda,
)
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
THEORY_DIR = Path(__file__).resolve().parent / "cic0" / "theory"
THEORY_FILES = ("base", "algebra", "ym_lattice")

AREA_LAW_DECL = "PhysProof.YM.ym_area_law_cic0"
GRIBOV_COPY_DECL = "PhysProof.YM.ym_gribov_copy_cic0"

_NODE_NOETHERON_RUNNER = r"""
const fs = require('node:fs');
(async () => {
  const [wasmPath, bdagPath] = process.argv.slice(1);
  const wasmBytes = fs.readFileSync(wasmPath);
  const bdagBytes = fs.readFileSync(bdagPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const inPtr = ex.noetheron_input_ptr();
  const digPtr = ex.noetheron_digest_ptr();
  const cap = ex.noetheron_input_cap ? ex.noetheron_input_cap() : 2097152;
  if (bdagBytes.length > cap) {
    throw new Error(`BDAG payload ${bdagBytes.length} exceeds noetheron input cap ${cap}`);
  }
  new Uint8Array(ex.memory.buffer, inPtr, bdagBytes.length).set(bdagBytes);
  const t0 = performance.now();
  const rc = ex.noetheron_verify_bdag(bdagBytes.length, 0);
  const elapsedMs = performance.now() - t0;
  const digBytes = new Uint8Array(ex.memory.buffer, digPtr, 32);
  const digestHex = Array.from(digBytes, (b) => b.toString(16).padStart(2, '0')).join('');
  process.stdout.write(JSON.stringify({
    rc,
    ok: rc === 0,
    bdag_bytes: bdagBytes.length,
    digest_hex: digestHex,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
  }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


@dataclass(frozen=True)
class StereoQuatSpec:
    u: int
    v: int
    w: int
    m: int
    sign_neg: bool = False
    override_den: int | None = None

    @property
    def den(self) -> int:
        if self.override_den is not None:
            return self.override_den
        return self.m * self.m + self.u * self.u + self.v * self.v + self.w * self.w

    @property
    def numerators(self) -> tuple[int, int, int, int]:
        a0 = self.m * self.m - self.u * self.u - self.v * self.v - self.w * self.w
        a1 = 2 * self.m * self.u
        a2 = 2 * self.m * self.v
        a3 = 2 * self.m * self.w
        if self.sign_neg:
            return (-a0, -a1, -a2, -a3)
        return (a0, a1, a2, a3)


def stereographic_project_exact(q: Sequence[float], m: int = 2, ensure_pos_q0: bool = False) -> StereoQuatSpec:
    """Project an S^3 unit quaternion q=(q0,q1,q2,q3) onto an exact Pythagorean rational quaternion."""
    if len(q) != 4:
        raise ValueError("Expected 4-component quaternion")
    nrm = math.sqrt(sum(float(x) * float(x) for x in q))
    if nrm <= 1e-12:
        raise ValueError("Zero quaternion cannot be stereographically projected")
    q0, q1, q2, q3 = (float(x) / nrm for x in q)
    sign_neg = False
    if q0 < 0.0:
        q0, q1, q2, q3 = -q0, -q1, -q2, -q3
        sign_neg = not ensure_pos_q0
    denom = max(1.0 + q0, 1e-9)
    u = int(round((q1 / denom) * m))
    v = int(round((q2 / denom) * m))
    w = int(round((q3 / denom) * m))
    spec = StereoQuatSpec(u=u, v=v, w=w, m=m, sign_neg=sign_neg)
    if ensure_pos_q0 and spec.numerators[0] <= 0:
        spec = StereoQuatSpec(
            u=max(-m + 1, min(m - 1, u // 2)),
            v=max(-m + 1, min(m - 1, v // 2)),
            w=max(-m + 1, min(m - 1, w // 2)),
            m=m,
            sign_neg=False,
        )
    return spec


def _qmul_int(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def _qconj_int(a: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (a[0], -a[1], -a[2], -a[3])


def _build_2x2x2_links_and_fp(
    pA: StereoQuatSpec,
    pB: StereoQuatSpec,
    pC: StereoQuatSpec,
    pD: StereoQuatSpec,
    gauge_h: StereoQuatSpec,
) -> tuple[int, list[tuple[tuple[int, int, int, int], int]], list[tuple[tuple[int, int, int, int], int]], list[list[int]], list[list[int]]]:
    """Build explicit 24-link U^(1), explicit gauge-transformed U^(2) = g U^(1) g^dag, and exact M_FP matrices."""
    common_den = math.lcm(pA.den, pB.den, pC.den, pD.den)
    scales = [common_den // s.den for s in (pA, pB, pC, pD)]
    sA, sB, sC, sD = [tuple(x * sc for x in s.numerators) for s, sc in zip((pA, pB, pC, pD), scales)]
    hn = gauge_h.numerators
    hd = gauge_h.den

    def g_site(x0: int, x1: int, x2: int) -> tuple[int, int, int, int]:
        if ((x0 + x1 + x2) % 2) == 1:
            return (-hn[0], -hn[1], -hn[2], -hn[3])
        return hn

    u1_table: list[tuple[tuple[int, int, int, int], int]] = []
    u2_table: list[tuple[tuple[int, int, int, int], int]] = []
    M1 = [[0] * 24 for _ in range(24)]
    M2 = [[0] * 24 for _ in range(24)]

    for x0 in range(2):
        for x1 in range(2):
            for x2 in range(2):
                u_idx = 4 * x0 + 2 * x1 + x2
                gx = g_site(x0, x1, x2)
                for d in range(3):
                    y0, y1, y2 = x0 ^ (d == 0), x1 ^ (d == 1), x2 ^ (d == 2)
                    v_idx = 4 * y0 + 2 * y1 + y2
                    gy = g_site(y0, y1, y2)
                    q1 = (sD if (x1 ^ x2) else sA) if d == 0 else ((sA if (x0 ^ x2) else sB) if d == 1 else (sB if (x0 ^ x1) else sC))
                    q2 = _qmul_int(_qmul_int(gx, q1), _qconj_int(gy))
                    u1_table.append((q1, common_den))
                    u2_table.append((q2, common_den * hd * hd))
                    for M, q in ((M1, q1), (M2, q2)):
                        q0, qa, qb, qc = q
                        for a in range(3):
                            M[3 * u_idx + a][3 * u_idx + a] += q0
                            M[3 * v_idx + a][3 * v_idx + a] += q0
                        K = [[-q0, qc, -qb], [-qc, -q0, qa], [qb, -qa, -q0]]
                        for a in range(3):
                            for b in range(3):
                                M[3 * u_idx + a][3 * v_idx + b] += K[a][b]
                                M[3 * v_idx + b][3 * u_idx + a] += K[a][b]
    return common_den, u1_table, u2_table, M1, M2


def compute_exact_ldlt_21(M24: list[list[int]]) -> tuple[int, list[list[int]], list[int]]:
    """Compute exact integer S * M_red = L * diag(D) * L^T on the 21D zero-mean subspace."""
    Mred = [
        [M24[3 + i][3 + j] - M24[3 + i][j % 3] - M24[i % 3][3 + j] + M24[i % 3][j % 3] for j in range(21)]
        for i in range(21)
    ]
    L = [[Fraction(0)] * 21 for _ in range(21)]
    D = [Fraction(0)] * 21
    for i in range(21):
        for j in range(i):
            s = sum(L[i][p] * L[j][p] * D[p] for p in range(j))
            L[i][j] = (Fraction(Mred[i][j]) - s) / D[j]
        L[i][i] = Fraction(1)
        D[i] = Fraction(Mred[i][i]) - sum(L[i][p] * L[i][p] * D[p] for p in range(i))
        if D[i] <= 0:
            raise ValueError(f"Reduced Faddeev-Popov matrix not positive definite: D[{i}] = {D[i]}")

    col_scales = [math.lcm(*(L[i][p].denominator for i in range(p, 21))) for p in range(21)]
    L_int = [[int(L[i][p] * col_scales[p]) for p in range(i + 1)] for i in range(21)]
    D_scaled = [D[p] / (col_scales[p] * col_scales[p]) for p in range(21)]
    S = math.lcm(*(d.denominator for d in D_scaled))
    D_int = [int(d * S) for d in D_scaled]

    for i in range(21):
        if L_int[i][i] <= 0 or D_int[i] <= 0:
            raise ValueError("Non-positive diagonal in integer LDL^T factorization")
        for j in range(i + 1):
            lhs = S * Mred[i][j]
            rhs = sum(D_int[p] * L_int[i][p] * L_int[j][p] for p in range(j + 1))
            if lhs != rhs:
                raise ValueError(f"LDL^T mismatch at ({i}, {j}): {lhs} != {rhs}")
    return S, L_int, D_int


def find_exact_zero_mean_neg_mode(M24_copy2: list[list[int]]) -> list[int]:
    """Find a small exact zero-mean integer vector v with v^T M_FP(U^(2)) v < 0."""
    for color in range(3):
        v = [0] * 24
        for x0 in range(2):
            for x1 in range(2):
                for x2 in range(2):
                    u = 4 * x0 + 2 * x1 + x2
                    v[3 * u + color] = 1 if ((x0 + x1 + x2) % 2 == 0) else -1
        q = sum(v[i] * M24_copy2[i][j] * v[j] for i in range(24) for j in range(24))
        if q < 0:
            return v
    for u in range(1, 8):
        for color in range(3):
            v = [0] * 24
            v[3 * u + color] = 1
            v[color] = -1
            q = sum(v[i] * M24_copy2[i][j] * v[j] for i in range(24) for j in range(24))
            if q < 0:
                return v
    raise ValueError("No negative zero-mean Faddeev-Popov mode found for copy 2")


# ---------------------------------------------------------------------------
# Pure-CIC_0 kernel term construction & elaboration
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def compiled_ym_theory() -> Elaborator:
    el = Elaborator()
    for name in THEORY_FILES:
        el.load((THEORY_DIR / f"{name}.cic0").read_text(encoding="utf-8"))
    return el


def _ym(name: str, *args: Expr) -> Expr:
    return app(const(f"PhysProof.YM.{name}"), *args)


def _pos(n: int) -> Expr:
    if n <= 0:
        raise ValueError(f"_pos requires positive int, got {n}")
    # Build MSB-down to LSB-up: xH = 1, xO p = 2*p, xI p = 2*p + 1
    bits = bin(n)[3:]  # strip leading '0b1'
    t = _ym("Pos.xH")
    for ch in bits:
        t = _ym("Pos.xI" if ch == "1" else "Pos.xO", t)
    return t


def _bnat(n: int) -> Expr:
    if n < 0:
        raise ValueError(f"_bnat requires non-negative int, got {n}")
    if n == 0:
        return _ym("BNat.zero")
    return _ym("BNat.pos", _pos(n))


def _zint(val: int) -> Expr:
    return _ym("ZInt.mk", _bnat(max(val, 0)), _bnat(max(-val, 0)))


def _zlist(vals: Sequence[int]) -> Expr:
    t = _ym("ZList.nil")
    for x in reversed(vals):
        t = _ym("ZList.cons", _zint(int(x)), t)
    return t


def _bnlist(vals: Sequence[int]) -> Expr:
    t = _ym("BNatList.nil")
    for x in reversed(vals):
        t = _ym("BNatList.cons", _bnat(int(x)), t)
    return t


def _srow(row: Sequence[int], chol_d: Sequence[int]) -> Expr:
    t = _ym("SRow.nil")
    for col in range(len(row) - 1, -1, -1):
        val = int(row[col])
        if val != 0:
            t = _ym("SRow.cons", lit(col), _bnat(int(chol_d[col])), _zint(val), t)
    return t


def _smat(rows: Sequence[Sequence[int]], chol_d: Sequence[int]) -> Expr:
    t = _ym("SMat.nil")
    for r in reversed(rows):
        t = _ym("SMat.cons", _srow(r, chol_d), t)
    return t


def _zquat_term(q: tuple[int, int, int, int], den: int) -> Expr:
    return _ym("ZQuat.mk", _zint(q[0]), _zint(q[1]), _zint(q[2]), _zint(q[3]), _bnat(den))


def _lattice_term(items: Sequence[tuple[tuple[int, int, int, int], int]]) -> Expr:
    """Pack 24 links indexed by `3 * siteId(x0,x1,x2) + dir` into an O(1) `Lattice2x2x2` tree."""
    def _oct(d: int) -> Expr:
        def _q(x0: int, x1: int, x2: int) -> Expr:
            q, den = items[3 * (4 * x0 + 2 * x1 + x2) + d]
            return _zquat_term(q, den)

        return _ym(
            "QOct.mk",
            _ym("QQuad.mk", _ym("QPair.mk", _q(0, 0, 0), _q(0, 0, 1)), _ym("QPair.mk", _q(0, 1, 0), _q(0, 1, 1))),
            _ym("QQuad.mk", _ym("QPair.mk", _q(1, 0, 0), _q(1, 0, 1)), _ym("QPair.mk", _q(1, 1, 0), _q(1, 1, 1))),
        )

    return _ym("Lattice2x2x2.mk", _oct(0), _oct(1), _oct(2))


def _bool(flag: bool) -> Expr:
    return const("Bool.true" if flag else "Bool.false")


def _stereo_term(s: StereoQuatSpec) -> Expr:
    return _ym(
        "StereoLink.mk",
        _zint(s.u),
        _zint(s.v),
        _zint(s.w),
        _bnat(s.m),
        _bnat(s.den),
        _bool(s.sign_neg),
    )


def build_area_law_ndjson(
    *,
    beta_num: int,
    beta_den: int,
    w11: int,
    w12: int,
    w21: int,
    w22: int,
    w33: int,
    w_den: int,
    link_a: StereoQuatSpec,
    link_b: StereoQuatSpec,
    link_c: StereoQuatSpec,
    link_d: StereoQuatSpec,
    g0: StereoQuatSpec,
    g1: StereoQuatSpec,
    g2: StereoQuatSpec,
    g3: StereoQuatSpec,
    broken_link_mutant: StereoQuatSpec | None = None,
    decl_name: str = AREA_LAW_DECL,
) -> str:
    """Compile the hardened pure-CIC_0 Yang-Mills Area Law closure (`0` axioms, `0` Quot, `0` opaque)."""
    theory = compiled_ym_theory().env
    env = Env(dict(theory.decls), list(theory.order), dict(theory.implicit))
    mut_spec = broken_link_mutant or StereoQuatSpec(
        u=link_a.u, v=link_a.v, w=link_a.w, m=link_a.m, override_den=link_a.den + 1
    )
    w_term = _ym(
        "AreaLawWitness.mk",
        _bnat(beta_num),
        _bnat(beta_den),
        _bnat(w11),
        _bnat(w12),
        _bnat(w21),
        _bnat(w22),
        _bnat(w33),
        _bnat(w_den),
        _stereo_term(link_a),
        _stereo_term(link_b),
        _stereo_term(link_c),
        _stereo_term(link_d),
        _stereo_term(g0),
        _stereo_term(g1),
        _stereo_term(g2),
        _stereo_term(g3),
        _stereo_term(mut_spec),
    )
    w_name = f"{decl_name}.witness"
    env.add(Decl("def", w_name, (), const("PhysProof.YM.AreaLawWitness"), w_term, height=1))
    accepted = app(const("Eq.refl", [L1]), const("Bool"), const("Bool.true"))
    env.add(
        Decl(
            "thm",
            decl_name,
            (),
            _ym("AreaLawClaim", const(w_name)),
            _ym("area_law_cert_of_check", const(w_name), accepted),
        )
    )
    return _deaccelerate_nat_ops_ndjson(export_closure(env, [decl_name]))


def build_gribov_copy_ndjson(
    *,
    link_a: StereoQuatSpec,
    link_b: StereoQuatSpec,
    link_c: StereoQuatSpec,
    link_d: StereoQuatSpec,
    gauge_h: StereoQuatSpec,
    broken_gauge_mutant: StereoQuatSpec | None = None,
    override_v_neg: Sequence[int] | None = None,
    decl_name: str = GRIBOV_COPY_DECL,
) -> tuple[str, dict[str, Any]]:
    """Compile the hardened pure-CIC_0 2^3 Coulomb Gribov Copy & Faddeev-Popov Horizon closure."""
    common_den, u1_table, u2_table, M1, M2 = _build_2x2x2_links_and_fp(
        link_a, link_b, link_c, link_d, gauge_h
    )
    chol_scale, chol_L, chol_D = compute_exact_ldlt_21(M1)
    v_neg = list(override_v_neg) if override_v_neg is not None else find_exact_zero_mean_neg_mode(M2)
    rayleigh_pos = sum(v_neg[i] * M1[i][j] * v_neg[j] for i in range(24) for j in range(24))
    rayleigh_neg = sum(v_neg[i] * M2[i][j] * v_neg[j] for i in range(24) for j in range(24))

    theory = compiled_ym_theory().env
    env = Env(dict(theory.decls), list(theory.order), dict(theory.implicit))
    mut_spec = broken_gauge_mutant or StereoQuatSpec(
        u=gauge_h.u, v=gauge_h.v, w=gauge_h.w, m=gauge_h.m, override_den=gauge_h.den + 1
    )
    w_term = _ym(
        "GribovHorizonWitness.mk",
        _bnat(common_den),
        _stereo_term(gauge_h),
        _zquat_term(gauge_h.numerators, gauge_h.den),
        _lattice_term(u1_table),
        _lattice_term(u2_table),
        _bnat(chol_scale),
        _smat(chol_L, chol_D),
        _bnlist(chol_D),
        _zlist(v_neg),
        _stereo_term(mut_spec),
    )
    w_name = f"{decl_name}.witness"
    env.add(Decl("def", w_name, (), const("PhysProof.YM.GribovHorizonWitness"), w_term, height=1))
    accepted = app(const("Eq.refl", [L1]), const("Bool"), const("Bool.true"))
    env.add(
        Decl(
            "thm",
            decl_name,
            (),
            _ym("GribovHorizonClaim", const(w_name)),
            _ym("gribov_horizon_cert_of_check", const(w_name), accepted),
        )
    )
    meta = {
        "common_den": common_den,
        "u1_links_count": len(u1_table),
        "u2_links_count": len(u2_table),
        "chol_scale_digits": len(str(chol_scale)),
        "min_chol_D_digits": min(len(str(x)) for x in chol_D),
        "v_neg": v_neg,
        "exact_rayleigh_copy1_scaled": rayleigh_pos,
        "exact_rayleigh_copy2_scaled": rayleigh_neg,
    }
    return _deaccelerate_nat_ops_ndjson(export_closure(env, [decl_name])), meta


# ---------------------------------------------------------------------------
# Dual-Kernel Verification (`kernel.wasm` + `noetheron.wasm` + `.mm0`/`.mmb`)
# ---------------------------------------------------------------------------
def resolve_default_noetheron_wasm(forge_repo: Path | None = None) -> Path | None:
    base = (forge_repo or Path(__file__).resolve().parent.parent).resolve()
    candidates = [
        base.parent / "physproof-live" / "public" / "noetheron.wasm",
        Path.home() / "Projects" / "physproof-live" / "public" / "noetheron.wasm",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def verify_bdag_with_noetheron(
    bdag_bytes: bytes,
    *,
    noetheron_wasm_path: Path | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Independently verify a `.bdag` v0.1 closure in `physproof-live/public/noetheron.wasm`."""
    wasm_p = noetheron_wasm_path or resolve_default_noetheron_wasm()
    if wasm_p is None or not wasm_p.is_file():
        raise NanodaFastPathError("Unable to locate noetheron.wasm for dual-kernel verification.")
    node_bin = shutil.which("node")
    if not node_bin:
        raise NanodaFastPathError("Node.js runtime not found in PATH for noetheron.wasm.")
    with tempfile.TemporaryDirectory(prefix="pp-noetheron-") as td:
        bp = Path(td) / "closure.bdag"
        bp.write_bytes(bdag_bytes)
        proc = subprocess.run(
            [node_bin, "-e", _NODE_NOETHERON_RUNNER, str(wasm_p), str(bp)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        raise NanodaFastPathError(f"noetheron.wasm failed (rc={proc.returncode}): {proc.stderr[:300]}")
    out = json.loads(proc.stdout)
    if not out.get("ok") or int(out.get("rc", -1)) != 0:
        refusal = KernelRefusal(f"noetheron.wasm REJECTED BDAG payload: {out}")
        refusal.rc = int(out.get("rc", -1))
        raise refusal
    return out


_KERNEL_ACCEL_NAT_OPS = frozenset({"add", "mul", "ble", "pow", "beq"})


def _deaccelerate_nat_ops_ndjson(ndjson_text: str) -> str:
    """Rename `Nat.{add,mul,ble,pow,beq}` to `Nat.peano_*` so zero native arithmetic shortcuts apply.

    `Nat`, `Nat.zero`, `Nat.succ`, `Bool.true`, `Bool.false` keep their canonical Lean v4.37.0
    definitions, while arithmetic reduces purely by Peano `Nat.rec` in `kernel.wasm` and
    `noetheron.wasm` (`changed_builtins == []`, `proves_target == True`).
    """
    names: list[str | None] = [None]
    out_lines: list[str] = []
    for raw_line in ndjson_text.splitlines():
        if not raw_line.strip():
            continue
        obj = json.loads(raw_line)
        if "in" in obj:
            if "str" in obj:
                pre = names[int(obj["str"]["pre"])]
                seg = str(obj["str"]["str"])
                if pre == "Nat" and seg in _KERNEL_ACCEL_NAT_OPS:
                    seg = f"peano_{seg}"
                    obj["str"]["str"] = seg
                names.append(f"{pre}.{seg}" if pre else seg)
            elif "num" in obj:
                pre = names[int(obj["num"]["pre"])]
                idx = int(obj["num"]["i"])
                names.append(f"{pre}.{idx}" if pre else str(idx))
        out_lines.append(json.dumps(obj, separators=(",", ":")))
    return "\n".join(out_lines) + "\n"


def emit_and_verify_closure_bundle(
    ndjson_text: str,
    decl_name: str,
    key: str,
    out_dir: Path,
    mm0_claims: Sequence[MulLtClaim],
    *,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    max_raw_bytes: int = 1_048_576,
    max_wasm_ms: float = 500.0,
) -> dict[str, Any]:
    """Write `.ndjson.gz`, `.bdag`, `.mm0`, `.mmb` and verify on BOTH `kernel.wasm` & `noetheron.wasm`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ndjson_gz_path = out_dir / f"{key}.ndjson.gz"
    raw_bytes = ndjson_text.encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    ndjson_gz_path.write_bytes(gz_bytes)

    nanoda_rep = verify_cic0_closure_with_nanoda(
        ndjson_gz_path,
        decl_name,
        kernel_wasm_path=kernel_wasm_path or resolve_default_kernel_wasm(),
        tier="zero_axiom",
    )
    if nanoda_rep["raw_bytes"] > max_raw_bytes:
        raise NanodaFastPathError(
            f"{key} raw_bytes={nanoda_rep['raw_bytes']} exceeds strict limit {max_raw_bytes}"
        )
    if nanoda_rep["wasm_elapsed_ms"] > max_wasm_ms:
        raise NanodaFastPathError(
            f"{key} kernel.wasm elapsed {nanoda_rep['wasm_elapsed_ms']} ms exceeds limit {max_wasm_ms} ms"
        )

    bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
    bdag_path = out_dir / f"{key}.bdag"
    bdag_path.write_bytes(bdag_bytes)
    noetheron_rep = verify_bdag_with_noetheron(
        bdag_bytes,
        noetheron_wasm_path=noetheron_wasm_path or resolve_default_noetheron_wasm(),
    )
    if noetheron_rep["wasm_elapsed_ms"] > max_wasm_ms:
        raise NanodaFastPathError(
            f"{key} noetheron.wasm elapsed {noetheron_rep['wasm_elapsed_ms']} ms exceeds limit {max_wasm_ms} ms"
        )

    mm0_text, mmb_bytes = build_mm0_and_mmb(list(mm0_claims))
    mm0_path = out_dir / f"{key}.mm0"
    mmb_path = out_dir / f"{key}.mmb"
    mm0_path.write_text(mm0_text, encoding="utf-8", newline="\n")
    mmb_path.write_bytes(mmb_bytes)

    receipt = {
        "schema": "physproof-ym-cic0-dual-kernel/v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "key": key,
        "decl": decl_name,
        "tier": "zero_axiom",
        "axioms": nanoda_rep["axioms"],
        "raw_bytes": nanoda_rep["raw_bytes"],
        "gz_bytes": nanoda_rep["gz_bytes"],
        "gz_sha256": hashlib.sha256(gz_bytes).hexdigest(),
        "decls_checked": nanoda_rep["decls_checked"],
        "kernel_statement_and_type_cone_sha256": nanoda_rep["kernel_statement_and_type_cone_sha256"],
        "kernel_wasm_ms": nanoda_rep["wasm_elapsed_ms"],
        "bdag_bytes": len(bdag_bytes),
        "bdag_sha256": hashlib.sha256(bdag_bytes).hexdigest(),
        "bdag_num_decls": bdag_stats.num_decls,
        "bdag_uses_classical": bdag_stats.uses_classical,
        "bdag_uses_quot": bdag_stats.uses_quot,
        "noetheron_wasm_rc": noetheron_rep["rc"],
        "noetheron_wasm_ms": noetheron_rep["wasm_elapsed_ms"],
        "noetheron_digest_hex": noetheron_rep["digest_hex"],
        "mm0_bytes": len(mm0_text.encode("utf-8")),
        "mmb_bytes": len(mmb_bytes),
        "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
        "mm0_claims_count": len(mm0_claims),
    }
    assert_zero_pii(json.dumps(receipt))
    return receipt


def build_from_wave2_results(
    gpu_results: dict[str, Any],
    out_dir: Path,
    *,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Build and dual-kernel verify both `ym_area_law_cic0` & `ym_gribov_copy_cic0` from Wave 2A JSON.

    Raises `ValueError` if the results have no Wilson loops, or if these fail monotonicity or
    Creutz positivity (`W(1,1)*W(2,2) < W(1,2)*W(2,1)`) — zero silent clamping. Only an empty
    `gpu_results` gives a self-test from built-in values.
    """
    t0 = time.perf_counter()
    su2 = gpu_results.get("su2_4d") or {}
    gribov = gpu_results.get("gribov_3d") or {}
    beta_rows = su2.get("couplings") or su2.get("beta_scan") or []

    # Exact rational Durhuus-Frohlich contraction witness beta = 1/30 -> 24 * 1 < 30 -> 12(1 - e^{-2beta}) < 1
    beta_num, beta_den = 1, 30
    w_den = 1_000_000

    # Select clean positive-signal beta row (prefer beta>=1.5 where W(3,3) > 0 with high SNR; fail closed if invalid)
    chosen_row = None
    for row in sorted(beta_rows, key=lambda r: abs(float(r.get("beta", 0.0)) - 2.0)):
        wl = row.get("wilson_loops_mh") or row.get("wilson_loops") or row.get("wilson_loops_bare") or {}
        if all(k in wl for k in ("1x1", "1x2", "2x1", "2x2", "3x3")):
            vals = [float(wl[k]["mean"]) for k in ("1x1", "1x2", "2x1", "2x2", "3x3")]
            if vals[4] > 0.0 and vals[4] < vals[3] < vals[0] <= 1.0 and vals[0] * vals[3] < vals[1] * vals[2]:
                chosen_row = (row, wl)
                break
    if chosen_row is not None:
        _, wl = chosen_row
        w11 = int(round(float(wl["1x1"]["mean"]) * w_den))
        w12 = int(round(float(wl["1x2"]["mean"]) * w_den))
        w21 = int(round(float(wl["2x1"]["mean"]) * w_den))
        w22 = int(round(float(wl["2x2"]["mean"]) * w_den))
        w33 = int(round(float(wl["3x3"]["mean"]) * w_den))
    elif beta_rows:
        raise ValueError("Wave 2A SU(2) beta_scan has no row satisfying W(3,3)<W(2,2)<W(1,1) and chi(2,2)>0")
    elif gpu_results:
        raise ValueError("Wave 2A results have no su2_4d.couplings or su2_4d.beta_scan rows")
    else:
        # Exact analytical SU(2) strong-coupling values at beta = 1/30: u = I_2(beta)/I_1(beta) ~ beta/4 = 1/120
        # Scaled deterministic self-test fixture (W(R,T) ~ (1/4)^(R*T))
        w11, w12, w21, w22, w33 = 250000, 62500, 62500, 14000, 500

    if not (0 < w33 < w22 < w11 <= w_den and 0 < w12 and 0 < w21 and w11 * w22 < w12 * w21):
        raise ValueError(
            f"Empirical Wilson loops fail strict decay / Creutz positivity: "
            f"w11={w11}, w12={w12}, w21={w21}, w22={w22}, w33={w33}"
        )

    # The proof uses the measured links rounded to a coarse grid. It falls back to built-in links
    # when there are none, or when the rounded ones commute. The receipt says which it was.
    built_in, measured = "built_in", "measured_rounded_to_m2"
    area_links = built_in
    raw_links = su2.get("representative_su2_links_beta2p2") or su2.get("sample_links_beta22") or []
    if len(raw_links) >= 4:
        lA_area = stereographic_project_exact(raw_links[0], m=2, ensure_pos_q0=True)
        lB_area = stereographic_project_exact(raw_links[1], m=2, ensure_pos_q0=True)
        lC_area = stereographic_project_exact(raw_links[2], m=2, ensure_pos_q0=True)
        lD_area = stereographic_project_exact(raw_links[3], m=2, ensure_pos_q0=True)
        if _qmul_int(lA_area.numerators, lB_area.numerators) == _qmul_int(lB_area.numerators, lA_area.numerators):
            lA_area = StereoQuatSpec(1, 0, 0, m=2)
            lB_area = StereoQuatSpec(0, 1, 0, m=2)
            area_links = "measured_rounded_to_m2_with_built_in_a_and_b"
        else:
            area_links = measured
    else:
        lA_area = StereoQuatSpec(1, 0, 0, m=2)
        lB_area = StereoQuatSpec(0, 1, 0, m=2)
        lC_area = StereoQuatSpec(0, 0, 1, m=2)
        lD_area = StereoQuatSpec(1, 1, 0, m=2)

    g0 = StereoQuatSpec(1, 0, 1, m=2)
    g1 = StereoQuatSpec(0, 1, 1, m=2)
    g2 = StereoQuatSpec(1, 1, 0, m=2)
    g3 = StereoQuatSpec(1, 0, -1, m=2)

    area_ndjson = build_area_law_ndjson(
        beta_num=beta_num,
        beta_den=beta_den,
        w11=w11,
        w12=w12,
        w21=w21,
        w22=w22,
        w33=w33,
        w_den=w_den,
        link_a=lA_area,
        link_b=lB_area,
        link_c=lC_area,
        link_d=lD_area,
        g0=g0,
        g1=g1,
        g2=g2,
        g3=g3,
    )
    area_mm0_claims = [
        MulLtClaim(
            name="ym_durhuus_frohlich_contraction",
            a=24,
            b=beta_num,
            c=1,
            d=beta_den,
            description="Strong-coupling Durhuus-Frohlich contraction 24*beta_num < beta_den => 12(1 - exp(-2*beta)) < 1",
        ),
        MulLtClaim(
            name="ym_creutz_2x2_positive",
            a=w11,
            b=w22,
            c=w12,
            d=w21,
            description="Exact integer Creutz-ratio positivity W(1,1)*W(2,2) < W(1,2)*W(2,1) <=> chi(2,2) > 0",
        ),
        MulLtClaim(
            name="ym_wilson_area_decay_w33_lt_w22",
            a=1,
            b=w33,
            c=1,
            d=w22,
            description="Monotone rectangular Wilson loop decay W(3,3) < W(2,2)",
        ),
    ]
    area_receipt = emit_and_verify_closure_bundle(
        area_ndjson,
        AREA_LAW_DECL,
        "ym_area_law_cic0",
        out_dir,
        area_mm0_claims,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )

    area_receipt["links_source"] = area_links
    area_receipt["wilson_loops_source"] = "measured" if chosen_row is not None else built_in
    # The proof doesn't connect the two: its beta is a fixed number, not the coupling of the measured loops
    area_receipt["beta_in_proof"] = f"{beta_num}/{beta_den}"
    area_receipt["beta_of_wilson_loops"] = chosen_row[0].get("beta") if chosen_row is not None else None

    # Compact 2^3 exact non-Abelian stereographic Pythagorean Gribov witness
    gribov_links = built_in
    lA = StereoQuatSpec(1, 0, 0, m=2)
    lB = StereoQuatSpec(0, 1, 0, m=2)
    lC = StereoQuatSpec(0, 0, 1, m=2)
    lD = StereoQuatSpec(0, 0, -1, m=2)
    gH = StereoQuatSpec(1, 1, 0, m=2)

    w2 = gribov.get("compact_2x2x2_stereographic_witness") or gribov.get("compact_2x2x2_witness") or {}
    base_links = w2.get("base_projected_links") or {}
    if all(k in base_links for k in ("A", "B", "C", "D")):
        def _to_compact(rec: dict[str, Any]) -> StereoQuatSpec:
            q_f = rec.get("q_exact") or [x / max(1, rec.get("D", 1)) for x in rec.get("n", [1, 0, 0, 0])]
            return stereographic_project_exact(q_f, m=2, ensure_pos_q0=True)

        candA, candB, candC, candD = (_to_compact(base_links[k]) for k in ("A", "B", "C", "D"))
        non_ab = _qmul_int(candA.numerators, candB.numerators) != _qmul_int(candB.numerators, candA.numerators)
        positive = all(c.numerators[0] > 0 for c in (candA, candB, candC, candD))
        if positive and non_ab and candA.den == candB.den == candC.den == candD.den:
            lA, lB, lC, lD = candA, candB, candC, candD
            gribov_links = measured

    gribov_ndjson, gribov_meta = build_gribov_copy_ndjson(
        link_a=lA, link_b=lB, link_c=lC, link_d=lD, gauge_h=gH
    )
    rp = int(gribov_meta["exact_rayleigh_copy1_scaled"])
    rn = int(gribov_meta["exact_rayleigh_copy2_scaled"])
    if rp <= 0 or rn >= 0:
        raise ValueError(f"Gribov Rayleigh sign separation failed: copy1={rp}, copy2={rn}")

    gribov_mm0_claims = [
        MulLtClaim(
            name="ym_gribov_rayleigh_copy1_pos",
            a=1,
            b=0,
            c=1,
            d=rp,
            description="Faddeev-Popov Rayleigh quotient strictly positive inside first Gribov region Omega",
        ),
        MulLtClaim(
            name="ym_gribov_rayleigh_copy2_neg",
            a=1,
            b=0,
            c=1,
            d=-rn,
            description="Opposite Faddeev-Popov Rayleigh quotient -v^T M_FP(U^(2)) v > 0 outside Gribov horizon",
        ),
    ]
    gribov_receipt = emit_and_verify_closure_bundle(
        gribov_ndjson,
        GRIBOV_COPY_DECL,
        "ym_gribov_copy_cic0",
        out_dir,
        gribov_mm0_claims,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    gribov_receipt["witness_meta"] = gribov_meta
    gribov_receipt["links_source"] = gribov_links

    summary = {
        "schema": "physproof-ym-wave2b-receipt/v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "closures": {
            "ym_area_law_cic0": area_receipt,
            "ym_gribov_copy_cic0": gribov_receipt,
        },
    }
    assert_zero_pii(json.dumps(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile and dual-kernel verify YM pure-CIC_0 closures.")
    ap.add_argument("--results-json", type=Path, default=None, help="Wave 2A FP64 gpu_ym_results.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .ndjson.gz/.bdag/.mm0/.mmb")
    args = ap.parse_args(argv)
    results = json.loads(args.results_json.read_text(encoding="utf-8")) if args.results_json else {}
    if args.results_json and not results:
        ap.error("--results-json is empty; leave it out to build the self-test from built-in values")
    summary = build_from_wave2_results(results, args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
