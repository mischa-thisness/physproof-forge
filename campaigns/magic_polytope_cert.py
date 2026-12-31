#!/usr/bin/env python3
"""Quantum Magic-State Polytope Farkas LP & Pure-CIC_0 Dual-Wasm Certificate Generator.

Strictly off-kernel (`KERNEL_AUTHORITY == 0`), zero third-party dependencies in the core
(Python >= 3.10 standard library only). Computes exact stabilizer-polytope vertex sets
(`n=1 -> 6`, `n=2 -> 60`, `n=3 -> 1,080` in `{-1, 0, +1}^{4^n - 1}`), validates exact
integer Farkas dual witnesses discovered on Google Colab `U3`, compiles each witness
into a zero-axiom pure-`CIC_0` proof closure (`MagicFarkas.farkas_sound`), and runs
every closure + fail-closed tamper mutant through two programs. Only the first one checks the proof:
  1. `ndjson_pin --tier zero_axiom` + `kernel_primitives` + `nanoda_lib 0.4.33` (`kernel.wasm`)
  2. `noetheron-core-bdag` (`noetheron.wasm`, `rc == 0`, `flags == 0`, `< 200 ms` 1T): structure
     and hashes of the `.bdag` file. It has no type checker and also accepts a false certificate.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence

from forge.bdag_exporter import export_ndjson_to_bdag
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.nanoda_fastpath import (
    NanodaFastPathError,
    locate_kernel,
    run_nanoda_kernel,
    verify_cic0_closure_with_nanoda,
)
from forge.ym_cic0_cert import _deaccelerate_nat_ops_ndjson
from guards.magic_farkas_guard import (
    EXACT_FIELD_RADICANDS,
    GPU7_PILOT_MAX_GAP,
    GPU7_PILOT_REF_TOL,
    GPU7_PILOT_STATE_IDS,
    KERNEL_AUTHORITY,
    MAX_WASM_VERIFY_MS,
    SCHEMA_MAGIC_EXACT_CERT,
    SCHEMA_MAGIC_FARKAS_RECEIPT,
    MagicFarkasGuardError,
    QuadRat,
    bits_to_full_pauli_index,
    exact_dual_max_over_stabilizers,
    expand_stabilizer_generators,
    expected_lagrangian_count,
    expected_stabilizer_count,
    full_pauli_index_to_bits,
    full_pauli_index_to_label,
    iter_lagrangian_subspaces,
    validate_farkas_witness_spec,
    validate_gpu7_pilot_result,
    validate_magic_cert_receipt,
    validate_primal_rom_decomposition,
    verify_exact_rom_certificate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
THEORY_DIR = REPO_ROOT / "forge" / "cic0" / "theory"
THEORY_PATH = THEORY_DIR / "magic_farkas.cic0"
BASE_THEORY_FILES = ("base.cic0", "algebra.cic0", "magic_farkas.cic0")

_NOETHERON_NODE_HARNESS = r"""
const fs = require('fs');
const { performance } = require('perf_hooks');
const [wasmPath, bdagPath] = process.argv.slice(1);
(async () => {
  const wasmBytes = fs.readFileSync(wasmPath);
  const bdagBytes = fs.readFileSync(bdagPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const mem = new Uint8Array(ex.memory.buffer);
  const inPtr = ex.noetheron_input_ptr();
  const digPtr = ex.noetheron_digest_ptr();
  if (bdagBytes.length > mem.length - inPtr) {
    console.log(JSON.stringify({ ok: false, rc: -99, flags: -1, ms: 0, error: 'input_too_large' }));
    return;
  }
  mem.set(bdagBytes, inPtr);
  const t0 = performance.now();
  const rc = ex.noetheron_verify_bdag(bdagBytes.length, 0);
  const ms = performance.now() - t0;
  const flags = typeof ex.noetheron_last_flags === 'function' ? ex.noetheron_last_flags() : -1;
  const hSig = Buffer.from(mem.slice(digPtr, digPtr + 32)).toString('hex');
  console.log(JSON.stringify({ ok: rc === 0 && flags === 0, rc, flags, ms: Number(ms.toFixed(3)), h_sig: hSig, bytes: bdagBytes.length }));
})().catch((err) => {
  console.log(JSON.stringify({ ok: false, rc: -1, flags: -1, ms: 0, error: String(err) }));
  process.exit(0);
});
"""


@dataclass(frozen=True)
class MagicCertificateSpec:
    cert_id: str
    label: str
    state_symbol: str
    n_qubits: int
    theorem_name: str
    target_num: tuple[int, ...]
    target_den: int
    full_dual_y: tuple[int, ...]
    full_dual_y0: int
    full_bound_b: int
    full_bound_abs: int
    full_rom_exact_label: str
    full_rom_exact_value: float
    cert_support: tuple[int, ...]
    cert_dual_y: tuple[int, ...]
    cert_bound_b: int
    cert_bound_abs: int
    description: str


def _symp_inner(a: int, b: int, n_qubits: int) -> int:
    mask = (1 << n_qubits) - 1
    ax, az = a >> n_qubits, a & mask
    bx, bz = b >> n_qubits, b & mask
    return ((ax & bz).bit_count() ^ (az & bx).bit_count()) & 1


def _pauli_mul_phase(a: int, b: int, n_qubits: int) -> int:
    tot = 0
    for q in range(n_qubits):
        pa = ((a >> (n_qubits + q)) & 1, (a >> q) & 1)
        pb = ((b >> (n_qubits + q)) & 1, (b >> q) & 1)
        if pa == (0, 0) or pb == (0, 0) or pa == pb:
            continue
        if (pa, pb) in (((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (1, 0))):
            tot += 1
        else:
            tot += 3
    return tot & 3


def _bits_to_pauli_index(bits: int, n_qubits: int) -> int:
    idx = 0
    for q in range(n_qubits - 1, -1, -1):
        x = (bits >> (n_qubits + q)) & 1
        z = (bits >> q) & 1
        d = 1 if (x, z) == (1, 0) else 2 if (x, z) == (1, 1) else 3 if (x, z) == (0, 1) else 0
        idx = idx * 4 + d
    return idx - 1


def pauli_index_to_label(index: int, n_qubits: int) -> str:
    val = index + 1
    chars = "IXYZ"
    out = []
    for _ in range(n_qubits):
        out.append(chars[val % 4])
        val //= 4
    return "".join(reversed(out))


_VERTEX_CACHE: dict[int, tuple[tuple[int, ...], ...]] = {}


def enumerate_stabilizer_vertices(n_qubits: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate all pure n-qubit stabilizer state Pauli expectation vectors in {-1,0,+1}^{4^n-1}.

    Exact counts: n=1 -> 6, n=2 -> 60, n=3 -> 1,080.
    """
    if n_qubits not in (1, 2, 3):
        raise ValueError(f"Supported n_qubits in (1, 2, 3); got {n_qubits}")
    if n_qubits in _VERTEX_CACHE:
        return _VERTEX_CACHE[n_qubits]

    dim = (4**n_qubits) - 1
    subspaces: set[frozenset[int]] = set()

    def _rec(gens: list[int], span: set[int]) -> None:
        if len(gens) == n_qubits:
            subspaces.add(frozenset(span))
            return
        start = gens[-1] + 1 if gens else 1
        for cand in range(start, 1 << (2 * n_qubits)):
            if cand in span:
                continue
            if all(_symp_inner(cand, g, n_qubits) == 0 for g in gens):
                next_span = set(span)
                for s in span:
                    next_span.add(s ^ cand)
                _rec(gens + [cand], next_span)

    _rec([], {0})

    verts: set[tuple[int, ...]] = set()
    for sp in subspaces:
        basis: list[int] = []
        built = {0}
        for el in sorted(sp):
            if el not in built:
                basis.append(el)
                built = built | {s ^ el for s in built}
                if len(basis) == n_qubits:
                    break
        elem_bits = [0] * (1 << n_qubits)
        elem_sign = [1] * (1 << n_qubits)
        for mask in range(1, 1 << n_qubits):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev = mask ^ lsb
            b = basis[i]
            ph = _pauli_mul_phase(elem_bits[prev], b, n_qubits)
            if ph not in (0, 2):
                raise RuntimeError(f"Non-real phase {ph} in commuting stabilizer subgroup")
            elem_bits[mask] = elem_bits[prev] ^ b
            elem_sign[mask] = elem_sign[prev] * (1 if ph == 0 else -1)
        for sign_mask in range(1 << n_qubits):
            vec = [0] * dim
            for mask in range(1, 1 << n_qubits):
                s = elem_sign[mask]
                if (mask & sign_mask).bit_count() & 1:
                    s = -s
                vec[_bits_to_pauli_index(elem_bits[mask], n_qubits)] = s
            verts.add(tuple(vec))

    result = tuple(sorted(verts))
    _VERTEX_CACHE[n_qubits] = result
    return result


def pauli_expectations_cs_2q() -> tuple[tuple[int, ...], int]:
    """Exact rational Pauli expectations r_CS = num / 2 for |CS> = (|00>+|01>+|10>+i|11>)/2."""
    return (1, 1, 0, 1, 1, 1, 1, 1, 1, 1, -1, 0, 1, -1, 0), 2


def primal_rom_decomposition_cs_2q() -> tuple[tuple[int, ...], int]:
    """Exact 10-vertex sparse primal decomposition attaining RoM(|CS>) = 11/5 over all 60 vertices.

    Returns `(weights_num, weights_den)` aligned with `enumerate_stabilizer_vertices(2)`:
    4 vertices with weight `+4/10 = +2/5` and 6 vertices with weight `-1/10` (`L1 = 22/10 = 11/5`).
    """
    verts = enumerate_stabilizer_vertices(2)
    pos_paulis = (
        frozenset({("XZ", 1), ("YY", 1), ("ZX", 1)}),
        frozenset({("XX", 1), ("YZ", -1), ("ZY", -1)}),
        frozenset({("IY", 1), ("XI", 1), ("XY", 1)}),
        frozenset({("IX", 1), ("YI", 1), ("YX", 1)}),
    )
    neg_paulis = (
        frozenset({("IX", -1), ("ZI", 1), ("ZX", -1)}),
        frozenset({("IY", -1), ("ZI", -1), ("ZY", 1)}),
        frozenset({("IZ", -1), ("YI", -1), ("YZ", 1)}),
        frozenset({("XX", -1), ("YY", -1), ("ZZ", -1)}),
        frozenset({("XY", -1), ("YX", -1), ("ZZ", 1)}),
        frozenset({("IZ", 1), ("XI", -1), ("XZ", -1)}),
    )
    weights: list[int] = []
    for v in verts:
        sig = frozenset((pauli_index_to_label(k, 2), v[k]) for k in range(15) if v[k] != 0)
        if sig in pos_paulis:
            weights.append(4)
        elif sig in neg_paulis:
            weights.append(-1)
        else:
            weights.append(0)
    return tuple(weights), 10


def qutrit_hudson_strange_witness() -> dict[str, Any]:
    """Exact 12-line qutrit Gross discrete Wigner polytope and RoM(|Strange>) = 3 strong-duality witness.

    Represented over 9 scaled phase-space coordinates (`W_scaled = 6 * W`), where each of the 12
    pure qutrit stabilizer states takes value `2` on 3 collinear points of `Z/3Z x Z/3Z` (`>= 0`)
    and `rhoStrange3` takes `-2` at `(0,0)` and `+1` on all 8 other points (`W(0,0) = -1/3`).
    """
    lines: list[tuple[int, ...]] = []
    line_specs: list[dict[str, Any]] = []
    families = [
        ("q", lambda q, p, c: q == c, ("|0>", "|1>", "|2>")),
        ("p", lambda q, p, c: p == c, ("|+>", "|+w>", "|+w2>")),
        ("p-q", lambda q, p, c: (p - q) % 3 == c, ("S0", "S1", "S2")),
        ("p+q", lambda q, p, c: (p + q) % 3 == c, ("S'0", "S'1", "S'2")),
    ]
    idx = 0
    for fam_eq, pred, names in families:
        for c in range(3):
            vec = tuple(2 if pred(q, p, c) else 0 for q in range(3) for p in range(3))
            coords = [[q, p] for q in range(3) for p in range(3) if pred(q, p, c)]
            lines.append(vec)
            line_specs.append({
                "id": idx,
                "label": f"{fam_eq}={c} ({names[c]})",
                "eq": f"{fam_eq} = {c}",
                "coords": coords,
            })
            idx += 1
    strange_num = (-2, 1, 1, 1, 1, 1, 1, 1, 1)
    weights_num = tuple(-1 if i % 3 == 0 else 1 for i in range(12))
    dual_y = (-5, 1, 1, 1, 1, 1, 1, 1, 1)
    check = validate_primal_rom_decomposition(
        vertices=lines,
        target_num=strange_num,
        target_den=1,
        weights_num=weights_num,
        weights_den=4,
        dual_y=dual_y,
        dual_y0=0,
        dual_bound_abs=6,
    )
    return {
        "stabilizer_states": 12,
        "all_stabilizer_wigner_nonneg": all(min(v) >= 0 for v in lines),
        "strange_wigner_origin": "-1/3",
        "strange_wigner_negativity": "1/3",
        "strange_rom_exact": "3",
        "strong_duality": check,
        "lines": line_specs,
    }


def pauli_expectations_ccz_3q() -> tuple[tuple[int, ...], int]:
    """Exact rational Pauli expectations r_CCZ = num / 4 for |CCZ> = CCZ|+++>."""
    return (
        2, 0, 0, 2, 2, 0, 2, 0, 0, 2, 0, 0, 2, 0, 0,
        2, 2, 0, 2, 2, 2, 0, 2, 0, 0, 2, 0, 2, 2, 0, -2,
        0, 0, 2, 0, 0, 0, 2, 0, 2, 2, 0, -2, 0, 0, -2, 0,
        0, 2, 0, 0, 2, 2, 0, -2, 0, 0, -2, 0, 0, -2, 0, 0,
    ), 4


def default_magic_certificate_specs() -> tuple[MagicCertificateSpec, ...]:
    """Canonical 1-, 2-, and 3-qubit Farkas witnesses discovered & verified on Colab U3."""
    cs_num, cs_den = pauli_expectations_cs_2q()
    ccz_num, ccz_den = pauli_expectations_ccz_3q()
    return (
        MagicCertificateSpec(
            cert_id="magic_1q_t",
            label="1-Qubit |T> Magic State (Bloch Octahedron Facet)",
            state_symbol="|T>",
            n_qubits=1,
            theorem_name="MagicFarkas.cert_magic_1q_t",
            target_num=(15, 15, 15),
            target_den=26,
            full_dual_y=(1, 1, 1),
            full_dual_y0=0,
            full_bound_b=1,
            full_bound_abs=1,
            full_rom_exact_label="sqrt(3)",
            full_rom_exact_value=1.73205081,
            cert_support=(0, 1, 2),
            cert_dual_y=(1, 1, 1),
            cert_bound_b=1,
            cert_bound_abs=1,
            description="Pell-convergent rational Bloch point (15,15,15)/26 inside the Bloch ball (||r||^2 = 675/676 = 0.99852 <= 1) strictly separated from all 6 stabilizer octahedron vertices by facet y=(1,1,1), y.r = 45/26 = 1.7308 > 1 (pure-Peano CIC_0, zero kernel arithmetic shortcuts).",
        ),
        MagicCertificateSpec(
            cert_id="magic_1q_h",
            label="1-Qubit |H> Magic State (XZ-Plane Edge Witness)",
            state_symbol="|H>",
            n_qubits=1,
            theorem_name="MagicFarkas.cert_magic_1q_h",
            target_num=(12, 0, 12),
            target_den=17,
            full_dual_y=(1, 0, 1),
            full_dual_y0=0,
            full_bound_b=1,
            full_bound_abs=1,
            full_rom_exact_label="sqrt(2)",
            full_rom_exact_value=1.41421356,
            cert_support=(0, 1, 2),
            cert_dual_y=(1, 0, 1),
            cert_bound_b=1,
            cert_bound_abs=1,
            description="Pell-convergent rational Bloch point (12,0,12)/17 inside the Bloch ball (||r||^2 = 288/289 = 0.99654 <= 1) strictly separated from all 6 stabilizer octahedron vertices by y=(1,0,1), y.r = 24/17 = 1.4118 > 1 (pure-Peano CIC_0, zero kernel arithmetic shortcuts).",
        ),
        MagicCertificateSpec(
            cert_id="magic_2q_cs",
            label="2-Qubit |CS> Exact Rational State (60-Vertex Polytope)",
            state_symbol="|CS>",
            n_qubits=2,
            theorem_name="MagicFarkas.cert_magic_2q_cs",
            target_num=cs_num,
            target_den=cs_den,
            full_dual_y=(3, 2, 0, 2, 1, 2, 2, 1, 2, 3, -3, 0, 1, -2, 0),
            full_dual_y0=-1,
            full_bound_b=6,
            full_bound_abs=5,
            full_rom_exact_label="11/5",
            full_rom_exact_value=2.2,
            cert_support=(1, 2, 4, 8, 12),
            cert_dual_y=(1, 1, 1, 1, 1),
            cert_bound_b=1,
            cert_bound_abs=1,
            description="Exact rational 2-qubit |CS> state (Dx=2, zero rounding). Full 15D Colab U3 affine Farkas dual certifies RoM(|CS>)>=11/5=2.2 (equality: magic_2q_cs_exact_rom) across all 60 vertices; 5-Pauli support projection certifies RoM>=2.0 across all 10 distinct projected vertices in pure CIC_0.",
        ),
        MagicCertificateSpec(
            cert_id="magic_3q_ccz",
            label="3-Qubit |CCZ> Exact Rational State (1,080-Vertex Polytope)",
            state_symbol="|CCZ>",
            n_qubits=3,
            theorem_name="MagicFarkas.cert_magic_3q_ccz",
            target_num=ccz_num,
            target_den=ccz_den,
            full_dual_y=(
                2, 0, 0, 2, 2, 1, 2, 0, 1, 2, -2, 0, 2, -2, 0,
                2, 2, -1, 2, 2, 2, 0, 2, -1, 0, 2, -1, 2, 2, -1, -2,
                2, 1, 2, 0, 1, 2, 2, 1, 2, 2, 0, -2, 0, 1, -2, 0,
                0, 2, 0, 0, 2, 2, -1, -2, 0, -1, -2, 0, 0, -2, 0, 0,
            ),
            full_dual_y0=-5,
            full_bound_b=14,
            full_bound_abs=9,
            full_rom_exact_label="23/9",
            full_rom_exact_value=2.55555556,
            cert_support=(0, 6, 18, 42, 51),
            cert_dual_y=(1, 1, 1, -1, 1),
            cert_bound_b=2,
            cert_bound_abs=2,
            description="Exact rational 3-qubit |CCZ> state (Dx=4, zero rounding). Full 63D Colab U3 affine Farkas dual certifies the lower bound RoM(|CCZ>)>=23/9=2.5556 across all 1,080 vertices (no primal decomposition here, so equality is not proved); 5-Pauli support projection certifies all 27 distinct projected vertices (covering all 1,080 stabilizer states) in pure CIC_0.",
        ),
    )


def _fmt_z(val: int) -> str:
    if val >= 0:
        return f"(Z.mk {val} 0)"
    return f"(Z.mk 0 {-val})"


def _fmt_vec(vals: Sequence[int]) -> str:
    out = "Vec.nil"
    for v in reversed(vals):
        out = f"(Vec.cons {_fmt_z(v)} {out})"
    return out


def _fmt_verts(verts: Sequence[Sequence[int]]) -> str:
    out = "Verts.nil"
    for v in reversed(verts):
        out = f"(Verts.cons {_fmt_vec(v)} {out})"
    return out


def _fmt_signed_weights(weights: Sequence[int]) -> str:
    out = "SignedWeights.nil"
    for w in reversed(weights):
        out = f"(SignedWeights.cons {_fmt_z(w)} {out})"
    return out


def _projected_spec_data(
    spec: MagicCertificateSpec,
) -> tuple[list[tuple[int, ...]], tuple[int, ...], tuple[int, ...], list[tuple[int, ...]]]:
    full_verts = enumerate_stabilizer_vertices(spec.n_qubits)
    proj_verts = sorted({tuple(v[i] for i in spec.cert_support) for v in full_verts})
    proj_x = tuple(spec.target_num[i] for i in spec.cert_support)
    return list(full_verts), proj_x, spec.cert_dual_y, proj_verts


def render_certificate_cic0_source(
    *,
    theorem_short_name: str,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    bound_b: int,
) -> str:
    """Render an instance certificate snippet appended to `MagicFarkas` theory."""
    sfx = theorem_short_name
    v_term = _fmt_verts(vertices)
    x_term = _fmt_vec(target_num)
    y_term = _fmt_vec(dual_y)
    b_term = _fmt_z(bound_b)
    return (
        "\nnamespace MagicFarkas\n\n"
        f"def verts_{sfx} : Verts := {v_term}\n"
        f"def target_{sfx} : Vec := {x_term}\n"
        f"def dual_{sfx} : Vec := {y_term}\n"
        f"def bound_{sfx} : Z := {b_term}\n\n"
        f"theorem {sfx} : InScaledHull verts_{sfx} target_{sfx} {target_den} → False :=\n"
        f"  farkas_sound verts_{sfx} target_{sfx} {target_den} dual_{sfx} bound_{sfx} rfl\n\n"
        "end MagicFarkas\n"
    )


def render_strong_duality_cic0_source(
    *,
    theorem_short_name: str,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    dual_y0: int,
    dual_bound_abs: int,
    primal_weights_num: Sequence[int],
    primal_weights_den: int,
    rom_num: int,
    rom_den: int,
) -> str:
    """Render a standalone pure-CIC_0 strong-duality RoM(x/Dx) = rom_num/rom_den instance."""
    sfx = theorem_short_name
    return (
        "\nnamespace MagicFarkas\n\n"
        f"def verts_{sfx} : Verts := {_fmt_verts(vertices)}\n"
        f"def target_{sfx} : Vec := {_fmt_vec(target_num)}\n"
        f"def dual_{sfx} : Vec := {_fmt_vec(dual_y)}\n"
        f"def dual_y0_{sfx} : Z := {_fmt_z(dual_y0)}\n"
        f"def primal_ws_{sfx} : SignedWeights := {_fmt_signed_weights(primal_weights_num)}\n\n"
        f"theorem {sfx} :\n"
        f"    (∀ (ws : SignedWeights) (Dw : Nat),\n"
        f"      IsSignedAffineDecomp verts_{sfx} target_{sfx} {target_den} ws Dw →\n"
        f"      {rom_num} * Dw ≤ {rom_den} * l1SignedW ws) ∧\n"
        f"    (Exists (fun (ws : SignedWeights) => Exists (fun (Dw : Nat) =>\n"
        f"      IsSignedAffineDecomp verts_{sfx} target_{sfx} {target_den} ws Dw ∧\n"
        f"      {rom_den} * l1SignedW ws = {rom_num} * Dw))) :=\n"
        f"  strong_duality_rom_sound\n"
        f"    verts_{sfx} target_{sfx} {target_den}\n"
        f"    dual_{sfx} dual_y0_{sfx} {dual_bound_abs}\n"
        f"    primal_ws_{sfx} {primal_weights_den} {rom_num} {rom_den}\n"
        f"    rfl rfl\n\n"
        "end MagicFarkas\n"
    )


def locate_noetheron_wasm(explicit: Path | None = None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    env_p = os.environ.get("PHYSPROOF_NOETHERON_WASM")
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        REPO_ROOT.parent / "physproof-live" / "public" / "noetheron.wasm",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Could not locate noetheron.wasm (tried {[str(c) for c in candidates]})")


def run_noetheron_wasm_check(bdag_path: Path, noetheron_wasm_path: Path) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node executable is required to run noetheron.wasm verification")
    proc = subprocess.run(
        [node, "-e", _NOETHERON_NODE_HARNESS, str(noetheron_wasm_path), str(bdag_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"noetheron.wasm harness failed (rc={proc.returncode}): {proc.stderr[:300]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _elaborate_magic_cic0(inst_src: str) -> Elaborator:
    el = Elaborator()
    for fname in BASE_THEORY_FILES:
        el.load((THEORY_DIR / fname).read_text(encoding="utf-8"))
    el.load(inst_src)
    return el


def compile_and_verify_cic0_certificate(
    *,
    cert_id: str,
    theorem_short_name: str,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    bound_b: int,
    bound_abs: int | None,
    out_dir: Path,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a validated Farkas spec to pure-CIC_0 `.ndjson.gz` + `.bdag` and dual-Wasm check."""
    spec_summary = validate_farkas_witness_spec(
        vertices=vertices,
        target_num=target_num,
        target_den=target_den,
        dual_y=dual_y,
        bound_b=bound_b,
        bound_abs=bound_abs,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    inst_src = render_certificate_cic0_source(
        theorem_short_name=theorem_short_name,
        vertices=vertices,
        target_num=target_num,
        target_den=target_den,
        dual_y=dual_y,
        bound_b=bound_b,
    )
    target_decl = f"MagicFarkas.{theorem_short_name}"
    t_elab0 = time.perf_counter()
    el = _elaborate_magic_cic0(inst_src)
    ndjson_text = _deaccelerate_nat_ops_ndjson(export_closure(el.env, [target_decl]))
    elab_ms = (time.perf_counter() - t_elab0) * 1000.0

    ndjson_gz_path = out_dir / f"{cert_id}.ndjson.gz"
    ndjson_bytes = ndjson_text.encode("utf-8")
    ndjson_gz_bytes = gzip.compress(ndjson_bytes, compresslevel=9, mtime=0)
    ndjson_gz_path.write_bytes(ndjson_gz_bytes)

    bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
    bdag_path = out_dir / f"{cert_id}.bdag"
    bdag_path.write_bytes(bdag_bytes)

    _, kwasm = locate_kernel(kernel_wasm_path)
    nwasm = locate_noetheron_wasm(noetheron_wasm_path)

    nanoda_rec = verify_cic0_closure_with_nanoda(ndjson_gz_path, target_decl, kernel_wasm_path=kwasm)
    direct_k = run_nanoda_kernel(ndjson_text, target_decl, kernel_wasm_path=kwasm)
    direct_rep = direct_k.get("report") or {}
    if direct_rep.get("proves_target") is not True or direct_rep.get("changed_builtins"):
        raise NanodaFastPathError(
            f"kernel.wasm proves_target check failed for {target_decl}: "
            f"proves_target={direct_rep.get('proves_target')}, "
            f"changed_builtins={direct_rep.get('changed_builtins')}, "
            f"objection={direct_rep.get('objection')}"
        )
    noeth_rec = run_noetheron_wasm_check(bdag_path, nwasm)

    k_ms_best = min(
        float(nanoda_rec.get("wasm_elapsed_ms", 9999.0)),
        float(direct_k.get("wasm_elapsed_ms", 9999.0)),
    )
    return {
        "id": cert_id,
        "decl": target_decl,
        "tier": "zero_axiom",
        "axioms": list(nanoda_rec.get("axioms") or []),
        "quots_used": list(nanoda_rec.get("quots_used") or []),
        "opaques_used": list(nanoda_rec.get("opaques_used") or []),
        "kernel_wasm_ok": bool(nanoda_rec.get("verify_ready") and direct_rep.get("proves_target") is True),
        "kernel_proves_target": bool(direct_rep.get("proves_target") is True),
        "kernel_changed_builtins": list(direct_rep.get("changed_builtins") or []),
        "kernel_wasm_ms": round(k_ms_best, 3),
        "kernel_decls": int(nanoda_rec.get("decls_checked", 0)),
        "kernel_statement_and_type_cone_sha256": str(
            nanoda_rec.get("kernel_statement_and_type_cone_sha256") or ""
        ),
        "noetheron_wasm_ok": bool(noeth_rec.get("ok")),
        "noetheron_checks_proof": False,
        "noetheron_wasm_rc": int(noeth_rec.get("rc", -1)),
        "noetheron_flags": int(noeth_rec.get("flags", -1)),
        "noetheron_wasm_ms": round(float(noeth_rec.get("ms", -1.0)), 3),
        "noetheron_h_sig": str(noeth_rec.get("h_sig", "")),
        "ndjson_gz_bytes": len(ndjson_gz_bytes),
        "ndjson_gz_sha256": hashlib.sha256(ndjson_gz_bytes).hexdigest(),
        "bdag_bytes": len(bdag_bytes),
        "bdag_sha256": hashlib.sha256(bdag_bytes).hexdigest(),
        "bdag_exprs": int(bdag_stats.num_exprs),
        "elab_ms": round(elab_ms, 2),
        "spec_summary": spec_summary,
        "ndjson_gz_filename": ndjson_gz_path.name,
        "bdag_filename": bdag_path.name,
    }


def compile_and_verify_strong_duality_cic0(
    *,
    cert_id: str,
    theorem_short_name: str,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    dual_y0: int,
    dual_bound_abs: int,
    primal_weights_num: Sequence[int],
    primal_weights_den: int,
    rom_num: int,
    rom_den: int,
    out_dir: Path,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a full-dimension pure-Peano CIC_0 strong-duality RoM closure and dual-Wasm verify."""
    sd_summary = validate_primal_rom_decomposition(
        vertices=vertices,
        target_num=target_num,
        target_den=target_den,
        weights_num=primal_weights_num,
        weights_den=primal_weights_den,
        dual_y=dual_y,
        dual_y0=dual_y0,
        dual_bound_abs=dual_bound_abs,
    )
    if sd_summary["l1_num"] * rom_den != sd_summary["weights_den"] * rom_num:
        raise MagicFarkasGuardError(
            f"exact RoM fraction mismatch: {sd_summary['l1_num']}/{sd_summary['weights_den']} != {rom_num}/{rom_den}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    inst_src = render_strong_duality_cic0_source(
        theorem_short_name=theorem_short_name,
        vertices=vertices,
        target_num=target_num,
        target_den=target_den,
        dual_y=dual_y,
        dual_y0=dual_y0,
        dual_bound_abs=dual_bound_abs,
        primal_weights_num=primal_weights_num,
        primal_weights_den=primal_weights_den,
        rom_num=rom_num,
        rom_den=rom_den,
    )
    target_decl = f"MagicFarkas.{theorem_short_name}"
    t_elab0 = time.perf_counter()
    el = _elaborate_magic_cic0(inst_src)
    ndjson_text = _deaccelerate_nat_ops_ndjson(export_closure(el.env, [target_decl]))
    elab_ms = (time.perf_counter() - t_elab0) * 1000.0

    ndjson_gz_path = out_dir / f"{cert_id}.ndjson.gz"
    ndjson_bytes = ndjson_text.encode("utf-8")
    ndjson_gz_bytes = gzip.compress(ndjson_bytes, compresslevel=9, mtime=0)
    ndjson_gz_path.write_bytes(ndjson_gz_bytes)

    bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
    bdag_path = out_dir / f"{cert_id}.bdag"
    bdag_path.write_bytes(bdag_bytes)

    _, kwasm = locate_kernel(kernel_wasm_path)
    nwasm = locate_noetheron_wasm(noetheron_wasm_path)

    nanoda_rec = verify_cic0_closure_with_nanoda(ndjson_gz_path, target_decl, kernel_wasm_path=kwasm)
    direct_k = run_nanoda_kernel(ndjson_text, target_decl, kernel_wasm_path=kwasm)
    direct_rep = direct_k.get("report") or {}
    if direct_rep.get("proves_target") is not True or direct_rep.get("changed_builtins"):
        raise NanodaFastPathError(
            f"kernel.wasm proves_target check failed for {target_decl}: "
            f"proves_target={direct_rep.get('proves_target')}, "
            f"changed_builtins={direct_rep.get('changed_builtins')}, "
            f"objection={direct_rep.get('objection')}"
        )
    noeth_rec = run_noetheron_wasm_check(bdag_path, nwasm)

    k_ms_best = min(
        float(nanoda_rec.get("wasm_elapsed_ms", 9999.0)),
        float(direct_k.get("wasm_elapsed_ms", 9999.0)),
    )
    return {
        "id": cert_id,
        "decl": target_decl,
        "tier": "zero_axiom",
        "kind": "strong_duality_exact_rom",
        "axioms": list(nanoda_rec.get("axioms") or []),
        "quots_used": list(nanoda_rec.get("quots_used") or []),
        "opaques_used": list(nanoda_rec.get("opaques_used") or []),
        "kernel_wasm_ok": bool(nanoda_rec.get("verify_ready") and direct_rep.get("proves_target") is True),
        "kernel_proves_target": bool(direct_rep.get("proves_target") is True),
        "kernel_changed_builtins": list(direct_rep.get("changed_builtins") or []),
        "kernel_wasm_ms": round(k_ms_best, 3),
        "kernel_decls": int(nanoda_rec.get("decls_checked", 0)),
        "kernel_statement_and_type_cone_sha256": str(
            nanoda_rec.get("kernel_statement_and_type_cone_sha256") or ""
        ),
        "noetheron_wasm_ok": bool(noeth_rec.get("ok")),
        "noetheron_checks_proof": False,
        "noetheron_wasm_rc": int(noeth_rec.get("rc", -1)),
        "noetheron_flags": int(noeth_rec.get("flags", -1)),
        "noetheron_wasm_ms": round(float(noeth_rec.get("ms", -1.0)), 3),
        "noetheron_h_sig": str(noeth_rec.get("h_sig", "")),
        "ndjson_gz_bytes": len(ndjson_gz_bytes),
        "ndjson_raw_bytes": len(ndjson_bytes),
        "ndjson_gz_sha256": hashlib.sha256(ndjson_gz_bytes).hexdigest(),
        "bdag_bytes": len(bdag_bytes),
        "bdag_sha256": hashlib.sha256(bdag_bytes).hexdigest(),
        "bdag_exprs": int(bdag_stats.num_exprs),
        "elab_ms": round(elab_ms, 2),
        "strong_duality_summary": sd_summary,
        "ndjson_gz_filename": ndjson_gz_path.name,
        "bdag_filename": bdag_path.name,
    }


def corrupted_closure_mutants(
    valid_bdag: Path,
    valid_ndjson_gz: Path,
    valid_decl: str,
    axiom_name: str,
    *,
    kwasm: Path,
    nwasm: Path,
) -> list[dict[str, Any]]:
    """Mutants 3 and 4 of both certificate suites: a flipped byte and a smuggled axiom."""
    mutants: list[dict[str, Any]] = []
    # Mutant 3: Corrupted .bdag payload (bit-flip in last byte) rejected by noetheron.wasm
    with tempfile.TemporaryDirectory(prefix="pp-closure-mut-") as td:
        corrupt_bdag = Path(td) / "corrupt.bdag"
        raw = bytearray(valid_bdag.read_bytes())
        raw[-1] ^= 0xFF
        corrupt_bdag.write_bytes(bytes(raw))
        m3_res = run_noetheron_wasm_check(corrupt_bdag, nwasm)
        mutants.append({
            "id": "mutant_corrupted_bdag_crc",
            "kind": "bdag_bitflip",
            "rejected": (not m3_res.get("ok")) and int(m3_res.get("rc", 0)) != 0,
            "noetheron_rc": int(m3_res.get("rc", 0)),
            "description": "Single-byte bit-flip in verified .bdag closure rejected fail-closed by noetheron.wasm.",
        })

        # Mutant 4: Smuggled custom axiom injected into .ndjson.gz rejected by ndjson_pin --tier zero_axiom
        raw_ndjson = gzip.decompress(valid_ndjson_gz.read_bytes()).decode("utf-8").splitlines()
        max_in = max((int(json.loads(ln)["in"]) for ln in raw_ndjson if '"in":' in ln), default=0)
        max_ie = max((int(json.loads(ln)["ie"]) for ln in raw_ndjson if '"ie":' in ln), default=0)
        ax_name_id = max_in + 1
        ax_expr_id = max_ie + 1
        tampered_lines = list(raw_ndjson)
        # Replace the target theorem's value with a freshly smuggled custom axiom!
        target_line_idx = None
        for idx, ln in enumerate(tampered_lines):
            obj = json.loads(ln)
            if "thm" in obj:
                target_line_idx = idx
        if target_line_idx is None:
            raise RuntimeError("Could not locate target thm line for smuggled-axiom mutant")
        target_obj = json.loads(tampered_lines[target_line_idx])
        target_type_ie = int(target_obj["thm"]["type"])
        tampered_lines.insert(
            target_line_idx,
            json.dumps({"in": ax_name_id, "str": {"pre": 0, "str": axiom_name}}, sort_keys=True, separators=(",", ":")),
        )
        tampered_lines.insert(
            target_line_idx + 1,
            json.dumps({"axiom": {"isUnsafe": False, "levelParams": [], "name": ax_name_id, "type": target_type_ie}}, sort_keys=True, separators=(",", ":")),
        )
        tampered_lines.insert(
            target_line_idx + 2,
            json.dumps({"ie": ax_expr_id, "const": {"name": ax_name_id, "us": []}}, sort_keys=True, separators=(",", ":")),
        )
        target_obj["thm"]["value"] = ax_expr_id
        tampered_lines[target_line_idx + 3] = json.dumps(target_obj, sort_keys=True, separators=(",", ":"))
        tampered_gz = Path(td) / "tampered_axiom.ndjson.gz"
        tampered_gz.write_bytes(gzip.compress(("\n".join(tampered_lines) + "\n").encode("utf-8"), mtime=0))
        m4_rej = False
        m4_err = ""
        try:
            verify_cic0_closure_with_nanoda(tampered_gz, valid_decl, kernel_wasm_path=kwasm)
        except NanodaFastPathError as exc:
            m4_rej = True
            m4_err = str(exc)[:180]
        mutants.append({
            "id": "mutant_smuggled_axiom",
            "kind": "zero_axiom_breach",
            "rejected": m4_rej,
            "rejection_reason": m4_err,
            "description": "Custom axiom smuggled into target theorem proof rejected fail-closed by ndjson_pin --tier zero_axiom.",
        })
    return mutants


def run_tamper_mutants(
    *,
    valid_ndjson_gz: Path,
    valid_bdag: Path,
    valid_decl: str,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Verify 4 fail-closed tamper mutants across guard, CIC_0 checker, noetheron.wasm, and ndjson_pin."""
    _, kwasm = locate_kernel(kernel_wasm_path)
    nwasm = locate_noetheron_wasm(noetheron_wasm_path)
    v1 = enumerate_stabilizer_vertices(1)
    mutants: list[dict[str, Any]] = []

    # Mutant 1: Classical stabilizer state |0> = (0,0,1000)/1000 masquerading as magic
    m1_guard_rej = False
    m1_cic0_rej = False
    try:
        validate_farkas_witness_spec(
            vertices=v1, target_num=(0, 0, 1000), target_den=1000, dual_y=(1, 1, 1), bound_b=1
        )
    except MagicFarkasGuardError:
        m1_guard_rej = True
    try:
        _elaborate_magic_cic0(
            render_certificate_cic0_source(
                theorem_short_name="mutant_stab_zero",
                vertices=v1,
                target_num=(0, 0, 1000),
                target_den=1000,
                dual_y=(1, 1, 1),
                bound_b=1,
            )
        )
    except Exception:
        m1_cic0_rej = True
    mutants.append({
        "id": "mutant_stabilizer_target",
        "kind": "stabilizer_state_as_magic",
        "rejected": bool(m1_guard_rej and m1_cic0_rej),
        "guard_rejected": m1_guard_rej,
        "cic0_rejected": m1_cic0_rej,
        "description": "Classical stabilizer state |0>=(0,0,1) fails strict separation (y.r = 1 <= B = 1); rejected by both guard and CIC_0 kernel.",
    })

    # Mutant 2: Weakened bound B=0 violated by vertex (+1,0,0)
    m2_guard_rej = False
    m2_cic0_rej = False
    try:
        validate_farkas_witness_spec(
            vertices=v1, target_num=(577, 577, 577), target_den=1000, dual_y=(1, 1, 1), bound_b=0
        )
    except MagicFarkasGuardError:
        m2_guard_rej = True
    try:
        _elaborate_magic_cic0(
            render_certificate_cic0_source(
                theorem_short_name="mutant_weak_bound",
                vertices=v1,
                target_num=(577, 577, 577),
                target_den=1000,
                dual_y=(1, 1, 1),
                bound_b=0,
            )
        )
    except Exception:
        m2_cic0_rej = True
    mutants.append({
        "id": "mutant_weakened_bound",
        "kind": "violated_polytope_bound",
        "rejected": bool(m2_guard_rej and m2_cic0_rej),
        "guard_rejected": m2_guard_rej,
        "cic0_rejected": m2_cic0_rej,
        "description": "Lowering B from 1 to 0 violates vertex (+1,0,0); rejected by both guard and CIC_0 kernel.",
    })

    mutants += corrupted_closure_mutants(
        valid_bdag, valid_ndjson_gz, valid_decl, "smuggled_magic_axiom", kwasm=kwasm, nwasm=nwasm
    )

    # Mutant 5: Perturbed strong-duality primal weight (+4 -> +3) rejected by BOTH guard & pure-CIC_0 kernel
    v2 = enumerate_stabilizer_vertices(2)
    cs_spec = next(s for s in default_magic_certificate_specs() if s.cert_id == "magic_2q_cs")
    ws_num, ws_den = primal_rom_decomposition_cs_2q()
    bad_ws = list(ws_num)
    first_pos = next(idx for idx, w in enumerate(bad_ws) if w == 4)
    bad_ws[first_pos] = 3
    m5_guard_rej = False
    m5_cic0_rej = False
    try:
        validate_primal_rom_decomposition(
            vertices=v2,
            target_num=cs_spec.target_num,
            target_den=cs_spec.target_den,
            weights_num=bad_ws,
            weights_den=ws_den,
            dual_y=cs_spec.full_dual_y,
            dual_y0=cs_spec.full_dual_y0,
            dual_bound_abs=cs_spec.full_bound_abs,
        )
    except MagicFarkasGuardError:
        m5_guard_rej = True
    try:
        _elaborate_magic_cic0(
            render_strong_duality_cic0_source(
                theorem_short_name="mutant_bad_primal_rom",
                vertices=v2,
                target_num=cs_spec.target_num,
                target_den=cs_spec.target_den,
                dual_y=cs_spec.full_dual_y,
                dual_y0=cs_spec.full_dual_y0,
                dual_bound_abs=cs_spec.full_bound_abs,
                primal_weights_num=bad_ws,
                primal_weights_den=ws_den,
                rom_num=11,
                rom_den=5,
            )
        )
    except Exception:
        m5_cic0_rej = True
    mutants.append({
        "id": "mutant_strong_duality_bad_primal",
        "kind": "primal_weight_tamper",
        "rejected": bool(m5_guard_rej and m5_cic0_rej),
        "guard_rejected": m5_guard_rej,
        "cic0_rejected": m5_cic0_rej,
        "description": "Perturbing one primal weight (+4 -> +3) breaks affine normalization & 15D Pauli reconstruction; rejected by both guard and pure-CIC_0 kernel.",
    })

    return mutants


def full_rom_lower_bound(spec: MagicCertificateSpec) -> Fraction:
    """The bound on RoM(target) that the affine dual gives if `|y.v + y0| <= full_bound_abs` for all v."""
    num = sum(a * b for a, b in zip(spec.full_dual_y, spec.target_num)) + spec.full_dual_y0 * spec.target_den
    return Fraction(abs(num), spec.target_den * spec.full_bound_abs)


def generate_magic_polytope_receipt(
    out_dir: Path,
    *,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    specs: Sequence[MagicCertificateSpec] | None = None,
) -> dict[str, Any]:
    """Generate, dual-Wasm verify, mutant-test, and guard-validate the full magic polytope receipt."""
    chosen = tuple(specs) if specs is not None else default_magic_certificate_specs()
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_rows: list[dict[str, Any]] = []

    for spec in chosen:
        full_verts, proj_x, proj_y, proj_verts = _projected_spec_data(spec)
        # Validate BOTH the full-dimension LP dual across ALL vertices (6 / 60 / 1,080)
        # AND the support-projected pure-CIC_0 witness!
        full_check = validate_farkas_witness_spec(
            vertices=full_verts,
            target_num=spec.target_num,
            target_den=spec.target_den,
            dual_y=spec.full_dual_y,
            bound_b=spec.full_bound_b,
            bound_abs=None,
        )
        # Verify exact affine symmetric RoM bound |y.v + y0| <= bound_abs across all vertices
        max_affine_abs = max(
            abs(sum(a * b for a, b in zip(spec.full_dual_y, v)) + spec.full_dual_y0)
            for v in full_verts
        )
        if max_affine_abs > spec.full_bound_abs:
            raise MagicFarkasGuardError(
                f"{spec.cert_id}: affine RoM bound violated ({max_affine_abs} > {spec.full_bound_abs})"
            )
        rom_lower_bound = full_rom_lower_bound(spec)
        if rom_lower_bound > spec.full_rom_exact_value + 1e-8:
            raise MagicFarkasGuardError(
                f"{spec.cert_id}: stated RoM {spec.full_rom_exact_label} is below the dual bound {rom_lower_bound}"
            )
        short_name = spec.theorem_name.split(".")[-1]
        cert = compile_and_verify_cic0_certificate(
            cert_id=spec.cert_id,
            theorem_short_name=short_name,
            vertices=proj_verts,
            target_num=proj_x,
            target_den=spec.target_den,
            dual_y=proj_y,
            bound_b=spec.cert_bound_b,
            bound_abs=spec.cert_bound_abs,
            out_dir=out_dir,
            kernel_wasm_path=kernel_wasm_path,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        cert.update({
            "label": spec.label,
            "state_symbol": spec.state_symbol,
            "n_qubits": spec.n_qubits,
            "full_dim": len(spec.target_num),
            "full_vertex_count": len(full_verts),
            "projected_dim": len(spec.cert_support),
            "projected_vertex_count": len(proj_verts),
            "support_paulis": [pauli_index_to_label(i, spec.n_qubits) for i in spec.cert_support],
            "cert_dual_y": list(spec.cert_dual_y),
            "cert_bound_b": spec.cert_bound_b,
            "target_den": spec.target_den,
            "full_rom_exact_label": spec.full_rom_exact_label,
            "full_rom_exact_value": spec.full_rom_exact_value,
            # The label is a stated value for the ideal state. The dual proves only this bound.
            "full_rom_exact_proved": False,
            "full_rom_lower_bound": str(rom_lower_bound),
            "full_dual_max_vertex_dot": full_check["max_vertex_dot"],
            "full_dual_y0": spec.full_dual_y0,
            "full_dual_bound_abs": spec.full_bound_abs,
            "description": spec.description,
        })
        cert_rows.append(cert)

    first = cert_rows[0]
    mutants = run_tamper_mutants(
        valid_ndjson_gz=out_dir / first["ndjson_gz_filename"],
        valid_bdag=out_dir / first["bdag_filename"],
        valid_decl=first["decl"],
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )

    # Also write a corrupted .bdag tamper fixture for interactive #lab/magic testing
    corrupt_fixture = out_dir / "magic_1q_t_tamper.bdag"
    raw_b = bytearray((out_dir / first["bdag_filename"]).read_bytes())
    raw_b[-1] ^= 0xFF
    corrupt_fixture.write_bytes(bytes(raw_b))

    cs_weights_num, cs_weights_den = primal_rom_decomposition_cs_2q()
    cs_spec = next(s for s in default_magic_certificate_specs() if s.cert_id == "magic_2q_cs")
    cs_verts = enumerate_stabilizer_vertices(2)
    cs_strong_duality = validate_primal_rom_decomposition(
        vertices=cs_verts,
        target_num=cs_spec.target_num,
        target_den=cs_spec.target_den,
        weights_num=cs_weights_num,
        weights_den=cs_weights_den,
        dual_y=cs_spec.full_dual_y,
        dual_y0=cs_spec.full_dual_y0,
        dual_bound_abs=cs_spec.full_bound_abs,
    )
    sd_cert = compile_and_verify_strong_duality_cic0(
        cert_id="magic_2q_cs_exact_rom",
        theorem_short_name="cert_magic_2q_cs_exact_rom",
        vertices=cs_verts,
        target_num=cs_spec.target_num,
        target_den=cs_spec.target_den,
        dual_y=cs_spec.full_dual_y,
        dual_y0=cs_spec.full_dual_y0,
        dual_bound_abs=cs_spec.full_bound_abs,
        primal_weights_num=cs_weights_num,
        primal_weights_den=cs_weights_den,
        rom_num=11,
        rom_den=5,
        out_dir=out_dir,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    sd_cert.update({
        "label": "2-Qubit |CS> Strong-Duality Exact RoM = 11/5 (Full 60-Vertex 15D CIC_0)",
        "state_symbol": "|CS> RoM=11/5",
        "n_qubits": 2,
        "full_dim": 15,
        "full_vertex_count": 60,
        "projected_dim": 15,
        "projected_vertex_count": 60,
        "support_paulis": [pauli_index_to_label(i, 2) for i in range(15)],
        "cert_dual_y": list(cs_spec.full_dual_y),
        "cert_bound_b": cs_spec.full_bound_b,
        "target_den": cs_spec.target_den,
        "full_rom_exact_label": "11/5",
        "full_rom_exact_value": 2.2,
        "full_rom_exact_proved": True,
        "full_rom_lower_bound": str(full_rom_lower_bound(cs_spec)),
        "full_dual_max_vertex_dot": cs_spec.full_bound_b,
        "full_dual_y0": cs_spec.full_dual_y0,
        "full_dual_bound_abs": cs_spec.full_bound_abs,
        "primal_support_vertices": cs_strong_duality["support_size"],
        "primal_weights_den": cs_weights_den,
        "primal_l1_num": cs_strong_duality["l1_num"],
        "duality_gap": 0,
        "description": (
            "Standalone pure-Peano CIC_0 strong-duality closure over ALL 60 2-qubit stabilizer vertices in full 15D: "
            "proves BOTH the universal affine dual lower bound (y0=-1, B=5, |2*y0+y.x|=22 => 11*Dw <= 5*L1(ws) for every "
            "signed affine decomposition) AND exact primal attainment via 10 vertices (4*(+4)+6*(-1) over Dw=10, L1=22/10=11/5, gap=0)."
        ),
    })
    cert_rows.append(sd_cert)
    qutrit_hudson = qutrit_hudson_strange_witness()

    receipt: dict[str, Any] = {
        "schema": SCHEMA_MAGIC_FARKAS_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_pool": "U3",
        "polytope_summary": {
            "n1_vertices": 6,
            "n2_vertices": 60,
            "n3_vertices": 1080,
            "rom_cs_exact": "11/5",
            "rom_cs_primal_support_vertices": cs_strong_duality["support_size"],
            "peres_mermin_quantum_score": 6,
            "peres_mermin_nchv_bound": 4,
            "peres_mermin_kirchmair2009_singlet": "5.46(4)",
            "peres_mermin_kirchmair2009_min10": "5.23(5)",
            "qutrit_stabilizer_states": qutrit_hudson["stabilizer_states"],
            "qutrit_strange_wigner_origin": "-1/3",
            "qutrit_strange_negativity": "1/3",
            "qutrit_strange_rom_exact": qutrit_hudson["strange_rom_exact"],
        },
        "lean_modules": [
            "PhysProof.Physics.Quantum.Contextuality.PeresMerminMagicSquare",
            "PhysProof.Physics.Quantum.Contextuality.StabilizerPolytopeFarkas",
            "PhysProof.Physics.Quantum.Contextuality.FarkasMagicCert",
            "PhysProof.Validation.QuantumInfo.PeresMerminContextualityTest",
        ],
        "primal_dual_cs_2q": {
            "cert_id": "magic_2q_cs_exact_rom",
            "projected_cert_id": "magic_2q_cs",
            "strong_duality_cert_id": "magic_2q_cs_exact_rom",
            "strong_duality_decl": "MagicFarkas.cert_magic_2q_cs_exact_rom",
            "rom_exact_label": "11/5",
            "primal_l1_label": "11/5",
            "dual_bound_label": "11/5",
            "duality_gap": 0,
            "full_vertices": 60,
            "support_vertices": cs_strong_duality["support_size"],
            "positive_terms": sum(1 for w in cs_weights_num if w > 0),
            "negative_terms": sum(1 for w in cs_weights_num if w < 0),
            "weights_formula": "4*(+2/5) + 6*(-1/10)",
            "dual_y0": cs_spec.full_dual_y0,
            "dual_bound_abs": cs_spec.full_bound_abs,
            "lean_thm": "rhoCS_rom_exact_eleven_fifths",
        },
        "peres_mermin_e3_benchmarks": {
            "citation": "Kirchmair et al., Nature 460, 494 (2009)",
            "doi": "10.1038/nature08172",
            "nchv_bound": 4,
            "quantum_ideal": 6,
            "omnibus_module": "PhysProof.Validation.QuantumInfo.PeresMerminContextualityTest",
            "measurements": [
                {
                    "id": "singlet",
                    "label": "Singlet (Fig. 2)",
                    "value": 5.46,
                    "uncertainty": 0.04,
                    "value_label": "5.46 +/- 0.04",
                    "sigma_above_nchv": 36.5,
                    "lean_decl": "kirchmair2009_pm_singlet",
                },
                {
                    "id": "min10",
                    "label": "10-State Min (Fig. 3)",
                    "value": 5.23,
                    "uncertainty": 0.05,
                    "value_label": "5.23 +/- 0.05",
                    "sigma_above_nchv": 24.6,
                    "lean_decl": "kirchmair2009_pm_min10",
                },
            ],
        },
        "qutrit_hudson_witness": {
            "stabilizer_states": qutrit_hudson["stabilizer_states"],
            "all_stabilizer_wigner_nonneg": qutrit_hudson["all_stabilizer_wigner_nonneg"],
            "converse_proved": True,
            "strange_wigner_origin": qutrit_hudson["strange_wigner_origin"],
            "strange_negativity": qutrit_hudson["strange_wigner_negativity"],
            "strange_rom_exact": qutrit_hudson["strange_rom_exact"],
            "strange_rom_value": int(qutrit_hudson["strong_duality"]["rom_exact"]),
            "lean_thm": "gross_discrete_hudson_qutrit_iff",
            "lean_pure_density_thm": "gross_discrete_hudson_qutrit_pure_density_iff",
            "lines": qutrit_hudson["lines"],
        },
        "certificates": cert_rows,
        "tamper_mutants": mutants,
        "tamper_bdag_filename": corrupt_fixture.name,
        "max_wasm_budget_ms": MAX_WASM_VERIFY_MS,
    }
    validate_magic_cert_receipt(receipt)
    (out_dir / "lab-magic.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return receipt


# =========================================================================
# GPU-7: Exact Rational & Q(sqrt(d)) Primal+Dual RoM Certificates (n = 1..5)
# =========================================================================

# Verified verbatim from opened arXiv:1807.10296v3 (Heinrich & Gross, Quantum 2019),
# Table 1 (p. 14), Fig. 7 (p. 15), and Fig. 8 (p. 15).
HEINRICH_GROSS_1807_10296_TABLES: dict[str, Any] = {
    "citation": "Heinrich & Gross, arXiv:1807.10296v3 (accepted Quantum 2019-04-01)",
    "stab_counts": {1: 6, 2: 60, 3: 1080, 4: 36720, 5: 2423520},
    "projected_vertices_H": {1: 2, 2: 4, 3: 8, 4: 13, 5: 32},
    "projected_vertices_T": {1: 2, 2: 4, 3: 6, 4: 12, 5: 22},
    "rom_H_tensor_n": {
        1: 1.41422,
        2: 1.74754,
        3: 2.21896,
        4: 2.86274,
        5: 3.68705,
    },
    "rom_T_tensor_n": {
        1: 1.73206,
        2: 2.23206,
        3: 3.09808,
        4: 4.33100,
        5: 6.04494,
    },
}

# Verified verbatim from opened arXiv:1609.07488v2 (Howard & Campbell, PRL 118, 090501, 2017),
# Eqs. 45-57 (pp. 8-9) and Table III (p. 10).
HOWARD_CAMPBELL_1609_07488_TABLES: dict[str, Any] = {
    "citation": "Howard & Campbell, arXiv:1609.07488v2 (PRL 118, 090501, 2017)",
    "rom_H_tensor_n_exact": {
        1: QuadRat(Fraction(0), Fraction(1), 2),
        2: QuadRat(Fraction(1, 3), Fraction(1), 2),
        3: QuadRat(Fraction(1, 3), Fraction(4, 3), 2),
        4: QuadRat(Fraction(3, 5), Fraction(8, 5), 2),
    },
    "rom_T_tensor_n_exact": {
        1: QuadRat(Fraction(0), Fraction(1), 3),
        2: QuadRat(Fraction(1, 2), Fraction(1), 3),
        3: QuadRat(Fraction(1, 2), Fraction(3, 2), 3),
        4: QuadRat(Fraction(13, 11), Fraction(20, 11), 3),
    },
    "rom_multi_qubit_numerical": {
        "2q_cs": 2.2,
        "3q_ccz": 2.55556,
        "3q_hoggar": 3.8,
        "4q_choi_u2": 4.6,
        "5q_h_tensor5": 3.68705,
    },
}


@dataclass(frozen=True)
class MagicStateCatalogEntry:
    state_id: str
    n_qubits: int
    field: str
    label: str
    in_heinrich_gross: bool
    literature_ref: dict[str, Any] | None


def pure_state_pauli_expectations_exact(
    amplitudes: Sequence[tuple[int | Fraction, int | Fraction]],
    n_qubits: int,
    *,
    field: str = "Q",
) -> tuple[QuadRat, ...]:
    """Compute exact 4^n Pauli expectations `Tr(P_k |psi><psi|) / <psi|psi>` from exact amplitudes in Q[i]."""
    if field not in EXACT_FIELD_RADICANDS:
        raise MagicFarkasGuardError(f"unsupported field {field!r}")
    d_rad = EXACT_FIELD_RADICANDS[field]
    hilb = 1 << n_qubits
    if len(amplitudes) != hilb:
        raise MagicFarkasGuardError(f"expected {hilb} amplitudes for {n_qubits} qubits (got {len(amplitudes)})")
    re_v = [Fraction(a[0]) for a in amplitudes]
    im_v = [Fraction(a[1]) for a in amplitudes]
    norm2 = sum(r * r + im * im for r, im in zip(re_v, im_v))
    if norm2 <= 0:
        raise MagicFarkasGuardError("state vector norm must be strictly positive")

    dim = 1 << (2 * n_qubits)
    mask_n = hilb - 1
    out: list[QuadRat] = []
    for p_idx in range(dim):
        bits = full_pauli_index_to_bits(p_idx, n_qubits)
        x = bits >> n_qubits
        z = bits & mask_n
        ny = (x & z).bit_count()
        acc_re = Fraction(0)
        acc_im = Fraction(0)
        for j in range(hilb):
            rj = re_v[j]
            ij = im_v[j]
            if rj == 0 and ij == 0:
                continue
            k = j ^ x
            rk = re_v[k]
            ik = im_v[k]
            if rk == 0 and ik == 0:
                continue
            phase = (ny + 2 * (z & j).bit_count()) & 3
            if phase == 0:
                pr, pi = rj, ij
            elif phase == 1:
                pr, pi = -ij, rj
            elif phase == 2:
                pr, pi = -rj, -ij
            else:
                pr, pi = ij, -rj
            # conj(psi_k) * (phase * psi_j)
            acc_re += rk * pr + ik * pi
            acc_im += rk * pi - ik * pr
        if acc_im != 0:
            raise MagicFarkasGuardError(
                f"non-zero imaginary part {acc_im} for Hermitian Pauli expectation at idx={p_idx}"
            )
        out.append(QuadRat(acc_re / norm2, Fraction(0), d_rad))
    return tuple(out)


def tensor_pauli_expectations_exact(
    vec_a: Sequence[QuadRat],
    vec_b: Sequence[QuadRat],
) -> tuple[QuadRat, ...]:
    """Exact Kronecker product of two Pauli expectation vectors over compatible fields."""
    if not vec_a or not vec_b:
        raise MagicFarkasGuardError("tensor factors must be non-empty")
    d_a = vec_a[0].d
    d_b = vec_b[0].d
    if d_a != d_b:
        if d_a == 1:
            vec_a = tuple(QuadRat(x.a, Fraction(0), d_b) for x in vec_a)
        elif d_b == 1:
            vec_b = tuple(QuadRat(x.a, Fraction(0), d_a) for x in vec_b)
        else:
            raise MagicFarkasGuardError(f"cannot combine incompatible quadratic fields d={d_a} and d={d_b}")
    out: list[QuadRat] = []
    for a in vec_a:
        for b in vec_b:
            out.append(a * b)
    return tuple(out)


def _single_qubit_h_pauli() -> tuple[QuadRat, ...]:
    # Heinrich & Gross Eq. 11: |H><H| = (I + (X + Y) / sqrt(2)) / 2
    inv_sqrt2 = QuadRat(Fraction(0), Fraction(1, 2), 2)
    return (
        QuadRat.from_int(1, 2),
        inv_sqrt2,
        inv_sqrt2,
        QuadRat.from_int(0, 2),
    )


def _single_qubit_t_pauli() -> tuple[QuadRat, ...]:
    # Heinrich & Gross Eq. 11: |T><T| = (I + (X + Y + Z) / sqrt(3)) / 2
    inv_sqrt3 = QuadRat(Fraction(0), Fraction(1, 3), 3)
    return (
        QuadRat.from_int(1, 3),
        inv_sqrt3,
        inv_sqrt3,
        inv_sqrt3,
    )


def _tensor_power_pauli(base: Sequence[QuadRat], n_copies: int) -> tuple[QuadRat, ...]:
    cur = tuple(base)
    for _ in range(n_copies - 1):
        cur = tensor_pauli_expectations_exact(cur, base)
    return cur


def _diag_clifford_hierarchy_amps(
    n_qubits: int,
    phase_fn: Any,
) -> list[tuple[int, int]]:
    """Build exact unnormalized amplitudes in {+1, +i, -1, -i} for diagonal gate on |+>^n."""
    phases = ((1, 0), (0, 1), (-1, 0), (0, -1))
    amps: list[tuple[int, int]] = []
    for j in range(1 << n_qubits):
        bits = tuple((j >> q) & 1 for q in range(n_qubits))
        amps.append(phases[int(phase_fn(bits)) & 3])
    return amps


def _dicke_amps(n_qubits: int, hamming_weight: int) -> list[tuple[int, int]]:
    return [(1, 0) if j.bit_count() == hamming_weight else (0, 0) for j in range(1 << n_qubits)]


def _choi_u2_amps() -> list[tuple[int, int]]:
    # Howard & Campbell arXiv:1609.07488v2 Eq. (56): 5*U (exact Gaussian integers, unitary/5)
    u5 = (
        ((-1, -2), (3, 1), (1, -3), (0, 0)),
        ((1, -3), (-3, -1), (-1, -2), (0, 0)),
        ((3, 1), (1, 2), (-3, -1), (0, 0)),
        ((0, 0), (0, 0), (0, 0), (5, 0)),
    )
    # |J_U> = sum_{j=0}^3 |j> \otimes (U |j>), amplitude on |j, r> is U[r][j]
    amps: list[tuple[int, int]] = [(0, 0)] * 16
    for j in range(4):
        for r in range(4):
            amps[(j << 2) | r] = u5[r][j]
    return amps


MAGIC_STATE_CATALOG: dict[str, MagicStateCatalogEntry] = {
    "1q_h": MagicStateCatalogEntry(
        "1q_h", 1, "Q_sqrt2", "1-qubit |H> magic state", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 1.41422, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "1q_t": MagicStateCatalogEntry(
        "1q_t", 1, "Q_sqrt3", "1-qubit |T> magic state", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 1.73206, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "2q_cs": MagicStateCatalogEntry(
        "2q_cs", 2, "Q", "2-qubit |CS> resource state", False,
        {"source": "Howard & Campbell 1609.07488v2 Table III", "value": 2.2, "tol": 1e-4, "beyond_heinrich_gross": True},
    ),
    "3q_ccz": MagicStateCatalogEntry(
        "3q_ccz", 3, "Q", "3-qubit |CCZ> = CCZ|+++> resource state", False,
        {"source": "Howard & Campbell 1609.07488v2 Table III", "value": 2.55556, "tol": 1e-4, "beyond_heinrich_gross": True},
    ),
    "3q_hoggar": MagicStateCatalogEntry(
        "3q_hoggar", 3, "Q", "3-qubit Hoggar SIC-POVM fiducial state", False,
        {"source": "Howard & Campbell 1609.07488v2 Eq. 53", "value": 3.8, "tol": 1e-4, "beyond_heinrich_gross": True},
    ),
    "3q_w3": MagicStateCatalogEntry(
        "3q_w3", 3, "Q", "3-qubit W-state |W_3>", False, None,
    ),
    "3q_cs_tri": MagicStateCatalogEntry(
        "3q_cs_tri", 3, "Q", "3-qubit CS triangle CS_01 CS_12 CS_02 |+++>", False, None,
    ),
    "3q_h_tensor3": MagicStateCatalogEntry(
        "3q_h_tensor3", 3, "Q_sqrt2", "3-qubit |H>^{\\otimes 3}", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 2.21896, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "3q_t_tensor3": MagicStateCatalogEntry(
        "3q_t_tensor3", 3, "Q_sqrt3", "3-qubit |T>^{\\otimes 3}", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 3.09808, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "4q_h_tensor4": MagicStateCatalogEntry(
        "4q_h_tensor4", 4, "Q_sqrt2", "4-qubit |H>^{\\otimes 4}", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 2.86274, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "4q_t_tensor4": MagicStateCatalogEntry(
        "4q_t_tensor4", 4, "Q_sqrt3", "4-qubit |T>^{\\otimes 4}", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 4.33100, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "4q_choi_u2": MagicStateCatalogEntry(
        "4q_choi_u2", 4, "Q", "4-qubit Choi state |J_{U_2}> (H&C Eq. 56)", False,
        {"source": "Howard & Campbell 1609.07488v2 Eq. 57", "value": 4.6, "tol": 1e-4, "beyond_heinrich_gross": True},
    ),
    "4q_cccz": MagicStateCatalogEntry(
        "4q_cccz", 4, "Q", "4-qubit 4th-level Clifford hierarchy |CCCZ>", False, None,
    ),
    "4q_cs_tensor2": MagicStateCatalogEntry(
        "4q_cs_tensor2", 4, "Q", "4-qubit |CS>^{\\otimes 2} submultiplicativity state", False, None,
    ),
    "4q_w4": MagicStateCatalogEntry(
        "4q_w4", 4, "Q", "4-qubit W-state |W_4>", False, None,
    ),
    "4q_dicke_4_2": MagicStateCatalogEntry(
        "4q_dicke_4_2", 4, "Q", "4-qubit Dicke state |D_4^2>", False, None,
    ),
    "4q_cs_ring4": MagicStateCatalogEntry(
        "4q_cs_ring4", 4, "Q", "4-qubit CS 4-cycle ring state", False, None,
    ),
    "4q_ccz123_cs34": MagicStateCatalogEntry(
        "4q_ccz123_cs34", 4, "Q", "4-qubit non-symmetric CCZ_012 CS_23 |++++>", False, None,
    ),
    "4q_h_otimes_ccz": MagicStateCatalogEntry(
        "4q_h_otimes_ccz", 4, "Q_sqrt2", "4-qubit heterogeneous |H> \\otimes |CCZ>", False, None,
    ),
    "5q_h_tensor5": MagicStateCatalogEntry(
        "5q_h_tensor5", 5, "Q_sqrt2", "5-qubit |H>^{\\otimes 5} (resolves H&C Eq. 49 exact form)", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 3.68705, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "5q_t_tensor5": MagicStateCatalogEntry(
        "5q_t_tensor5", 5, "Q_sqrt3", "5-qubit |T>^{\\otimes 5} (exact Q(sqrt(3)) form)", True,
        {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 6.04494, "tol": 1e-4, "beyond_heinrich_gross": False},
    ),
    "5q_ccccz": MagicStateCatalogEntry(
        "5q_ccccz", 5, "Q", "5-qubit 5th-level Clifford hierarchy |CCCCZ>", False, None,
    ),
    "5q_cs_otimes_ccz": MagicStateCatalogEntry(
        "5q_cs_otimes_ccz", 5, "Q", "5-qubit |CS> \\otimes |CCZ> submultiplicativity state", False, None,
    ),
    "5q_w5": MagicStateCatalogEntry(
        "5q_w5", 5, "Q", "5-qubit W-state |W_5>", False, None,
    ),
    "5q_dicke_5_2": MagicStateCatalogEntry(
        "5q_dicke_5_2", 5, "Q", "5-qubit Dicke state |D_5^2>", False, None,
    ),
    "5q_ccz123_ccz345": MagicStateCatalogEntry(
        "5q_ccz123_ccz345", 5, "Q", "5-qubit overlapping CCZ_012 CCZ_234 |+++++>", False, None,
    ),
    "5q_cs_ring5": MagicStateCatalogEntry(
        "5q_cs_ring5", 5, "Q", "5-qubit CS 5-cycle ring state", False, None,
    ),
    "5q_cccz1234_cs45": MagicStateCatalogEntry(
        "5q_cccz1234_cs45", 5, "Q", "5-qubit non-symmetric CCCZ_0123 CS_34 |+++++>", False, None,
    ),
}

_STATE_TARGET_CACHE: dict[str, tuple[QuadRat, ...]] = {}


def build_exact_state_target(state_id: str) -> tuple[QuadRat, ...]:
    """Independently compute the exact 4^n Pauli expectation vector for a catalog state."""
    if state_id in _STATE_TARGET_CACHE:
        return _STATE_TARGET_CACHE[state_id]
    if state_id not in MAGIC_STATE_CATALOG:
        raise MagicFarkasGuardError(f"unknown magic state_id: {state_id!r}")

    if state_id == "1q_h":
        vec = _single_qubit_h_pauli()
    elif state_id == "1q_t":
        vec = _single_qubit_t_pauli()
    elif state_id == "2q_cs":
        vec = pure_state_pauli_expectations_exact([(1, 0), (1, 0), (1, 0), (0, 1)], 2)
    elif state_id == "3q_ccz":
        vec = pure_state_pauli_expectations_exact([(1, 0)] * 7 + [(-1, 0)], 3)
    elif state_id == "3q_hoggar":
        vec = pure_state_pauli_expectations_exact(
            [(1, 1), (0, 0), (-1, 0), (1, 0), (0, -1), (1, 0), (0, 0), (0, 0)], 3
        )
    elif state_id == "3q_w3":
        vec = pure_state_pauli_expectations_exact(_dicke_amps(3, 1), 3)
    elif state_id == "3q_cs_tri":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(3, lambda b: b[0] * b[1] + b[1] * b[2] + b[0] * b[2]), 3
        )
    elif state_id == "3q_h_tensor3":
        vec = _tensor_power_pauli(_single_qubit_h_pauli(), 3)
    elif state_id == "3q_t_tensor3":
        vec = _tensor_power_pauli(_single_qubit_t_pauli(), 3)
    elif state_id == "4q_h_tensor4":
        vec = _tensor_power_pauli(_single_qubit_h_pauli(), 4)
    elif state_id == "4q_t_tensor4":
        vec = _tensor_power_pauli(_single_qubit_t_pauli(), 4)
    elif state_id == "4q_choi_u2":
        vec = pure_state_pauli_expectations_exact(_choi_u2_amps(), 4)
    elif state_id == "4q_cccz":
        vec = pure_state_pauli_expectations_exact([(1, 0)] * 15 + [(-1, 0)], 4)
    elif state_id == "4q_cs_tensor2":
        cs = build_exact_state_target("2q_cs")
        vec = tensor_pauli_expectations_exact(cs, cs)
    elif state_id == "4q_w4":
        vec = pure_state_pauli_expectations_exact(_dicke_amps(4, 1), 4)
    elif state_id == "4q_dicke_4_2":
        vec = pure_state_pauli_expectations_exact(_dicke_amps(4, 2), 4)
    elif state_id == "4q_cs_ring4":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(
                4, lambda b: b[0] * b[1] + b[1] * b[2] + b[2] * b[3] + b[3] * b[0]
            ),
            4,
        )
    elif state_id == "4q_ccz123_cs34":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(4, lambda b: 2 * (b[0] * b[1] * b[2]) + (b[2] * b[3])), 4
        )
    elif state_id == "4q_h_otimes_ccz":
        vec = tensor_pauli_expectations_exact(_single_qubit_h_pauli(), build_exact_state_target("3q_ccz"))
    elif state_id == "5q_h_tensor5":
        vec = _tensor_power_pauli(_single_qubit_h_pauli(), 5)
    elif state_id == "5q_t_tensor5":
        vec = _tensor_power_pauli(_single_qubit_t_pauli(), 5)
    elif state_id == "5q_ccccz":
        vec = pure_state_pauli_expectations_exact([(1, 0)] * 31 + [(-1, 0)], 5)
    elif state_id == "5q_cs_otimes_ccz":
        vec = tensor_pauli_expectations_exact(
            build_exact_state_target("2q_cs"), build_exact_state_target("3q_ccz")
        )
    elif state_id == "5q_w5":
        vec = pure_state_pauli_expectations_exact(_dicke_amps(5, 1), 5)
    elif state_id == "5q_dicke_5_2":
        vec = pure_state_pauli_expectations_exact(_dicke_amps(5, 2), 5)
    elif state_id == "5q_ccz123_ccz345":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(
                5, lambda b: 2 * ((b[0] * b[1] * b[2]) ^ (b[2] * b[3] * b[4]))
            ),
            5,
        )
    elif state_id == "5q_cs_ring5":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(
                5,
                lambda b: b[0] * b[1] + b[1] * b[2] + b[2] * b[3] + b[3] * b[4] + b[4] * b[0],
            ),
            5,
        )
    elif state_id == "5q_cccz1234_cs45":
        vec = pure_state_pauli_expectations_exact(
            _diag_clifford_hierarchy_amps(
                5, lambda b: 2 * (b[0] * b[1] * b[2] * b[3]) + (b[3] * b[4])
            ),
            5,
        )
    else:
        raise MagicFarkasGuardError(f"unhandled magic state_id: {state_id!r}")

    _STATE_TARGET_CACHE[state_id] = vec
    return vec


def build_exact_cert_1q_h() -> dict[str, Any]:
    """Exact zero-gap strong-duality Q(sqrt(2)) certificate for 1-qubit |H> (RoM = sqrt(2))."""
    target = build_exact_state_target("1q_h")
    entry = MAGIC_STATE_CATALOG["1q_h"]
    # |H><H| = (1/sqrt(2))|+X><+X| + (1/sqrt(2))|+Y><+Y| + (1 - sqrt(2))|0><0|? No:
    # Check: (sqrt(2)/2)|+X> + (sqrt(2)/2)|+Y> + ((1-sqrt(2))/2)|0> + ((1-sqrt(2))/2)|1>
    # sum = 1, X = sqrt(2)/2, Y = sqrt(2)/2, Z = 0, L1 = sqrt(2)/2 + sqrt(2)/2 + (sqrt(2)-1)/2 + (sqrt(2)-1)/2 = 2*sqrt(2)-1? NO!
    # Optimal decomposition: (+X) weight 1/sqrt(2), (+Y) weight 1/sqrt(2), and to cancel trace 1 - sqrt(2) < 0:
    # Use (-X) and (+X) or (|0>, |1>): wait, optimal L1 = sqrt(2) requires ALL weights >= 0? NO!
    # Wait: (sqrt(2)/2) * (+X) + (1/2)*(+Y) + ((1-sqrt(2))/2)*(-Y) -> check!
    # sum = sqrt(2)/2 + 1/2 + (1-sqrt(2))/2 = 1!
    # X = sqrt(2)/2, Y = 1/2 - (1-sqrt(2))/2 = sqrt(2)/2, Z = 0!
    # L1 = sqrt(2)/2 + 1/2 + (sqrt(2)-1)/2 = sqrt(2)!! (Matches Howard & Campbell Eq. 2!)
    w_px = QuadRat(Fraction(0), Fraction(1, 2), 2)
    w_py = QuadRat(Fraction(1, 2), Fraction(0), 2)
    w_my = QuadRat(Fraction(1, 2), Fraction(-1, 2), 2)
    return {
        "schema": SCHEMA_MAGIC_EXACT_CERT,
        "kernel_authority": KERNEL_AUTHORITY,
        "cert_id": "exact_1q_h",
        "state_id": "1q_h",
        "n_qubits": 1,
        "field": "Q_sqrt2",
        "target_pauli": [x.to_json() for x in target],
        "primal": {
            "support": [
                {"gens": ["+X"], "weight": w_px.to_json()},
                {"gens": ["+Y"], "weight": w_py.to_json()},
                {"gens": ["-Y"], "weight": w_my.to_json()},
            ]
        },
        "dual": {
            "y_num": [0, 1, 1, 0],
            "y_den": 1,
        },
        "claimed_bounds": {"exact_strong_duality": True},
        "literature_ref": entry.literature_ref,
    }


def build_exact_cert_1q_t() -> dict[str, Any]:
    """Exact zero-gap strong-duality Q(sqrt(3)) certificate for 1-qubit |T> (RoM = sqrt(3))."""
    target = build_exact_state_target("1q_t")
    entry = MAGIC_STATE_CATALOG["1q_t"]
    # Optimal decomposition attaining L1 = sqrt(3):
    # w(+X) = 1/sqrt(3), w(+Y) = 1/sqrt(3), w(+Z) = (1 + 1/sqrt(3))/2? Check!
    # Better: w(+X) = 1/sqrt(3), w(+Y) = 1/sqrt(3), w(+Z) = (1 - 1/sqrt(3))/2 + 1/sqrt(3)? No:
    # Let w(+X) = sqrt(3)/3, w(+Y) = sqrt(3)/3, w(+Z) = (3 + sqrt(3))/6, w(-Z) = (3 - 5*sqrt(3))? No, check:
    # If w(+X) = a, w(+Y) = b, w(+Z) = c, w(-Z) = d:
    # a = sqrt(3)/3, b = sqrt(3)/3, c - d = sqrt(3)/3, a + b + c + d = 1 => c + d = 1 - 2*sqrt(3)/3
    # => c = (1 - sqrt(3)/3)/2 > 0! and d = (1 - sqrt(3))/2 < 0!
    # Check L1 = a + b + c + (-d) = 2*sqrt(3)/3 + (1 - sqrt(3)/3)/2 + (sqrt(3) - 1)/2 = 2*sqrt(3)/3 + sqrt(3)/3 = sqrt(3)!!
    w_px = QuadRat(Fraction(0), Fraction(1, 3), 3)
    w_py = QuadRat(Fraction(0), Fraction(1, 3), 3)
    w_pz = QuadRat(Fraction(1, 2), Fraction(-1, 6), 3)
    w_mz = QuadRat(Fraction(1, 2), Fraction(-1, 2), 3)
    return {
        "schema": SCHEMA_MAGIC_EXACT_CERT,
        "kernel_authority": KERNEL_AUTHORITY,
        "cert_id": "exact_1q_t",
        "state_id": "1q_t",
        "n_qubits": 1,
        "field": "Q_sqrt3",
        "target_pauli": [x.to_json() for x in target],
        "primal": {
            "support": [
                {"gens": ["+X"], "weight": w_px.to_json()},
                {"gens": ["+Y"], "weight": w_py.to_json()},
                {"gens": ["+Z"], "weight": w_pz.to_json()},
                {"gens": ["-Z"], "weight": w_mz.to_json()},
            ]
        },
        "dual": {
            "y_num": [0, 1, 1, 1],
            "y_den": 1,
        },
        "claimed_bounds": {"exact_strong_duality": True},
        "literature_ref": entry.literature_ref,
    }


def build_exact_cert_2q_cs() -> dict[str, Any]:
    """Exact zero-gap strong-duality Q certificate for 2-qubit |CS> (RoM = 11/5 over all 60 states)."""
    target = build_exact_state_target("2q_cs")
    entry = MAGIC_STATE_CATALOG["2q_cs"]
    cs_spec = next(s for s in default_magic_certificate_specs() if s.cert_id == "magic_2q_cs")
    pos_gens = (
        ["+XZ", "+YY"],
        ["+XX", "-YZ"],
        ["+IY", "+XI"],
        ["+IX", "+YI"],
    )
    neg_gens = (
        ["-IX", "+ZI"],
        ["-IY", "-ZI"],
        ["-IZ", "-YI"],
        ["-XX", "-YY"],
        ["-XY", "-YX"],
        ["+IZ", "-XI"],
    )
    support = (
        [{"gens": g, "weight": [2, 5]} for g in pos_gens]
        + [{"gens": g, "weight": [-1, 10]} for g in neg_gens]
    )
    return {
        "schema": SCHEMA_MAGIC_EXACT_CERT,
        "kernel_authority": KERNEL_AUTHORITY,
        "cert_id": "exact_2q_cs",
        "state_id": "2q_cs",
        "n_qubits": 2,
        "field": "Q",
        "target_pauli": [x.to_json() for x in target],
        "primal": {"support": support},
        "dual": {
            "y_num": [cs_spec.full_dual_y0, *cs_spec.full_dual_y],
            "y_den": cs_spec.full_bound_abs,
        },
        "claimed_bounds": {"exact_strong_duality": True},
        "literature_ref": entry.literature_ref,
    }


def verify_exact_magic_certificate(
    cert: Mapping[str, Any],
    *,
    verify_catalog_target: bool = True,
    max_gap: Fraction | None = None,
    check_literature_ref: bool = True,
) -> dict[str, Any]:
    """Independently verify a `physproof-magic-exact-cert/v1` certificate in pure stdlib exact arithmetic."""
    expected_target: tuple[QuadRat, ...] | None = None
    sid = str(cert.get("state_id") or "")
    if verify_catalog_target and sid in MAGIC_STATE_CATALOG:
        expected_target = build_exact_state_target(sid)
    return verify_exact_rom_certificate(
        cert,
        expected_target=expected_target,
        max_gap=max_gap,
        check_literature_ref=check_literature_ref,
    )


def compare_against_heinrich_gross(
    verified_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify verified exact certificates cleanly into H&G (1807.10296) calibrations vs beyond-H&G states."""
    calibration_rows: list[dict[str, Any]] = []
    beyond_hg_rows: list[dict[str, Any]] = []
    for rec in verified_summaries:
        sid = str(rec.get("state_id") or "")
        entry = MAGIC_STATE_CATALOG.get(sid)
        in_hg = bool(entry.in_heinrich_gross) if entry is not None else False
        row = {
            "state_id": sid,
            "n_qubits": int(rec["n_qubits"]),
            "field": str(rec["field"]),
            "states_checked": int(rec["states_checked"]),
            "lower_str": rec["lower_bound"].pretty() if isinstance(rec.get("lower_bound"), QuadRat) else str(rec.get("lower_bound")),
            "upper_str": rec["upper_bound"].pretty() if isinstance(rec.get("upper_bound"), QuadRat) else str(rec.get("upper_bound")),
            "gap_str": rec["gap"].pretty() if isinstance(rec.get("gap"), QuadRat) else str(rec.get("gap")),
            "exact_strong_duality": bool(rec.get("exact_strong_duality")),
            "lower_float": float(rec.get("lower_float", 0.0)),
            "upper_float": float(rec.get("upper_float", 0.0)),
            "in_heinrich_gross_1807_10296": in_hg,
        }
        if in_hg:
            n_q = int(rec["n_qubits"])
            hg_val = (
                HEINRICH_GROSS_1807_10296_TABLES["rom_H_tensor_n"].get(n_q)
                if "h_tensor" in sid or sid == "1q_h"
                else HEINRICH_GROSS_1807_10296_TABLES["rom_T_tensor_n"].get(n_q)
            )
            row["heinrich_gross_table_value"] = hg_val
            row["claim_scope"] = "calibration_and_exact_certificate_upgrade"
            calibration_rows.append(row)
        else:
            row["claim_scope"] = "beyond_heinrich_gross_1807_10296"
            beyond_hg_rows.append(row)
    return {
        "reference": HEINRICH_GROSS_1807_10296_TABLES["citation"],
        "calibration_count": len(calibration_rows),
        "beyond_heinrich_gross_count": len(beyond_hg_rows),
        "calibration_rows": calibration_rows,
        "beyond_heinrich_gross_rows": beyond_hg_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile & dual-Wasm verify pure-CIC_0 Quantum Magic-State Farkas certificates, or verify exact rational/QuadRat LP certificates."
    )
    parser.add_argument(
        "--verify-exact-cert",
        type=Path,
        default=None,
        help="Verify a standalone physproof-magic-exact-cert/v1 JSON certificate in pure stdlib exact arithmetic",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "out" / "magic_polytope",
        help="Output directory for .ndjson.gz, .bdag, and lab-magic.json receipt",
    )
    parser.add_argument(
        "--kernel-wasm",
        type=Path,
        default=None,
        help="Optional explicit path to nanoda_lib kernel.wasm",
    )
    parser.add_argument(
        "--noetheron-wasm",
        type=Path,
        default=None,
        help="Optional explicit path to noetheron.wasm",
    )
    parser.add_argument(
        "--export-live-dir",
        type=Path,
        default=None,
        help="Optional physproof-live/public/data directory to copy verified closures + lab-magic.json",
    )
    args = parser.parse_args(argv)

    if args.verify_exact_cert is not None:
        cert = json.loads(args.verify_exact_cert.read_text(encoding="utf-8"))
        res = verify_exact_magic_certificate(cert)
        print(
            f"[EXACT-CERT PASS] {res['state_id']} (n={res['n_qubits']}, {res['states_checked']} states) | "
            f"L={res['lower_bound'].pretty()} U={res['upper_bound'].pretty()} gap={res['gap'].pretty()} "
            f"strong_duality={res['exact_strong_duality']}"
        )
        return 0

    receipt = generate_magic_polytope_receipt(
        args.out_dir,
        kernel_wasm_path=args.kernel_wasm,
        noetheron_wasm_path=args.noetheron_wasm,
    )
    if args.export_live_dir is not None:
        args.export_live_dir.mkdir(parents=True, exist_ok=True)
        for cert in receipt["certificates"]:
            shutil.copy2(args.out_dir / cert["ndjson_gz_filename"], args.export_live_dir / cert["ndjson_gz_filename"])
            shutil.copy2(args.out_dir / cert["bdag_filename"], args.export_live_dir / cert["bdag_filename"])
        shutil.copy2(args.out_dir / receipt["tamper_bdag_filename"], args.export_live_dir / receipt["tamper_bdag_filename"])
        shutil.copy2(args.out_dir / "lab-magic.json", args.export_live_dir / "lab-magic.json")

    for c in receipt["certificates"]:
        print(
            f"[PASS] {c['id']:13s} | {c['n_qubits']}q ({c['full_vertex_count']:4d} verts -> {c['projected_vertex_count']:2d} proj) | "
            f"RoM{'=' if c['full_rom_exact_proved'] else '>='}{c['full_rom_lower_bound']:6s} | kernel.wasm={c['kernel_wasm_ms']:6.2f} ms ({c['kernel_decls']} decls, axioms={len(c['axioms'])}) | "
            f"noetheron.wasm={c['noetheron_wasm_ms']:5.2f} ms (rc={c['noetheron_wasm_rc']}, flags={c['noetheron_flags']}, {c['bdag_exprs']} exprs)"
        )
    for m in receipt["tamper_mutants"]:
        print(f"[MUTANT {'KILLED' if m['rejected'] else 'SURVIVED'}] {m['id']}: {m['description']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
