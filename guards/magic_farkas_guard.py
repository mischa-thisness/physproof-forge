"""Fail-closed guard for quantum magic-state Farkas polytope certificates (`KERNEL_AUTHORITY == 0`).

Zero third-party dependencies (Python >= 3.10 standard library only). Verifies:
  1. Exact integer Farkas witness specifications (non-empty vertex set, matching
     dimension, strict integer entries with zero float/bool coercion, `Dx >= 1`,
     every stabilizer vertex `dot(y, v_i) <= B`, strict separation `B * Dx < dot(y, x)`).
  2. Dual-Wasm pure-`CIC_0` certificate receipts (`kernel.wasm` + `noetheron.wasm`):
     strictly `0` axioms, `0` quots, `0` opaques, `noetheron_flags == 0`,
     both 1T verification latencies strictly `< 200 ms`, all tamper mutants rejected,
     and strictly zero PII or local filesystem paths.
"""
from __future__ import annotations

import itertools
import json
import math
from typing import Any, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_MAGIC_FARKAS_RECEIPT = "physproof-magic-farkas-cert/v1"
MAX_WASM_VERIFY_MS = 200.0
MIN_TAMPER_MUTANTS = 3


class MagicFarkasGuardError(ValueError):
    """Fail-closed exception raised on invalid Farkas specs or weak/tampered receipts."""


def _require_exact_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise MagicFarkasGuardError(f"{label} must be an exact int (got {type(val).__name__})")
    return val


def _dot_int(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(x * y for x, y in zip(a, b))


def validate_farkas_witness_spec(
    *,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    bound_b: int,
    bound_abs: int | None = None,
) -> dict[str, Any]:
    """Validate an exact integer Farkas separating-hyperplane specification fail-closed."""
    dx = _require_exact_int(target_den, "target_den")
    if dx < 1:
        raise MagicFarkasGuardError(f"target_den must be >= 1 (got {dx})")
    b_val = _require_exact_int(bound_b, "bound_b")
    if not vertices:
        raise MagicFarkasGuardError("vertices must be non-empty")
    dim = len(target_num)
    if dim < 1:
        raise MagicFarkasGuardError("target_num must have dimension >= 1")
    if len(dual_y) != dim:
        raise MagicFarkasGuardError(f"dual_y length {len(dual_y)} != target dimension {dim}")

    x_vec = [_require_exact_int(v, f"target_num[{k}]") for k, v in enumerate(target_num)]
    y_vec = [_require_exact_int(v, f"dual_y[{k}]") for k, v in enumerate(dual_y)]

    max_vertex_dot: int | None = None
    max_vertex_abs_dot = 0
    for idx, raw_v in enumerate(vertices):
        if len(raw_v) != dim:
            raise MagicFarkasGuardError(
                f"vertex[{idx}] length {len(raw_v)} != target dimension {dim}"
            )
        v_vec = [_require_exact_int(val, f"vertex[{idx}][{k}]") for k, val in enumerate(raw_v)]
        val_dot = _dot_int(y_vec, v_vec)
        if val_dot > b_val:
            raise MagicFarkasGuardError(
                f"vertex[{idx}] violates Farkas bound: dot(y, v) = {val_dot} > B = {b_val}"
            )
        if max_vertex_dot is None or val_dot > max_vertex_dot:
            max_vertex_dot = val_dot
        if abs(val_dot) > max_vertex_abs_dot:
            max_vertex_abs_dot = abs(val_dot)

    if bound_abs is not None:
        b_abs = _require_exact_int(bound_abs, "bound_abs")
        if b_abs < 1:
            raise MagicFarkasGuardError(f"bound_abs must be >= 1 (got {b_abs})")
        if max_vertex_abs_dot > b_abs:
            raise MagicFarkasGuardError(
                f"symmetric RoM bound violated: max |dot(y, v)| = {max_vertex_abs_dot} > {b_abs}"
            )

    target_dot = _dot_int(y_vec, x_vec)
    lhs_scaled = b_val * dx
    if target_dot <= lhs_scaled:
        raise MagicFarkasGuardError(
            f"target is NOT strictly separated: dot(y, x) = {target_dot} <= B * Dx = {lhs_scaled}"
        )

    return {
        "dim": dim,
        "num_vertices": len(vertices),
        "target_den": dx,
        "bound_b": b_val,
        "max_vertex_dot": max_vertex_dot,
        "max_vertex_abs_dot": max_vertex_abs_dot,
        "target_dot_num": target_dot,
        "margin_num": target_dot - lhs_scaled,
        "rom_lower_bound": (
            abs(target_dot) / (dx * max_vertex_abs_dot) if max_vertex_abs_dot > 0 else 0.0
        ),
    }


def validate_primal_rom_decomposition(
    *,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    weights_num: Sequence[int],
    weights_den: int,
    dual_y: Sequence[int],
    dual_y0: int,
    dual_bound_abs: int,
) -> dict[str, Any]:
    """Verify exact integer-scaled primal + affine-dual strong duality for Robustness of Magic."""
    dx = _require_exact_int(target_den, "target_den")
    dw = _require_exact_int(weights_den, "weights_den")
    y0 = _require_exact_int(dual_y0, "dual_y0")
    b_abs = _require_exact_int(dual_bound_abs, "dual_bound_abs")
    if dx < 1:
        raise MagicFarkasGuardError(f"target_den must be >= 1 (got {dx})")
    if dw < 1:
        raise MagicFarkasGuardError(f"weights_den must be >= 1 (got {dw})")
    if b_abs < 1:
        raise MagicFarkasGuardError(f"dual_bound_abs must be >= 1 (got {b_abs})")
    if not vertices or len(weights_num) != len(vertices):
        raise MagicFarkasGuardError("weights_num length must match non-empty vertices")
    dim = len(target_num)
    if dim < 1 or len(dual_y) != dim:
        raise MagicFarkasGuardError("dual_y length must match target_num dimension >= 1")

    x_vec = [_require_exact_int(v, f"target_num[{k}]") for k, v in enumerate(target_num)]
    y_vec = [_require_exact_int(v, f"dual_y[{k}]") for k, v in enumerate(dual_y)]
    w_vec = [_require_exact_int(w, f"weights_num[{i}]") for i, w in enumerate(weights_num)]

    w_sum = sum(w_vec)
    if w_sum != dw:
        raise MagicFarkasGuardError(
            f"affine normalization failed: sum(weights_num) = {w_sum} != weights_den = {dw}"
        )

    v_rows: list[list[int]] = []
    max_affine_abs = 0
    for idx, raw_v in enumerate(vertices):
        if len(raw_v) != dim:
            raise MagicFarkasGuardError(f"vertex[{idx}] length {len(raw_v)} != {dim}")
        v_row = [_require_exact_int(val, f"vertex[{idx}][{k}]") for k, val in enumerate(raw_v)]
        v_rows.append(v_row)
        aff = abs(y0 + _dot_int(y_vec, v_row))
        if aff > b_abs:
            raise MagicFarkasGuardError(
                f"vertex[{idx}] violates affine dual bound: |y0 + y.v| = {aff} > {b_abs}"
            )
        if aff > max_affine_abs:
            max_affine_abs = aff

    for k in range(dim):
        lhs = sum(w_vec[i] * v_rows[i][k] for i in range(len(v_rows))) * dx
        rhs = dw * x_vec[k]
        if lhs != rhs:
            raise MagicFarkasGuardError(
                f"primal reconstruction mismatch at coord {k}: {lhs} != {rhs}"
            )

    l1_num = sum(abs(w) for w in w_vec)
    dual_target_num = abs(y0 * dx + _dot_int(y_vec, x_vec))
    if l1_num * b_abs * dx != dw * dual_target_num:
        raise MagicFarkasGuardError(
            f"strong duality gap: primal {l1_num}/{dw} != dual {dual_target_num}/({b_abs}*{dx})"
        )

    return {
        "num_vertices": len(v_rows),
        "support_size": sum(1 for w in w_vec if w != 0),
        "l1_num": l1_num,
        "weights_den": dw,
        "rom_exact": l1_num / dw,
        "max_affine_abs": max_affine_abs,
    }


def _quad_nonneg(d: int, a: int, b: int) -> bool:
    """Exact algebraic sign test a + b * sqrt(d) >= 0 for integers a, b and non-square d >= 2."""
    if a >= 0 and b >= 0:
        return True
    if a >= 0 and b < 0:
        return d * b * b <= a * a
    if a < 0 and b >= 0:
        return a * a <= d * b * b
    return False


def _quad_abs(d: int, a: int, b: int) -> tuple[int, int]:
    return (a, b) if _quad_nonneg(d, a, b) else (-a, -b)


def _require_quad(val: Any, label: str) -> tuple[int, int]:
    if not isinstance(val, (tuple, list)) or len(val) != 2:
        raise MagicFarkasGuardError(f"{label} must be a 2-tuple (a, b) in Z[sqrt(d)]")
    return (_require_exact_int(val[0], f"{label}[0]"), _require_exact_int(val[1], f"{label}[1]"))


def validate_quad_rom_spec(
    *,
    d: int,
    vertices: Sequence[Sequence[int]],
    target_num: Sequence[tuple[int, int]],
    target_den: int,
    dual_y: Sequence[int],
    dual_bound_abs: int,
    weights_num: Sequence[tuple[int, int]],
    weights_den: int,
    rom_quad: tuple[int, int],
    rom_den: int,
) -> dict[str, Any]:
    """Fail-closed exact Z[sqrt(d)] strong-duality RoM validator (zero floats, zero truncation)."""
    d_val = _require_exact_int(d, "d")
    if d_val < 2 or math.isqrt(d_val) ** 2 == d_val:
        raise MagicFarkasGuardError(f"d must be a non-square integer >= 2 (got {d_val})")
    dx = _require_exact_int(target_den, "target_den")
    dw = _require_exact_int(weights_den, "weights_den")
    b_abs = _require_exact_int(dual_bound_abs, "dual_bound_abs")
    q_den = _require_exact_int(rom_den, "rom_den")
    if dx < 1 or dw < 1 or b_abs < 1 or q_den < 1:
        raise MagicFarkasGuardError("target_den, weights_den, dual_bound_abs, rom_den must be >= 1")
    if not vertices or len(weights_num) != len(vertices):
        raise MagicFarkasGuardError("weights_num length must match non-empty vertices")
    dim = len(target_num)
    if dim < 1 or len(dual_y) != dim:
        raise MagicFarkasGuardError("dual_y length must match target_num dimension >= 1")

    x_vec = [_require_quad(u, f"target_num[{k}]") for k, u in enumerate(target_num)]
    y_vec = [_require_exact_int(v, f"dual_y[{k}]") for k, v in enumerate(dual_y)]
    w_vec = [_require_quad(w, f"weights_num[{i}]") for i, w in enumerate(weights_num)]
    r_a, r_b = _require_quad(rom_quad, "rom_quad")

    norm_a = sum(a * a + d_val * b * b for a, b in x_vec)
    norm_b = sum(2 * a * b for a, b in x_vec)
    if norm_a != dx * dx or norm_b != 0:
        raise MagicFarkasGuardError(
            f"exact Bloch unit norm ||r||^2 = 1 violated: ({norm_a}, {norm_b}) != ({dx * dx}, 0)"
        )

    v_rows: list[list[int]] = []
    max_abs_dot = 0
    for idx, raw_v in enumerate(vertices):
        if len(raw_v) != dim:
            raise MagicFarkasGuardError(f"vertex[{idx}] length {len(raw_v)} != {dim}")
        v_row = [_require_exact_int(val, f"vertex[{idx}][{k}]") for k, val in enumerate(raw_v)]
        v_rows.append(v_row)
        ad = abs(_dot_int(y_vec, v_row))
        if ad > b_abs:
            raise MagicFarkasGuardError(f"vertex[{idx}] violates quadratic dual bound: |y.v|={ad} > {b_abs}")
        if ad > max_abs_dot:
            max_abs_dot = ad

    # Dual lower bound: rom_quad * (B * Dx) <= Q * |y . x| in Z[sqrt(d)]
    dot_a = sum(y_vec[k] * x_vec[k][0] for k in range(dim))
    dot_b = sum(y_vec[k] * x_vec[k][1] for k in range(dim))
    abs_dot_a, abs_dot_b = _quad_abs(d_val, dot_a, dot_b)
    diff_a = q_den * abs_dot_a - (b_abs * dx) * r_a
    diff_b = q_den * abs_dot_b - (b_abs * dx) * r_b
    if not _quad_nonneg(d_val, diff_a, diff_b):
        raise MagicFarkasGuardError(
            f"quadratic dual lower bound failed: ({r_a}+{r_b}*sqrt({d_val}))/{q_den} > |y.x|/({b_abs}*{dx})"
        )

    # Primal normalization sum(w_i) = (Dw, 0)
    sum_a = sum(a for a, _ in w_vec)
    sum_b = sum(b for _, b in w_vec)
    if sum_a != dw or sum_b != 0:
        raise MagicFarkasGuardError(
            f"quadratic primal normalization failed: sum(w)=({sum_a}, {sum_b}) != ({dw}, 0)"
        )

    # Primal coordinate reconstruction Dw * x[k] == Dx * sum_i w_i * v_i[k]
    for k in range(dim):
        lhs_a = sum(w_vec[i][0] * v_rows[i][k] for i in range(len(v_rows))) * dx
        lhs_b = sum(w_vec[i][1] * v_rows[i][k] for i in range(len(v_rows))) * dx
        rhs_a = dw * x_vec[k][0]
        rhs_b = dw * x_vec[k][1]
        if lhs_a != rhs_a or lhs_b != rhs_b:
            raise MagicFarkasGuardError(
                f"quadratic primal reconstruction mismatch at coord {k}: ({lhs_a},{lhs_b}) != ({rhs_a},{rhs_b})"
            )

    # Exact L1 zero duality gap: Q * L1(w) == Dw * R in Z[sqrt(d)]
    l1_a = 0
    l1_b = 0
    for a, b in w_vec:
        aa, ab = _quad_abs(d_val, a, b)
        l1_a += aa
        l1_b += ab
    if q_den * l1_a != dw * r_a or q_den * l1_b != dw * r_b:
        raise MagicFarkasGuardError(
            f"quadratic strong duality gap: Q*L1=({q_den*l1_a},{q_den*l1_b}) != Dw*R=({dw*r_a},{dw*r_b})"
        )

    return {
        "d": d_val,
        "dim": dim,
        "num_vertices": len(v_rows),
        "support_size": sum(1 for a, b in w_vec if a != 0 or b != 0),
        "weights_den": dw,
        "l1_quad": [l1_a, l1_b],
        "rom_quad": [r_a, r_b],
        "rom_den": q_den,
        "exact_unit_norm": True,
        "duality_gap": 0,
    }


S3_PERMS: dict[str, tuple[int, int, int]] = {
    "id": (0, 1, 2),
    "s01": (1, 0, 2),
    "s12": (0, 2, 1),
    "s02": (2, 1, 0),
    "c012": (1, 2, 0),
    "c021": (2, 0, 1),
}


def perm_pauli3_label(label: str, perm_name: str) -> str:
    p = S3_PERMS[perm_name]
    return label[p[0]] + label[p[1]] + label[p[2]]


def _pauli3_label_to_idx(label: str) -> int:
    lut = {"I": 0, "X": 1, "Y": 2, "Z": 3}
    return (lut[label[0]] * 16 + lut[label[1]] * 4 + lut[label[2]]) - 1


def walsh_sign_vec7(
    rep_paulis: Sequence[tuple[str, int]],
    perm_name: str,
    b0: int,
    b1: int,
    b2: int,
) -> tuple[int, ...]:
    flips = (
        b0,
        b1,
        b0 ^ b1,
        b2,
        b0 ^ b2,
        b1 ^ b2,
        b0 ^ b1 ^ b2,
    )
    vec = [0] * 63
    for (lbl, sgn), fl in zip(rep_paulis, flips):
        plbl = perm_pauli3_label(lbl, perm_name)
        idx = _pauli3_label_to_idx(plbl)
        vec[idx] = -sgn if fl else sgn
    return tuple(vec)


def validate_ccz_orbit_bijection(
    *,
    orbits: Sequence[Mapping[str, Any]],
    expected_vertices: Sequence[Sequence[int]],
    target_num: Sequence[int],
    target_den: int,
    dual_y: Sequence[int],
    dual_y0: int,
    dual_bound_abs: int,
    sparse_weights: Sequence[tuple[int, int, int, int, int, int]],
    weights_den: int,
    rom_num: int,
    rom_den: int,
) -> dict[str, Any]:
    """Verify exact 1:1 bijection between 45 S_3 orbits x 8 Walsh signs and all 1,080 3q vertices."""
    dx = _require_exact_int(target_den, "target_den")
    dw = _require_exact_int(weights_den, "weights_den")
    y0 = _require_exact_int(dual_y0, "dual_y0")
    b_abs = _require_exact_int(dual_bound_abs, "dual_bound_abs")
    p_num = _require_exact_int(rom_num, "rom_num")
    q_den = _require_exact_int(rom_den, "rom_den")
    if dx < 1 or dw < 1 or b_abs < 1 or p_num < 1 or q_den < 1:
        raise MagicFarkasGuardError("denominators and bounds must be >= 1")
    if len(target_num) != 63 or len(dual_y) != 63:
        raise MagicFarkasGuardError("3-qubit CCZ target_num and dual_y must have length 63")

    x_vec = [_require_exact_int(v, f"target_num[{k}]") for k, v in enumerate(target_num)]
    y_vec = [_require_exact_int(v, f"dual_y[{k}]") for k, v in enumerate(dual_y)]

    # 1. Verify strict S_3 permutation invariance of dual_y across all 63 Pauli coordinates
    chars = "IXYZ"
    for perm_name in S3_PERMS:
        for idx in range(63):
            val = idx + 1
            lbl = chars[val // 16] + chars[(val // 4) % 4] + chars[val % 4]
            pidx = _pauli3_label_to_idx(perm_pauli3_label(lbl, perm_name))
            if y_vec[pidx] != y_vec[idx]:
                raise MagicFarkasGuardError(
                    f"dual_y is NOT S_3-invariant under {perm_name} at {lbl}: {y_vec[pidx]} != {y_vec[idx]}"
                )

    # 2. Expand every orbit through S_3 perms x 8 Walsh sign flips and verify 1:1 bijection with expected_vertices
    expanded_set: set[tuple[int, ...]] = set()
    max_affine_abs = 0
    lag_count = 0
    for oi, orb in enumerate(orbits):
        perms = tuple(orb["perms"])
        rep_paulis = tuple(orb["rep_paulis"])
        if len(rep_paulis) != 7:
            raise MagicFarkasGuardError(f"orbit[{oi}] must have exactly 7 non-identity Paulis")
        lag_count += len(perms)
        for perm_name in perms:
            if perm_name not in S3_PERMS:
                raise MagicFarkasGuardError(f"unknown S_3 permutation {perm_name!r}")
            for b2, b1, b0 in itertools.product((0, 1), repeat=3):
                v = walsh_sign_vec7(rep_paulis, perm_name, b0, b1, b2)
                if v in expanded_set:
                    raise MagicFarkasGuardError(f"duplicate vertex expanded in orbit {oi} perm {perm_name}")
                expanded_set.add(v)
                aff = abs(y0 + _dot_int(y_vec, v))
                if aff > b_abs:
                    raise MagicFarkasGuardError(
                        f"orbit {oi} vertex violates affine dual bound: |y0 + y.v|={aff} > {b_abs}"
                    )
                max_affine_abs = max(max_affine_abs, aff)

    expected_set = {tuple(int(c) for c in v) for v in expected_vertices}
    if expanded_set != expected_set:
        raise MagicFarkasGuardError(
            f"orbit expansion bijection failed: expanded {len(expanded_set)} unique vs expected {len(expected_set)}"
        )

    # 3. Verify sparse primal reconstruction, affine sum, and zero duality gap
    sp_sum = 0
    l1_num = 0
    accum = [0] * 63
    for idx, entry in enumerate(sparse_weights):
        w, oi, pos, b0, b1, b2 = (_require_exact_int(z, f"sparse[{idx}]") for z in entry)
        if oi < 0 or oi >= len(orbits):
            raise MagicFarkasGuardError(f"sparse[{idx}] orbit index {oi} out of range")
        perms = orbits[oi]["perms"]
        if pos < 0 or pos >= len(perms):
            raise MagicFarkasGuardError(f"sparse[{idx}] perm pos {pos} out of range")
        v = walsh_sign_vec7(orbits[oi]["rep_paulis"], perms[pos], b0, b1, b2)
        sp_sum += w
        l1_num += abs(w)
        for k in range(63):
            accum[k] += w * v[k]

    if sp_sum != dw:
        raise MagicFarkasGuardError(f"CCZ sparse primal sum {sp_sum} != weights_den {dw}")
    for k in range(63):
        if accum[k] * dx != dw * x_vec[k]:
            raise MagicFarkasGuardError(
                f"CCZ sparse primal reconstruction mismatch at coord {k}: {accum[k]*dx} != {dw*x_vec[k]}"
            )
    dual_target_num = abs(y0 * dx + _dot_int(y_vec, x_vec))
    if l1_num * b_abs * dx != dw * dual_target_num or l1_num * q_den != dw * p_num:
        raise MagicFarkasGuardError(
            f"CCZ strong duality gap: L1={l1_num}/{dw}, dual={dual_target_num}/({b_abs}*{dx}), target={p_num}/{q_den}"
        )

    return {
        "orbit_count": len(orbits),
        "lagrangian_count": lag_count,
        "expanded_vertices": len(expanded_set),
        "support_size": len(sparse_weights),
        "l1_num": l1_num,
        "weights_den": dw,
        "rom_exact": l1_num / dw,
        "max_affine_abs": max_affine_abs,
        "duality_gap": 0,
    }


def validate_magic_cert_receipt(
    receipt: Mapping[str, Any],
    *,
    max_wasm_ms: float = MAX_WASM_VERIFY_MS,
) -> None:
    """Fail-closed validation of a dual-Wasm (`kernel.wasm` + `noetheron.wasm`) Farkas receipt."""
    assert_zero_pii(json.dumps(receipt, sort_keys=True))
    if receipt.get("schema") != SCHEMA_MAGIC_FARKAS_RECEIPT:
        raise MagicFarkasGuardError(
            f"unexpected schema: {receipt.get('schema')!r} != {SCHEMA_MAGIC_FARKAS_RECEIPT!r}"
        )
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise MagicFarkasGuardError("kernel_authority must remain strictly 0")
    certs = receipt.get("certificates")
    if not isinstance(certs, list) or not certs:
        raise MagicFarkasGuardError("receipt must include at least one verified certificate")

    for cert in certs:
        cid = str(cert.get("id") or "<unnamed>")
        if cert.get("tier") != "zero_axiom":
            raise MagicFarkasGuardError(f"{cid}: tier must be 'zero_axiom'")
        for key in ("axioms", "quots_used", "opaques_used", "kernel_changed_builtins"):
            if not isinstance(cert.get(key), list):
                raise MagicFarkasGuardError(f"{cid}: {key} must be present as a list")
        if cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used"):
            raise MagicFarkasGuardError(f"{cid}: non-empty axioms/quots/opaques in pure-CIC_0 cert")
        if cert.get("kernel_wasm_ok") is not True:
            raise MagicFarkasGuardError(f"{cid}: kernel.wasm verification did not pass")
        if cert.get("kernel_proves_target") is not True:
            raise MagicFarkasGuardError(f"{cid}: kernel.wasm proves_target must be True")
        if cert.get("kernel_changed_builtins"):
            raise MagicFarkasGuardError(
                f"{cid}: kernel_changed_builtins must be empty (pure Peano, got {cert.get('kernel_changed_builtins')})"
            )
        if cert.get("noetheron_wasm_ok") is not True:
            raise MagicFarkasGuardError(f"{cid}: noetheron.wasm verification did not pass")
        if cert.get("noetheron_flags") != 0:
            raise MagicFarkasGuardError(
                f"{cid}: noetheron_flags must be 0 for pure CIC_0 (got {cert.get('noetheron_flags')})"
            )
        k_ms = float(cert.get("kernel_wasm_ms", -1.0))
        n_ms = float(cert.get("noetheron_wasm_ms", -1.0))
        if not (0.0 <= k_ms < max_wasm_ms):
            raise MagicFarkasGuardError(
                f"{cid}: kernel_wasm_ms={k_ms} exceeds < {max_wasm_ms} ms budget"
            )
        if not (0.0 <= n_ms < max_wasm_ms):
            raise MagicFarkasGuardError(
                f"{cid}: noetheron_wasm_ms={n_ms} exceeds < {max_wasm_ms} ms budget"
            )

    mutants = receipt.get("tamper_mutants")
    if not isinstance(mutants, list) or len(mutants) < MIN_TAMPER_MUTANTS:
        raise MagicFarkasGuardError(
            f"receipt must verify at least {MIN_TAMPER_MUTANTS} rejected tamper mutants"
        )
    for m in mutants:
        mid = str(m.get("id") or "<unnamed>")
        if m.get("rejected") is not True:
            raise MagicFarkasGuardError(f"tamper mutant {mid} was NOT rejected fail-closed")
