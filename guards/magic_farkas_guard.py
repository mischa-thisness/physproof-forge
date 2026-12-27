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

import json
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
