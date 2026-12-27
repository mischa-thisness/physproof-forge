"""Fail-closed guard for Pure-Peano CIC_0 Landauer Erasure certificates (`KERNEL_AUTHORITY == 0`).

Zero third-party dependencies (Python >= 3.10 standard library only). Verifies:
  1. Exact finite gate-table and bath-multiplicity Landauer specifications:
     - non-empty exact non-negative integer transition table `T` (zero float/bool coercion),
     - exact non-negative integer `target_output`, `bath_in >= 1`, `bath_out >= 1`,
     - exact fiber cardinality `F = count(v == target_output for v in T)` strictly exceeds
       bath expansion capacity: `F * bath_in > bath_out` (so reversible bath embedding is impossible).
  2. Dual-Wasm pure-`CIC_0` certificate receipts (`kernel.wasm` + `noetheron.wasm`):
     - `tier == "zero_axiom"`, strictly `0` axioms, `0` quots, `0` opaques,
     - `kernel_proves_target is True` and `kernel_changed_builtins == []` (zero accelerated Nat ops),
     - `noetheron_wasm_ok is True` and `noetheron_flags == 0`,
     - both single-threaded verification latencies strictly `< 200 ms`,
     - at least 3 fail-closed tamper mutants all rejected (`rejected is True`),
     - strictly zero PII or local filesystem paths.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_LANDAUER_ERASURE_RECEIPT = "physproof-landauer-erasure-cert/v1"
MAX_WASM_VERIFY_MS = 200.0
MIN_TAMPER_MUTANTS = 3


class LandauerErasureGuardError(ValueError):
    """Fail-closed exception raised on invalid Landauer specs or weak/tampered receipts."""


def _require_exact_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise LandauerErasureGuardError(f"{label} must be an exact int (got {type(val).__name__})")
    if val < 0:
        raise LandauerErasureGuardError(f"{label} must be >= 0 (got {val})")
    return val


def validate_landauer_erasure_spec(
    *,
    table: Sequence[int],
    target_output: int,
    bath_in: int,
    bath_out: int,
) -> dict[str, Any]:
    """Validate an exact integer Landauer fiber-multiplicity erasure specification fail-closed."""
    if not table:
        raise LandauerErasureGuardError("table must be non-empty")
    clean_table = [_require_exact_nonneg_int(v, f"table[{i}]") for i, v in enumerate(table)]
    y_val = _require_exact_nonneg_int(target_output, "target_output")
    b_in = _require_exact_nonneg_int(bath_in, "bath_in")
    b_out = _require_exact_nonneg_int(bath_out, "bath_out")
    if b_in < 1:
        raise LandauerErasureGuardError(f"bath_in must be >= 1 (got {b_in})")
    if b_out < 1:
        raise LandauerErasureGuardError(f"bath_out must be >= 1 (got {b_out})")

    fiber_size = sum(1 for v in clean_table if v == y_val)
    if fiber_size < 2:
        raise LandauerErasureGuardError(
            f"target_output={y_val} has fiber_size={fiber_size} < 2 (no irreversible collision)"
        )

    required_bath_out = fiber_size * b_in
    if b_out >= required_bath_out:
        raise LandauerErasureGuardError(
            f"bath_out={b_out} >= required_bath_out={required_bath_out} "
            f"(fiber_size={fiber_size} * bath_in={b_in}); reversible embedding is NOT refuted"
        )

    distinct_outputs = len(set(clean_table))
    return {
        "domain_size": len(clean_table),
        "distinct_outputs": distinct_outputs,
        "target_output": y_val,
        "fiber_size": fiber_size,
        "bath_in": b_in,
        "bath_out": b_out,
        "required_bath_out": required_bath_out,
        "deficit": required_bath_out - b_out,
        "min_bath_entropy_bits": round(math.log2(fiber_size), 6),
    }


def validate_landauer_cert_receipt(
    receipt: Mapping[str, Any],
    *,
    max_wasm_ms: float = MAX_WASM_VERIFY_MS,
) -> None:
    """Fail-closed validation of a dual-Wasm (`kernel.wasm` + `noetheron.wasm`) Landauer receipt."""
    assert_zero_pii(json.dumps(receipt, sort_keys=True))
    if receipt.get("schema") != SCHEMA_LANDAUER_ERASURE_RECEIPT:
        raise LandauerErasureGuardError(
            f"unexpected schema: {receipt.get('schema')!r} != {SCHEMA_LANDAUER_ERASURE_RECEIPT!r}"
        )
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise LandauerErasureGuardError("kernel_authority must remain strictly 0")
    certs = receipt.get("certificates")
    if not isinstance(certs, list) or not certs:
        raise LandauerErasureGuardError("receipt must include at least one verified certificate")

    for cert in certs:
        cid = str(cert.get("id") or "<unnamed>")
        if cert.get("tier") != "zero_axiom":
            raise LandauerErasureGuardError(f"{cid}: tier must be 'zero_axiom'")
        for key in ("axioms", "quots_used", "opaques_used", "kernel_changed_builtins"):
            if not isinstance(cert.get(key), list):
                raise LandauerErasureGuardError(f"{cid}: {key} must be present as a list")
        if cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used"):
            raise LandauerErasureGuardError(f"{cid}: non-empty axioms/quots/opaques in pure-CIC_0 cert")
        if cert.get("kernel_wasm_ok") is not True or cert.get("kernel_proves_target") is not True:
            raise LandauerErasureGuardError(f"{cid}: kernel.wasm proves_target verification did not pass")
        if cert.get("kernel_changed_builtins"):
            raise LandauerErasureGuardError(
                f"{cid}: kernel_changed_builtins must be empty for pure-Peano CIC_0 "
                f"(got {cert.get('kernel_changed_builtins')})"
            )
        if cert.get("noetheron_wasm_ok") is not True:
            raise LandauerErasureGuardError(f"{cid}: noetheron.wasm verification did not pass")
        if cert.get("noetheron_flags") != 0:
            raise LandauerErasureGuardError(
                f"{cid}: noetheron_flags must be 0 for pure CIC_0 (got {cert.get('noetheron_flags')})"
            )
        k_ms = float(cert.get("kernel_wasm_ms", -1.0))
        n_ms = float(cert.get("noetheron_wasm_ms", -1.0))
        if not (0.0 <= k_ms < max_wasm_ms):
            raise LandauerErasureGuardError(
                f"{cid}: kernel_wasm_ms={k_ms} exceeds < {max_wasm_ms} ms budget"
            )
        if not (0.0 <= n_ms < max_wasm_ms):
            raise LandauerErasureGuardError(
                f"{cid}: noetheron_wasm_ms={n_ms} exceeds < {max_wasm_ms} ms budget"
            )

    mutants = receipt.get("tamper_mutants")
    if not isinstance(mutants, list) or len(mutants) < MIN_TAMPER_MUTANTS:
        raise LandauerErasureGuardError(
            f"receipt must verify at least {MIN_TAMPER_MUTANTS} rejected tamper mutants"
        )
    for m in mutants:
        mid = str(m.get("id") or "<unnamed>")
        if m.get("rejected") is not True:
            raise LandauerErasureGuardError(f"tamper mutant {mid} was NOT rejected fail-closed")
