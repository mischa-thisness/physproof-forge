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

from dataclasses import dataclass
from fractions import Fraction
import functools
import itertools
import json
import math
from typing import Any, Callable, Iterator, Mapping, Sequence

from guards.ndjson_pin import NdjsonClosure, compute_ndjson_kernel_pin, parse_ndjson_lines
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_MAGIC_FARKAS_RECEIPT = "physproof-magic-farkas-cert/v1"
SCHEMA_MAGIC_EXACT_CERT = "physproof-magic-exact-cert/v1"
SCHEMA_MAGIC_EXACT_BUNDLE = "physproof-magic-exact-bundle/v1"
MAX_WASM_VERIFY_MS = 200.0
MIN_TAMPER_MUTANTS = 3
CCZ_LOWER_EXACT_CONE_SHA256 = (
    "468cf9f774e6becc316d8a172b929c4f8eeb1faa4d4ee7ebc3274e039a81240b"
)
CCZ_ATTAINED_EXACT_CONE_SHA256 = (
    "5f3a8a3fcb2029fc54bf7d8267f86bc230c17dbff6e9f86c5ec611b252d33e0a"
)
UNCONDITIONAL_BOUND_KINDS = frozenset({
    "farkas_separation",
    "strong_duality_exact_rom",
    "quad_strong_duality_exact_rom",
    "rom_lower_bound",
    "rom_attained",
})
EXACT_FIELD_RADICANDS: Mapping[str, int] = {"Q": 1, "Q_sqrt2": 2, "Q_sqrt3": 3}
EXACT_LIT_REF_DEFAULT_TOL = Fraction(1, 10_000)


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


def _gate_images(n: int) -> list[list[tuple[int, int]]]:
    """How H and S on each qubit and CNOT on neighbours map Paulis (base-4 index, I X Y Z = 0..3) to (index, sign)."""
    h = ((0, 1), (3, 1), (2, -1), (1, 1))
    s = ((0, 1), (2, 1), (1, -1), (3, 1))
    cnot = (  # images of control-target pairs II, IX, IY, IZ, XI, ...
        (0, 1), (1, 1), (14, 1), (15, 1), (5, 1), (4, 1), (11, 1), (10, -1),
        (9, 1), (8, 1), (7, -1), (6, 1), (12, 1), (13, 1), (2, 1), (3, 1),
    )
    gates = [(gate, 1, 4 ** q) for q in range(n) for gate in (h, s)] + [(cnot, 2, 4 ** q) for q in range(n - 1)]
    return [
        [(i + (image - part) * low, sign) for i in range(4 ** n) for part in (i // low % 4 ** width,)
         for image, sign in (gate[part],)]
        for gate, width, low in gates
    ]


@functools.lru_cache(maxsize=None)
def stabilizer_states_by_gates(n: int) -> frozenset[tuple[int, ...]]:
    """The Pauli expectation values (without the identity) of every state that H, S and CNOT reach from |0...0>."""
    start = tuple(int(all(i // 4 ** q % 4 in (0, 3) for q in range(n))) for i in range(4 ** n))
    gates = _gate_images(n)
    seen, todo = {start}, [start]
    while todo:
        state = todo.pop()
        for gate in gates:
            image = tuple(sign * state[i] for i, sign in gate)
            if image not in seen:
                seen.add(image)
                todo.append(image)
    return frozenset(state[1:] for state in seen)


def _ccz_target() -> tuple[int, ...]:
    """8 <P> for the 63 Paulis P, from the eight amplitudes +-1/sqrt(8) of CCZ|+++>."""
    amp = [1] * 7 + [-1]
    out = []
    for i in range(1, 64):
        digits = [i // 4 ** q % 4 for q in range(3)]
        flip = sum((d in (1, 2)) << q for q, d in enumerate(digits))
        phase = sum((d in (2, 3)) << q for q, d in enumerate(digits))
        n_y = digits.count(2)
        real = (1, 0, -1, 0)[n_y]  # P = i^n_y X^flip Z^phase, and the amplitudes are real
        out.append(real * sum(amp[b] * amp[b ^ flip] * (-1) ** (b & phase).bit_count() for b in range(8)))
    return tuple(out)


def _strange_target() -> tuple[int, ...]:
    """12 W(q, p) for the discrete Wigner function W of (|1> - |2>)/sqrt(2)."""
    amp = (0, 1, -1)
    return tuple(
        sum(amp[(q + y) % 3] * amp[(q - y) % 3] * (2 if y * p % 3 == 0 else -1) for y in range(3))
        for q in range(3) for p in range(3)
    )


def _qutrit_lines() -> frozenset[tuple[int, ...]]:
    """6 W for the 12 pure qutrit stabilizer states: 2 on one line a*q + b*p = c of the 3x3 grid, else 0."""
    return frozenset(
        tuple(2 * ((a * q + b * p) % 3 == c) for q in range(3) for p in range(3))
        for a, b in ((1, 0), (0, 1), (1, 1), (1, 2)) for c in range(3)
    )


# name -> (radicand d, stabilizer states, numerators a + b*sqrt(d) as pairs, denominator)
NAMED_MAGIC_STATES: dict[str, Callable[[], tuple[int, frozenset[tuple[int, ...]], tuple[tuple[int, int], ...], int]]] = {
    # The Hadamard eigenstate with Bloch vector (1, 0, 1)/sqrt(2)
    "|H>": lambda: (2, stabilizer_states_by_gates(1), ((0, 1), (0, 0), (0, 1)), 2),
    # Bravyi and Kitaev's |T> with Bloch vector (1, 1, 1)/sqrt(3), not the state T|+>
    "|T>": lambda: (3, stabilizer_states_by_gates(1), ((0, 1), (0, 1), (0, 1)), 3),
    "|CCZ>": lambda: (0, stabilizer_states_by_gates(3), tuple((v, 0) for v in _ccz_target()), 8),
    "|Strange>": lambda: (0, _qutrit_lines(), tuple((v, 0) for v in _strange_target()), 2),
}


def validate_named_magic_state(
    name: str, *, vertices: Sequence[Sequence[int]], target_num: Sequence[Any], target_den: int, d: int = 0
) -> None:
    """What the kernel can't know: the list is every stabilizer state once, and the target is the named state."""
    radicand, states, num, den = NAMED_MAGIC_STATES[name]()
    if len(vertices) != len(states) or {tuple(v) for v in vertices} != states:
        raise MagicFarkasGuardError(f"{name}: the vertices are not the {len(states)} stabilizer states, each once")
    pairs = [t if isinstance(t, tuple) else (t, 0) for t in target_num]
    if d != radicand or [(a * den, b * den) for a, b in pairs] != [(a * target_den, b * target_den) for a, b in num]:
        raise MagicFarkasGuardError(f"{name}: the target is a different state")


def _expr_is_closed(exprs: Mapping[int, Mapping[str, Any]], root_eid: int) -> bool:
    """Return True iff `root_eid` contains no free de Bruijn variable (every `bvar < binder_depth`)."""
    seen: set[tuple[int, int]] = set()
    stack: list[tuple[int, int]] = [(root_eid, 0)]
    while stack:
        eid, depth = stack.pop()
        if (eid, depth) in seen:
            continue
        seen.add((eid, depth))
        rec = exprs.get(eid)
        if rec is None:
            return False
        if "bvar" in rec:
            if int(rec["bvar"]) >= depth:
                return False
        elif "app" in rec:
            stack.append((int(rec["app"]["fn"]), depth))
            stack.append((int(rec["app"]["arg"]), depth))
        elif "lam" in rec:
            stack.append((int(rec["lam"]["type"]), depth))
            stack.append((int(rec["lam"]["body"]), depth + 1))
        elif "forallE" in rec:
            stack.append((int(rec["forallE"]["type"]), depth))
            stack.append((int(rec["forallE"]["body"]), depth + 1))
        elif "letE" in rec:
            stack.append((int(rec["letE"]["type"]), depth))
            stack.append((int(rec["letE"]["value"]), depth))
            stack.append((int(rec["letE"]["body"]), depth + 1))
        elif "proj" in rec:
            stack.append((int(rec["proj"]["struct"]), depth))
        elif "mdata" in rec:
            stack.append((int(rec["mdata"]["expr"]), depth))
    return True


def _strip_mdata(exprs: Mapping[int, Mapping[str, Any]], eid: int) -> int:
    while "mdata" in exprs.get(eid, {}):
        eid = int(exprs[eid]["mdata"]["expr"])
    return eid


def _is_false_const(closure: NdjsonClosure, eid: int) -> bool:
    rec = closure.exprs.get(_strip_mdata(closure.exprs, eid), {})
    if "const" not in rec:
        return False
    return closure.names.get(int(rec["const"]["name"])) == "False"


def assert_unconditional_cic0_theorem(
    ndjson_text: str,
    decl: str,
    *,
    expected_cone_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed check that `decl` is a zero-axiom unconditional theorem (not `P -> Q`) matching its cone pin."""
    try:
        cl = parse_ndjson_lines(ndjson_text.splitlines())
    except Exception as exc:
        raise MagicFarkasGuardError(f"closure parse failed for {decl}: {exc}") from exc

    pin = compute_ndjson_kernel_pin(cl, decl, tier="zero_axiom")
    if not pin.get("policy_ok"):
        raise MagicFarkasGuardError(
            f"{decl}: zero_axiom policy failed: {pin.get('policy_violations')}"
        )

    _, payload = cl.decls[decl]
    ty_eid = _strip_mdata(cl.exprs, int(payload["type"]))
    ty_rec = cl.exprs.get(ty_eid, {})
    if "forallE" in ty_rec:
        body_eid = int(ty_rec["forallE"]["body"])
        if _expr_is_closed(cl.exprs, body_eid) and not _is_false_const(cl, body_eid):
            raise MagicFarkasGuardError(
                f"{decl} is a conditional implication (P -> Q), not an unconditional bound"
            )

    if expected_cone_sha256 is not None and pin["kernel_statement_and_type_cone_sha256"] != expected_cone_sha256:
        raise MagicFarkasGuardError(
            f"{decl} statement cone drifted from pinned exact bound: "
            f"{pin['kernel_statement_and_type_cone_sha256']} != {expected_cone_sha256}"
        )

    return {
        "decl": decl,
        "unconditional": True,
        "kernel_statement_sha256": pin["kernel_statement_sha256"],
        "kernel_statement_and_type_cone_sha256": pin["kernel_statement_and_type_cone_sha256"],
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
        is_conditional = bool(cert.get("conditional")) or bool(cert.get("requires_lemma"))
        if is_conditional and (
            cert.get("kind") in UNCONDITIONAL_BOUND_KINDS or cert.get("full_rom_exact_proved") is True
        ):
            raise MagicFarkasGuardError(
                f"{cid}: conditional implication cannot be labelled as an unconditional bound ({cert.get('kind')!r})"
            )
        pinned_cone = {
            "magic_3q_ccz_rom_lower": CCZ_LOWER_EXACT_CONE_SHA256,
            "magic_3q_ccz_rom_attained": CCZ_ATTAINED_EXACT_CONE_SHA256,
        }.get(cid)
        if pinned_cone is not None and cert.get("kernel_statement_and_type_cone_sha256") != pinned_cone:
            raise MagicFarkasGuardError(
                f"{cid}: statement cone hash drifted from pinned exact bound "
                f"({cert.get('kernel_statement_and_type_cone_sha256')!r} != {pinned_cone!r})"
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


# =========================================================================
# Exact Rational & Q(sqrt(d)) Primal + Exhaustive Dual Verifier (n = 1..5)
# =========================================================================


@dataclass(frozen=True)
class QuadRat:
    """Exact element `a + b * sqrt(d)` of `Q` (`d=1`, `b=0`) or `Q(sqrt(d))` (`d in {2, 3}`)."""

    a: Fraction
    b: Fraction = Fraction(0)
    d: int = 1

    def __post_init__(self) -> None:
        if self.d not in (1, 2, 3):
            raise MagicFarkasGuardError(f"QuadRat radicand d must be in (1, 2, 3); got {self.d!r}")
        if not isinstance(self.a, Fraction) or not isinstance(self.b, Fraction):
            raise MagicFarkasGuardError("QuadRat components must be exact fractions.Fraction")
        if self.d == 1 and self.b != 0:
            raise MagicFarkasGuardError("QuadRat with d=1 (field Q) must have b == 0")

    @classmethod
    def from_int(cls, val: int, d: int = 1) -> QuadRat:
        return cls(Fraction(_require_exact_int(val, "val")), Fraction(0), d)

    @classmethod
    def from_fraction(cls, val: Fraction, d: int = 1) -> QuadRat:
        return cls(val, Fraction(0), d)

    @classmethod
    def from_json(cls, raw: Any, field: str, label: str = "scalar") -> QuadRat:
        if field not in EXACT_FIELD_RADICANDS:
            raise MagicFarkasGuardError(f"unsupported exact field {field!r}")
        d = EXACT_FIELD_RADICANDS[field]
        if not isinstance(raw, (list, tuple)):
            raise MagicFarkasGuardError(
                f"{label} must be an integer tuple [num, den] or [a_n, a_d, b_n, b_d]"
            )
        if len(raw) == 2:
            an = _require_exact_int(raw[0], f"{label}[0]")
            ad = _require_exact_int(raw[1], f"{label}[1]")
            if ad < 1:
                raise MagicFarkasGuardError(f"{label} denominator must be >= 1 (got {ad})")
            return cls(Fraction(an, ad), Fraction(0), d)
        if len(raw) == 4:
            an = _require_exact_int(raw[0], f"{label}[0]")
            ad = _require_exact_int(raw[1], f"{label}[1]")
            bn = _require_exact_int(raw[2], f"{label}[2]")
            bd = _require_exact_int(raw[3], f"{label}[3]")
            if ad < 1 or bd < 1:
                raise MagicFarkasGuardError(f"{label} denominators must be >= 1")
            if d == 1 and bn != 0:
                raise MagicFarkasGuardError(f"{label}: nonzero radical term in pure rational field Q")
            return cls(Fraction(an, ad), Fraction(bn, bd), d)
        raise MagicFarkasGuardError(f"{label} must have length 2 or 4 (got {len(raw)})")

    def to_json(self) -> list[int]:
        if self.d == 1:
            return [self.a.numerator, self.a.denominator]
        return [self.a.numerator, self.a.denominator, self.b.numerator, self.b.denominator]

    def _check_compat(self, other: QuadRat) -> None:
        if self.d != other.d:
            raise MagicFarkasGuardError(f"incompatible QuadRat fields: d={self.d} vs d={other.d}")

    def __neg__(self) -> QuadRat:
        return QuadRat(-self.a, -self.b, self.d)

    def __add__(self, other: QuadRat) -> QuadRat:
        self._check_compat(other)
        return QuadRat(self.a + other.a, self.b + other.b, self.d)

    def __sub__(self, other: QuadRat) -> QuadRat:
        self._check_compat(other)
        return QuadRat(self.a - other.a, self.b - other.b, self.d)

    def __mul__(self, other: QuadRat) -> QuadRat:
        self._check_compat(other)
        if self.d == 1:
            return QuadRat(self.a * other.a, Fraction(0), 1)
        return QuadRat(
            self.a * other.a + self.d * self.b * other.b,
            self.a * other.b + self.b * other.a,
            self.d,
        )

    def scale_int(self, k: int) -> QuadRat:
        ki = _require_exact_int(k, "scale")
        return QuadRat(self.a * ki, self.b * ki, self.d)

    def scale_fraction(self, q: Fraction) -> QuadRat:
        return QuadRat(self.a * q, self.b * q, self.d)

    def __truediv__(self, other: QuadRat) -> QuadRat:
        self._check_compat(other)
        if other.a == 0 and other.b == 0:
            raise ZeroDivisionError("QuadRat division by zero")
        if self.d == 1:
            return QuadRat(self.a / other.a, Fraction(0), 1)
        norm = other.a * other.a - self.d * other.b * other.b
        return QuadRat(
            (self.a * other.a - self.d * self.b * other.b) / norm,
            (self.b * other.a - self.a * other.b) / norm,
            self.d,
        )

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.d == 1 or self.b == 0:
            return 1 if self.a > 0 else -1
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        a2 = self.a * self.a
        db2 = self.d * self.b * self.b
        if self.a > 0:
            return 1 if a2 > db2 else -1
        return 1 if db2 > a2 else -1

    def abs(self) -> QuadRat:
        return self if self.sign() >= 0 else -self

    def __lt__(self, other: QuadRat) -> bool:
        return (self - other).sign() < 0

    def __le__(self, other: QuadRat) -> bool:
        return (self - other).sign() <= 0

    def __gt__(self, other: QuadRat) -> bool:
        return (self - other).sign() > 0

    def __ge__(self, other: QuadRat) -> bool:
        return (self - other).sign() >= 0

    def to_rational_bounds(self, tol_den: int = 10**18) -> tuple[Fraction, Fraction]:
        """Return mathematically certified exact Fraction interval `[lo, hi]` containing `self`."""
        if self.d == 1 or self.b == 0:
            return self.a, self.a
        k = _require_exact_int(tol_den, "tol_den")
        if k < 1:
            raise MagicFarkasGuardError("tol_den must be >= 1")
        r = math.isqrt(self.d * k * k)
        if not (r * r <= self.d * k * k < (r + 1) * (r + 1)):
            raise MagicFarkasGuardError("integer isqrt enclosure invariant violated")
        s_lo = Fraction(r, k)
        s_hi = Fraction(r + 1, k)
        if self.b > 0:
            return self.a + self.b * s_lo, self.a + self.b * s_hi
        return self.a + self.b * s_hi, self.a + self.b * s_lo

    def to_float(self) -> float:
        return float(self.a) + float(self.b) * math.sqrt(self.d)

    def pretty(self) -> str:
        if self.d == 1 or self.b == 0:
            return str(self.a)
        sign = "+" if self.b > 0 else "-"
        b_abs = abs(self.b)
        if self.a == 0:
            prefix = "" if self.b > 0 else "-"
            return f"{prefix}{b_abs}*sqrt({self.d})"
        return f"({self.a} {sign} {b_abs}*sqrt({self.d}))"


def expected_lagrangian_count(n_qubits: int) -> int:
    """Exact number of maximal isotropic (Lagrangian) subspaces of F_2^{2n}: prod_{j=1}^n (2^j + 1)."""
    n = _require_exact_int(n_qubits, "n_qubits")
    if n < 1:
        raise MagicFarkasGuardError(f"n_qubits must be >= 1 (got {n})")
    prod = 1
    for j in range(1, n + 1):
        prod *= (1 << j) + 1
    return prod


def expected_stabilizer_count(n_qubits: int) -> int:
    """Exact number of pure n-qubit stabilizer states: 2^n * prod_{j=1}^n (2^j + 1)."""
    n = _require_exact_int(n_qubits, "n_qubits")
    return (1 << n) * expected_lagrangian_count(n)


def pauli_symp_inner(a: int, b: int, n_qubits: int) -> int:
    """Symplectic inner product <a, b> mod 2 for 2n-bit Pauli labels (x << n) | z."""
    mask = (1 << n_qubits) - 1
    ax, az = a >> n_qubits, a & mask
    bx, bz = b >> n_qubits, b & mask
    return ((ax & bz).bit_count() ^ (az & bx).bit_count()) & 1


def pauli_mul_phase(a: int, b: int, n_qubits: int) -> int:
    """Exact phase exponent k in {0,1,2,3} such that P_a * P_b = i^k * P_{a^b}."""
    mask = (1 << n_qubits) - 1
    ax, az = (a >> n_qubits) & mask, a & mask
    bx, bz = (b >> n_qubits) & mask, b & mask
    nax, naz = mask ^ ax, mask ^ az
    nbx, nbz = mask ^ bx, mask ^ bz
    plus1 = (ax & naz & bx & bz) | (ax & az & nbx & bz) | (nax & az & bx & nbz)
    minus1 = (ax & az & bx & nbz) | (nax & az & bx & bz) | (ax & naz & nbx & bz)
    return (plus1.bit_count() - minus1.bit_count()) & 3


def bits_to_full_pauli_index(bits: int, n_qubits: int) -> int:
    """Map 2n-bit Pauli label (x << n) | z to index in 0..(4^n - 1), with 0 = I^n."""
    idx = 0
    for q in range(n_qubits - 1, -1, -1):
        x = (bits >> (n_qubits + q)) & 1
        z = (bits >> q) & 1
        d = 1 if (x, z) == (1, 0) else 2 if (x, z) == (1, 1) else 3 if (x, z) == (0, 1) else 0
        idx = idx * 4 + d
    return idx


def full_pauli_index_to_bits(index: int, n_qubits: int) -> int:
    """Inverse of `bits_to_full_pauli_index`: maps 0..(4^n - 1) to (x << n) | z."""
    val = _require_exact_int(index, "pauli_index")
    if not (0 <= val < (1 << (2 * n_qubits))):
        raise MagicFarkasGuardError(f"pauli_index {val} out of range for n={n_qubits}")
    x = 0
    z = 0
    for q in range(n_qubits):
        d = val & 3
        val >>= 2
        if d in (1, 2):
            x |= 1 << q
        if d in (2, 3):
            z |= 1 << q
    return (x << n_qubits) | z


def full_pauli_index_to_label(index: int, n_qubits: int) -> str:
    """Map 0..(4^n - 1) to Pauli string over {'I','X','Y','Z'} of length n_qubits."""
    val = _require_exact_int(index, "pauli_index")
    if not (0 <= val < (1 << (2 * n_qubits))):
        raise MagicFarkasGuardError(f"pauli_index {val} out of range for n={n_qubits}")
    chars = "IXYZ"
    out = []
    for _ in range(n_qubits):
        out.append(chars[val & 3])
        val >>= 2
    return "".join(reversed(out))


def pauli_label_to_bits(label: str, n_qubits: int) -> int:
    """Parse an unsigned n-qubit Pauli string over {'I','X','Y','Z'} to 2n-bit integer."""
    if not isinstance(label, str) or len(label) != n_qubits:
        raise MagicFarkasGuardError(f"Pauli label {label!r} must have length {n_qubits}")
    x = 0
    z = 0
    for pos, ch in enumerate(label):
        q = n_qubits - 1 - pos
        if ch == "I":
            continue
        elif ch == "X":
            x |= 1 << q
        elif ch == "Y":
            x |= 1 << q
            z |= 1 << q
        elif ch == "Z":
            z |= 1 << q
        else:
            raise MagicFarkasGuardError(f"invalid Pauli character {ch!r} in {label!r}")
    return (x << n_qubits) | z


def parse_signed_pauli_generator(gen: str, n_qubits: int) -> tuple[int, int]:
    """Parse a signed stabilizer generator like '+ZZI' or '-XYX' -> (sign, 2n-bit bits)."""
    if not isinstance(gen, str) or len(gen) != n_qubits + 1 or gen[0] not in ("+", "-"):
        raise MagicFarkasGuardError(
            f"signed Pauli generator {gen!r} must start with '+' or '-' followed by {n_qubits} Pauli chars"
        )
    sign = 1 if gen[0] == "+" else -1
    bits = pauli_label_to_bits(gen[1:], n_qubits)
    if bits == 0:
        raise MagicFarkasGuardError(f"stabilizer generator {gen!r} cannot be the identity operator")
    return sign, bits


def _gf2_rank(vectors: Sequence[int]) -> int:
    basis: list[int] = []
    for v in vectors:
        cur = v
        for b in basis:
            if cur == 0:
                break
            cur = min(cur, cur ^ b)
        if cur != 0:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


def expand_stabilizer_generators(
    gens: Sequence[str],
    n_qubits: int,
) -> tuple[tuple[int, int], ...]:
    """Validate n signed Pauli generators fail-closed and expand to all 2^n `(full_pauli_idx, sign)` pairs."""
    n = _require_exact_int(n_qubits, "n_qubits")
    if not isinstance(gens, (list, tuple)) or len(gens) != n:
        raise MagicFarkasGuardError(
            f"stabilizer state must have exactly {n} generators "
            f"(got {len(gens) if isinstance(gens, (list, tuple)) else type(gens).__name__})"
        )
    parsed = [parse_signed_pauli_generator(g, n) for g in gens]
    signs = [p[0] for p in parsed]
    bits_list = [p[1] for p in parsed]

    for i in range(n):
        for j in range(i + 1, n):
            if pauli_symp_inner(bits_list[i], bits_list[j], n) != 0:
                raise MagicFarkasGuardError(
                    f"stabilizer generators {gens[i]!r} and {gens[j]!r} do not commute"
                )

    if _gf2_rank(bits_list) != n:
        raise MagicFarkasGuardError(
            f"stabilizer generators {list(gens)!r} are not F_2-linearly independent (rank < {n})"
        )

    size = 1 << n
    elem_bits = [0] * size
    elem_sign = [1] * size
    for mask in range(1, size):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        prev = mask ^ lsb
        ph = pauli_mul_phase(elem_bits[prev], bits_list[i], n)
        elem_bits[mask] = elem_bits[prev] ^ bits_list[i]
        elem_sign[mask] = elem_sign[prev] * signs[i] * (1 if ph == 0 else -1)

    return tuple((bits_to_full_pauli_index(elem_bits[m], n), elem_sign[m]) for m in range(size))


def _iter_rref_binary_matrices(
    k: int, n: int
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    """Yield `(pivots, free_cols, rows)` for every k x n binary matrix in RREF (exact q-binomial count)."""
    if k == 0:
        yield (), tuple(range(n)), ()
        return
    for pivots in itertools.combinations(range(n), k):
        piv_set = set(pivots)
        free_cols = tuple(c for c in range(n) if c not in piv_set)
        row_free_lists = [tuple(j for j in free_cols if j > pivots[a]) for a in range(k)]
        row_choices = []
        for a in range(k):
            base = 1 << pivots[a]
            fcols = row_free_lists[a]
            opts = []
            for bits in range(1 << len(fcols)):
                r = base
                for idx_f, col in enumerate(fcols):
                    if (bits >> idx_f) & 1:
                        r |= 1 << col
                opts.append(r)
            row_choices.append(opts)
        for rows in itertools.product(*row_choices):
            yield pivots, free_cols, rows


def iter_lagrangian_subspaces(n_qubits: int) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Yield `(pauli_indices, canonical_signs)` of length 2^n for every maximal isotropic subspace of F_2^{2n}.

    Uses the canonical Dehaene-De Moor RREF `(U, S)` bijection:
      sum_{k=0}^n binom(n, k)_2 * 2^{k(k+1)/2} = prod_{j=1}^n (2^j + 1)
    distinct Lagrangian subspaces (`n=1: 3`, `n=2: 15`, `n=3: 135`, `n=4: 2,295`, `n=5: 75,735`).
    """
    n = _require_exact_int(n_qubits, "n_qubits")
    if not (1 <= n <= 5):
        raise MagicFarkasGuardError(f"supported n_qubits in 1..5; got {n}")
    size = 1 << n
    mask_n = size - 1
    bits_to_idx = [bits_to_full_pauli_index(b, n) for b in range(1 << (2 * n))]
    lsb_idx = [(m & -m).bit_length() - 1 if m else 0 for m in range(size)]

    for k in range(n + 1):
        num_sym_bits = k * (k + 1) // 2
        pair_pos: list[tuple[int, int]] = []
        for a in range(k):
            for b in range(a, k):
                pair_pos.append((a, b))
        for pivots, free_cols, x_rows in _iter_rref_binary_matrices(k, n):
            z_perp: list[int] = []
            for j in free_cols:
                zp = 1 << j
                for a in range(k):
                    if (x_rows[a] >> j) & 1:
                        zp |= 1 << pivots[a]
                z_perp.append(zp)
            for s_bits in range(1 << num_sym_bits):
                z_rows = [0] * k
                for bit_i, (a, b) in enumerate(pair_pos):
                    if (s_bits >> bit_i) & 1:
                        z_rows[a] |= 1 << pivots[b]
                        if a != b:
                            z_rows[b] |= 1 << pivots[a]
                gens = [(x_rows[a] << n) | z_rows[a] for a in range(k)] + z_perp
                elem_bits = [0] * size
                elem_sign = [1] * size
                for m in range(1, size):
                    i = lsb_idx[m]
                    prev = m ^ (1 << i)
                    a_b = elem_bits[prev]
                    b_b = gens[i]
                    ax, az = a_b >> n, a_b & mask_n
                    bx, bz = b_b >> n, b_b & mask_n
                    nax, naz = mask_n ^ ax, mask_n ^ az
                    nbx, nbz = mask_n ^ bx, mask_n ^ bz
                    plus1 = (ax & naz & bx & bz) | (ax & az & nbx & bz) | (nax & az & bx & nbz)
                    minus1 = (ax & az & bx & nbz) | (nax & az & bx & bz) | (ax & naz & nbx & bz)
                    ph = (plus1.bit_count() - minus1.bit_count()) & 3
                    elem_bits[m] = a_b ^ b_b
                    elem_sign[m] = elem_sign[prev] if ph == 0 else -elem_sign[prev]
                yield tuple(bits_to_idx[eb] for eb in elem_bits), tuple(elem_sign)


def _exact_int_wht_max_abs(u: list[int], n_qubits: int) -> tuple[int, int, int]:
    """In-place exact integer Walsh-Hadamard transform returning `(max_abs, argmax_mask, signed_val)`."""
    size = 1 << n_qubits
    step = 1
    while step < size:
        stride = step << 1
        for base in range(0, size, stride):
            end = base + step
            for offset in range(base, end):
                a = u[offset]
                b = u[offset + step]
                u[offset] = a + b
                u[offset + step] = a - b
        step = stride
    best_abs = -1
    best_mask = 0
    best_val = 0
    for mask, val in enumerate(u):
        av = val if val >= 0 else -val
        if av > best_abs:
            best_abs = av
            best_mask = mask
            best_val = val
    return best_abs, best_mask, best_val


def exact_dual_max_over_stabilizers_batch(
    y_num_list: Sequence[Sequence[int]],
    n_qubits: int,
) -> list[dict[str, Any]]:
    """Compute exact `max_{s in stab(n)} |sum_{g in S(s)} sgn(g) * y_num[P_g]|` for a batch of duals in one pass."""
    n = _require_exact_int(n_qubits, "n_qubits")
    if not (1 <= n <= 5):
        raise MagicFarkasGuardError(f"n_qubits must be in 1..5 (got {n})")
    dim = 1 << (2 * n)
    if not y_num_list:
        return []
    y_vecs: list[list[int]] = []
    for b_idx, y_num in enumerate(y_num_list):
        if not isinstance(y_num, (list, tuple)) or len(y_num) != dim:
            raise MagicFarkasGuardError(f"dual y_num[{b_idx}] must have length 4^{n} = {dim}")
        y_vecs.append([_require_exact_int(v, f"y_num[{b_idx}][{k}]") for k, v in enumerate(y_num)])

    count = len(y_vecs)
    max_abs = [-1] * count
    best_sub = [-1] * count
    best_mask = [0] * count
    best_signed = [0] * count
    subspaces = 0

    for sub_idx, (p_indices, c_signs) in enumerate(iter_lagrangian_subspaces(n)):
        for b_idx, y_vec in enumerate(y_vecs):
            u = [y_vec[p] if s == 1 else -y_vec[p] for p, s in zip(p_indices, c_signs)]
            sub_abs, sub_mask, sub_val = _exact_int_wht_max_abs(u, n)
            if sub_abs > max_abs[b_idx]:
                max_abs[b_idx] = sub_abs
                best_sub[b_idx] = sub_idx
                best_mask[b_idx] = sub_mask
                best_signed[b_idx] = sub_val
        subspaces += 1

    exp_sub = expected_lagrangian_count(n)
    states = subspaces * (1 << n)
    exp_states = expected_stabilizer_count(n)
    if subspaces != exp_sub or states != exp_states:
        raise MagicFarkasGuardError(
            f"stabilizer enumeration count mismatch: got {subspaces}/{states}, expected {exp_sub}/{exp_states}"
        )

    return [
        {
            "max_abs_dot": max_abs[i],
            "best_subspace_index": best_sub[i],
            "best_sign_mask": best_mask[i],
            "best_signed_dot": best_signed[i],
            "subspaces_checked": subspaces,
            "states_checked": states,
        }
        for i in range(count)
    ]


def exact_dual_max_over_stabilizers(
    y_num: Sequence[int],
    n_qubits: int,
) -> dict[str, Any]:
    """Compute exact `max_{s in stab(n)} |sum_{g in S(s)} sgn(g) * y_num[P_g]|` over ALL |stab(n)| states."""
    return exact_dual_max_over_stabilizers_batch([y_num], n_qubits)[0]


def verify_exact_rom_certificate(
    cert: Mapping[str, Any],
    *,
    expected_target: Sequence[QuadRat] | None = None,
    max_gap: Fraction | None = None,
    check_literature_ref: bool = True,
    precomputed_dual_scan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed exact primal + exhaustive dual Robustness-of-Magic certificate verifier (`n in 1..5`).

    Verifies strictly in exact `int` / `Fraction` / `QuadRat` arithmetic (zero float trust):
      1. Zero-PII, schema (`physproof-magic-exact-cert/v1`), `kernel_authority == 0`, valid `n_qubits` & field;
      2. Exact target Pauli vector `b` has `b_0 == 1`, satisfies purity `sum_k b_k^2 <= 2^n`,
         and matches `expected_target` identically when supplied;
      3. Primal upper bound `RoM(rho) <= U`: every support stabilizer state has `n` pairwise commuting,
         F_2-linearly-independent non-identity Pauli generators, `sum_j w_j == 1`, and exact
         `4^n`-dimensional Pauli reconstruction `sum_j w_j Tr(P_k s_j) == b_k` for every `k`;
      4. Dual lower bound `RoM(rho) >= L`: pure rational witness `W = (1/D_y) sum_k Y_k P_k` satisfies
         `|Tr(W s)| <= 1` exhaustively across ALL `|stab(n)|` pure stabilizer states (`1,080` / `36,720` / `2,423,520`);
      5. Strong duality / interval consistency (`L <= U`, `gap = U - L`, honest `exact_strong_duality` claim,
         optional `max_gap` ceiling, and optional `literature_ref` interval agreement).
    """
    assert_zero_pii(json.dumps(cert, sort_keys=True))
    if cert.get("schema") != SCHEMA_MAGIC_EXACT_CERT:
        raise MagicFarkasGuardError(
            f"unexpected exact cert schema: {cert.get('schema')!r} != {SCHEMA_MAGIC_EXACT_CERT!r}"
        )
    if cert.get("kernel_authority") != KERNEL_AUTHORITY:
        raise MagicFarkasGuardError("kernel_authority must remain strictly 0")
    n_qubits = _require_exact_int(cert.get("n_qubits"), "n_qubits")
    if not (1 <= n_qubits <= 5):
        raise MagicFarkasGuardError(f"n_qubits must be in 1..5 (got {n_qubits})")
    field = cert.get("field")
    if not isinstance(field, str) or field not in EXACT_FIELD_RADICANDS:
        raise MagicFarkasGuardError(f"unsupported exact field: {field!r}")
    d_rad = EXACT_FIELD_RADICANDS[field]
    dim = 1 << (2 * n_qubits)

    raw_target = cert.get("target_pauli")
    if not isinstance(raw_target, (list, tuple)) or len(raw_target) != dim:
        raise MagicFarkasGuardError(f"target_pauli must have length 4^{n_qubits} = {dim}")
    target = [QuadRat.from_json(raw_target[k], field, f"target_pauli[{k}]") for k in range(dim)]

    one = QuadRat.from_int(1, d_rad)
    zero = QuadRat.from_int(0, d_rad)
    if target[0] != one:
        raise MagicFarkasGuardError(f"target_pauli[0] (Tr(rho)) must equal 1 (got {target[0].pretty()})")

    purity_sum = zero
    for bk in target:
        purity_sum = purity_sum + (bk * bk)
    max_purity = QuadRat.from_int(1 << n_qubits, d_rad)
    if purity_sum > max_purity:
        raise MagicFarkasGuardError(
            f"target_pauli violates quantum purity bound sum(b_k^2) <= 2^{n_qubits}: {purity_sum.pretty()}"
        )

    if expected_target is not None:
        if len(expected_target) != dim:
            raise MagicFarkasGuardError(f"expected_target length {len(expected_target)} != {dim}")
        for k in range(dim):
            if target[k] != expected_target[k]:
                raise MagicFarkasGuardError(
                    f"target_pauli[{k}] does not match catalog exact state: "
                    f"{target[k].pretty()} != {expected_target[k].pretty()}"
                )

    primal_obj = cert.get("primal")
    if not isinstance(primal_obj, Mapping):
        raise MagicFarkasGuardError("primal section must be a mapping")
    support = primal_obj.get("support")
    if not isinstance(support, (list, tuple)) or not support:
        raise MagicFarkasGuardError("primal.support must be a non-empty list of stabilizer states")

    recon = [zero] * dim
    weight_sum = zero
    upper = zero
    for idx, entry in enumerate(support):
        if not isinstance(entry, Mapping):
            raise MagicFarkasGuardError(f"primal.support[{idx}] must be a mapping")
        w = QuadRat.from_json(entry.get("weight"), field, f"primal.support[{idx}].weight")
        expanded = expand_stabilizer_generators(entry.get("gens"), n_qubits)
        weight_sum = weight_sum + w
        upper = upper + w.abs()
        for p_idx, sgn in expanded:
            recon[p_idx] = recon[p_idx] + (w if sgn == 1 else -w)

    if weight_sum != one:
        raise MagicFarkasGuardError(
            f"primal affine normalization failed: sum(weights) = {weight_sum.pretty()} != 1"
        )
    for k in range(dim):
        if recon[k] != target[k]:
            raise MagicFarkasGuardError(
                f"primal Pauli reconstruction mismatch at index {k} ({full_pauli_index_to_label(k, n_qubits)}): "
                f"{recon[k].pretty()} != {target[k].pretty()}"
            )

    dual_obj = cert.get("dual")
    if not isinstance(dual_obj, Mapping):
        raise MagicFarkasGuardError("dual section must be a mapping")
    y_den = _require_exact_int(dual_obj.get("y_den"), "dual.y_den")
    if y_den < 1:
        raise MagicFarkasGuardError(f"dual.y_den must be >= 1 (got {y_den})")
    y_num_raw = dual_obj.get("y_num")
    if not isinstance(y_num_raw, (list, tuple)) or len(y_num_raw) != dim:
        raise MagicFarkasGuardError(f"dual.y_num must have length 4^{n_qubits} = {dim}")
    y_vec = [_require_exact_int(v, f"dual.y_num[{k}]") for k, v in enumerate(y_num_raw)]

    if precomputed_dual_scan is not None:
        exp_sub = expected_lagrangian_count(n_qubits)
        exp_states = expected_stabilizer_count(n_qubits)
        if (
            precomputed_dual_scan.get("subspaces_checked") != exp_sub
            or precomputed_dual_scan.get("states_checked") != exp_states
        ):
            raise MagicFarkasGuardError("precomputed_dual_scan counts do not match expected |stab(n)|")
        dual_scan = dict(precomputed_dual_scan)
    else:
        dual_scan = exact_dual_max_over_stabilizers(y_vec, n_qubits)

    if dual_scan["max_abs_dot"] > y_den:
        raise MagicFarkasGuardError(
            f"dual witness infeasible: max |Tr(W s)| = {dual_scan['max_abs_dot']}/{y_den} > 1 "
            f"(subspace={dual_scan['best_subspace_index']}, sign_mask={dual_scan['best_sign_mask']})"
        )

    dual_dot = zero
    for k, yk in enumerate(y_vec):
        if yk != 0:
            dual_dot = dual_dot + target[k].scale_int(yk)
    lower = dual_dot.abs().scale_fraction(Fraction(1, y_den))

    if lower > upper:
        raise MagicFarkasGuardError(
            f"weak duality contradiction: lower {lower.pretty()} > upper {upper.pretty()}"
        )
    gap = upper - lower
    exact_sd = gap.sign() == 0

    claimed = cert.get("claimed_bounds")
    if isinstance(claimed, Mapping):
        if claimed.get("exact_strong_duality") is True and not exact_sd:
            raise MagicFarkasGuardError(
                f"certificate claims exact_strong_duality=True but exact gap = {gap.pretty()} > 0"
            )

    if max_gap is not None:
        max_gap_qr = QuadRat.from_fraction(max_gap, d_rad)
        if gap > max_gap_qr:
            raise MagicFarkasGuardError(
                f"exact duality gap {gap.pretty()} exceeds allowed max_gap {max_gap}"
            )

    lo_l, hi_l = lower.to_rational_bounds()
    lo_u, hi_u = upper.to_rational_bounds()

    lit_ok = True
    lit_ref = cert.get("literature_ref")
    if check_literature_ref and isinstance(lit_ref, Mapping) and lit_ref.get("value") is not None:
        ref_val_raw = lit_ref.get("value")
        ref_tol_raw = lit_ref.get("tol", float(EXACT_LIT_REF_DEFAULT_TOL))
        if isinstance(ref_val_raw, bool) or not isinstance(ref_val_raw, (int, float)):
            raise MagicFarkasGuardError("literature_ref.value must be numeric")
        if isinstance(ref_tol_raw, bool) or not isinstance(ref_tol_raw, (int, float)) or ref_tol_raw < 0:
            raise MagicFarkasGuardError("literature_ref.tol must be a non-negative number")
        ref_frac = Fraction(str(ref_val_raw))
        tol_frac = Fraction(str(ref_tol_raw))
        if lo_l > ref_frac + tol_frac or hi_u < ref_frac - tol_frac:
            raise MagicFarkasGuardError(
                f"certified interval [{float(lo_l):.8f}, {float(hi_u):.8f}] disagrees with "
                f"literature_ref {ref_val_raw} +/- {ref_tol_raw}"
            )

    return {
        "cert_id": str(cert.get("cert_id") or cert.get("state_id") or ""),
        "state_id": str(cert.get("state_id") or ""),
        "n_qubits": n_qubits,
        "field": field,
        "states_checked": dual_scan["states_checked"],
        "subspaces_checked": dual_scan["subspaces_checked"],
        "primal_support_size": len(support),
        "dual_max_abs_dot": dual_scan["max_abs_dot"],
        "dual_y_den": y_den,
        "lower_bound": lower,
        "upper_bound": upper,
        "gap": gap,
        "exact_strong_duality": exact_sd,
        "lower_rational_bounds": (lo_l, hi_l),
        "upper_rational_bounds": (lo_u, hi_u),
        "lower_float": lower.to_float(),
        "upper_float": upper.to_float(),
        "gap_float": gap.to_float(),
        "literature_parity_ok": lit_ok,
    }


def validate_exact_magic_bundle(
    bundle: Mapping[str, Any],
    *,
    expected_targets: Mapping[str, Sequence[QuadRat]] | None = None,
    max_gap: Fraction | None = None,
    require_exact_strong_duality: bool = False,
    check_literature_ref: bool = True,
) -> dict[str, Any]:
    """Fail-closed verifier for a multi-state `physproof-magic-exact-bundle/v1` certificate archive.

    Batches exhaustive dual scans per qubit count `n` so all 3-, 4-, and 5-qubit dual witnesses are
    exhaustively verified across all `1,080` / `36,720` / `2,423,520` pure stabilizer states in one
    exact integer WHT pass per `n`.
    """
    assert_zero_pii(json.dumps(bundle, sort_keys=True))
    if bundle.get("schema") != SCHEMA_MAGIC_EXACT_BUNDLE:
        raise MagicFarkasGuardError(
            f"unexpected bundle schema: {bundle.get('schema')!r} != {SCHEMA_MAGIC_EXACT_BUNDLE!r}"
        )
    if bundle.get("kernel_authority") != KERNEL_AUTHORITY:
        raise MagicFarkasGuardError("bundle kernel_authority must remain strictly 0")
    certs = bundle.get("certificates")
    if not isinstance(certs, list) or not certs:
        raise MagicFarkasGuardError("bundle must contain a non-empty certificates list")

    by_n: dict[int, list[tuple[int, Sequence[int]]]] = {}
    seen_ids: set[str] = set()
    for idx, cert in enumerate(certs):
        if not isinstance(cert, Mapping):
            raise MagicFarkasGuardError(f"bundle.certificates[{idx}] must be a mapping")
        sid = str(cert.get("state_id") or "")
        if not sid:
            raise MagicFarkasGuardError(f"bundle.certificates[{idx}] missing state_id")
        if sid in seen_ids:
            raise MagicFarkasGuardError(f"duplicate state_id {sid!r} in exact certificate bundle")
        seen_ids.add(sid)
        n_q = _require_exact_int(cert.get("n_qubits"), f"certificates[{idx}].n_qubits")
        if not (1 <= n_q <= 5):
            raise MagicFarkasGuardError(f"{sid}: n_qubits must be in 1..5 (got {n_q})")
        dual_obj = cert.get("dual")
        if not isinstance(dual_obj, Mapping):
            raise MagicFarkasGuardError(f"{sid}: dual section must be a mapping")
        y_raw = dual_obj.get("y_num")
        dim = 1 << (2 * n_q)
        if not isinstance(y_raw, (list, tuple)) or len(y_raw) != dim:
            raise MagicFarkasGuardError(f"{sid}: dual.y_num must have length 4^{n_q} = {dim}")
        by_n.setdefault(n_q, []).append((idx, y_raw))

    precomputed: dict[int, dict[str, Any]] = {}
    for n_q, items in sorted(by_n.items()):
        scans = exact_dual_max_over_stabilizers_batch([y for _, y in items], n_q)
        for (idx, _), scan in zip(items, scans):
            precomputed[idx] = scan

    verified_list: list[dict[str, Any]] = []
    zero_gap_count = 0
    for idx, cert in enumerate(certs):
        sid = str(cert["state_id"])
        exp_t = expected_targets.get(sid) if expected_targets is not None else None
        res = verify_exact_rom_certificate(
            cert,
            expected_target=exp_t,
            max_gap=max_gap,
            check_literature_ref=check_literature_ref,
            precomputed_dual_scan=precomputed[idx],
        )
        if require_exact_strong_duality and not res["exact_strong_duality"]:
            raise MagicFarkasGuardError(
                f"{sid}: required exact_strong_duality=True but gap={res['gap'].pretty()}"
            )
        if res["exact_strong_duality"]:
            zero_gap_count += 1
        verified_list.append(res)

    claimed_total = bundle.get("certified_count")
    if claimed_total is not None:
        ct = _require_exact_int(claimed_total, "certified_count")
        if ct != len(verified_list):
            raise MagicFarkasGuardError(
                f"bundle certified_count={ct} != verified {len(verified_list)}"
            )
    claimed_zg = bundle.get("exact_zero_gap_count")
    if claimed_zg is not None:
        cz = _require_exact_int(claimed_zg, "exact_zero_gap_count")
        if cz != zero_gap_count:
            raise MagicFarkasGuardError(
                f"bundle exact_zero_gap_count={cz} != verified {zero_gap_count}"
            )

    return {
        "verified_count": len(verified_list),
        "exact_zero_gap_count": zero_gap_count,
        "by_qubit_count": {n_q: len(items) for n_q, items in sorted(by_n.items())},
        "verified": verified_list,
    }
