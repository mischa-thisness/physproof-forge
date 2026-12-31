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

import functools
import json
from typing import Any, Callable, Mapping, Sequence

from guards.ndjson_pin import NdjsonClosure, compute_ndjson_kernel_pin, parse_ndjson_lines
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_MAGIC_FARKAS_RECEIPT = "physproof-magic-farkas-cert/v1"
MAX_WASM_VERIFY_MS = 200.0
MIN_TAMPER_MUTANTS = 3
CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256 = (
    "468cf9f774e6becc316d8a172b929c4f8eeb1faa4d4ee7ebc3274e039a81240b"
)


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


def _synthetic_thm_view(
    closure: NdjsonClosure,
    *,
    decl_name: str,
    name_str: str,
    name_segments: tuple[tuple[str, Any], ...],
    name_tokens: bytes,
    type_eid: int,
    level_params: Sequence[Any],
) -> NdjsonClosure:
    """Create a view of `closure` where `decl_name` has type `type_eid` for exact cone hashing."""
    names = dict(closure.names)
    segs = dict(closure.name_segments)
    toks = dict(closure.name_tokens)
    nid = max(names.keys(), default=0) + 1
    names[nid] = name_str
    segs[nid] = name_segments
    toks[nid] = name_tokens
    decls = dict(closure.decls)
    decls[decl_name] = (
        "thm",
        {"name": nid, "levelParams": list(level_params), "type": type_eid, "value": type_eid},
    )
    return NdjsonClosure(
        meta=closure.meta,
        names=names,
        name_segments=segs,
        name_tokens=toks,
        levels=closure.levels,
        exprs=closure.exprs,
        decls=decls,
        inductive_blocks=closure.inductive_blocks,
    )


def validate_split_implication_closures(
    lemma_ndjson_text: str,
    lemma_decl: str,
    main_ndjson_text: str,
    main_decl: str,
    *,
    expected_conclusion_cone_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed modus-ponens check linking two pure-CIC_0 closures (`P` and `P -> Q`).

    Verifies strictly from the two NDJSON closures that:
      1. Both closures pass `ndjson_pin --tier zero_axiom` (0 axioms, 0 quots, 0 opaques, `thm`).
      2. `main_decl` has a non-dependent implication type `P -> Q` (`Q` contains no free `bvar`).
      3. `lemma_decl`'s statement & full transitive definitional type cone SHA-256 equals `P`'s
         statement & full transitive definitional type cone SHA-256 in `main_decl`'s closure.
      4. If `expected_conclusion_cone_sha256` is given, `Q`'s statement & full transitive type
         cone SHA-256 matches it bit-for-bit.
    """
    try:
        lemma_cl = parse_ndjson_lines(lemma_ndjson_text.splitlines())
        main_cl = parse_ndjson_lines(main_ndjson_text.splitlines())
    except Exception as exc:
        raise MagicFarkasGuardError(f"split closure parse failed: {exc}") from exc

    lemma_pin = compute_ndjson_kernel_pin(lemma_cl, lemma_decl, tier="zero_axiom")
    main_pin = compute_ndjson_kernel_pin(main_cl, main_decl, tier="zero_axiom")
    if not lemma_pin.get("policy_ok") or not main_pin.get("policy_ok"):
        raise MagicFarkasGuardError(
            f"split closure zero_axiom policy failed: lemma={lemma_pin.get('policy_violations')} "
            f"main={main_pin.get('policy_violations')}"
        )

    _, lemma_payload = lemma_cl.decls[lemma_decl]
    _, main_payload = main_cl.decls[main_decl]
    main_ty_eid = int(main_payload["type"])
    while "mdata" in main_cl.exprs.get(main_ty_eid, {}):
        main_ty_eid = int(main_cl.exprs[main_ty_eid]["mdata"]["expr"])
    main_ty_rec = main_cl.exprs.get(main_ty_eid, {})
    if "forallE" not in main_ty_rec:
        raise MagicFarkasGuardError(f"{main_decl} type is not an implication P -> Q")
    premise_eid = int(main_ty_rec["forallE"]["type"])
    conclusion_eid = int(main_ty_rec["forallE"]["body"])
    if not _expr_is_closed(main_cl.exprs, conclusion_eid):
        raise MagicFarkasGuardError(f"{main_decl} conclusion depends on its premise binder (not P -> Q)")

    lnid = int(lemma_payload["name"])
    mnid = int(main_payload["name"])
    premise_view = _synthetic_thm_view(
        main_cl,
        decl_name=lemma_decl,
        name_str=lemma_cl.names[lnid],
        name_segments=lemma_cl.name_segments[lnid],
        name_tokens=lemma_cl.name_tokens[lnid],
        type_eid=premise_eid,
        level_params=lemma_payload.get("levelParams") or [],
    )
    conclusion_view = _synthetic_thm_view(
        main_cl,
        decl_name=main_decl,
        name_str=main_cl.names[mnid],
        name_segments=main_cl.name_segments[mnid],
        name_tokens=main_cl.name_tokens[mnid],
        type_eid=conclusion_eid,
        level_params=main_payload.get("levelParams") or [],
    )
    premise_pin = compute_ndjson_kernel_pin(premise_view, lemma_decl, tier="zero_axiom")
    conclusion_pin = compute_ndjson_kernel_pin(conclusion_view, main_decl, tier="zero_axiom")
    if (
        lemma_pin["kernel_statement_sha256"] != premise_pin["kernel_statement_sha256"]
        or lemma_pin["kernel_statement_and_type_cone_sha256"]
        != premise_pin["kernel_statement_and_type_cone_sha256"]
    ):
        raise MagicFarkasGuardError(
            f"split lemma {lemma_decl} does not match premise of {main_decl}: "
            f"lemma={lemma_pin['kernel_statement_and_type_cone_sha256']} != "
            f"premise={premise_pin['kernel_statement_and_type_cone_sha256']}"
        )
    if (
        expected_conclusion_cone_sha256 is not None
        and conclusion_pin["kernel_statement_and_type_cone_sha256"] != expected_conclusion_cone_sha256
    ):
        raise MagicFarkasGuardError(
            f"split conclusion of {main_decl} drifted from pinned cone: "
            f"{conclusion_pin['kernel_statement_and_type_cone_sha256']} != {expected_conclusion_cone_sha256}"
        )
    return {
        "lemma_decl": lemma_decl,
        "main_decl": main_decl,
        "modus_ponens_valid": True,
        "premise_statement_sha256": premise_pin["kernel_statement_sha256"],
        "premise_cone_sha256": premise_pin["kernel_statement_and_type_cone_sha256"],
        "conclusion_statement_sha256": conclusion_pin["kernel_statement_sha256"],
        "conclusion_cone_sha256": conclusion_pin["kernel_statement_and_type_cone_sha256"],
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

    ccz_meta = receipt.get("primal_dual_ccz_3q")
    if isinstance(ccz_meta, Mapping) and "split_linkage" in ccz_meta:
        link = ccz_meta.get("split_linkage")
        if not isinstance(link, Mapping) or link.get("modus_ponens_valid") is not True:
            raise MagicFarkasGuardError("primal_dual_ccz_3q.split_linkage.modus_ponens_valid must be True")
        by_id = {str(c.get("id")): c for c in certs}
        orb_id = str(ccz_meta.get("lower_orbits_cert_id") or "")
        low_id = str(ccz_meta.get("lower_bound_cert_id") or "")
        if orb_id not in by_id or low_id not in by_id:
            raise MagicFarkasGuardError(
                f"primal_dual_ccz_3q split certificates missing from receipt: {orb_id!r}, {low_id!r}"
            )
        if link.get("premise_cone_sha256") != by_id[orb_id].get("kernel_statement_and_type_cone_sha256"):
            raise MagicFarkasGuardError("primal_dual_ccz_3q split premise cone hash mismatch")
        if link.get("conclusion_cone_sha256") != CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256:
            raise MagicFarkasGuardError("primal_dual_ccz_3q split conclusion cone hash mismatch")

    mutants = receipt.get("tamper_mutants")
    if not isinstance(mutants, list) or len(mutants) < MIN_TAMPER_MUTANTS:
        raise MagicFarkasGuardError(
            f"receipt must verify at least {MIN_TAMPER_MUTANTS} rejected tamper mutants"
        )
    for m in mutants:
        mid = str(m.get("id") or "<unnamed>")
        if m.get("rejected") is not True:
            raise MagicFarkasGuardError(f"tamper mutant {mid} was NOT rejected fail-closed")
