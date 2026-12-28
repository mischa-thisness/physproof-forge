#!/usr/bin/env python3
"""Pre-Proving Immune System: `falsify-before-prove` Gate & `ForgeSIM` `P8` Feedback Hook.

Pure Python >= 3.10 standard-library module (`schema: "physproof-falsifier-sim-hook/v1"`,
`KERNEL_AUTHORITY == 0`, zero PII / zero local paths):

  1. Probes speculative mathematical/physics theorem obligations BEFORE spending Lean
     proving budget across all 5 ForgeFalsifier families:
       - `loewner_square`       (Matrix Analysis: Loewner monotonicity of X -> X^2)
       - `i3322_ceiling`        (Quantum Information: d-level projective I_{3322} <= 1/4)
       - `kirkwood_dirac`       (Quantum Information: Kirkwood-Dirac Tr(rho E F) >= 0)
       - `yoshida4_stability`   (Symplectic Dynamics: Yoshida-4 stability over h in [0, 2])
       - `werner_holevo_renyi5` (Quantum Information: dynamically delegates to
         `forge.werner_holevo_cic0` when installed, failing open to prover otherwise)
  2. Fail-closed `assert_falsify_before_prove_gate`: NEVER allows Lean proving budget
     to be suppressed (`should_invoke_prover=False`) unless the probe produced a
     `FALSIFIED_CLASS_A_BEFORE_PROVE` certificate passing the full 5-stage `CIC_0`
     Class-A promotion gate (`assert_class_a_promotion_eligible`: 0 axioms, 0 quots,
     0 opaques, < 1 MiB raw NDJSON, < 500 ms in both `kernel.wasm` & `noetheron.wasm`,
     `noetheron_bdag_flags & 0x3E == 0`, non-empty BLAKE3 `H_sig` + `.mmb` digest).
     Unverified Class-C candidates (`verify_kernels=False`) ALWAYS keep
     `should_invoke_prover=True` and `saved_prover_budget=False`.
  3. `record_falsification_in_sim`: persists Class-A verified pre-proving falsifications
     as `ForgeSIM` `P8` root-cause records via `SimLedger.stage_attempt` and
     `SimLedger.commit_attempt_outcome`, strictly inheriting `SimLedger`'s
     `HeldOutLeakageError`, TCB self-modification `SimFirewallError`, Constitutional
     Model Policy (`ModelPolicyViolationError`), and zero-PII scrubbing.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

from campaigns.conjecture_falsifier import (
    BCCQCALIVWitness,
    BlockProjectorSpec,
    FalsifierError,
    I3322Witness,
    KCBSWitness,
    KirkwoodDiracWitness,
    LoewnerWitness,
    MagicStab2Term,
    MagicSubMultWitness,
    MatrixWord6Witness,
    Yoshida4Witness,
    assert_class_a_promotion_eligible,
    assert_wave2_triple_kernel_receipt,
    compile_bcc_qca_liv_disproof,
    compile_i3322_disproof,
    compile_i3322_tightened_disproof,
    compile_kcbs_disproof,
    compile_kirkwood_dirac_disproof,
    compile_loewner_disproof,
    compile_magic_submult_disproof,
    compile_matrix_word6_disproof,
    compile_yoshida4_disproof,
    snap_bcc_qca_liv_from_gpu,
    snap_i3322_from_gpu,
    snap_i3322_tightened_from_gpu,
    snap_kcbs_from_gpu,
    snap_kirkwood_dirac_from_gpu,
    snap_loewner_from_gpu,
    snap_magic_submult_from_gpu,
    snap_matrix_word6_from_gpu,
    snap_yoshida4_from_gpu,
    validate_bcc_qca_liv_witness,
    validate_i3322_tightened_witness,
    validate_i3322_witness,
    validate_kcbs_witness,
    validate_kirkwood_dirac_witness,
    validate_loewner_witness,
    validate_magic_submult_witness,
    validate_matrix_word6_witness,
    validate_yoshida4_witness,
    verify_falsification_certificate,
)
from forge.cic0.core import CicError
from forge.nanoda_fastpath import NanodaFastPathError
from forge.sim_ledger import (
    HeldOutLeakageError,
    SimLedger,
)
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_FALSIFIER_SIM_HOOK = "physproof-falsifier-sim-hook/v1"
SCHEMA_IMMUNE_SCREEN = "physproof-falsifier-immune-screen/v1"

STATUS_FALSIFIED_CLASS_A = "FALSIFIED_CLASS_A_BEFORE_PROVE"
STATUS_NO_COUNTEREXAMPLE = "NO_COUNTEREXAMPLE_FOUND"
STATUS_CLASS_C_UNVERIFIED = "CLASS_C_CANDIDATE_UNVERIFIED"
STATUS_INVALID_INPUT = "INVALID_CANDIDATE_INPUT"

ALLOWED_INVOKE_PROVER_STATUSES: frozenset[str] = frozenset(
    {STATUS_NO_COUNTEREXAMPLE, STATUS_CLASS_C_UNVERIFIED, STATUS_INVALID_INPUT}
)

WAVE2_FALSIFIER_FAMILIES: frozenset[str] = frozenset(
    {
        "kcbs_contextuality",
        "magic_robustness_submult",
        "matrix_word6_trace",
        "bcc_qca_quadratic_liv",
        "i3322_tightened_ceiling",
    }
)

SUPPORTED_FALSIFIER_FAMILIES: frozenset[str] = frozenset(
    {
        "loewner_square",
        "i3322_ceiling",
        "kirkwood_dirac",
        "yoshida4_stability",
        "werner_holevo_renyi5",
        *WAVE2_FALSIFIER_FAMILIES,
    }
)

_FAMILY_DEFAULT_DOMAIN: dict[str, str] = {
    "loewner_square": "Matrix Analysis",
    "i3322_ceiling": "Quantum Information",
    "kirkwood_dirac": "Quantum Information",
    "yoshida4_stability": "Symplectic Dynamics",
    "werner_holevo_renyi5": "Quantum Information",
    "kcbs_contextuality": "Quantum Nonlocality / Contextuality",
    "magic_robustness_submult": "Quantum Channels / Magic Polytopes",
    "matrix_word6_trace": "Operator / Matrix Inequalities",
    "bcc_qca_quadratic_liv": "Discrete QCA / Lattice LIV",
    "i3322_tightened_ceiling": "Quantum Nonlocality / Contextuality",
}

_LOCAL_HOSTNAME_RE = re.compile(
    r"\b[A-Za-z0-9-]+\.(?:local|lan|home\.arpa|internal)\b",
    re.IGNORECASE,
)


class FalsifierHookError(ValueError):
    """Fail-closed exception for pre-proving falsifier gate or SIM hook violations."""


class CandidateInputError(FalsifierError):
    """`candidate_params` cannot be read as a candidate, so nothing was probed."""


@dataclass(frozen=True)
class SpeculativeObligation:
    """Speculative theorem obligation probed before invoking Lean proving budget."""

    obligation_id: str
    family: str
    candidate_params: dict[str, Any]
    description: str
    touched_components: tuple[str, ...] = ("campaigns/conjecture_falsifier.py",)
    domain: str = ""


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _scrub_hook_payload(payload_text: str, *, context: str) -> None:
    assert_zero_pii(payload_text, context=context)
    if _LOCAL_HOSTNAME_RE.search(payload_text):
        raise ValueError(f"Zero-PII scrub FAILED for {context}: local hostname detected")


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _as_int_triple(val: Any, *, field_name: str) -> tuple[int, int, int]:
    if not isinstance(val, (list, tuple)) or len(val) != 3 or not all(_is_exact_int(x) for x in val):
        raise CandidateInputError(f"Expected 3-integer tuple for {field_name}, got {val!r}")
    return (int(val[0]), int(val[1]), int(val[2]))


def _require_positive(params: Mapping[str, Any], *keys: str) -> None:
    for k in keys:
        if params[k] < 1:
            raise CandidateInputError(f"Parameter {k!r} must be >= 1, got {params[k]!r}")


def _has_non_finite_float(val: Any) -> bool:
    if isinstance(val, float):
        return not math.isfinite(val)
    if isinstance(val, Mapping):
        return any(_has_non_finite_float(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return any(_has_non_finite_float(v) for v in val)
    return False


def _parse_block_spec(raw: Any, *, field_name: str) -> BlockProjectorSpec:
    if isinstance(raw, BlockProjectorSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise CandidateInputError(f"Expected BlockProjectorSpec or mapping for {field_name}")
    mode = str(raw.get("mode", "")).strip()
    corner = raw.get("corner")
    blocks_raw = raw.get("blocks")
    if not _is_exact_int(corner) or not isinstance(blocks_raw, (list, tuple)):
        raise CandidateInputError(f"Invalid BlockProjectorSpec fields in {field_name}")
    blocks = tuple(_as_int_triple(blk, field_name=f"{field_name}.block") for blk in blocks_raw)
    return BlockProjectorSpec(mode=mode, corner=int(corner), blocks=blocks)


def _witness_to_dict(witness: Any) -> dict[str, Any]:
    if is_dataclass(witness) and not isinstance(witness, type):
        return asdict(witness)
    if isinstance(witness, Mapping):
        return dict(witness)
    if hasattr(witness, "__dict__"):
        out: dict[str, Any] = {}
        for k, v in vars(witness).items():
            if not k.startswith("_"):
                out[k] = list(v) if isinstance(v, tuple) else v
        return out
    return {"repr": repr(witness)}


def _resolve_loewner(params: Mapping[str, Any]) -> tuple[LoewnerWitness, dict[str, Any]]:
    exact_keys = ("den", "a00", "a01", "a11", "b00", "b01", "b11", "vx", "vy")
    if all(k in params for k in exact_keys):
        if not all(_is_exact_int(params[k]) for k in exact_keys):
            raise CandidateInputError("Loewner exact witness parameters must all be integers")
        _require_positive(params, "den")
        witness = LoewnerWitness(**{k: int(params[k]) for k in exact_keys})
        return witness, validate_loewner_witness(witness)
    if all(k in params for k in ("A", "B", "v")):
        witness = snap_loewner_from_gpu(dict(params))
        return witness, validate_loewner_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for loewner_square")


def _resolve_i3322(params: Mapping[str, Any]) -> tuple[I3322Witness, dict[str, Any]]:
    exact_keys = ("dim", "psi_den", "psi_diag", "a_den", "a_specs", "b_den", "b_specs")
    if all(k in params for k in exact_keys):
        for k in ("dim", "psi_den", "a_den", "b_den"):
            if not _is_exact_int(params[k]):
                raise CandidateInputError(f"I3322 parameter {k!r} must be an integer")
        _require_positive(params, "dim", "psi_den", "a_den", "b_den")
        psi_raw = params["psi_diag"]
        if not isinstance(psi_raw, (list, tuple)) or not all(_is_exact_int(x) for x in psi_raw):
            raise CandidateInputError("I3322 psi_diag must be a sequence of integers")
        if len(psi_raw) != params["dim"]:
            raise CandidateInputError(f"I3322 psi_diag needs dim={params['dim']} entries, got {len(psi_raw)}")
        a_raw = params["a_specs"]
        b_raw = params["b_specs"]
        if (
            not isinstance(a_raw, (list, tuple))
            or len(a_raw) != 3
            or not isinstance(b_raw, (list, tuple))
            or len(b_raw) != 3
        ):
            raise CandidateInputError("I3322 a_specs and b_specs must each have length 3")
        a_specs = tuple(_parse_block_spec(s, field_name=f"a_specs[{i}]") for i, s in enumerate(a_raw))
        b_specs = tuple(_parse_block_spec(s, field_name=f"b_specs[{i}]") for i, s in enumerate(b_raw))
        witness = I3322Witness(
            dim=int(params["dim"]),
            psi_den=int(params["psi_den"]),
            psi_diag=tuple(int(x) for x in psi_raw),
            a_den=int(params["a_den"]),
            a_specs=(a_specs[0], a_specs[1], a_specs[2]),
            b_den=int(params["b_den"]),
            b_specs=(b_specs[0], b_specs[1], b_specs[2]),
        )
        return witness, validate_i3322_witness(witness)
    if "dim" in params and "c_angles" in params:
        if len(params["c_angles"]) != int(params["dim"]) - 1:
            raise CandidateInputError(
                f"I3322 c_angles needs dim - 1 entries for dim={params['dim']}, got {len(params['c_angles'])}"
            )
        witness = snap_i3322_from_gpu(dict(params))
        return witness, validate_i3322_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for i3322_ceiling")


def _resolve_kirkwood_dirac(params: Mapping[str, Any]) -> tuple[KirkwoodDiracWitness, dict[str, Any]]:
    exact_keys = ("rho_den", "rho", "e_den", "e_mat", "f_den", "f_mat")
    if all(k in params for k in exact_keys):
        for k in ("rho_den", "e_den", "f_den"):
            if not _is_exact_int(params[k]):
                raise CandidateInputError(f"Kirkwood-Dirac denominator {k!r} must be an integer")
        _require_positive(params, "rho_den", "e_den", "f_den")
        witness = KirkwoodDiracWitness(
            rho_den=int(params["rho_den"]),
            rho=_as_int_triple(params["rho"], field_name="rho"),
            e_den=int(params["e_den"]),
            e_mat=_as_int_triple(params["e_mat"], field_name="e_mat"),
            f_den=int(params["f_den"]),
            f_mat=_as_int_triple(params["f_mat"], field_name="f_mat"),
        )
        return witness, validate_kirkwood_dirac_witness(witness)
    if all(k in params for k in ("rho", "E", "F")):
        witness = snap_kirkwood_dirac_from_gpu(dict(params))
        return witness, validate_kirkwood_dirac_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for kirkwood_dirac")


def _resolve_yoshida4(params: Mapping[str, Any]) -> tuple[Yoshida4Witness, dict[str, Any]]:
    if "h_num" in params and "h_den" in params:
        if not (_is_exact_int(params["h_num"]) and _is_exact_int(params["h_den"])):
            raise CandidateInputError("Yoshida-4 h_num and h_den must be integers")
        _require_positive(params, "h_den")
        witness = Yoshida4Witness(h_num=int(params["h_num"]), h_den=int(params["h_den"]))
        return witness, validate_yoshida4_witness(witness)
    if "h_candidate" in params or "h" in params:
        raw_h = params["h_candidate"] if "h_candidate" in params else params["h"]
        witness = snap_yoshida4_from_gpu({"h_candidate": float(raw_h)})
        return witness, validate_yoshida4_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for yoshida4_stability")


def _resolve_kcbs(params: Mapping[str, Any]) -> tuple[KCBSWitness, dict[str, Any]]:
    if all(k in params for k in ("v_den", "v", "us")):
        if not _is_exact_int(params["v_den"]):
            raise CandidateInputError("KCBS v_den must be an integer")
        _require_positive(params, "v_den")
        v = _as_int_triple(params["v"], field_name="v")
        us_raw = params["us"]
        if not isinstance(us_raw, (list, tuple)) or len(us_raw) != 5:
            raise CandidateInputError("KCBS us must contain exactly 5 3D integer vectors")
        us = tuple(_as_int_triple(u, field_name=f"us[{i}]") for i, u in enumerate(us_raw))
        witness = KCBSWitness(v_den=int(params["v_den"]), v=v, us=us)  # type: ignore[arg-type]
        return witness, validate_kcbs_witness(witness)
    if all(k in params for k in ("v", "u0", "u2", "u3")):
        witness = snap_kcbs_from_gpu(dict(params))
        return witness, validate_kcbs_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for kcbs_contextuality")


def _parse_magic_term(raw: Any, *, idx: int) -> MagicStab2Term:
    if isinstance(raw, MagicStab2Term):
        return raw
    if not isinstance(raw, Mapping):
        raise CandidateInputError(f"Magic term[{idx}] must be MagicStab2Term or mapping")
    coeff = raw.get("coeff")
    if not _is_exact_int(coeff):
        raise CandidateInputError(f"Magic term[{idx}].coeff must be an integer")
    p1 = str(raw.get("p1", "")).strip()
    p2 = str(raw.get("p2", "")).strip()
    s1 = raw.get("s1")
    s2 = raw.get("s2")
    if not isinstance(s1, bool) or not isinstance(s2, bool):
        raise CandidateInputError(f"Magic term[{idx}] signs s1, s2 must be booleans")
    return MagicStab2Term(coeff=int(coeff), p1=p1, s1=s1, p2=p2, s2=s2)


def _resolve_magic_submult(params: Mapping[str, Any]) -> tuple[MagicSubMultWitness, dict[str, Any]]:
    if all(k in params for k in ("rho_den", "rho", "coeff_den", "terms")):
        for k in ("rho_den", "coeff_den"):
            if not _is_exact_int(params[k]):
                raise CandidateInputError(f"Magic parameter {k!r} must be an integer")
        _require_positive(params, "rho_den", "coeff_den")
        rho = _as_int_triple(params["rho"], field_name="rho")
        terms_raw = params["terms"]
        if not isinstance(terms_raw, (list, tuple)) or not terms_raw:
            raise CandidateInputError("Magic terms must be a non-empty sequence")
        terms = tuple(_parse_magic_term(t, idx=i) for i, t in enumerate(terms_raw))
        witness = MagicSubMultWitness(
            rho_den=int(params["rho_den"]),
            rho=rho,
            coeff_den=int(params["coeff_den"]),
            terms=terms,
        )
        return witness, validate_magic_submult_witness(witness)
    if all(k in params for k in ("bloch_x", "bloch_z", "weights_24")):
        witness = snap_magic_submult_from_gpu(dict(params))
        return witness, validate_magic_submult_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for magic_robustness_submult")


def _as_int_mat3(val: Any, *, field_name: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise CandidateInputError(f"{field_name} must be a 3x3 integer matrix")
    rows = tuple(_as_int_triple(r, field_name=f"{field_name}[{i}]") for i, r in enumerate(val))
    return (rows[0], rows[1], rows[2])


def _resolve_matrix_word6(params: Mapping[str, Any]) -> tuple[MatrixWord6Witness, dict[str, Any]]:
    if "la" in params and "lb" in params:
        witness = MatrixWord6Witness(
            la=_as_int_mat3(params["la"], field_name="la"),
            lb=_as_int_mat3(params["lb"], field_name="lb"),
        )
        return witness, validate_matrix_word6_witness(witness)
    if "LA" in params and "LB" in params:
        witness = snap_matrix_word6_from_gpu(dict(params))
        return witness, validate_matrix_word6_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for matrix_word6_trace")


def _resolve_bcc_qca_liv(params: Mapping[str, Any]) -> tuple[BCCQCALIVWitness, dict[str, Any]]:
    exact_keys = ("den", "cx", "sx", "cy", "sy", "cz", "sz")
    if all(k in params for k in exact_keys):
        if not all(_is_exact_int(params[k]) for k in exact_keys):
            raise CandidateInputError("BCC QCA exact witness parameters must all be integers")
        _require_positive(params, "den")
        witness = BCCQCALIVWitness(**{k: int(params[k]) for k in exact_keys})
        return witness, validate_bcc_qca_liv_witness(witness)
    if all(k in params for k in ("kx", "ky", "kz")):
        witness = snap_bcc_qca_liv_from_gpu(dict(params))
        return witness, validate_bcc_qca_liv_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for bcc_qca_quadratic_liv")


def _resolve_i3322_tightened(params: Mapping[str, Any]) -> tuple[I3322Witness, dict[str, Any]]:
    exact_keys = ("dim", "psi_den", "psi_diag", "a_den", "a_specs", "b_den", "b_specs")
    if all(k in params for k in exact_keys):
        witness, _ = _resolve_i3322(params)
        return witness, validate_i3322_tightened_witness(witness)
    if "dim" in params and "c_angles" in params:
        if len(params["c_angles"]) != int(params["dim"]) - 1:
            raise CandidateInputError(
                f"I3322 tightened c_angles needs dim - 1 entries for dim={params['dim']}"
            )
        witness = snap_i3322_tightened_from_gpu(dict(params))
        return witness, validate_i3322_tightened_witness(witness)
    raise CandidateInputError("Unsupported candidate_params schema for i3322_tightened_ceiling")


def _resolve_werner_holevo(
    params: Mapping[str, Any],
) -> tuple[Any, dict[str, Any], Callable[[Any], tuple[str, str, dict[str, Any]]] | None, str | None]:
    """Dynamically resolve `forge.werner_holevo_cic0` when available (graceful before/after Track B)."""
    try:
        wh_mod = importlib.import_module("forge.werner_holevo_cic0")
    except ModuleNotFoundError:
        return (
            None,
            {},
            None,
            "forge.werner_holevo_cic0 is not installed in this checkout; deferring fail-open to prover.",
        )

    witness_cls = getattr(wh_mod, "WernerHolevoWitness", None)
    validator = getattr(wh_mod, "validate_werner_holevo_witness", None) or getattr(
        wh_mod, "validate_witness", None
    )
    snapper = getattr(wh_mod, "snap_werner_holevo_from_gpu", None) or getattr(
        wh_mod, "snap_werner_holevo", None
    )
    compiler = getattr(wh_mod, "compile_werner_holevo_disproof", None) or getattr(
        wh_mod, "compile_disproof", None
    )
    if compiler is None:
        return (
            None,
            {},
            None,
            "forge.werner_holevo_cic0 lacks compile_werner_holevo_disproof; deferring fail-open to prover.",
        )

    vec = next((params[k] for k in ("w", "psi", "state_vec", "state") if params.get(k) is not None), None)
    if (
        not isinstance(vec, (list, tuple))
        or len(vec) != 9
        or not all(_is_exact_int(x) or isinstance(x, float) for x in vec)
    ):
        raise CandidateInputError("werner_holevo_renyi5 needs a vector of 9 numbers under 'w'")
    # A float vector still has to be snapped to integers, also under the witness field name 'w'
    needs_snap = snapper is not None and any(isinstance(x, float) for x in vec)
    wh_error = getattr(wh_mod, "WernerHolevoError", FalsifierError)

    witness: Any = None
    if witness_cls is not None and not needs_snap:
        if is_dataclass(witness_cls):
            cls_fields = {f.name for f in fields(witness_cls)}
        else:
            try:
                cls_fields = {
                    name
                    for name in inspect.signature(witness_cls).parameters
                    if name != "self"
                }
            except (TypeError, ValueError):
                cls_fields = set()
        matching_keys = cls_fields.intersection(params.keys())
        if matching_keys:
            kwargs: dict[str, Any] = {}
            for fname in matching_keys:
                val = params[fname]
                kwargs[fname] = tuple(val) if isinstance(val, list) else val
            try:
                witness = witness_cls(**kwargs)
            except TypeError:
                witness = None

    if witness is None and snapper is not None:
        try:
            witness = snapper(dict(params))
        except wh_error as exc:
            raise FalsifierError(str(exc)) from exc

    if witness is None:
        raise CandidateInputError("Unsupported candidate_params schema for werner_holevo_renyi5")

    if validator is not None:
        try:
            meta = validator(witness)
        except wh_error as exc:
            raise FalsifierError(str(exc)) from exc
    else:
        meta = {
            "conjecture_id": "werner_holevo_renyi5_nonmultiplicative",
            "domain": "Quantum Information",
        }
    return witness, meta, compiler, None


def assert_falsify_before_prove_gate(result: Mapping[str, Any]) -> None:
    """Fail-closed pre-proving immune gate: NEVER suppress proving without a Class-A CIC_0 proof.

    Enforces:
      - When `should_invoke_prover is False`:
          * `status` MUST equal `"FALSIFIED_CLASS_A_BEFORE_PROVE"`;
          * `certificate` MUST be a `dict` passing `assert_class_a_promotion_eligible(cert)`
            (0 axioms, 0 quots, 0 opaques, < 1 MiB, < 500 ms in `kernel.wasm` & `noetheron.wasm`,
            `noetheron_bdag_flags & 0x3E == 0`, non-empty BLAKE3 `H_sig` and `.mmb` digest);
          * `saved_prover_budget`, if present, MUST be `True`.
      - When `should_invoke_prover is True`:
          * `status` MUST be in `{"NO_COUNTEREXAMPLE_FOUND", "CLASS_C_CANDIDATE_UNVERIFIED",
            "INVALID_CANDIDATE_INPUT"}`;
          * `saved_prover_budget` MUST be `False`.
    """
    if not isinstance(result, Mapping):
        raise FalsifierHookError(
            f"falsify-before-prove gate expects a mapping result, got {type(result).__name__}"
        )

    should_invoke = result.get("should_invoke_prover")
    if not isinstance(should_invoke, bool):
        raise FalsifierHookError(
            f"falsify-before-prove gate requires boolean should_invoke_prover, got {should_invoke!r}"
        )

    status = result.get("status")
    if should_invoke is False:
        if status != STATUS_FALSIFIED_CLASS_A:
            raise FalsifierHookError(
                "Refusing to suppress Lean prover without Class-A pre-proving falsification "
                f"(status={status!r}, expected {STATUS_FALSIFIED_CLASS_A!r})"
            )
        cert = result.get("certificate")
        if not isinstance(cert, dict):
            raise FalsifierHookError(
                "Refusing to suppress Lean prover without a Class-A kernel certificate dict"
            )
        try:
            assert_class_a_promotion_eligible(cert)
        except FalsifierError as exc:
            raise FalsifierHookError(
                f"Refusing to suppress Lean prover: certificate failed Class-A promotion gate: {exc}"
            ) from exc
        if "saved_prover_budget" in result and result.get("saved_prover_budget") is not True:
            raise FalsifierHookError(
                f"Inconsistent Class-A suppression result: saved_prover_budget={result.get('saved_prover_budget')!r}"
            )
        return

    if status not in ALLOWED_INVOKE_PROVER_STATUSES:
        raise FalsifierHookError(
            f"Invalid status={status!r} when should_invoke_prover=True "
            f"(expected one of {sorted(ALLOWED_INVOKE_PROVER_STATUSES)})"
        )
    if result.get("saved_prover_budget") is not False:
        raise FalsifierHookError(
            f"Inconsistent should_invoke_prover=True result: "
            f"saved_prover_budget={result.get('saved_prover_budget')!r} (expected False)"
        )


def probe_speculative_obligation(
    obligation: SpeculativeObligation,
    *,
    verify_kernels: bool = True,
    out_dir: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Probe a speculative theorem obligation for an exact counterexample before Lean proving.

    Returns a zero-PII `physproof-falsifier-sim-hook/v1` result dict:
      - No violating witness found (or `werner_holevo_cic0` absent):
        `status="NO_COUNTEREXAMPLE_FOUND"`, `should_invoke_prover=True`, `saved_prover_budget=False`.
      - `candidate_params` unreadable (missing or misspelled key, wrong type or length), nothing probed:
        `status="INVALID_CANDIDATE_INPUT"`, `should_invoke_prover=True`, `saved_prover_budget=False`.
      - Exact counterexample found with `verify_kernels=False`:
        `status="CLASS_C_CANDIDATE_UNVERIFIED"`, `should_invoke_prover=True`, `saved_prover_budget=False`
        (unverified Class-C candidates NEVER suppress Lean proving!).
      - Exact counterexample found with `verify_kernels=True` and passing all 5 verification stages:
        `status="FALSIFIED_CLASS_A_BEFORE_PROVE"`, `should_invoke_prover=False`,
        `saved_prover_budget=True`, with `certificate` and `counterexample_digest`.
    """
    if not isinstance(obligation, SpeculativeObligation):
        raise FalsifierHookError(
            f"Expected SpeculativeObligation, got {type(obligation).__name__}"
        )
    obligation_id = str(obligation.obligation_id or "").strip()
    if not obligation_id:
        raise FalsifierHookError("SpeculativeObligation.obligation_id must be a non-empty string")
    family = str(obligation.family or "").strip()
    if family not in SUPPORTED_FALSIFIER_FAMILIES:
        raise FalsifierHookError(
            f"Unsupported falsifier family {family!r}; expected one of {sorted(SUPPORTED_FALSIFIER_FAMILIES)}"
        )
    if not isinstance(obligation.candidate_params, Mapping):
        raise FalsifierHookError("SpeculativeObligation.candidate_params must be a mapping")

    domain = (obligation.domain or _FAMILY_DEFAULT_DOMAIN[family]).strip()
    _scrub_hook_payload(
        json.dumps(
            {
                "obligation_id": obligation_id,
                "family": family,
                "domain": domain,
                "description": obligation.description,
            },
            sort_keys=True,
        ),
        context=f"falsifier_hook_input:{obligation_id}",
    )

    def _no_counterexample(note: str, status: str = STATUS_NO_COUNTEREXAMPLE) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": SCHEMA_FALSIFIER_SIM_HOOK,
            "kernel_authority": KERNEL_AUTHORITY,
            "obligation_id": obligation_id,
            "family": family,
            "domain": domain,
            "status": status,
            "should_invoke_prover": True,
            "saved_prover_budget": False,
            "probe_note": note,
        }
        _scrub_hook_payload(json.dumps(out, sort_keys=True), context=f"falsifier_hook_probe:{obligation_id}")
        return out

    witness: Any
    meta: dict[str, Any]
    compiler: Callable[[Any], tuple[str, str, dict[str, Any]]]

    try:
        if _has_non_finite_float(obligation.candidate_params):
            raise CandidateInputError("candidate_params contain a NaN or infinite number")
        if family == "loewner_square":
            witness, meta = _resolve_loewner(obligation.candidate_params)
            compiler = compile_loewner_disproof
        elif family == "i3322_ceiling":
            witness, meta = _resolve_i3322(obligation.candidate_params)
            compiler = compile_i3322_disproof
        elif family == "kirkwood_dirac":
            witness, meta = _resolve_kirkwood_dirac(obligation.candidate_params)
            compiler = compile_kirkwood_dirac_disproof
        elif family == "yoshida4_stability":
            witness, meta = _resolve_yoshida4(obligation.candidate_params)
            compiler = compile_yoshida4_disproof
        elif family == "kcbs_contextuality":
            witness, meta = _resolve_kcbs(obligation.candidate_params)
            compiler = compile_kcbs_disproof
        elif family == "magic_robustness_submult":
            witness, meta = _resolve_magic_submult(obligation.candidate_params)
            compiler = compile_magic_submult_disproof
        elif family == "matrix_word6_trace":
            witness, meta = _resolve_matrix_word6(obligation.candidate_params)
            compiler = compile_matrix_word6_disproof
        elif family == "bcc_qca_quadratic_liv":
            witness, meta = _resolve_bcc_qca_liv(obligation.candidate_params)
            compiler = compile_bcc_qca_liv_disproof
        elif family == "i3322_tightened_ceiling":
            witness, meta = _resolve_i3322_tightened(obligation.candidate_params)
            compiler = compile_i3322_tightened_disproof
        else:
            wh_witness, wh_meta, wh_compiler, unavailable_note = _resolve_werner_holevo(
                obligation.candidate_params
            )
            if unavailable_note is not None or wh_compiler is None:
                return _no_counterexample(
                    unavailable_note or "werner_holevo_renyi5 compiler unavailable; invoking prover."
                )
            witness = wh_witness
            meta = wh_meta
            compiler = wh_compiler
    except (ValueError, TypeError, LookupError) as exc:
        if isinstance(exc, FalsifierError) and not isinstance(exc, CandidateInputError):
            return _no_counterexample(f"No valid counterexample found for {family}: {exc}")
        return _no_counterexample(f"Unreadable candidate_params for {family}: {exc}", STATUS_INVALID_INPUT)

    witness_dict = _witness_to_dict(witness)
    exact_metrics = {k: v for k, v in meta.items() if k != "mm0_claim"}
    resolved_domain = str(obligation.domain or meta.get("domain") or domain).strip()

    if not verify_kernels:
        digest = _sha256_canonical(
            {
                "obligation_id": obligation_id,
                "family": family,
                "witness": witness_dict,
                "epistemic_class": STATUS_CLASS_C_UNVERIFIED,
            }
        )
        out_unverified: dict[str, Any] = {
            "schema": SCHEMA_FALSIFIER_SIM_HOOK,
            "kernel_authority": KERNEL_AUTHORITY,
            "obligation_id": obligation_id,
            "family": family,
            "domain": resolved_domain,
            "status": STATUS_CLASS_C_UNVERIFIED,
            "should_invoke_prover": True,
            "saved_prover_budget": False,
            "witness": witness_dict,
            "exact_metrics": exact_metrics,
            "counterexample_digest": digest,
            "certificate": None,
            "probe_note": (
                f"Exact {family} witness passed numerical/rational validation with verify_kernels=False; "
                "keeping should_invoke_prover=True because Class-C candidates never suppress Lean proving."
            ),
        }
        _scrub_hook_payload(
            json.dumps(out_unverified, sort_keys=True),
            context=f"falsifier_hook_unverified:{obligation_id}",
        )
        return out_unverified

    try:
        decl_name, ndjson_text, compiled_meta = compiler(witness)
        conjecture_id = str(compiled_meta.get("conjecture_id") or family)
        cert_domain = str(compiled_meta.get("domain") or resolved_domain)
        cert = verify_falsification_certificate(
            conjecture_id=conjecture_id,
            domain=cert_domain,
            decl_name=decl_name,
            ndjson_text=ndjson_text,
            mm0_claim=compiled_meta["mm0_claim"],
            out_dir=out_dir,
            kernel_wasm_path=kernel_wasm_path,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        assert_class_a_promotion_eligible(cert)
    except (FalsifierError, CicError, NanodaFastPathError, KeyError) as exc:
        raise FalsifierHookError(
            f"Kernel verification failed for {obligation_id} ({family}): {exc}"
        ) from exc

    compiled_metrics = {k: v for k, v in compiled_meta.items() if k != "mm0_claim"}
    counterexample_digest = _sha256_canonical(
        {
            "family": family,
            "decl": decl_name,
            "witness": witness_dict,
            "noetheron_h_sig_blake3": cert["noetheron_h_sig_blake3"],
            "mmb_sha256": cert["mmb_sha256"],
            "kernel_statement_and_type_cone_sha256": cert["kernel_statement_and_type_cone_sha256"],
        }
    )
    out_verified: dict[str, Any] = {
        "schema": SCHEMA_FALSIFIER_SIM_HOOK,
        "kernel_authority": KERNEL_AUTHORITY,
        "obligation_id": obligation_id,
        "family": family,
        "domain": resolved_domain,
        "status": STATUS_FALSIFIED_CLASS_A,
        "should_invoke_prover": False,
        "saved_prover_budget": True,
        "decl": decl_name,
        "witness": witness_dict,
        "exact_metrics": compiled_metrics,
        "counterexample_digest": counterexample_digest,
        "certificate": cert,
        "probe_note": (
            f"Exact {family} counterexample verified in 0-axiom CIC_0 "
            f"(decl={decl_name}, raw_bytes={cert['raw_bytes']}, "
            f"nanoda_ms={cert['nanoda_wasm_elapsed_ms']:.2f}, "
            f"noetheron_ms={cert['noetheron_wasm_elapsed_ms']:.2f}, "
            f"H_sig={cert['noetheron_h_sig_blake3'][:16]})."
        ),
    }
    _scrub_hook_payload(
        json.dumps(out_verified, sort_keys=True),
        context=f"falsifier_hook_verified:{obligation_id}",
    )
    return out_verified


def record_falsification_in_sim(
    ledger: SimLedger,
    obligation: SpeculativeObligation,
    probe_result: Mapping[str, Any],
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    attempt_id: str | None = None,
    lean_version: str = "4.37.0",
    round_num: int = 1,
) -> dict[str, Any]:
    """Persist a Class-A pre-proving falsification as a `ForgeSIM` `P8` root-cause entry.

    Fail-closed guarantees:
      1. Enforces `assert_falsify_before_prove_gate(probe_result)` AND requires
         `probe_result["status"] == "FALSIFIED_CLASS_A_BEFORE_PROVE"` (raises
         `FalsifierHookError` on Class-C or unverified inputs).
      2. Enforces Constitutional Model Policy via
         `assert_physproof_model_allowed(policy_model, run_scope="standard")`
         (`ModelPolicyViolationError`).
      3. Strictly inherits `SimLedger`'s `HeldOutLeakageError` (both target-ID and
         prose leakage), TCB self-modification `SimFirewallError` (blocking
         `guards/*`, `TRUST.md`, `Linter.lean`, `RootGates.lean`, `metal/tcb/*`, etc.),
         and zero-PII scrubbing.
    """
    assert_falsify_before_prove_gate(probe_result)
    if probe_result.get("status") != STATUS_FALSIFIED_CLASS_A or probe_result.get("should_invoke_prover") is not False:
        raise FalsifierHookError(
            "Refusing to record non-Class-A falsification in ForgeSIM "
            f"(status={probe_result.get('status')!r}, should_invoke_prover={probe_result.get('should_invoke_prover')!r})"
        )

    if not isinstance(obligation, SpeculativeObligation):
        raise FalsifierHookError(f"Expected SpeculativeObligation, got {type(obligation).__name__}")
    obligation_id = str(obligation.obligation_id or "").strip()
    if not obligation_id:
        raise FalsifierHookError("SpeculativeObligation.obligation_id must be a non-empty string")
    family = str(obligation.family or "").strip()
    if family not in SUPPORTED_FALSIFIER_FAMILIES:
        raise FalsifierHookError(
            f"Unsupported falsifier family {family!r}; expected one of {sorted(SUPPORTED_FALSIFIER_FAMILIES)}"
        )
    desc = str(obligation.description or "").strip()
    if not desc:
        raise FalsifierHookError("SpeculativeObligation.description must be a non-empty string")

    probe_oid = str(probe_result.get("obligation_id") or "").strip()
    if probe_oid and probe_oid != obligation_id:
        raise FalsifierHookError(
            f"Cross-obligation certificate mismatch: obligation_id={obligation_id!r} != probe_result={probe_oid!r}"
        )

    model_spec = assert_physproof_model_allowed(
        policy_model,
        run_scope="standard",
        target_module_count=1,
    )

    clean_ext_attempt_id = str(attempt_id).strip() if attempt_id is not None else ""
    if clean_ext_attempt_id:
        _scrub_hook_payload(clean_ext_attempt_id, context="falsifier_hook_external_attempt_id")

    # Guard against prose-level held-out target leakage before staging
    for ho_id in sorted(ledger._held_out_ids):
        if ho_id and re.search(rf"(?<![A-Za-z0-9_]){re.escape(ho_id)}(?![A-Za-z0-9_])", desc):
            raise HeldOutLeakageError(
                f"Held-out leakage BLOCKED in obligation.description: {ho_id!r} belongs to X_heldout."
            )

    cert = probe_result["certificate"]
    domain = str(obligation.domain or cert.get("domain") or _FAMILY_DEFAULT_DOMAIN[family]).strip()
    decl_name = str(cert.get("decl") or probe_result.get("decl") or f"ForgeFalsifier.{family}.disproved")
    h_sig = str(cert["noetheron_h_sig_blake3"])
    mmb_sha = str(cert["mmb_sha256"])
    nanoda_ms = float(cert["nanoda_wasm_elapsed_ms"])
    noetheron_ms = float(cert["noetheron_wasm_elapsed_ms"])
    raw_bytes = int(cert["raw_bytes"])
    digest = str(probe_result["counterexample_digest"])

    root_cause = (
        f"P8 pre-proving falsification ({family} / {domain}): "
        "speculative obligation refuted by 0-axiom CIC_0 counterexample before Lean proving"
    )
    action_summary = (
        f"Pre-proving falsify-before-prove gate disproved {obligation_id} ({family}): "
        f"{desc} via {decl_name} (saved Lean proving budget)"
    )
    observation_summary = (
        f"P8 FALSIFIED_CLASS_A_BEFORE_PROVE: obligation={obligation_id} decl={decl_name} "
        f"axioms=0 raw_bytes={raw_bytes} nanoda_ms={nanoda_ms:.2f} noetheron_ms={noetheron_ms:.2f} "
        f"h_sig={h_sig[:16]} mmb={mmb_sha[:16]} digest={digest[:16]} saved_prover_budget=True"
    )
    notes_parts = [
        "p8_falsified=true",
        f"family={family}",
        f"decl={decl_name}",
        f"h_sig={h_sig}",
        f"mmb_sha256={mmb_sha}",
        f"counterexample_digest={digest}",
    ]
    if clean_ext_attempt_id:
        notes_parts.append(f"external_attempt_id={clean_ext_attempt_id}")

    staged = ledger.stage_attempt(
        root_cause=root_cause,
        action_summary=action_summary,
        predicted_targets=[obligation_id],
        touched_components=obligation.touched_components,
        table4_category="reused_directly",
        provenance={
            "policy_model": model_spec.canonical_id,
            "lean_version": str(lean_version).strip() or "4.37.0",
            "tier": "zero_axiom",
            "track_id": "CI4_falsify_before_prove",
            "round": max(1, int(round_num)),
        },
        stratum="zero_axiom",
        baseline_passed_targets=[],
    )
    # P8 persistence: falsified obligation is NOT proved (fixed=[]), retained permanently in SIM
    # so subsequent prover rounds never re-spend Lean budget on a Class-A refuted conjecture.
    total_evolve = max(1, len(ledger._evolve_ids))
    committed = ledger.commit_attempt_outcome(
        attempt_id=staged.attempt_id,
        passed_targets=[],
        total=total_evolve,
        observation_summary=observation_summary,
        cu_consumed=0.0,
        reverted_or_replaced=True,
        extra_notes=";".join(notes_parts),
    )
    ledger.merge_duplicate_root_causes()

    sim_entry: dict[str, Any] = {
        "schema": SCHEMA_FALSIFIER_SIM_HOOK,
        "kernel_authority": KERNEL_AUTHORITY,
        "obligation_id": obligation_id,
        "family": family,
        "domain": domain,
        "status": STATUS_FALSIFIED_CLASS_A,
        "p8_persisted": True,
        "saved_prover_budget": True,
        "problem_id": staged.problem_id,
        "attempt_id": committed["attempt_id"],
        "policy_model": model_spec.canonical_id,
        "decl": decl_name,
        "counterexample_digest": digest,
        "noetheron_h_sig_blake3": h_sig,
        "mmb_sha256": mmb_sha,
        "ledger_sha256": ledger.ledger_sha256(),
        "sim_record": committed,
    }
    if clean_ext_attempt_id:
        sim_entry["external_attempt_id"] = clean_ext_attempt_id

    _scrub_hook_payload(
        json.dumps(sim_entry, sort_keys=True),
        context=f"falsifier_hook_sim_entry:{obligation_id}",
    )
    return sim_entry


def falsify_before_prove(
    obligation: SpeculativeObligation,
    *,
    sim_ledger: SimLedger | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    verify_kernels: bool = True,
    out_dir: Path | None = None,
    attempt_id: str | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """End-to-end pre-proving immune gate: probe -> fail-closed gate -> optional P8 SIM commit."""
    probe_result = probe_speculative_obligation(
        obligation,
        verify_kernels=verify_kernels,
        out_dir=out_dir,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    assert_falsify_before_prove_gate(probe_result)

    if sim_ledger is not None and probe_result["status"] == STATUS_FALSIFIED_CLASS_A:
        sim_entry = record_falsification_in_sim(
            sim_ledger,
            obligation,
            probe_result,
            policy_model=policy_model,
            attempt_id=attempt_id,
        )
        probe_result["sim_recorded"] = True
        probe_result["sim_entry"] = sim_entry
    else:
        probe_result["sim_recorded"] = False

    _scrub_hook_payload(
        json.dumps(probe_result, sort_keys=True),
        context=f"falsify_before_prove:{obligation.obligation_id}",
    )
    return probe_result


def screen_physproof_sublemmas(
    obligations: Sequence[SpeculativeObligation],
    *,
    sim_ledger: SimLedger | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    verify_kernels: bool = True,
    require_wave2_triple_kernel: bool = True,
    out_dir: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Batch Pre-Proving Immune Screen across candidate PhysProof sub-lemmas.

    Every obligation passes through `falsify_before_prove` + `assert_falsify_before_prove_gate`.
    Only obligations with a Class-A verified 0-axiom CIC_0 disproof are removed from `prover_queue`
    and committed as `P8` records in `sim_ledger`; all others remain in `prover_queue` fail-open.
    """
    if not obligations:
        raise FalsifierHookError("screen_physproof_sublemmas requires at least one SpeculativeObligation")
    seen_ids: set[str] = set()
    results: list[dict[str, Any]] = []
    falsified_hits: list[dict[str, Any]] = []
    prover_queue: list[str] = []

    for idx, ob in enumerate(obligations, start=1):
        if not isinstance(ob, SpeculativeObligation):
            raise FalsifierHookError(f"Obligation #{idx} is not a SpeculativeObligation")
        oid = str(ob.obligation_id or "").strip()
        if not oid or oid in seen_ids:
            raise FalsifierHookError(f"Duplicate or empty obligation_id in immune screen: {oid!r}")
        seen_ids.add(oid)
        res = falsify_before_prove(
            ob,
            sim_ledger=sim_ledger,
            policy_model=policy_model,
            verify_kernels=verify_kernels,
            out_dir=out_dir,
            kernel_wasm_path=kernel_wasm_path,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        assert_falsify_before_prove_gate(res)
        if res["status"] == STATUS_FALSIFIED_CLASS_A:
            if require_wave2_triple_kernel and ob.family in WAVE2_FALSIFIER_FAMILIES:
                try:
                    assert_wave2_triple_kernel_receipt(res["certificate"])
                except FalsifierError as exc:
                    raise FalsifierHookError(
                        f"Wave 2 triple-kernel receipt check failed for {oid}: {exc}"
                    ) from exc
            cert = res["certificate"]
            falsified_hits.append(
                {
                    "obligation_id": oid,
                    "family": ob.family,
                    "domain": res["domain"],
                    "decl": res["decl"],
                    "raw_bytes": int(cert["raw_bytes"]),
                    "nanoda_ms": float(cert["nanoda_wasm_elapsed_ms"]),
                    "noetheron_ms": float(cert["noetheron_wasm_elapsed_ms"]),
                    "lean_ms": cert.get("lean_v437_kernel_ms"),
                    "rat_bridge_verified": bool(cert.get("lean_rat_bridge_verified")),
                    "counterexample_digest": res["counterexample_digest"],
                    "sim_recorded": bool(res.get("sim_recorded")),
                }
            )
        else:
            prover_queue.append(oid)
        results.append(res)

    report: dict[str, Any] = {
        "schema": SCHEMA_IMMUNE_SCREEN,
        "kernel_authority": KERNEL_AUTHORITY,
        "total_screened": len(results),
        "falsified_class_a_count": len(falsified_hits),
        "passed_to_prover_count": len(prover_queue),
        "saved_prover_budget_count": sum(1 for r in results if r.get("saved_prover_budget") is True),
        "invalid_input_count": sum(1 for r in results if r.get("status") == STATUS_INVALID_INPUT),
        "falsified_obligations": falsified_hits,
        "prover_queue": prover_queue,
        "results": results,
    }
    _scrub_hook_payload(json.dumps(report, sort_keys=True), context="screen_physproof_sublemmas")
    return report


def _load_params_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise FalsifierHookError("--params-json must decode to a JSON object")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pre-proving immune system: falsify-before-prove gate & ForgeSIM P8 hook."
    )
    ap.add_argument("--obligation-id", required=True, help="Target obligation ID in X_evolve")
    ap.add_argument(
        "--family",
        required=True,
        choices=sorted(SUPPORTED_FALSIFIER_FAMILIES),
        help="Conjecture falsifier family",
    )
    ap.add_argument(
        "--params-json",
        required=True,
        help="Candidate parameters as JSON object string (or @path/to/params.json)",
    )
    ap.add_argument(
        "--description",
        default="",
        help="Human-readable description of the speculative obligation",
    )
    ap.add_argument("--domain", default="", help="Optional physics/math domain label")
    ap.add_argument(
        "--touched-component",
        action="append",
        default=[],
        help="Repeatable Zone-1 touched component path (default: campaigns/conjecture_falsifier.py)",
    )
    ap.add_argument(
        "--sim-ledger",
        default="",
        help="Optional ForgeSIM JSON ledger path to load, update on Class-A falsification, and save",
    )
    ap.add_argument(
        "--policy-model",
        default=DEFAULT_PHYSPROOF_MODEL,
        help="Constitutional model ID for ForgeSIM provenance (default: Gemini Neon (XHigh))",
    )
    ap.add_argument(
        "--no-verify-kernels",
        action="store_true",
        help="Skip CIC_0 kernel verification (returns CLASS_C_CANDIDATE_UNVERIFIED; NEVER suppresses prover)",
    )
    ap.add_argument("--out-dir", default="", help="Optional output directory for compiled closures")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON hook result")
    args = ap.parse_args(argv)

    params = _load_params_json(args.params_json)
    description = (
        args.description.strip()
        or f"Speculative {args.family} obligation {args.obligation_id.strip()}"
    )
    touched = (
        tuple(args.touched_component)
        if args.touched_component
        else ("campaigns/conjecture_falsifier.py",)
    )
    obligation = SpeculativeObligation(
        obligation_id=args.obligation_id.strip(),
        family=args.family,
        candidate_params=params,
        description=description,
        touched_components=touched,
        domain=args.domain.strip(),
    )

    sim_path = Path(args.sim_ledger) if args.sim_ledger else None
    ledger: SimLedger | None = None
    if sim_path is not None:
        ledger = SimLedger.load(sim_path) if sim_path.is_file() else SimLedger()

    out_dir = Path(args.out_dir) if args.out_dir else None
    result = falsify_before_prove(
        obligation,
        sim_ledger=ledger,
        policy_model=args.policy_model,
        verify_kernels=not args.no_verify_kernels,
        out_dir=out_dir,
    )
    if sim_path is not None and ledger is not None and result.get("sim_recorded"):
        ledger.save(sim_path)

    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
