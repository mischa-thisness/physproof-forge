#!/usr/bin/env python3
"""Pure-stdlib Blind Failure-Mode Review & Clean-Room Reproduction Gate for physproof-forge.

Enforces the "route around the claimant" discipline on off-kernel Class C discoveries
before any non-null candidate can be promoted to a PhysProof PR or non-null Verdict Card:
  1. Three independent, blind, single-failure-mode audits (distinct reviewer IDs, none
     equal to the claimant, each blind to claimant prose and peer reviewers):
       - `look_elsewhere_and_prior`  (trial ledger, +/-1-decade prior flip, holdout integrity)
       - `physics_approximation`     (leadinglog vs exact smelli drift, truncation, omitted obs)
       - `contract_vacuity`          (emitted Lean cert non-vacuity & failing mutant controls)
  2. One independent clean-room reproduction from the candidate specification alone
     (`from_spec_only = True`, distinct reproducer ID, bounded log B_10 & mode drift).
  3. Narrative-stripped blind review packet exporter (`build_blind_review_packet`) that
     omits claimant commentary and passes zero-PII scrubbing.

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

MAX_ALLOWED_DRIFT_NATS: float = 1.5
MAX_ALLOWED_MODE_L2_DISTANCE: float = 0.25
# The receipts round log B_10 to five decimals
CLAIMED_LOG_B10_ROUNDING: float = 1e-5

REQUIRED_WAVE2_AUDIT_MODES: tuple[str, ...] = (
    "look_elsewhere_and_prior",
    "physics_approximation",
    "contract_vacuity",
)

ALLOWED_PROMOTION_GATE_STATUSES: tuple[str, ...] = (
    "not_required_null_or_refutation",
    "blocked_awaiting_blind_review_and_clean_room_repro",
    "approved_blind_review_and_clean_room_repro",
    "rejected_failed_audit_or_repro",
)


def classify_non_null_discovery_claim(
    *,
    real_log_b10_trial_adjusted: float,
    mdl_prefers: str,
    prior_sign_flip: bool,
    log_b10_threshold_nats: float = 2.0,
) -> tuple[bool, str]:
    """Return `(claims_non_null_discovery, reason)` for a Wave 2 empirical episode."""
    b10_val = float(real_log_b10_trial_adjusted)
    thresh_val = float(log_b10_threshold_nats)
    if not (math.isfinite(b10_val) and math.isfinite(thresh_val)):
        raise ValueError(
            f"Non-finite log B_10 or threshold forbidden in classify_non_null_discovery_claim: "
            f"b10={real_log_b10_trial_adjusted!r}, threshold={log_b10_threshold_nats!r}"
        )
    prefers_bsm = mdl_prefers != "SM_NULL"
    strong_b10 = b10_val >= thresh_val
    if strong_b10 or prefers_bsm:
        reasons: list[str] = []
        if strong_b10:
            reasons.append(
                f"trial-adjusted log B_10={real_log_b10_trial_adjusted:.5f} >= {log_b10_threshold_nats:.2f} nats"
            )
        if prefers_bsm:
            reasons.append(f"clean-room MDL prefers {mdl_prefers!r}")
        if prior_sign_flip:
            reasons.append("WARNING: +/-1-decade prior sign flip detected")
        return True, "; ".join(reasons)
    return (
        False,
        f"SM null / refutation regime (trial-adjusted log B_10={real_log_b10_trial_adjusted:.5f} < "
        f"{log_b10_threshold_nats:.2f} nats, MDL prefers {mdl_prefers!r}).",
    )


def build_blind_review_packet(
    *,
    theory_id: str,
    claimant_id: str,
    lean_module: str,
    lean_cert_sha256: str,
    spec_payload: dict[str, Any],
    empirical_metrics: dict[str, Any],
    negative_controls: dict[str, Any],
    trial_ledger_summary: dict[str, Any],
    first_unjustified_step: str,
) -> dict[str, Any]:
    """Construct a narrative-free blind review packet for independent failure-mode auditors.

    Deliberately excludes claimant prose, chain-of-thought, or optimization trajectories
    so blind auditors and the clean-room reproducer inspect only formal spec & raw metrics.
    """
    canonical_spec = json.dumps(spec_payload, sort_keys=True, separators=(",", ":"))
    spec_sha256 = hashlib.sha256(canonical_spec.encode("utf-8")).hexdigest()
    return {
        "schema": "physproof-forge-blind-packet/v1",
        "theory_id": theory_id,
        "claimant_id": claimant_id,
        "narrative_stripped": True,
        "lean_class_a_target": {
            "module": lean_module,
            "source_sha256": lean_cert_sha256,
        },
        "candidate_spec": spec_payload,
        "candidate_spec_sha256": spec_sha256,
        "empirical_metrics": empirical_metrics,
        "negative_controls": negative_controls,
        "trial_ledger": trial_ledger_summary,
        "declared_first_unjustified_step": first_unjustified_step,
        "required_blind_audit_modes": list(REQUIRED_WAVE2_AUDIT_MODES),
        "clean_room_reproduction_required": True,
    }


def validate_blind_review_gate(gate: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for a Wave 2 blind review + clean-room reproduction gate."""
    errs: list[str] = []
    if not isinstance(gate, dict):
        return False, ["blind_review_gate must be a JSON object"]

    status = gate.get("gate_status")
    if status not in ALLOWED_PROMOTION_GATE_STATUSES:
        errs.append(f"invalid gate_status: {status!r}")

    claims_non_null = gate.get("claims_non_null_discovery")
    if not isinstance(claims_non_null, bool):
        errs.append("claims_non_null_discovery must be boolean")
        return False, errs

    promotion_allowed = gate.get("promotion_allowed")
    if not isinstance(promotion_allowed, bool):
        errs.append("promotion_allowed must be boolean")
        return False, errs

    if not claims_non_null:
        if promotion_allowed:
            errs.append("promotion_allowed cannot be True when claims_non_null_discovery is False")
        if status != "not_required_null_or_refutation":
            errs.append(
                f"null/refutation episode must use gate_status='not_required_null_or_refutation', got {status!r}"
            )
        return len(errs) == 0, errs

    # Non-null discovery claimed: if blocked or rejected, promotion_allowed MUST be False
    if not promotion_allowed:
        if status not in (
            "blocked_awaiting_blind_review_and_clean_room_repro",
            "rejected_failed_audit_or_repro",
        ):
            errs.append(
                f"unpromoted non-null gate must be blocked or rejected, got {status!r}"
            )
        return len(errs) == 0, errs

    # promotion_allowed == True on a non-null discovery -> enforce full B.6 verification!
    if status != "approved_blind_review_and_clean_room_repro":
        errs.append(
            f"promotion_allowed=True requires gate_status='approved_blind_review_and_clean_room_repro', got {status!r}"
        )

    claimant_id = str(gate.get("claimant_id", "")).strip()
    if not claimant_id:
        errs.append("missing non-empty claimant_id")

    audits = gate.get("blind_audits")
    if not isinstance(audits, list):
        errs.append("blind_audits must be a list when promotion_allowed=True")
        audits = []

    seen_modes: dict[str, dict[str, Any]] = {}
    reviewer_ids: set[str] = set()
    for idx, audit in enumerate(audits):
        if not isinstance(audit, dict):
            errs.append(f"blind_audits[{idx}] must be an object")
            continue
        mode = str(audit.get("failure_mode", "")).strip()
        rev_id = str(audit.get("reviewer_id", "")).strip()
        if not mode:
            errs.append(f"blind_audits[{idx}] missing failure_mode")
            continue
        if mode in seen_modes:
            errs.append(f"duplicate blind audit mode: {mode!r}")
        seen_modes[mode] = audit

        if not rev_id:
            errs.append(f"blind_audits[{mode}] missing reviewer_id")
        elif claimant_id and rev_id == claimant_id:
            errs.append(f"anti-collusion violation: reviewer_id == claimant_id ({rev_id!r}) in {mode!r}")
        elif rev_id in reviewer_ids:
            errs.append(
                f"anti-collusion violation: distinct reviewer_id required per failure mode (reused {rev_id!r})"
            )
        else:
            reviewer_ids.add(rev_id)

        if audit.get("blind_to_claimant_narrative") is not True:
            errs.append(f"blind_audits[{mode}] must set blind_to_claimant_narrative=True")
        if audit.get("blind_to_peer_reviewers") is not True:
            errs.append(f"blind_audits[{mode}] must set blind_to_peer_reviewers=True")
        if audit.get("passed") is not True:
            errs.append(f"blind_audits[{mode}] did not pass")
        if not str(audit.get("finding", "")).strip():
            errs.append(f"blind_audits[{mode}] missing non-empty finding")

    for req_mode in REQUIRED_WAVE2_AUDIT_MODES:
        if req_mode not in seen_modes:
            errs.append(f"missing required blind failure-mode audit: {req_mode!r}")

    # Clean-room reproduction from specification alone
    repro = gate.get("clean_room_reproduction")
    if not isinstance(repro, dict):
        errs.append("missing clean_room_reproduction object for promoted non-null discovery")
    else:
        rep_id = str(repro.get("reproducer_id", "")).strip()
        if not rep_id:
            errs.append("clean_room_reproduction missing reproducer_id")
        elif claimant_id and rep_id == claimant_id:
            errs.append(f"anti-collusion violation: reproducer_id == claimant_id ({rep_id!r})")
        elif rep_id in reviewer_ids:
            errs.append(f"anti-collusion violation: reproducer_id overlaps blind reviewer ({rep_id!r})")
        if repro.get("from_spec_only") is not True:
            errs.append("clean_room_reproduction must set from_spec_only=True")
        # The reproduction has to be of this claim: the same spec and the same claimed evidence
        spec_sha = str(repro.get("spec_sha256", "")).strip()
        if not spec_sha:
            errs.append("clean_room_reproduction missing spec_sha256")
        elif spec_sha != str(gate.get("candidate_spec_sha256") or "").strip():
            errs.append("clean_room_reproduction spec_sha256 is not the gate's candidate_spec_sha256")
        if not str(repro.get("independent_sampler", "")).strip():
            errs.append("clean_room_reproduction missing independent_sampler")
        if repro.get("passed") is not True:
            errs.append("clean_room_reproduction did not pass")
        try:
            c_b10 = float(repro["claimant_log_b10"])
            r_b10 = float(repro["reproduced_log_b10"])
            max_drift = float(repro.get("max_drift_nats", MAX_ALLOWED_DRIFT_NATS))
            if not (math.isfinite(c_b10) and math.isfinite(r_b10) and math.isfinite(max_drift)):
                errs.append("clean_room_reproduction non-finite log_b10 or max_drift_nats")
            elif max_drift <= 0.0 or max_drift > MAX_ALLOWED_DRIFT_NATS:
                errs.append(
                    f"clean_room_reproduction max_drift_nats {max_drift:.4f} exceeds cap {MAX_ALLOWED_DRIFT_NATS:.2f}"
                )
            elif abs(r_b10 - c_b10) > max_drift:
                errs.append(
                    f"clean_room_reproduction log_b10 drift {abs(r_b10 - c_b10):.4f} > {max_drift:.4f} nats"
                )
        except (KeyError, TypeError, ValueError):
            errs.append("clean_room_reproduction missing numeric claimant_log_b10 / reproduced_log_b10")
        try:
            if not math.isclose(
                float(repro["claimant_log_b10"]),
                float(gate["real_log_b10_trial_adjusted"]),
                rel_tol=0.0,
                abs_tol=CLAIMED_LOG_B10_ROUNDING,
            ):
                errs.append("clean_room_reproduction claimant_log_b10 is not the gate's real_log_b10_trial_adjusted")
        except (KeyError, TypeError, ValueError):
            errs.append("missing numeric real_log_b10_trial_adjusted to compare with claimant_log_b10")
        try:
            mode_dist = float(repro["mode_l2_distance"])
            max_mode = float(repro.get("max_mode_l2_distance", MAX_ALLOWED_MODE_L2_DISTANCE))
            if not (math.isfinite(mode_dist) and math.isfinite(max_mode)):
                errs.append("clean_room_reproduction non-finite mode_l2_distance or max_mode_l2_distance")
            elif mode_dist < 0.0:
                errs.append(f"clean_room_reproduction negative mode_l2_distance {mode_dist:.4f}")
            elif max_mode <= 0.0 or max_mode > MAX_ALLOWED_MODE_L2_DISTANCE:
                errs.append(
                    f"clean_room_reproduction max_mode_l2_distance {max_mode:.4f} exceeds cap {MAX_ALLOWED_MODE_L2_DISTANCE:.2f}"
                )
            elif mode_dist > max_mode:
                errs.append(
                    f"clean_room_reproduction mode_l2_distance {mode_dist:.4f} > {max_mode:.4f}"
                )
        except (KeyError, TypeError, ValueError):
            errs.append("clean_room_reproduction missing numeric mode_l2_distance")

    return len(errs) == 0, errs


def evaluate_wave2_promotion_gate(
    *,
    claimant_id: str,
    real_log_b10_trial_adjusted: float,
    mdl_prefers: str,
    prior_sign_flip: bool,
    blind_audits: Sequence[dict[str, Any]] | None = None,
    clean_room_reproduction: dict[str, Any] | None = None,
    log_b10_threshold_nats: float = 2.0,
    candidate_spec_sha256: str = "",
) -> dict[str, Any]:
    """Build and fail-closed evaluate the Wave 2 promotion gate for a receipt.

    `candidate_spec_sha256` is the value of the same name in the blind review packet. A promotion
    needs it, because the clean-room reproduction must be of that spec.
    """
    claims_non_null, claim_reason = classify_non_null_discovery_claim(
        real_log_b10_trial_adjusted=real_log_b10_trial_adjusted,
        mdl_prefers=mdl_prefers,
        prior_sign_flip=prior_sign_flip,
        log_b10_threshold_nats=log_b10_threshold_nats,
    )
    if not claims_non_null:
        return {
            "claims_non_null_discovery": False,
            "claim_classification_reason": claim_reason,
            "claimant_id": claimant_id,
            "real_log_b10_trial_adjusted": real_log_b10_trial_adjusted,
            "candidate_spec_sha256": candidate_spec_sha256,
            "required_audit_modes": list(REQUIRED_WAVE2_AUDIT_MODES),
            "blind_audits": list(blind_audits or []),
            "clean_room_reproduction": clean_room_reproduction,
            "promotion_allowed": False,
            "gate_status": "not_required_null_or_refutation",
            "validation_errors": [],
        }

    audits_list = list(blind_audits or [])
    candidate_approved = {
        "claims_non_null_discovery": True,
        "claim_classification_reason": claim_reason,
        "claimant_id": claimant_id,
        "real_log_b10_trial_adjusted": real_log_b10_trial_adjusted,
        "candidate_spec_sha256": candidate_spec_sha256,
        "required_audit_modes": list(REQUIRED_WAVE2_AUDIT_MODES),
        "blind_audits": audits_list,
        "clean_room_reproduction": clean_room_reproduction,
        "promotion_allowed": True,
        "gate_status": "approved_blind_review_and_clean_room_repro",
    }
    ok, errs = validate_blind_review_gate(candidate_approved)
    if ok:
        candidate_approved["validation_errors"] = []
        return candidate_approved

    any_explicit_fail = any(
        isinstance(a, dict) and a.get("passed") is False for a in audits_list
    ) or (
        isinstance(clean_room_reproduction, dict)
        and clean_room_reproduction.get("passed") is False
    )
    return {
        "claims_non_null_discovery": True,
        "claim_classification_reason": claim_reason,
        "claimant_id": claimant_id,
        "real_log_b10_trial_adjusted": real_log_b10_trial_adjusted,
        "candidate_spec_sha256": candidate_spec_sha256,
        "required_audit_modes": list(REQUIRED_WAVE2_AUDIT_MODES),
        "blind_audits": audits_list,
        "clean_room_reproduction": clean_room_reproduction,
        "promotion_allowed": False,
        "gate_status": (
            "rejected_failed_audit_or_repro"
            if any_explicit_fail
            else "blocked_awaiting_blind_review_and_clean_room_repro"
        ),
        "validation_errors": errs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Wave 2 blind failure-mode review & clean-room reproduction gate."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="Verify blind_review_gate inside a Wave 2 receipt JSON")
    v.add_argument("--receipt", required=True, help="Path to Wave 2 Class-C receipt JSON")
    v.add_argument(
        "--require-promoted",
        action="store_true",
        help="Fail unless non-null promotion is explicitly approved (for non-null BSM PR gates).",
    )
    args = parser.parse_args(argv)

    doc = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    gate = doc.get("blind_review_gate")
    ok, errs = validate_blind_review_gate(gate)
    if ok and args.require_promoted and not gate.get("promotion_allowed"):
        ok = False
        errs.append(f"promotion_allowed is False (gate_status={gate.get('gate_status')!r})")

    print(json.dumps({"ok": ok, "gate_status": (gate or {}).get("gate_status"), "errors": errs}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


# --- Static Lean Audit 3-Mode Blind Review Gate (Gate G2 / CNL-20261221-1D2A) ---
# Kept strictly additive alongside frozen REQUIRED_WAVE2_AUDIT_MODES above.

REQUIRED_STATIC_AUDIT_MODES: tuple[str, ...] = (
    "vacuity_hunter",
    "warrant_fidelity_auditor",
    "axiom_and_def_surface_auditor",
)

STATIC_AUDIT_PASS1_MODEL: str = "gemini-helium-high"
STATIC_AUDIT_PASS2_MODEL: str = "gemini-helium-xhigh"


def validate_static_audit_gate(gate: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for the 3-mode blind static Lean audit + 4th reproducer seat.

    Enforces:
      - All 3 distinct blind failure modes (`vacuity_hunter`, `warrant_fidelity_auditor`,
        `axiom_and_def_surface_auditor`) with distinct reviewer IDs != claimant_id.
      - Narrative stripping (`narrative_stripped == True`) for every mode and
        `include_proof_body == False` strictly for `warrant_fidelity_auditor`.
      - Distinct 4th `reproducer_id` confirmation seat, unless the gate sets
        `require_reproducer_seat` to false.
    """
    errs: list[str] = []
    if not isinstance(gate, dict):
        return False, ["static_audit_gate must be a JSON object"]

    claimant_id = str(gate.get("claimant_id", "")).strip()
    if not claimant_id:
        errs.append("missing non-empty claimant_id")

    audits = gate.get("blind_audits")
    if not isinstance(audits, list):
        return False, errs + ["blind_audits must be a list"]

    seen_modes: dict[str, dict[str, Any]] = {}
    reviewer_ids: set[str] = set()
    for idx, audit in enumerate(audits):
        if not isinstance(audit, dict):
            errs.append(f"blind_audits[{idx}] must be an object")
            continue
        mode = str(audit.get("failure_mode", "")).strip()
        rev_id = str(audit.get("reviewer_id", "")).strip()
        if not mode:
            errs.append(f"blind_audits[{idx}] missing failure_mode")
            continue
        if mode in seen_modes:
            errs.append(f"duplicate static audit mode: {mode!r}")
        seen_modes[mode] = audit

        if not rev_id:
            errs.append(f"blind_audits[{mode}] missing reviewer_id")
        elif rev_id == claimant_id:
            errs.append(f"anti-collusion violation: reviewer_id == claimant_id ({rev_id!r}) in {mode!r}")
        elif rev_id in reviewer_ids:
            errs.append(f"anti-collusion violation: reused reviewer_id ({rev_id!r}) in {mode!r}")
        else:
            reviewer_ids.add(rev_id)

        if audit.get("narrative_stripped") is not True:
            errs.append(f"blind_audits[{mode}] must set narrative_stripped=True")
        if audit.get("blind_to_peer_reviewers") is not True:
            errs.append(f"blind_audits[{mode}] must set blind_to_peer_reviewers=True")
        if mode == "warrant_fidelity_auditor" and audit.get("include_proof_body") is not False:
            errs.append("warrant_fidelity_auditor MUST set include_proof_body=False")

    for req in REQUIRED_STATIC_AUDIT_MODES:
        if req not in seen_modes:
            errs.append(f"missing required static blind audit mode: {req!r}")

    if gate.get("require_reproducer_seat", True):
        repro = gate.get("reproducer_seat")
        if not isinstance(repro, dict):
            errs.append("missing 4th distinct reproducer_seat object")
        else:
            static_rep_id = str(repro.get("reproducer_id", "")).strip()
            if not static_rep_id:
                errs.append("reproducer_seat missing reproducer_id")
            elif static_rep_id == claimant_id:
                errs.append(f"anti-collusion violation: reproducer_id == claimant_id ({static_rep_id!r})")
            elif static_rep_id in reviewer_ids:
                errs.append(f"anti-collusion violation: reproducer_id overlaps blind reviewer ({static_rep_id!r})")
            if repro.get("narrative_stripped") is not True:
                errs.append("reproducer_seat must set narrative_stripped=True")

    return len(errs) == 0, errs
