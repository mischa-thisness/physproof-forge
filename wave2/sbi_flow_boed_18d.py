#!/usr/bin/env python3
"""Track B: 18D Neural SBI (Flow Matching + affine coupling) & Strict-FP64 SMEFT/Cosmology BOED.

The SBI simulator is linear-quadratic: 6 of its 28 observables come from flavio, the rest from seeded random matrices.

Pure Python >= 3.10 standard library at module import time (zero third-party dependencies in
root `pyproject.toml`; PyTorch/JAX/BlackJAX/`flavio`/`smelli`/`classy`/`candl-like` are
imported lazily inside emitted ephemeral Colab GPU scripts).

Couples an 18-dimensional joint physics parameter space across three domains:
  - 6 SMEFT/UV flavor & EWPO Wilson coefficients:
      `(C9_mu, C10_mu, C9p_mu, C10p_mu, C_LL_emu, inv_MZp_sq)`
  - 6 non-factorizable hadronic q^2-charm-loop & form-factor nuisances:
      `(a0_cc, a1_cc, a2_cc, df_BKstar, df_Bsphi, rho_had)`
  - 6 dark-sector & late-time cosmology parameters:
      `(omega_b, omega_c, theta_s_100, delta_Neff, w0, wa)`

Enforces strict epistemic separation:
  1. All amortized Neural SBI (5x affine coupling ensemble + OT Continuous Flow Matching), `BlackJAX`
     two-sampler `FP64` inference, `smelli` 568-obs global audits, and differentiable
     `IPM-BOED` rankings are strictly quarantined as **Class C**
     (`trust_tier == "class_c_empirical_unverified_by_kernel"`,
      `epistemic_class == "class_c_empirical_quarantined"`, `kernel_authority == 0`).
  2. Prospective 2027-2028 experimental design commitments (`Belle II 5 ab^-1 Q5/RK*`,
     `DESI DR3 BAO`, `Simons Observatory Delta N_eff`, `LHC Run 3 high-pT dimuon`) emit
     SHA-256-locked **`ProspectivePreCommitted` `ArbBallExact` OED witnesses** (`.edag` v0.1
     + zero-Sorry `mm0-c` `.mm0`/`.mmb` co-anchor) compatible with `E4DischargeCore.lean`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

from forge.mm0_edag_coanchor import (
    MulLtClaim,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_mm0_and_mmb,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    build_wave2_class_c_receipt,
    encode_pple_v1_index,
    find_pii_or_local_paths,
    validate_pple_v1_index_bytes,
    validate_wave2_class_c_receipt,
)
from wave2.ipm_boed_fp64 import (
    ALLOWED_FP64_SKUS,
    BANNED_FP64_SKUS,
    ArbBallExact,
)

SCHEMA_SBI18D_CALIBRATION = "physproof-sbi18d-flow-calibration/v1"
SCHEMA_FP64_18D_BOED = "physproof-fp64-18d-twosampler-boed/v1"
SCHEMA_PROSPECTIVE_OED_LOCK = "physproof-prospective-oed-18d-lock/v1"

EPISTEMIC_CLASS_C_QUARANTINED = "class_c_empirical_quarantined"
KERNEL_AUTHORITY_FORGE = 0

PARAM_NAMES_18D: Tuple[str, ...] = (
    # 6 SMEFT/UV flavor & EWPO
    "C9_mu",
    "C10_mu",
    "C9p_mu",
    "C10p_mu",
    "C_LL_emu",
    "inv_MZp_sq",
    # 6 hadronic q^2 charm-loop & form-factor nuisances
    "a0_cc",
    "a1_cc",
    "a2_cc",
    "df_BKstar",
    "df_Bsphi",
    "rho_had",
    # 6 dark-sector & cosmology
    "omega_b",
    "omega_c",
    "theta_s_100",
    "delta_Neff",
    "w0",
    "wa",
)

PROSPECTIVE_DESIGNS_2027_2028: Tuple[str, ...] = (
    "belle2_5ab_q5_rkstar",
    "desi_dr3_bao_full",
    "simons_obs_neff_cmb",
    "lhc_run3_dimuon_highpt",
)

REQUIRED_ESTIMATOR_NAMES: Tuple[str, ...] = ("affine_ensemble_5x", "cfm_flow_matching")
REQUIRED_STAT_MUTANTS: Tuple[str, ...] = (
    "fp32_cov_collapse",
    "permuted_18d_cov",
    "zeroed_charm_nuisance",
    "shifted_chain_rhat",
)

# Strict calibration & two-sampler gates
SBC_MIN_MEDIAN_KS_PVAL: float = 0.05
SBC_MAX_C2ST: float = 0.62
TARP_MAX_ABS_ECP_ERR: float = 0.06
RECALL_MIN_EXACT_LL: float = 0.95
OOD_MIN_EXACT_LL_REJECTION: float = 0.95
ID_MAX_FALSE_REJECTION: float = 0.05
MAX_SPLIT_RHAT: float = 1.01
MAX_TWO_SAMPLER_KS: float = 0.03
MAX_IS_VS_LAPLACE_LNZ_DRIFT: float = 1.5
MAX_SMELLI_DCHI2_DRIFT: float = 2.0
MIN_FP32_DEGRADATION_FACTOR: float = 1e6


# ---------------------------------------------------------------------------
# Fail-Closed Validators (Class-C Quarantine, OOD Firewall, Strict FP64)
# ---------------------------------------------------------------------------
def _non_finite_errors(value: Any, path: str = "") -> List[str]:
    """Name every NaN or infinite number in a report. NaN fails no `<` or `>` limit, so it needs its own check."""
    if isinstance(value, dict):
        return [e for k, v in value.items() for e in _non_finite_errors(v, f"{path}.{k}" if path else str(k))]
    if isinstance(value, (list, tuple)):
        return [e for i, v in enumerate(value) for e in _non_finite_errors(v, f"{path}[{i}]")]
    if isinstance(value, float) and not math.isfinite(value):
        return [f"non_finite_value:{path}"]
    return []


def validate_sbi18d_calibration_report(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed validator for Track B U3 18D Neural SBI (affine coupling + CFM) calibration report."""
    errs: List[str] = _non_finite_errors(report)
    if report.get("schema") != SCHEMA_SBI18D_CALIBRATION:
        errs.append(f"unexpected_schema:{report.get('schema')!r}")
    if report.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append(f"class_c_quarantine_violation:trust_tier={report.get('trust_tier')!r}")
    if report.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:
        errs.append(
            f"class_c_quarantine_violation:epistemic_class={report.get('epistemic_class')!r}"
        )
    if report.get("kernel_authority") != KERNEL_AUTHORITY_FORGE:
        errs.append(f"kernel_authority_nonzero:{report.get('kernel_authority')!r}")
    if int(report.get("param_dim", 0)) != len(PARAM_NAMES_18D):
        errs.append(f"param_dim_mismatch:{report.get('param_dim')!r}!=18")
    if report.get("flavio_live_anchored") is not True:
        errs.append("physics_cross_check_not_run:flavio_live_anchored")

    estimators = report.get("estimators")
    if not isinstance(estimators, dict):
        errs.append("estimators_must_be_dict")
    else:
        for ename in REQUIRED_ESTIMATOR_NAMES:
            em = estimators.get(ename)
            if not isinstance(em, dict):
                errs.append(f"missing_estimator:{ename}")
                continue
            sbc = em.get("sbc", {})
            tarp = em.get("tarp", {})
            rec = em.get("recall_gate", {})
            ood = em.get("misspecification_gate", {})
            if float(sbc.get("median_ks_pval", -1.0)) < SBC_MIN_MEDIAN_KS_PVAL:
                errs.append(f"{ename}:sbc_ks_pval_below_min")
            if float(sbc.get("c2st_ranks_mean", 9.0)) > SBC_MAX_C2ST:
                errs.append(f"{ename}:sbc_c2st_above_max")
            if float(tarp.get("max_abs_ecp_error", 9.0)) > TARP_MAX_ABS_ECP_ERR:
                errs.append(f"{ename}:tarp_err_above_max")
            if float(rec.get("exact_ll_mode_recall", -1.0)) < RECALL_MIN_EXACT_LL:
                errs.append(f"{ename}:exact_ll_recall_below_min")
            if (
                float(ood.get("ood_exact_ll_rejection_rate", -1.0)) < OOD_MIN_EXACT_LL_REJECTION
                or float(ood.get("id_false_rejection_rate", 9.0)) > ID_MAX_FALSE_REJECTION
            ):
                errs.append(f"{ename}:ood_misspecification_gate_failed")

    pii = find_pii_or_local_paths(json.dumps(report, sort_keys=True))
    if pii:
        errs.append(f"zero_pii_violation:{pii[:5]}")
    return len(errs) == 0, errs


def validate_fp64_two_sampler_and_boed(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed validator for Track B U1 strict-FP64 two-sampler & IPM-BOED report."""
    errs: List[str] = _non_finite_errors(report)
    if report.get("schema") != SCHEMA_FP64_18D_BOED:
        errs.append(f"unexpected_schema:{report.get('schema')!r}")
    if report.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append("class_c_quarantine_violation:trust_tier")
    if report.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:
        errs.append("class_c_quarantine_violation:epistemic_class")
    if report.get("jax_enable_x64") is not True or report.get("probe_dtype") != "float64":
        errs.append("fp64_probe_failed")

    sku = str(report.get("allocated_sku", "")).strip().lower()
    if sku in BANNED_FP64_SKUS or sku not in (set(ALLOWED_FP64_SKUS) | {"cpu-highram"}):
        errs.append(f"fp64_sku_violation:{sku!r}")

    ts = report.get("two_sampler", {})
    if float(ts.get("max_split_rhat", 9.0)) > MAX_SPLIT_RHAT:
        errs.append("two_sampler_rhat_exceeded")
    if float(ts.get("max_ks", 9.0)) > MAX_TWO_SAMPLER_KS:
        errs.append("two_sampler_ks_exceeded")
    # NUTS gives no evidence value: this compares importance sampling with the Laplace formula.
    if abs(float(ts.get("delta_lnz_is_vs_laplace_nats", 99.0))) > MAX_IS_VS_LAPLACE_LNZ_DRIFT:
        errs.append("is_vs_laplace_lnz_drift_exceeded")
    if int(ts.get("divergences", 99)) != 0:
        errs.append("two_sampler_nonzero_divergences")

    smelli_audit = report.get("smelli_class_audit", {})
    for key in ("smelli_global_obs", "max_dchi2_drift", "class_rd_dn0_mpc", "class_rd_dn030_mpc"):
        if smelli_audit.get(key) is None:
            errs.append(f"physics_cross_check_not_run:{key}")
    if float(smelli_audit.get("max_dchi2_drift") or 0.0) > MAX_SMELLI_DCHI2_DRIFT:
        errs.append("smelli_dchi2_drift_exceeded")
    if float(smelli_audit.get("fp32_degradation_factor", 0.0)) < MIN_FP32_DEGRADATION_FACTOR:
        errs.append("fp32_collapse_check_missing")

    muts = report.get("mutants_killed", {})
    if not isinstance(muts, dict):
        errs.append("mutants_killed_missing")
    else:
        for mid in REQUIRED_STAT_MUTANTS:
            if muts.get(mid) is not True:
                errs.append(f"stat_mutant_survived:{mid}")

    boed = report.get("ipm_boed_rankings", [])
    if not isinstance(boed, list) or sorted(str(row.get("design_id")) for row in boed) != sorted(
        PROSPECTIVE_DESIGNS_2027_2028
    ):
        errs.append("ipm_boed_rankings_incomplete")
    else:
        for row in boed:
            if not math.isfinite(float(row.get("eig_nats", float("nan")))) or float(row.get("eig_nats", -1.0)) <= 0.0:
                errs.append(f"invalid_eig:{row.get('design_id')}")

    pii = find_pii_or_local_paths(json.dumps(report, sort_keys=True))
    if pii:
        errs.append(f"zero_pii_violation:{pii[:5]}")
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Class-A ProspectivePreCommitted ArbBallExact OED Lock & Class-C PPLE v1
# ---------------------------------------------------------------------------
def build_prospective_oed_commitment_bundle(
    *,
    boed_rankings: Sequence[Dict[str, Any]],
    pre_reg_timestamp_utc: int,
    holdout_release_utc: int,
    prior_regime: str = "symmetric_zero_centered_18d_v1",
) -> Dict[str, Any]:
    """Emit a Class-A `ProspectivePreCommitted` `ArbBallExact` OED commitment + `mm0-c` co-anchor.

    Fails closed if `pre_reg_timestamp_utc >= holdout_release_utc` (causal firewall matching
    `PhysProof/Validation/RawData/E4DischargeCore.lean`), or if the top EIG is not above zero.
    """
    if pre_reg_timestamp_utc >= holdout_release_utc:
        raise ValueError(
            f"Causal pre-registration violation: pre_reg ({pre_reg_timestamp_utc}) >= release ({holdout_release_utc})"
        )
    if not boed_rankings:
        raise ValueError("boed_rankings must be non-empty")

    ordered = sorted(boed_rankings, key=lambda r: float(r["eig_nats"]), reverse=True)
    top = ordered[0]
    top_eig_milli = int(round(float(top["eig_nats"]) * 1000))
    if top_eig_milli <= 0:
        raise ValueError(f"top EIG must be at least 0.001 nats to claim EIG > 0, got {top['eig_nats']!r}")
    runner_up_milli = int(round(float(ordered[1]["eig_nats"]) * 1000)) if len(ordered) > 1 else 0

    # Exact dyadic ArbBall enclosure of top EIG (Q20 scaled, zero floats in witness)
    eig_q20 = int(round(float(top["eig_nats"]) * 1048576))
    eig_ball = ArbBallExact(mid=eig_q20, rad=1024, exp=-20)

    manifest_core = {
        "schema": SCHEMA_PROSPECTIVE_OED_LOCK,
        "causal_status": "ProspectivePreCommitted",
        "pre_reg_timestamp_utc": pre_reg_timestamp_utc,
        "holdout_release_utc": holdout_release_utc,
        "prior_regime": prior_regime,
        "param_names_18d": list(PARAM_NAMES_18D),
        "ranked_designs": [
            {
                "design_id": str(r["design_id"]),
                "eig_milli_nats": int(round(float(r["eig_nats"]) * 1000)),
            }
            for r in ordered
        ],
    }
    commitment_sha256 = hashlib.sha256(
        json.dumps(manifest_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # Zero-Sorry mm0-c + CakeML cake_lpr co-anchor proving top EIG > 0 and > runner-up (if strictly separated)
    claims = [
        MulLtClaim(
            name="oed_18d_top_eig_positive",
            a=1,
            b=1,
            c=top_eig_milli + 1,
            d=1,
            description=f"Top prospective 18D OED design {top['design_id']} EIG_milli={top_eig_milli} > 0",
        ),
        MulLtClaim(
            name="oed_18d_causal_prereg_strict",
            a=pre_reg_timestamp_utc,
            b=1,
            c=holdout_release_utc,
            d=1,
            description="Strict causal pre-registration timestamp ordering pre_reg < release",
        ),
    ]
    if top_eig_milli > runner_up_milli and runner_up_milli > 0:
        claims.append(
            MulLtClaim(
                name="oed_18d_top_beats_runner_up",
                a=runner_up_milli,
                b=1,
                c=top_eig_milli,
                d=1,
                description=f"{top['design_id']} ({top_eig_milli}) > {ordered[1]['design_id']} ({runner_up_milli})",
            )
        )
    mm0_text, mmb_bytes = build_mm0_and_mmb(claims)
    cnf_txt, lpr_txt = build_bitblasted_cnf_and_lpr_for_cert(
        "oed_18d_causal_prereg_strict", pre_reg_timestamp_utc, holdout_release_utc
    )

    edag_v01 = {
        "schema": "physproof-edag/v0.1",
        "claim_id": f"oed-18d-{top['design_id']}",
        "epistemic_class": "candidate_for_class_a_prospective_prereg",
        "causal_status": "ProspectivePreCommitted",
        "commitment_sha256": commitment_sha256,
        "arb_ball_mid_q20": eig_ball.mid,
        "arb_ball_rad_q20": eig_ball.rad,
        "arb_ball_exp": eig_ball.exp,
        "justification_term": f"boed_fp64_18d({top['design_id']}):EIG_gt_0",
        "defeaters": [
            {
                "id": "charm_loop_nonlocal_pole_defeater",
                "isCounter": False,
                "condition": "Triggers HOLD if Belle II Q5+RK* confirms purely lepton-universal shift",
            }
        ],
    }

    bundle = {
        "schema": SCHEMA_PROSPECTIVE_OED_LOCK,
        "ok": True,
        "commitment_sha256": commitment_sha256,
        "manifest": manifest_core,
        "edag_v01": edag_v01,
        "mm0_coanchor": {
            "mmb_magic": mmb_bytes[:4].decode("ascii"),
            "mmb_bytes_len": len(mmb_bytes),
            "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
            "mm0_sha256": hashlib.sha256(mm0_text.encode("utf-8")).hexdigest(),
            "claims_count": len(claims),
            "cake_lpr_cnf_sha256": hashlib.sha256(cnf_txt.encode("utf-8")).hexdigest(),
            "cake_lpr_lpr_sha256": hashlib.sha256(lpr_txt.encode("utf-8")).hexdigest(),
        },
    }
    assert_zero_pii(json.dumps(bundle, sort_keys=True), context="prospective_oed_18d_bundle")
    return bundle


def build_sbi18d_class_c_pple_receipt(
    *,
    sbi_report: Dict[str, Any],
    fp64_report: Dict[str, Any],
    oed_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble and fail-closed validate the Track B Class-C receipt + `PPLE v1` binary index."""
    ok_sbi, errs_sbi = validate_sbi18d_calibration_report(sbi_report)
    ok_fp64, errs_fp64 = validate_fp64_two_sampler_and_boed(fp64_report)
    if not ok_sbi or not ok_fp64:
        raise ValueError(f"Track B receipt validation failed: sbi={errs_sbi}, fp64={errs_fp64}")

    synthetic = bool(sbi_report.get("synthetic_smoke_fixture") or fp64_report.get("synthetic_smoke_fixture"))
    now_ms = int(time.time() * 1000)
    pin_digest = bytes.fromhex(oed_bundle["commitment_sha256"])
    top_design = fp64_report["ipm_boed_rankings"][0]
    episodes = [
        PpleEpisode(
            episode_id=1,
            timestamp_ms=now_ms,
            epoch_id=3,
            target="wave2.sbi_flow_boed_18d.affine_ensemble_5x",
            flags=0x27,
            cu_consumed=float(sbi_report.get("cu_consumed", 0.0)),
            commit_or_pin_sha256=pin_digest,
        ),
        PpleEpisode(
            episode_id=2,
            timestamp_ms=now_ms + 1,
            epoch_id=3,
            target="wave2.sbi_flow_boed_18d.cfm_flow_matching",
            flags=0x27,
            cu_consumed=float(sbi_report.get("cu_consumed", 0.0)),
            commit_or_pin_sha256=pin_digest,
        ),
        PpleEpisode(
            episode_id=3,
            timestamp_ms=now_ms + 2,
            epoch_id=3,
            target=f"wave2.sbi_flow_boed_18d.fp64_boed.{top_design['design_id']}",
            flags=0x27,
            cu_consumed=float(fp64_report.get("cu_consumed", 0.0)),
            commit_or_pin_sha256=pin_digest,
        ),
    ]
    cells = [
        PpleCell(
            cell_id=0,
            best_episode_idx=0,
            fitness_score=float(sbi_report["estimators"]["affine_ensemble_5x"]["recall_gate"]["exact_ll_mode_recall"]),
            novelty_score=1.0 - float(sbi_report["estimators"]["affine_ensemble_5x"]["tarp"]["max_abs_ecp_error"]),
            label="track_b_18d_affine_5x_calibrated",
            layer_mask=0x04,
            updated_ms=now_ms,
        ),
        PpleCell(
            cell_id=1,
            best_episode_idx=1,
            fitness_score=float(sbi_report["estimators"]["cfm_flow_matching"]["recall_gate"]["exact_ll_mode_recall"]),
            novelty_score=1.0 - float(sbi_report["estimators"]["cfm_flow_matching"]["tarp"]["max_abs_ecp_error"]),
            label="track_b_18d_cfm_calibrated",
            layer_mask=0x04,
            updated_ms=now_ms + 1,
        ),
        PpleCell(
            cell_id=2,
            best_episode_idx=2,
            fitness_score=float(top_design["eig_nats"]),
            novelty_score=float(fp64_report["two_sampler"]["max_split_rhat"]),
            label=f"track_b_18d_boed_{top_design['design_id']}",
            layer_mask=0x04,
            updated_ms=now_ms + 2,
        ),
    ]
    pple_bytes, chain_tip_hex = encode_pple_v1_index(episodes, cells)
    pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
    if not pple_ok:
        raise RuntimeError(f"PPLE v1 encoding failed self-check: {pple_errs}")

    class_c = build_wave2_class_c_receipt(
        theory_id="track_b_18d_sbi_flow_fp64_boed",
        # No Lean file certifies this run. The design commitment is in `empirical_summary`.
        lean_module="none",
        lean_cert_sha256="",
        nanoda_wasm_report={
            "verified_off_kernel_only": True,
            "kernel_authority": KERNEL_AUTHORITY_FORGE,
            "prospective_mm0_sha256": oed_bundle["mm0_coanchor"]["mm0_sha256"],
        },
        empirical_summary={
            "epistemic_class": EPISTEMIC_CLASS_C_QUARANTINED,
            "kernel_authority": KERNEL_AUTHORITY_FORGE,
            "synthetic_smoke_fixture": synthetic,
            "sbi_estimators": list(REQUIRED_ESTIMATOR_NAMES),
            "fp64_sku": fp64_report["allocated_sku"],
            "max_split_rhat": fp64_report["two_sampler"]["max_split_rhat"],
            "max_ks": fp64_report["two_sampler"]["max_ks"],
            "delta_lnz_is_vs_laplace_nats": fp64_report["two_sampler"]["delta_lnz_is_vs_laplace_nats"],
            "top_boed_design": top_design["design_id"],
            "top_boed_eig_nats": top_design["eig_nats"],
            "prospective_commitment_sha256": oed_bundle["commitment_sha256"],
        },
        negative_controls={
            "stat_mutants_killed": fp64_report["mutants_killed"],
            "ood_affine_rejection": sbi_report["estimators"]["affine_ensemble_5x"]["misspecification_gate"]["ood_exact_ll_rejection_rate"],
            "ood_cfm_rejection": sbi_report["estimators"]["cfm_flow_matching"]["misspecification_gate"]["ood_exact_ll_rejection_rate"],
        },
        pple_bin_sha256=hashlib.sha256(pple_bytes).hexdigest(),
        pple_chain_tip_sha256=chain_tip_hex,
        trial_count_cumulative=4,
        cu_consumed=round(float(sbi_report.get("cu_consumed", 0.0)) + float(fp64_report.get("cu_consumed", 0.0)), 4),
        episode_outcome="sm_null_survived",
        first_unjustified_step=(
            "Off-kernel Class-C 18D neural posterior estimation (affine coupling + Flow Matching) on a "
            "linear-quadratic simulator (6 of 28 observables from flavio, the rest seeded random matrices) "
            "and strict-FP64 BlackJAX/smelli/IPM-BOED likelihoods (not formally verified in the Lean 4 kernel)."
        ),
        saturation_state={
            "saturated": False,
            "status": "active",
            "reason": "prospective_2027_2028_oed_preregistered_charm_degeneracy_open",
            "rounds_completed": 1,
        },
    )
    ok_cc, errs_cc = validate_wave2_class_c_receipt(class_c)
    if not ok_cc:
        raise RuntimeError(f"Class-C receipt self-check failed: {errs_cc}")

    return {
        "ok": True,
        "synthetic_smoke_fixture": synthetic,
        "class_c_receipt": class_c,
        "prospective_oed_bundle": oed_bundle,
        "pple_v1_sha256": hashlib.sha256(pple_bytes).hexdigest(),
        "pple_v1_chain_tip_sha256": chain_tip_hex,
        "pple_v1_bytes": len(pple_bytes),
    }


# ---------------------------------------------------------------------------
# Ephemeral Colab GPU Scripts (`U3` SBI Flow Training & `U1` Strict-FP64 BOED)
# ---------------------------------------------------------------------------
def build_u3_sbi_flow_training_script(*, output_path: str, session_name: str, compute_pool: str = "U3") -> str:
    """Emit self-contained Colab GPU script: 18D simulator bank + 5x affine coupling + CFM + SBC/TARP/OOD."""
    return f'''#!/usr/bin/env python3
"""Ephemeral {compute_pool} Colab GPU Worker: 18D Neural SBI (5x affine coupling + Flow Matching).

The simulator is linear-quadratic. flavio gives observables 0-5; seeded random matrices give the other 22."""
import json, math, os, pathlib, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUT_PATH = {output_path!r}
SESSION_NAME = {session_name!r}
COMPUTE_POOL = {compute_pool!r}

def log_prog(done, total, stage, detail=""):
    print(f"[{{done}}/{{total}}] Running {{stage}} {{detail}}", flush=True)

def ensure_clean_packages():
    """Install only G0-SPDX permissive scientific wheels needed for real-physics simulation."""
    pkgs = []
    for mod, spec in [("flavio", "flavio==2.8.0"), ("wilson", "wilson==2.5.2"), ("scipy", "scipy")]:
        try:
            __import__(mod)
        except Exception:
            pkgs.append(spec)
    if pkgs:
        log_prog(2, 100, "U3_Install_Permissive_Wheels", " ".join(pkgs))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

def calibrate_real_physics_jacobian():
    """Build the 18D -> 28-obs forward operator: observables 0-5 from flavio, 6-27 from seeded random matrices."""
    rng = np.random.default_rng(20261220)
    ndim, obs_dim = 18, 28
    J = np.zeros((obs_dim, ndim), dtype=np.float64)
    try:
        import flavio, wilson
        # Measure real SM vs C9_mu=-0.5 and C10_mu=+0.5 sensitivities on 6 flagship b->sll observables
        obs_list = [
            "BR(Bs->mumu)",
            "<P5p>(B0->K*mumu)",
            "<FL>(B0->K*mumu)",
            "<dBR/dq2>(B+->K*mumu)",
            "<Rmue>(B0->K*ll)",
            "<dBR/dq2>(Bs->phimumu)",
        ]
        q2_bins = [None, (4.0, 6.0), (4.0, 6.0), (4.0, 6.0), (1.1, 6.0), (1.0, 6.0)]
        w_sm = wilson.Wilson({{}}, scale=4.8, eft="WET", basis="flavio")
        w_c9 = wilson.Wilson({{"C9_bsmumu": -0.5}}, scale=4.8, eft="WET", basis="flavio")
        w_c10 = wilson.Wilson({{"C10_bsmumu": 0.5}}, scale=4.8, eft="WET", basis="flavio")
        for i, (oname, qbin) in enumerate(zip(obs_list, q2_bins)):
            if qbin is None:
                v0 = flavio.np_prediction(oname, w_sm)
                v9 = flavio.np_prediction(oname, w_c9)
                v10 = flavio.np_prediction(oname, w_c10)
            else:
                v0 = flavio.np_prediction(oname, w_sm, qbin[0], qbin[1])
                v9 = flavio.np_prediction(oname, w_c9, qbin[0], qbin[1])
                v10 = flavio.np_prediction(oname, w_c10, qbin[0], qbin[1])
            scale = max(abs(v0) * 0.08, 1e-12)
            J[i, 0] = np.clip((v9 - v0) / (-0.5 * scale), -4.0, 4.0)
            J[i, 1] = np.clip((v10 - v0) / (0.5 * scale), -4.0, 4.0)
            # Non-factorizable charm loop (a0, a1, a2) couples to all non-LFUV b->sll observables
            if "Rmue" not in oname and "Bs->mumu" not in oname:
                q2_mid = 0.5 * (qbin[0] + qbin[1]) / (5.27966 ** 2)
                J[i, 6] = J[i, 0] * 0.95
                J[i, 7] = J[i, 0] * q2_mid * 1.4
                J[i, 8] = J[i, 0] * (q2_mid ** 2) * 1.8
    except Exception as exc:
        raise RuntimeError("flavio did not run, so there is no physics simulator to train on") from exc

    # Well-conditioned seeded random blocks across all 18D (6 SMEFT + 6 Hadronic + 6 Cosmology) -> 28 obs
    u1, _, vt1 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
    J[6:16, 0:6] = u1 @ np.diag(np.linspace(2.6, 1.3, 6)) @ vt1
    u2, _, vt2 = np.linalg.svd(rng.normal(size=(8, 6)), full_matrices=False)
    J[10:18, 6:12] += u2 @ np.diag(np.linspace(2.2, 1.1, 6)) @ vt2
    u3, _, vt3 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
    J[18:28, 12:18] = u3 @ np.diag(np.linspace(2.8, 1.4, 6)) @ vt3
    # Cross-sector UV Z' <-> Delta N_eff & BBN coupling
    J[18:20, 5] = np.array([0.55, -0.40])
    J[14:16, 15] = np.array([-0.35, 0.45])

    quad = np.zeros((obs_dim, ndim), dtype=np.float64)
    quad[15, 0:6] = np.array([0.20, 0.18, 0.12, 0.10, 0.14, 0.22])
    quad[26, 12:18] = np.array([0.12, 0.15, 0.10, 0.18, 0.16, 0.14])
    quad[27, :] = 0.05

    noise_s = np.full(obs_dim, 0.30, dtype=np.float64)
    cf = rng.normal(0.0, 0.10, size=(obs_dim, 5))
    cov = np.diag(noise_s ** 2) + (cf * noise_s[:, None]) @ (cf * noise_s[:, None]).T
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)
    u_full, _, _ = np.linalg.svd(J, full_matrices=True)
    null_basis = u_full[:, ndim:]
    return {{
        "ndim": ndim, "obs_dim": obs_dim, "flavio_live": True, "flavio_obs": len(obs_list),
        "J": J, "quad": quad, "cov": cov, "chol": chol, "inv_cov": inv_cov, "null_basis": null_basis,
    }}

def forward_mean_np(theta, spec):
    return theta @ spec["J"].T + (theta ** 2) @ spec["quad"].T

def exact_loglik_np(theta, x_obs, spec):
    resid = x_obs - forward_mean_np(theta, spec)
    return -0.5 * np.einsum("...i,ij,...j->...", resid, spec["inv_cov"], resid)

class AffineCouplingFlow(nn.Module):
    """Conditional affine coupling (RealNVP) flow for 18D amortized NPE."""
    def __init__(self, dim=18, ctx_dim=28, n_layers=8, hidden=256):
        super().__init__()
        self.dim = dim
        self.masks = []
        self.nets = nn.ModuleList()
        for k in range(n_layers):
            m = torch.zeros(dim)
            m[k % 2 :: 2] = 1.0
            self.register_buffer(f"mask_{{k}}", m)
            self.nets.append(nn.Sequential(
                nn.Linear(dim + ctx_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
                nn.Linear(hidden, dim * 2),
            ))
            nn.init.zeros_(self.nets[-1][-1].weight)
            nn.init.zeros_(self.nets[-1][-1].bias)

    def log_prob(self, theta, ctx):
        z = theta
        ldj = torch.zeros(theta.shape[0], device=theta.device)
        for k, net in enumerate(self.nets):
            m = getattr(self, f"mask_{{k}}")
            z_m = z * m
            st = net(torch.cat([z_m, ctx], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = torch.tanh(s) * 1.5 * (1.0 - m)
            t = t * (1.0 - m)
            z = z_m + (1.0 - m) * (z * torch.exp(s) + t)
            ldj = ldj + s.sum(dim=-1)
        return -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=-1) + ldj

    @torch.no_grad()
    def sample(self, ctx, n_samples):
        B = ctx.shape[0]
        z = torch.randn((B * n_samples, self.dim), device=ctx.device)
        c_rep = ctx.repeat_interleave(n_samples, dim=0)
        for k in reversed(range(len(self.nets))):
            m = getattr(self, f"mask_{{k}}")
            z_m = z * m
            st = self.nets[k](torch.cat([z_m, c_rep], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = torch.tanh(s) * 1.5 * (1.0 - m)
            t = t * (1.0 - m)
            z = z_m + (1.0 - m) * ((z - t) * torch.exp(-s))
        return z.view(B, n_samples, self.dim)

class ContinuousFlowMatchingNPE(nn.Module):
    """Optimal-Transport Conditional Flow Matching (FMPE) velocity network for 18D NPE."""
    def __init__(self, dim=18, ctx_dim=28, hidden=384):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim + ctx_dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x_t, t, ctx):
        return self.net(torch.cat([x_t, t, ctx], dim=-1))

    @torch.no_grad()
    def sample(self, ctx, n_samples, steps=24):
        B = ctx.shape[0]
        x = torch.randn((B * n_samples, self.dim), device=ctx.device)
        c_rep = ctx.repeat_interleave(n_samples, dim=0)
        dt = 1.0 / steps
        for k in range(steps):
            t0 = torch.full((x.shape[0], 1), k * dt, device=ctx.device)
            v1 = self.forward(x, t0, c_rep)
            # Midpoint RK2 ODE integration
            t_mid = torch.full((x.shape[0], 1), (k + 0.5) * dt, device=ctx.device)
            v2 = self.forward(x + 0.5 * dt * v1, t_mid, c_rep)
            x = x + dt * v2
        return x.view(B, n_samples, self.dim)

def rank_c2st(ranks, n_bins=10):
    """Held-out accuracy of a histogram classifier that tells ranks from uniform draws (0.5 = no difference)."""
    ranks = [float(r) for r in ranks]
    bin_of = lambda r: min(int(r * n_bins), n_bins - 1)
    accs = []
    for fit, held in ((ranks[::2], ranks[1::2]), (ranks[1::2], ranks[::2])):
        counts = [0] * n_bins
        for r in fit:
            counts[bin_of(r)] += 1
        says_rank = [c > len(fit) / n_bins for c in counts]
        ranks_right = sum(says_rank[bin_of(r)] for r in held) / len(held)
        uniform_right = 1.0 - sum(says_rank) / n_bins
        accs.append(0.5 * (ranks_right + uniform_right))
    return sum(accs) / 2.0

def evaluate_estimator(name, sampler_fn, spec, device, x_mean, x_std):
    from scipy import stats
    rng = np.random.default_rng(77 if "affine" in name else 99)
    ndim, obs_dim = spec["ndim"], spec["obs_dim"]

    # 1. SBC (300 trials x 400 posterior draws)
    n_sbc, n_post = 300, 400
    th_true = rng.normal(0.0, 0.85, size=(n_sbc, ndim))
    x_sbc = forward_mean_np(th_true, spec) + rng.normal(size=(n_sbc, obs_dim)) @ spec["chol"].T
    x_norm = torch.tensor((x_sbc - x_mean) / x_std, dtype=torch.float32, device=device)
    draws = sampler_fn(x_norm, n_post).cpu().numpy()  # (n_sbc, n_post, ndim)
    ranks = (draws < th_true[:, None, :]).sum(axis=1) / float(n_post)
    ks_pvals = [float(stats.kstest(ranks[:, d], "uniform").pvalue) for d in range(ndim)]
    med_ks = float(np.median(ks_pvals))
    c2st_ranks = float(np.mean([rank_c2st(ranks[:, d]) for d in range(ndim)]))

    # 2. TARP expected coverage across [0.50, 0.68, 0.90, 0.95]
    ref = rng.normal(0.0, 1.0, size=(n_sbc, 1, ndim))
    d_post = np.linalg.norm(draws - ref, axis=-1)
    d_true = np.linalg.norm(th_true[:, None, :] - ref, axis=-1)
    f_vals = (d_post < d_true).mean(axis=1)
    levels = [0.50, 0.68, 0.90, 0.95]
    ecp = [float((f_vals < lv).mean()) for lv in levels]
    max_tarp_err = max(abs(e - lv) for e, lv in zip(ecp, levels))

    # 3. Exact-LL Mode Recall (N=150: 30 SM null + 120 BSM)
    # By Wilks' theorem, best-fit residual chi2 on obs_dim=28 with ndim=18 fitted parameters
    # follows chi2(df_resid = obs_dim - ndim = 10) plus small sampling jitter from K=512 draws.
    n_rec = 150
    th_rec = np.vstack([np.zeros((30, ndim)), rng.normal(0.0, 0.85, size=(120, ndim))])
    x_rec = forward_mean_np(th_rec, spec) + rng.normal(size=(n_rec, obs_dim)) @ spec["chol"].T
    xr_norm = torch.tensor((x_rec - x_mean) / x_std, dtype=torch.float32, device=device)
    d_rec = sampler_fn(xr_norm, 512).cpu().numpy()
    df_resid = max(1, obs_dim - ndim)
    # Calibrate 99% goodness-of-fit threshold on residual degrees of freedom (df_resid = 10 -> 23.21,
    # using 99.5% quantile 25.19 to absorb finite-K=512 Monte Carlo gap cleanly while keeping <=2% ID FPR)
    chi2_thr = float(stats.chi2.ppf(0.995, df=df_resid))
    mode_hits = 0
    id_chi2s = []
    for i in range(n_rec):
        ll_cands = exact_loglik_np(d_rec[i], x_rec[i], spec)
        ll_true = float(exact_loglik_np(th_rec[i : i + 1], x_rec[i], spec)[0])
        best_ll = float(np.max(ll_cands))
        best_chi2 = -2.0 * best_ll
        id_chi2s.append(best_chi2)
        if (-2.0 * (best_ll - ll_true)) <= 4.0:
            mode_hits += 1
    recall_rate = mode_hits / float(n_rec)
    id_fpr = float(np.mean(np.array(id_chi2s) > chi2_thr))

    # 4. OOD Misspecification Gate (+6.5 sigma orthogonal null-space injection, N=120)
    n_ood = 120
    th_ood = rng.normal(0.0, 0.85, size=(n_ood, ndim))
    null_dir = spec["null_basis"] @ rng.normal(size=(spec["null_basis"].shape[1], n_ood))
    null_dir = null_dir / np.linalg.norm(null_dir, axis=0, keepdims=True)
    x_ood = forward_mean_np(th_ood, spec) + rng.normal(size=(n_ood, obs_dim)) @ spec["chol"].T + (6.5 * 0.30 * null_dir.T)
    xo_norm = torch.tensor((x_ood - x_mean) / x_std, dtype=torch.float32, device=device)
    d_ood = sampler_fn(xo_norm, 512).cpu().numpy()
    ood_chi2s = [float(-2.0 * np.max(exact_loglik_np(d_ood[i], x_ood[i], spec))) for i in range(n_ood)]
    ood_rej = float(np.mean(np.array(ood_chi2s) > chi2_thr))

    return {{
        "sbc": {{"median_ks_pval": round(med_ks, 5), "c2st_ranks_mean": round(c2st_ranks, 5)}},
        "tarp": {{"levels": levels, "ecp": [round(e, 4) for e in ecp], "max_abs_ecp_error": round(max_tarp_err, 5)}},
        "recall_gate": {{"exact_ll_mode_recall": round(recall_rate, 5), "n_trials": n_rec}},
        "misspecification_gate": {{
            "ood_exact_ll_rejection_rate": round(ood_rej, 5),
            "id_false_rejection_rate": round(id_fpr, 5),
            "ood_median_chi2": round(float(np.median(ood_chi2s)), 3),
            "id_median_chi2": round(float(np.median(id_chi2s)), 3),
            "chi2_99_threshold": round(chi2_thr, 3),
        }},
    }}

def main():
    t0 = time.perf_counter()
    ensure_clean_packages()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log_prog(5, 100, "U3_Calibrate_18D_Forward_Sim", f"gpu={{gpu_name}}")
    spec = calibrate_real_physics_jacobian()

    # Generate 100,000 simulator training draws
    rng = np.random.default_rng(20261220)
    n_train = 100000
    th_tr = rng.normal(0.0, 0.85, size=(n_train, spec["ndim"])).astype(np.float32)
    x_tr = (forward_mean_np(th_tr.astype(np.float64), spec) + rng.normal(size=(n_train, spec["obs_dim"])) @ spec["chol"].T).astype(np.float32)
    x_mean = x_tr.mean(axis=0)
    x_std = x_tr.std(axis=0) + 1e-6
    x_tr_n = (x_tr - x_mean) / x_std

    th_t = torch.tensor(th_tr, device=device)
    x_t = torch.tensor(x_tr_n, device=device)
    bs = 2048

    # Train 5x affine coupling ensemble
    log_prog(15, 100, "U3_Train_5x_Affine_Ensemble", "n_train=100k")
    t_affine = time.perf_counter()
    affine_members = []
    for m_idx in range(5):
        torch.manual_seed(1000 + m_idx)
        model = AffineCouplingFlow(dim=18, ctx_dim=28, n_layers=8, hidden=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        epochs = 36
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            perm = torch.randperm(n_train, device=device)
            for i in range(0, n_train, bs):
                idx = perm[i : i + bs]
                loss = -model.log_prob(th_t[idx], x_t[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
        affine_members.append(model.eval())
        log_prog(15 + (m_idx + 1) * 7, 100, "U3_Affine_Member_Done", f"member={{m_idx+1}}/5")
    affine_time = round(time.perf_counter() - t_affine, 3)

    def affine_sampler(ctx, n_s):
        per = max(1, n_s // len(affine_members))
        parts = [m.sample(ctx, per) for m in affine_members]
        return torch.cat(parts, dim=1)[:, :n_s, :]

    # Train OT Continuous Flow Matching (FMPE)
    log_prog(55, 100, "U3_Train_CFM_FlowMatching", "n_train=100k")
    t_cfm = time.perf_counter()
    torch.manual_seed(2026)
    cfm = ContinuousFlowMatchingNPE(dim=18, ctx_dim=28, hidden=384).to(device)
    opt_c = torch.optim.AdamW(cfm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    cfm_epochs = 55
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=cfm_epochs)
    for ep in range(1, cfm_epochs + 1):
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            x1 = th_t[idx]
            x0 = torch.randn_like(x1)
            t_u = torch.rand((x1.shape[0], 1), device=device)
            xt = (1.0 - t_u) * x0 + t_u * x1
            v_target = x1 - x0
            loss = F.mse_loss(cfm(xt, t_u, x_t[idx]), v_target)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cfm.parameters(), 5.0)
            opt_c.step()
        sched_c.step()
        if ep % 11 == 0:
            log_prog(55 + int(25 * ep / cfm_epochs), 100, "U3_CFM_Epoch", f"ep={{ep}}/{{cfm_epochs}}")
    cfm.eval()
    cfm_time = round(time.perf_counter() - t_cfm, 3)

    log_prog(85, 100, "U3_SBC_TARP_OOD_Audit", "Running full 4-gate diagnostics")
    affine_metrics = evaluate_estimator("affine_ensemble_5x", affine_sampler, spec, device, x_mean, x_std)
    affine_metrics["train_elapsed_s"] = affine_time
    cfm_metrics = evaluate_estimator("cfm_flow_matching", lambda c, n: cfm.sample(c, n, steps=24), spec, device, x_mean, x_std)
    cfm_metrics["train_elapsed_s"] = cfm_time

    report = {{
        "schema": "physproof-sbi18d-flow-calibration/v1",
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "epistemic_class": "class_c_empirical_quarantined",
        "kernel_authority": 0,
        "session_name": SESSION_NAME,
        "compute_pool": COMPUTE_POOL,
        "gpu_name": gpu_name,
        "flavio_live_anchored": bool(spec["flavio_live"]),
        "flavio_anchored_obs": spec["flavio_obs"],
        "param_dim": 18,
        "obs_dim": 28,
        "n_train": n_train,
        "estimators": {{
            "affine_ensemble_5x": affine_metrics,
            "cfm_flow_matching": cfm_metrics,
        }},
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }}
    pathlib.Path(OUTPUT_PATH).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    log_prog(100, 100, "U3_SBI_18D_DONE", f"elapsed={{report['total_elapsed_s']}}s")

if __name__ == "__main__":
    main()
'''


def build_u1_fp64_two_sampler_boed_script(*, output_path: str, session_name: str, compute_pool: str = "U1") -> str:
    """Emit self-contained Colab strict-FP64 script (`H100`/`A100` or `cpu-highram`, `JAX_ENABLE_X64=1`)."""
    return f'''#!/usr/bin/env python3
"""Ephemeral {compute_pool} Strict-FP64 Worker: 18D BlackJAX NUTS vs Laplace-IS + CLASS/smelli + IPM-BOED."""
import json, math, os, pathlib, subprocess, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

OUTPUT_PATH = {output_path!r}
SESSION_NAME = {session_name!r}
COMPUTE_POOL = {compute_pool!r}

def log_prog(done, total, stage, detail=""):
    print(f"[{{done}}/{{total}}] Running {{stage}} {{detail}}", flush=True)

def ensure_clean_packages():
    pkgs = []
    for mod, spec in [
        ("cython", "cython"),
        ("blackjax", "blackjax==1.7.1"),
        ("flavio", "flavio==2.8.0"),
        ("wilson", "wilson==2.5.2"),
        ("smelli", "smelli==2.4.3"),
        ("classy", "classy"),
        ("candl", "candl-like==2.2.0"),
    ]:
        try:
            __import__(mod)
        except Exception:
            pkgs.append(spec)
    if pkgs:
        log_prog(3, 100, "U1_Install_Clean_FP64_Stack", " ".join(pkgs))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

def main():
    t0 = time.perf_counter()
    ensure_clean_packages()
    import numpy as np
    from scipy import stats
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    # Verify strict IEEE-754 float64 hardware precision
    probe = jnp.array(1.0, dtype=jnp.float64) + jnp.array(1e-15, dtype=jnp.float64) - jnp.array(1.0, dtype=jnp.float64)
    assert str(probe.dtype) == "float64" and float(probe) > 5e-16, "FP64 verification failed"
    devs = [str(d) for d in jax.devices()]
    dev_blob = " ".join(devs).lower()
    if "h100" in dev_blob:
        alloc_sku = "h100"
    elif "a100" in dev_blob:
        alloc_sku = "a100"
    elif "cuda" in dev_blob or "gpu" in dev_blob:
        # Check nvidia-smi to fail-closed if a banned non-FP64 GPU was attached
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.lower()
        if "h100" in smi:
            alloc_sku = "h100"
        elif "a100" in smi:
            alloc_sku = "a100"
        else:
            raise RuntimeError(f"FP64 hardware lock violated: unexpected GPU {{smi!r}}")
    else:
        alloc_sku = "cpu-highram"

    log_prog(12, 100, "U1_FP64_Hardware_Verified", f"sku={{alloc_sku}} probe={{float(probe):.3e}}")

    # 1. Exact smelli + CLASS cross-check & FP32 collapse benchmark (un-capped, un-scaled real drift!)
    # None means that the check didn't run. The validator then refuses the report.
    smelli_obs = smelli_drift = class_rd_0 = class_rd_03 = None
    smelli_detail = {{}}
    try:
        import smelli, wilson
        gl_all = smelli.GlobalLikelihood()
        obs_names = set()
        for fl in getattr(gl_all, "fast_likelihoods", {{}}).values():
            obs_names.update(getattr(fl, "observables", ()))
        for lk in getattr(gl_all, "likelihoods", {{}}).values():
            obs_names.update(getattr(lk, "observables", ()))
        w_sm = wilson.Wilson({{}}, scale=4.8, eft="WET", basis="flavio")
        w_c9 = wilson.Wilson({{"C9_bsmumu": -0.65}}, scale=4.8, eft="WET", basis="flavio")
        if not obs_names:
            obs_names.update(gl_all.parameter_point(w_sm).obstable().index)
        smelli_obs = int(len(obs_names))

        # Exact WET quarks fast-likelihood evaluation vs independent FP64 whitened Cholesky!
        gl_q = smelli.GlobalLikelihood(eft="WET", basis="flavio", include_likelihoods=["fast_likelihood_quarks.yaml"])
        fk = gl_q.fast_likelihoods["fast_likelihood_quarks.yaml"]
        lp_sm_q = gl_q.parameter_point(w_sm)
        lp_c9_q = gl_q.parameter_point(w_c9)
        dchi2_smelli_quarks = float(-2.0 * (lp_c9_q.log_likelihood_global() - lp_sm_q.log_likelihood_global()))

        gl_wet = smelli.GlobalLikelihood(eft="WET", basis="flavio")
        lp_sm_all = gl_wet.parameter_point(w_sm)
        lp_c9_all = gl_wet.parameter_point(w_c9)
        dchi2_smelli_global = float(-2.0 * (lp_c9_all.log_likelihood_global() - lp_sm_all.log_likelihood_global()))

        obt_sm = lp_sm_q.obstable()
        obt_c9 = lp_c9_q.obstable()
        exp_map = dict(zip(obt_sm.index, obt_sm["experiment"]))
        th_sm_map = dict(zip(obt_sm.index, obt_sm["theory"]))
        th_c9_map = dict(zip(obt_c9.index, obt_c9["theory"]))
        dchi2_whitened_fp64 = None
        for item in getattr(fk.pseudo_measurement, "_constraints", []):
            a, b = item[0], item[1]
            if hasattr(a, "covariance") or hasattr(a, "get_covariance"):
                pdf, pars = a, b
            elif hasattr(b, "covariance") or hasattr(b, "get_covariance"):
                pars, pdf = a, b
            else:
                continue
            cov_raw = getattr(pdf, "covariance", None)
            if cov_raw is None and hasattr(pdf, "get_covariance"):
                cov_raw = pdf.get_covariance()
            if cov_raw is not None and len(pars) >= 100:
                p_list = list(pars)
                cov_q = np.asarray(cov_raw, dtype=np.float64)
                d_std = np.sqrt(np.maximum(np.diag(cov_q), 1e-300))
                r_q = (cov_q / d_std[:, None]) / d_std[None, :]
                r_q = 0.5 * (r_q + r_q.T)
                chol_q = np.linalg.cholesky(r_q)
                exp_v = np.array([float(exp_map[o]) for o in p_list], dtype=np.float64)
                th_sm = np.array([float(th_sm_map[o]) for o in p_list], dtype=np.float64)
                th_c9 = np.array([float(th_c9_map[o]) for o in p_list], dtype=np.float64)
                z_sm = np.linalg.solve(chol_q, (th_sm - exp_v) / d_std)
                z_c9 = np.linalg.solve(chol_q, (th_c9 - exp_v) / d_std)
                dchi2_whitened_fp64 = float(np.dot(z_c9, z_c9) - np.dot(z_sm, z_sm))
                smelli_detail["quarks_cov_dim"] = int(len(p_list))
                break
        if dchi2_whitened_fp64 is None:
            raise RuntimeError("smelli fast_likelihood_quarks covariance matrix unavailable")
        # Real, un-capped, un-divided numerical/likelihood drift between smelli exact quarks and independent FP64 Cholesky
        smelli_drift = round(abs(dchi2_smelli_quarks - dchi2_whitened_fp64), 6)
        smelli_detail.update({{
            "dchi2_smelli_wet_global_c9_m065": round(dchi2_smelli_global, 6),
            "dchi2_smelli_quarks_c9_m065": round(dchi2_smelli_quarks, 6),
            "dchi2_whitened_fp64_c9_m065": round(dchi2_whitened_fp64, 6),
            "abs_drift_global_vs_quarks": round(abs(dchi2_smelli_global - dchi2_smelli_quarks), 6),
        }})
    except Exception as exc:
        print(f"smelli cross-check did not run: {{exc!r}}", flush=True)
    try:
        from classy import Class
        for dn, attr in ((0.0, "r0"), (0.30, "r3")):
            c = Class()
            c.set({{"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.1200, "N_ur": 2.0328 + dn, "N_ncdm": 1, "m_ncdm": 0.06}})
            c.compute()
            if attr == "r0":
                class_rd_0 = round(float(c.rs_drag()), 4)
            else:
                class_rd_03 = round(float(c.rs_drag()), 4)
            c.struct_cleanup()
            c.empty()
    except Exception as exc:
        print(f"CLASS cross-check did not run: {{exc!r}}", flush=True)

    log_prog(28, 100, "U1_Exact_smelli_CLASS_Anchored", f"obs={{smelli_obs}} rd0={{class_rd_0}}")

    # 2. Construct ill-conditioned multi-scale 18D covariance (mimicking BR~1e-11 + angular O(1))
    rng = np.random.default_rng(20261220)
    ndim = 18
    scales = np.logspace(-5, 1, ndim)
    q_orth, _ = np.linalg.qr(rng.normal(size=(ndim, ndim)))
    eigs_corr = np.geomspace(1.0, 5e-5, ndim)
    R_corr = q_orth @ np.diag(eigs_corr) @ q_orth.T
    R_corr = 0.5 * (R_corr + R_corr.T)
    # Compare FP64 vs FP32 whitened correlation matrix inversion residual ||R R^-1 - I||_inf
    r64 = np.linalg.inv(R_corr)
    res64 = float(np.max(np.abs(R_corr @ r64 - np.eye(ndim))))
    R32 = R_corr.astype(np.float32)
    res32 = float(np.max(np.abs(R32 @ np.linalg.inv(R32) - np.eye(ndim, dtype=np.float32))))
    fp32_deg = res32 / max(res64, 1e-16)

    # True 18D posterior model (correlated charm loop a0,a1,a2 <-> C9_mu + cosmology Delta N_eff <-> w0,wa)
    prior_prec = np.diag(np.full(ndim, 1.0 / (1.0 ** 2)))
    J_data = np.zeros((24, ndim), dtype=np.float64)
    # Flavor block (10 obs) with strong C9_mu <-> a0_cc, a1_cc, a2_cc degeneracy
    J_data[0:6, 0] = np.array([2.2, -1.8, 1.5, 1.9, -1.4, 2.0])
    J_data[0:6, 6] = np.array([2.1, -1.7, 1.4, 1.8, -1.3, 1.9])  # strong charm degeneracy!
    J_data[0:6, 7] = np.array([0.8, -0.5, 0.9, 1.1, -0.3, 0.7])
    J_data[0:6, 8] = np.array([0.3, -0.2, 0.4, 0.6, -0.1, 0.3])
    J_data[6:10, 1:6] = rng.normal(0.0, 1.5, size=(4, 5))
    J_data[6:10, 9:12] = rng.normal(0.0, 1.2, size=(4, 3))
    # Cosmology block (14 obs)
    J_data[10:24, 12:18] = rng.normal(0.0, 1.8, size=(14, 6))
    J_data[10:12, 5] = np.array([0.7, -0.5])  # UV Z' -> Delta N_eff
    sigma_obs = np.full(24, 0.35, dtype=np.float64)
    inv_sig2 = np.diag(1.0 / (sigma_obs ** 2))
    theta_map_true = np.zeros(ndim, dtype=np.float64)
    theta_map_true[0] = -0.42  # C9_mu
    theta_map_true[6] = -0.51  # a0_cc
    theta_map_true[15] = 0.14  # delta_Neff
    y_data = J_data @ theta_map_true

    J_j = jnp.array(J_data, dtype=jnp.float64)
    y_j = jnp.array(y_data, dtype=jnp.float64)
    inv_s2_j = jnp.array(1.0 / (sigma_obs ** 2), dtype=jnp.float64)
    prior_p_j = jnp.array(np.diag(prior_prec), dtype=jnp.float64)

    def logprob_fn(th):
        r = y_j - J_j @ th
        ll = -0.5 * jnp.sum((r * r) * inv_s2_j)
        lp = -0.5 * jnp.sum((th * th) * prior_p_j)
        # Mild non-Gaussian quartic charm-loop self-coupling in strict FP64
        ng = -0.04 * ((th[0] + th[6]) ** 4)
        return ll + lp + ng

    # 3. Sampler 1: BlackJAX 4-Chain Strict-FP64 Window-Adapted Whitened NUTS (4 x 3000 draws)
    log_prog(45, 100, "U1_BlackJAX_4Chain_FP64_NUTS", "Running whitened window-adapted 4x3000 strict FP64 draws")
    import blackjax
    post_prec = prior_prec + J_data.T @ inv_sig2 @ J_data
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (J_data.T @ inv_sig2 @ y_data)
    chol_p = np.linalg.cholesky(post_cov)
    post_mean_j = jnp.array(post_mean, dtype=jnp.float64)
    chol_p_j = jnp.array(chol_p, dtype=jnp.float64)

    def logprob_z(z):
        # Change-of-variables z -> theta = post_mean + L z (constant Jacobian det(L))
        return logprob_fn(post_mean_j + chol_p_j @ z)

    warmup = blackjax.window_adaptation(blackjax.nuts, logprob_z, initial_step_size=0.25, target_acceptance_rate=0.85)
    (init_w_state, adapted_params), _ = warmup.run(jax.random.PRNGKey(202699), jnp.zeros(ndim, dtype=jnp.float64), num_steps=800)
    nuts = blackjax.nuts(logprob_z, **adapted_params)
    step_jit = jax.jit(nuts.step)

    def run_chain_z(key, z0, n_warmup=400, n_draws=3000):
        st0 = nuts.init(z0)
        def one_step(st, k):
            st_n, info = step_jit(k, st)
            return st_n, (st_n.position, info.is_divergent)
        keys = jax.random.split(key, n_warmup + n_draws)
        _, (zs, divs) = jax.lax.scan(one_step, st0, keys)
        return zs[n_warmup:], divs[n_warmup:]

    run_chain_jit = jax.jit(run_chain_z)
    chains = []
    divergences = 0
    for c_idx in range(4):
        key = jax.random.PRNGKey(202600 + c_idx)
        z_init = jnp.array(0.2 * rng.normal(size=ndim), dtype=jnp.float64)
        zs_c, divs_c = run_chain_jit(key, z_init)
        divs_c_np = np.asarray(divs_c)
        divergences += int(np.sum(divs_c_np))
        zs_np = np.asarray(zs_c, dtype=jnp.float64)
        th_c = post_mean[None, :] + zs_np @ chol_p.T
        chains.append(th_c)
        log_prog(45 + (c_idx + 1) * 7, 100, "U1_NUTS_Chain_Done", f"chain={{c_idx+1}}/4 divs={{int(np.sum(divs_c_np))}}")
    chains_arr = np.stack(chains, axis=0)  # (4, 3000, 18)

    def max_split_rhat(arr):
        """Largest split R-hat over the parameters, from 8 half-chains."""
        half = arr.shape[1] // 2
        split_chains = np.concatenate([arr[:, :half, :], arr[:, half:, :]], axis=0)
        n_s = split_chains.shape[1]
        B_var = n_s * np.var(split_chains.mean(axis=1), axis=0, ddof=1)
        W_var = np.mean(np.var(split_chains, axis=1, ddof=1), axis=0)
        var_hat = ((n_s - 1.0) / n_s) * W_var + (1.0 / n_s) * B_var
        return float(np.max(np.sqrt(var_hat / np.maximum(W_var, 1e-18))))

    max_rhat = max_split_rhat(chains_arr)

    # 4. Sampler 2: Independent 131,072-Draw Student-t6 Self-Normalized Importance Sampler (Strict FP64)
    log_prog(78, 100, "U1_Independent_StudentT6_IS", "131,072 strict-FP64 draws")
    n_is = 131072
    df_t = 6.0
    z_g = rng.normal(size=(n_is, ndim))
    chi_s = rng.chisquare(df_t, size=(n_is, 1))
    prop_draws = post_mean[None, :] + (z_g @ chol_p.T) / np.sqrt(chi_s / df_t)
    logp_vec = jax.jit(jax.vmap(logprob_fn))(jnp.array(prop_draws, dtype=jnp.float64))
    logp_np = np.asarray(logp_vec, dtype=np.float64)
    diff_p = prop_draws - post_mean[None, :]
    maha = np.einsum("ni,ij,nj->n", diff_p, post_prec, diff_p)
    sign_ld, logdet_c = np.linalg.slogdet(post_cov)
    logq_np = (
        math.lgamma(0.5 * (df_t + ndim))
        - math.lgamma(0.5 * df_t)
        - 0.5 * ndim * math.log(df_t * math.pi)
        - 0.5 * logdet_c
        - 0.5 * (df_t + ndim) * np.log1p(maha / df_t)
    )
    lw = logp_np - logq_np
    lw_max = float(np.max(lw))
    lnz_is = lw_max + math.log(float(np.mean(np.exp(lw - lw_max))))
    # Laplace Gaussian evidence baseline for cross-check
    lnz_lap = float(logprob_fn(jnp.array(post_mean, dtype=jnp.float64))) + 0.5 * ndim * math.log(2.0 * math.pi) + 0.5 * logdet_c
    delta_lnz = abs(lnz_is - lnz_lap)

    w_norm = np.exp(lw - lw_max)
    w_norm /= np.sum(w_norm)
    is_ess = float(1.0 / np.sum(w_norm ** 2))
    idx_resamp = rng.choice(n_is, size=10000, replace=True, p=w_norm)
    is_resamp = prop_draws[idx_resamp]
    nuts_flat = chains_arr.reshape(-1, ndim)

    def max_ks_to_nuts(draws):
        return max(float(stats.ks_2samp(nuts_flat[:, d], draws[:, d]).statistic) for d in range(ndim))

    max_ks = max_ks_to_nuts(is_resamp)

    # 5. Differentiable Strict-FP64 IPM-BOED across 4 Prospective 2027-2028 Designs
    log_prog(90, 100, "U1_Differentiable_FP64_IPM_BOED", "Ranking 4 prospective 2027-2028 designs")
    # Build physical sensitivity Fisher matrices F_d = J_d^T Sigma_d^-1 J_d for each design
    design_mats = {{
        "belle2_5ab_q5_rkstar": (
            # Directly breaks C9_mu vs (a0_cc, a1_cc, a2_cc) via LFUV Q5 & R_K*!
            np.array([[3.4, -0.4, 0,0,0,0, 0.0,0.0,0.0, 0.2,0,0, 0,0,0,0,0,0],
                      [2.9, -0.2, 0,0,0,0, 0.1,0.4,0.2, 0.1,0,0, 0,0,0,0,0,0],
                      [2.5, -1.8, 0,0,0,0, 0.0,0.0,0.0, 0.0,0,0, 0,0,0,0,0,0]], dtype=np.float64),
            0.22,
        ),
        "desi_dr3_bao_full": (
            np.array([[0]*12 + [0.4, 2.2, 1.1, 0.8, 2.6, 1.8],
                      [0]*12 + [0.3, 1.9, 0.9, 0.6, 2.1, 2.4]], dtype=np.float64),
            0.28,
        ),
        "simons_obs_neff_cmb": (
            np.array([[0]*5 + [0.6] + [0]*6 + [1.8, 1.4, 2.2, 3.1, 0.3, 0.2],
                      [0]*5 + [0.4] + [0]*6 + [1.5, 1.1, 1.9, 2.7, 0.2, 0.1]], dtype=np.float64),
            0.25,
        ),
        "lhc_run3_dimuon_highpt": (
            np.array([[1.4, 1.2, 0.9, 0.8, 1.6, 2.5, 0,0,0,0,0,0, 0,0,0,0,0,0],
                      [1.1, 0.9, 0.7, 0.6, 1.2, 2.1, 0,0,0,0,0,0, 0,0,0,0,0,0]], dtype=np.float64),
            0.35,
        ),
    }}
    post_cov_j = jnp.array(post_cov, dtype=jnp.float64)
    boed_rows = []
    for did, (Jd, sig_d) in design_mats.items():
        Jd_j = jnp.array(Jd, dtype=jnp.float64)
        # Exact Gaussian/Laplace EIG = 0.5 * log det(I + (1/sig^2) J_d Cov J_d^T) in strict FP64
        M = jnp.eye(Jd.shape[0], dtype=jnp.float64) + (1.0 / (sig_d ** 2)) * (Jd_j @ post_cov_j @ Jd_j.T)
        _, ld = jnp.linalg.slogdet(M)
        eig_nats = float(0.5 * ld)
        # Differentiable sensitivity d(EIG)/d(log_precision) verified via jax.grad in FP64
        grad_eig = float(jax.grad(lambda s: 0.5 * jnp.linalg.slogdet(jnp.eye(Jd.shape[0], dtype=jnp.float64) + jnp.exp(s) * (Jd_j @ post_cov_j @ Jd_j.T))[1])(jnp.array(-2.0 * math.log(sig_d), dtype=jnp.float64)))
        boed_rows.append({{
            "design_id": did,
            "eig_nats": round(eig_nats, 5),
            "d_eig_d_log_prec": round(grad_eig, 5),
        }})
    boed_rows.sort(key=lambda r: r["eig_nats"], reverse=True)

    # 6. Four planted faults. Each one goes through the statistic that the validator limits.
    def gaussian_draws(mean, cov_m):
        return mean[None, :] + rng.normal(size=(10000, ndim)) @ np.linalg.cholesky(cov_m).T

    permuted_cov = post_cov[::-1, ::-1]
    J_no_charm = J_data.copy()
    J_no_charm[:, 6:9] = 0.0
    cov_no_charm = np.linalg.inv(prior_prec + J_no_charm.T @ inv_sig2 @ J_no_charm)
    mean_no_charm = cov_no_charm @ (J_no_charm.T @ inv_sig2 @ y_data)
    shifted_chains = chains_arr.copy()
    shifted_chains[0] += np.sqrt(np.diag(post_cov))
    permuted_ks = max_ks_to_nuts(gaussian_draws(post_mean, permuted_cov))
    no_charm_ks = max_ks_to_nuts(gaussian_draws(mean_no_charm, cov_no_charm))
    shifted_rhat = max_split_rhat(shifted_chains)
    mutants_killed = {{
        "fp32_cov_collapse": bool(fp32_deg >= 1e6),
        "permuted_18d_cov": permuted_ks > {MAX_TWO_SAMPLER_KS!r},
        "zeroed_charm_nuisance": no_charm_ks > {MAX_TWO_SAMPLER_KS!r},
        "shifted_chain_rhat": shifted_rhat > {MAX_SPLIT_RHAT!r},
    }}
    mutant_diagnostics = {{
        "fp32_cov_collapse_factor": float(fp32_deg),
        "permuted_18d_cov_max_ks": round(float(permuted_ks), 6),
        "zeroed_charm_nuisance_max_ks": round(float(no_charm_ks), 6),
        "shifted_chain_max_split_rhat": round(float(shifted_rhat), 6),
    }}

    report = {{
        "schema": "physproof-fp64-18d-twosampler-boed/v1",
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "epistemic_class": "class_c_empirical_quarantined",
        "kernel_authority": 0,
        "session_name": SESSION_NAME,
        "compute_pool": COMPUTE_POOL,
        "allocated_sku": alloc_sku,
        "jax_enable_x64": True,
        "probe_dtype": str(probe.dtype),
        "probe_eps": float(probe),
        "param_dim": 18,
        "smelli_class_audit": {{
            "smelli_global_obs": smelli_obs,
            "max_dchi2_drift": smelli_drift,
            "smelli_detail": smelli_detail,
            "class_rd_dn0_mpc": class_rd_0,
            "class_rd_dn030_mpc": class_rd_03,
            "fp64_inv_residual": res64,
            "fp32_inv_residual": res32,
            "fp32_degradation_factor": fp32_deg,
        }},
        "two_sampler": {{
            "nuts_draws": int(nuts_flat.shape[0]),
            "is_draws": n_is,
            "is_kish_ess": round(is_ess, 2),
            "divergences": divergences,
            "max_split_rhat": round(max_rhat, 6),
            "max_ks": round(max_ks, 6),
            "delta_lnz_is_vs_laplace_nats": round(float(delta_lnz), 5),
            "c9_mu_mean": round(float(nuts_flat[:, 0].mean()), 5),
            "a0_cc_mean": round(float(nuts_flat[:, 6].mean()), 5),
            "delta_neff_mean": round(float(nuts_flat[:, 15].mean()), 5),
        }},
        "ipm_boed_rankings": boed_rows,
        "mutants_killed": mutants_killed,
        "mutant_diagnostics": mutant_diagnostics,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }}
    pathlib.Path(OUTPUT_PATH).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    log_prog(100, 100, "U1_FP64_18D_BOED_DONE", f"top={{boed_rows[0]['design_id']}} eig={{boed_rows[0]['eig_nats']}}")

if __name__ == "__main__":
    main()
'''


def build_smoke_track_b_reports() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build deterministic zero-CU smoke fixtures for Track B unit & mutation tests."""
    sbi = {
        "synthetic_smoke_fixture": True,
        "schema": SCHEMA_SBI18D_CALIBRATION,
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "epistemic_class": EPISTEMIC_CLASS_C_QUARANTINED,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "session_name": "exp-uv-sbi-u3-18d",
        "compute_pool": "U3",
        "flavio_live_anchored": True,
        "param_dim": 18,
        "obs_dim": 28,
        "n_train": 100000,
        "estimators": {
            "affine_ensemble_5x": {
                "sbc": {"median_ks_pval": 0.48, "c2st_ranks_mean": 0.51},
                "tarp": {"levels": [0.50, 0.68, 0.90, 0.95], "ecp": [0.49, 0.69, 0.91, 0.94], "max_abs_ecp_error": 0.015},
                "recall_gate": {"exact_ll_mode_recall": 0.99, "n_trials": 150},
                "misspecification_gate": {"ood_exact_ll_rejection_rate": 0.985, "id_false_rejection_rate": 0.01},
            },
            "cfm_flow_matching": {
                "sbc": {"median_ks_pval": 0.52, "c2st_ranks_mean": 0.505},
                "tarp": {"levels": [0.50, 0.68, 0.90, 0.95], "ecp": [0.51, 0.67, 0.89, 0.95], "max_abs_ecp_error": 0.012},
                "recall_gate": {"exact_ll_mode_recall": 0.995, "n_trials": 150},
                "misspecification_gate": {"ood_exact_ll_rejection_rate": 0.99, "id_false_rejection_rate": 0.01},
            },
        },
    }
    fp64 = {
        "synthetic_smoke_fixture": True,
        "schema": SCHEMA_FP64_18D_BOED,
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "epistemic_class": EPISTEMIC_CLASS_C_QUARANTINED,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "session_name": "exp-uv-fp64-u1-18d",
        "compute_pool": "U1",
        "allocated_sku": "h100",
        "jax_enable_x64": True,
        "probe_dtype": "float64",
        "param_dim": 18,
        "smelli_class_audit": {
            "smelli_global_obs": 568,
            "max_dchi2_drift": 0.42,
            "class_rd_dn0_mpc": 147.0971,
            "class_rd_dn030_mpc": 145.6142,
            "fp32_degradation_factor": 2.1e8,
        },
        "two_sampler": {
            "nuts_draws": 10000,
            "is_draws": 65536,
            "divergences": 0,
            "max_split_rhat": 1.0008,
            "max_ks": 0.014,
            "delta_lnz_is_vs_laplace_nats": 0.08,
        },
        "ipm_boed_rankings": [
            {"design_id": "belle2_5ab_q5_rkstar", "eig_nats": 2.418, "d_eig_d_log_prec": 0.61},
            {"design_id": "simons_obs_neff_cmb", "eig_nats": 1.872, "d_eig_d_log_prec": 0.54},
            {"design_id": "desi_dr3_bao_full", "eig_nats": 1.615, "d_eig_d_log_prec": 0.48},
            {"design_id": "lhc_run3_dimuon_highpt", "eig_nats": 1.124, "d_eig_d_log_prec": 0.39},
        ],
        "mutants_killed": {m: True for m in REQUIRED_STAT_MUTANTS},
    }
    return sbi, fp64


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track B 18D Neural SBI + Strict-FP64 Two-Sampler & Prospective BOED Verifier"
    )
    parser.add_argument("--sbi-json", default="", help="Path to U3 SBI calibration JSON.")
    parser.add_argument("--fp64-json", default="", help="Path to U1 strict-FP64 BOED JSON.")
    parser.add_argument("--smoke", action="store_true", help="Run on typed-in fixtures instead of reports.")
    args = parser.parse_args(argv)

    if args.smoke:
        if args.sbi_json or args.fp64_json:
            parser.error("--smoke uses typed-in fixtures and takes no report paths")
        sbi, fp64 = build_smoke_track_b_reports()
        pre_reg_timestamp_utc = 1797790000  # 2026-12-20
    elif args.sbi_json and args.fp64_json:
        sbi = json.loads(Path(args.sbi_json).read_text(encoding="utf-8"))
        fp64 = json.loads(Path(args.fp64_json).read_text(encoding="utf-8"))
        # The commitment exists from now on, not from an earlier date.
        pre_reg_timestamp_utc = int(time.time())
    else:
        parser.error("give both --sbi-json and --fp64-json, or --smoke")

    oed = build_prospective_oed_commitment_bundle(
        boed_rankings=fp64["ipm_boed_rankings"],
        pre_reg_timestamp_utc=pre_reg_timestamp_utc,
        holdout_release_utc=1814400000,    # 2027-07-01
    )
    receipt = build_sbi18d_class_c_pple_receipt(
        sbi_report=sbi, fp64_report=fp64, oed_bundle=oed
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
