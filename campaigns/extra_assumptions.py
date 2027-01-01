"""ASSUME-6: Extra-Assumptions Master Table, Independent Recomputations & Fail-Closed Guards.

Pure Python standard-library module (`pyproject.toml` `dependencies = []`, `kernel_authority == 0`,
`epistemic_status == "computed_not_proved"`, `0.00 CU`) implementing the Round 7 extra-assumptions
master table across:

- Core 5 candidates (`A`, `B`, `C`, `D`, `E`)
- Up to 3 closest parameter-free scout candidates (`F1`, `F2`, `F3`) from `SCOUT-1`
- 5 dead-or-out-of-reach one-line reference rows (`D1`..`D5`)
- 12 one-line scout drops (`S01`..`S12`)

Every derived numerical quantity is independently recomputed from SI / CODATA 2018 and opened
cosmological constants via two algebraically distinct formulas (parity `< 1e-10`), accompanied by
free-choice sensitivity variations, synthetic positive/negative validation controls, and 11
fail-closed epistemic/provenance guards backed by add-only mutants in `guards/guard_mutation.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Epistemic & Pre-Registration Metadata
# ---------------------------------------------------------------------------

EXTRA_ASSUMPTIONS_SCHEMA = "physproof-r7-extra-assumptions-v1"
LANE_ID = "ASSUME-6"
EPISTEMIC_STATUS = "computed_not_proved"
KERNEL_AUTHORITY = 0
COMPUTE_UNITS_USED = 0.0
PREREG_PLAN_PATH = "docs/research/2026-12-31_extra_assumptions_plan.md"
PREREG_COMMIT_SHA = "1cb04a2d24b01a26ab70e1896cc04a74bcec3c57"
ASSUME3B_RAW_SHA256 = "7295440d02527d2c319c15b37a70fd23ae48df2e1293effa1b524ae3d1091b94"

DUAL_FORMULA_MAX_REL_DIFF = 1.0e-10
VALID_EXCLUSION_STATUSES: frozenset[str] = frozenset(
    {
        "excluded",
        "excluded_benchmark_under_pressure",
        "split_by_mechanism",
        "not_excluded",
        "regime_split_no_direct_nonanalytic_bound",
        "not_applicable_identical_to_gr",
    }
)
VERDICT_FAIL_RE = re.compile(r"^fails at question ([1-5]) because .+")
VALID_CITATION_RE = re.compile(
    r"^(arXiv:[A-Za-z0-9.\-/]+|10\.\d{4,9}/\S+|PhysProof/[A-Za-z0-9_./]+\.lean)$"
)
PROVED_CLAIM_RE = re.compile(r"\bproved\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# SI / CODATA 2018 & Opened Cosmology Constants
# ---------------------------------------------------------------------------

C_SI = 299_792_458.0  # m s^-1 (exact SI)
HBAR_SI = 1.054_571_817e-34  # J s (CODATA 2018)
G_SI = 6.674_30e-11  # m^3 kg^-1 s^-2 (CODATA 2018)
KB_SI = 1.380_649e-23  # J K^-1 (exact SI)
E_CHARGE_SI = 1.602_176_634e-19  # J eV^-1 (exact SI)
M_PROTON_SI = 1.672_621_923_69e-27  # kg (CODATA 2018)
AMU_SI = 1.660_539_066_60e-27  # kg (CODATA 2018)
GM_SUN_SI = 1.327_124_4e20  # m^3 s^-2 (IAU 2015 Resolution B3)
MPC_M = 3.085_677_581_491_367_3e22  # m (IAU 2012)
H0_PLANCK18_KM_S_MPC = 67.36  # km s^-1 Mpc^-1 (arXiv:1807.06209 Tables 1-2)
OMEGA_LAMBDA_PLANCK18 = 0.6847  # arXiv:1807.06209 Table 2
GM_EARTH_SI = 3.986_004_418e14  # m^3 s^-2 (WGS-84 / IERS nominal)
R_EARTH_SI = 6.371e6  # m (mean Earth radius)
M_RB87_AMU = 86.909_180_5  # u (87Rb atomic mass)

LP_GQUEST_PRINTED_M = 8.1e-35  # m (arXiv:2404.07524 Eq. (2); GeontropicInterferometry.lean)
LP_UNREDUCED_LEAN_M = 1.616_255e-35  # m (GeontropicInterferometry.lean & SingleSetSmearingThreshold.lean)
RH_ASSUME5_LEAN_M = 1.37e26  # m (SingleSetSmearingThreshold.hubbleRadiusSI = 137 * 10^24)
EOTWASH2020_LAMBDA_STRENGTH_ONE_M = 38.6e-6  # m (Lee et al. 2020 PRL 124, 101101 Abstract)
EOTWASH2020_LAMBDA_TWOSIDED_ONE_THIRD_M = 56.0e-6  # m (Lee et al. 2020 Supp. Mat. p. 7: |alpha95|=0.30 < 1/3)
EOTWASH2020_LAMBDA_POS_ONE_THIRD_M = 63.0e-6  # m (Lee et al. 2020 Supp. Mat. p. 7: +alpha95=0.251 < 1/3)
BERRY_GAIR_2011_A2_BOUND_M2 = 2.0e-9  # m^2 (Berry & Gair 2011 PRD 83, 104022, arXiv:1104.0819)
CASSINI_PPN_GAMMA_UNC = 2.3e-5  # ChainObservationalEquivalence.lean ppn_gamma.uncertainty

# ASSUME-3b Planck 2018 four-sector baseline xi_needed(z_hadron) for baryons
ASSUME3B_BARYON_XI_HADRON_S_INV = 4.158_761_088_413_833e-31
JPS_1604_BARYON_XI_HADRON_S_INV = 4.3e-31


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CitationRef:
    arxiv_or_doi: str
    page_or_eq: str
    note: str = ""


@dataclass(frozen=True)
class DualFormulaCheck:
    check_id: str
    candidate_id: str
    quantity: str
    unit: str
    formula_a_desc: str
    formula_b_desc: str
    value_a: float
    value_b: float
    rel_diff: float
    notes: str = ""


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    tier: str  # "core" | "scout" | "dead_or_out_of_reach"
    name: str
    assumption_short: str
    information_reading: str
    extra_assumptions: tuple[str, ...]
    has_free_constant: bool
    changed_equation_and_lean: str
    predicted_number_summary: str
    measured_data_summary: str
    exclusion_status: str
    measured_bound_value: float | None
    measured_bound_unit: str | None
    q1_follows: bool
    q2_differs: bool
    q3_has_number: bool
    q4_can_fail: bool
    q5_has_not_failed: bool
    verdict: str
    citations: tuple[CitationRef, ...]
    caveats: str
    stage_note: str


# ---------------------------------------------------------------------------
# Fail-Closed Validation Guards
# ---------------------------------------------------------------------------


class ExtraAssumptionsGuardError(ValueError):
    """Raised when any fail-closed epistemic, mathematical, or provenance guard trips."""


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_dual_formula_check(check: DualFormulaCheck) -> None:
    """Fail-closed parity guard between two independent algebraic formulas."""
    if not _is_finite_number(check.value_a) or not _is_finite_number(check.value_b):
        raise ExtraAssumptionsGuardError(
            f"{check.check_id}: non-finite recomputation result ({check.value_a!r}, {check.value_b!r})"
        )
    denom = max(abs(check.value_a), abs(check.value_b), 1.0e-300)
    recomputed_rel = abs(check.value_a - check.value_b) / denom
    if recomputed_rel > DUAL_FORMULA_MAX_REL_DIFF or check.rel_diff > DUAL_FORMULA_MAX_REL_DIFF:
        raise ExtraAssumptionsGuardError(
            f"{check.check_id}: dual-formula parity exceeded threshold "
            f"(rel_diff={recomputed_rel:.3e} > {DUAL_FORMULA_MAX_REL_DIFF:.1e})"
        )


def validate_candidate_record(rec: CandidateRecord) -> None:
    """Validate one candidate row against all locked Round 7 Q1-Q5 and provenance rules."""
    q_flags = (
        rec.q1_follows,
        rec.q2_differs,
        rec.q3_has_number,
        rec.q4_can_fail,
        rec.q5_has_not_failed,
    )
    if any(not isinstance(flag, bool) for flag in q_flags):
        raise ExtraAssumptionsGuardError(f"{rec.candidate_id}: Q1..Q5 flags must be strict booleans")

    # Guard 1: Verdict grammar and consistency with Q1..Q5 booleans.
    if rec.verdict == "passes":
        if not all(q_flags):
            raise ExtraAssumptionsGuardError(
                f"{rec.candidate_id}: verdict 'passes' rejected because not all Q1..Q5 are True ({q_flags})"
            )
    else:
        m = VERDICT_FAIL_RE.match(rec.verdict)
        if m is None:
            raise ExtraAssumptionsGuardError(
                f"{rec.candidate_id}: verdict must be 'passes' or 'fails at question N because ...', got {rec.verdict!r}"
            )
        failed_q = int(m.group(1))
        if q_flags[failed_q - 1]:
            raise ExtraAssumptionsGuardError(
                f"{rec.candidate_id}: verdict cites failed question {failed_q}, but Q{failed_q} is True"
            )

    # Guard 2: More than one extra assumption forbids Q1 = True.
    if len(rec.extra_assumptions) > 1 and rec.q1_follows:
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: Q1 cannot be True with {len(rec.extra_assumptions)} extra assumptions (> 1)"
        )

    # Guard 3: Free constant forbids Q3 = True or verdict == "passes".
    if rec.has_free_constant and (rec.q3_has_number or rec.verdict == "passes"):
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: free constant forbids Q3=True or verdict='passes'"
        )

    # Guard 4: Opened primary citations required on every candidate.
    has_invalid_citation = len(rec.citations) == 0 or any(
        (not c.arxiv_or_doi.strip())
        or (not c.page_or_eq.strip())
        or (VALID_CITATION_RE.match(c.arxiv_or_doi.strip()) is None)
        for c in rec.citations
    )
    if has_invalid_citation:
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: missing or malformed opened primary citation (arxiv_or_doi + page_or_eq required)"
        )

    # Guard 5 (Epistemic): Never mark computed verdicts as "proved".
    if PROVED_CLAIM_RE.search(rec.verdict) is not None:
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: computed table verdict must not claim 'proved' ({rec.verdict!r})"
        )

    # Guard 6: Claiming "excluded" requires an explicit finite numeric measured bound and unit.
    if rec.exclusion_status not in VALID_EXCLUSION_STATUSES:
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: invalid exclusion_status {rec.exclusion_status!r}"
        )
    has_numeric_bound = (
        _is_finite_number(rec.measured_bound_value)
        and isinstance(rec.measured_bound_unit, str)
        and bool(rec.measured_bound_unit.strip())
    )
    if rec.exclusion_status == "excluded" and not has_numeric_bound:
        raise ExtraAssumptionsGuardError(
            f"{rec.candidate_id}: exclusion_status='excluded' requires finite numeric measured_bound_value and unit"
        )


def validate_master_payload(payload: Mapping[str, Any]) -> None:
    """Validate top-level pre-registration link, epistemic boundary, parity checks, and all rows."""
    # Guard 7: Pre-registration plan path & commit link required.
    plan_path = payload.get("preregistration_plan_path")
    plan_commit = payload.get("preregistration_commit_sha")
    invalid_prereg = (
        not isinstance(plan_path, str)
        or not plan_path.strip().endswith("_plan.md")
        or not isinstance(plan_commit, str)
        or len(plan_commit.strip()) < 7
    )
    if invalid_prereg:
        raise ExtraAssumptionsGuardError(
            "Master table payload missing valid preregistration_plan_path or preregistration_commit_sha"
        )

    # Guard 8: Epistemic status must remain computed_not_proved with kernel_authority == 0.
    invalid_epistemic = (
        payload.get("epistemic_status") != EPISTEMIC_STATUS
        or payload.get("kernel_authority") != 0
    )
    if invalid_epistemic:
        raise ExtraAssumptionsGuardError(
            f"Master table payload must carry epistemic_status={EPISTEMIC_STATUS!r} and kernel_authority=0"
        )

    # Guard 9 (Stage 2 Hold): ASSUME-4b must remain explicitly marked PENDING CLAUDE RECOMPUTATION
    # and must never appear in integrated_upstream_artifacts until Claude approves its numbers.
    pending_recomps = payload.get("pending_upstream_recomputations")
    integrated_upstream = payload.get("integrated_upstream_artifacts")
    invalid_assume4b_hold = (
        not isinstance(pending_recomps, Mapping)
        or "PENDING CLAUDE RECOMPUTATION" not in str(pending_recomps.get("ASSUME-4b", ""))
        or (isinstance(integrated_upstream, Mapping) and "ASSUME-4b" in integrated_upstream)
    )
    if invalid_assume4b_hold:
        raise ExtraAssumptionsGuardError(
            "ASSUME-4b must remain explicitly marked 'PENDING CLAUDE RECOMPUTATION' and excluded from integrated_upstream_artifacts"
        )

    # Guard 10 (Stage 2 Quarantine): Candidate E continuum collider/optomechanical bounds must not
    # be marked transferable without a separate argument, and Candidate E cannot claim exclusion.
    sens = payload.get("sensitivities")
    cand_e_sens = sens.get("cand_e_smearing_sensitivity") if isinstance(sens, Mapping) else None
    cand_e_rows = [
        r
        for r in payload.get("core_candidates", [])
        if isinstance(r, Mapping) and r.get("candidate_id") == "E"
    ]
    invalid_cand_e_quarantine = (
        not isinstance(cand_e_sens, Mapping)
        or cand_e_sens.get("non_analytic_transfer_valid") is not False
        or len(cand_e_rows) != 1
        or cand_e_rows[0].get("exclusion_status") == "excluded"
    )
    if invalid_cand_e_quarantine:
        raise ExtraAssumptionsGuardError(
            "Candidate E must quarantine analytic collider/optomechanical transfer (non_analytic_transfer_valid=False) and not claim exclusion"
        )

    recomps = payload.get("recomputations", [])
    if not isinstance(recomps, list) or len(recomps) == 0:
        raise ExtraAssumptionsGuardError("Master table payload must include non-empty recomputations")
    for item in recomps:
        validate_dual_formula_check(DualFormulaCheck(**item))

    for group_key in ("core_candidates", "scout_candidates", "dead_or_out_of_reach_rows"):
        rows = payload.get(group_key, [])
        if not isinstance(rows, list) or len(rows) == 0:
            raise ExtraAssumptionsGuardError(f"Master table payload missing non-empty {group_key}")
        for row in rows:
            cits = tuple(CitationRef(**c) for c in row["citations"])
            rec = CandidateRecord(
                candidate_id=row["candidate_id"],
                tier=row["tier"],
                name=row["name"],
                assumption_short=row["assumption_short"],
                information_reading=row["information_reading"],
                extra_assumptions=tuple(row["extra_assumptions"]),
                has_free_constant=row["has_free_constant"],
                changed_equation_and_lean=row["changed_equation_and_lean"],
                predicted_number_summary=row["predicted_number_summary"],
                measured_data_summary=row["measured_data_summary"],
                exclusion_status=row["exclusion_status"],
                measured_bound_value=row["measured_bound_value"],
                measured_bound_unit=row["measured_bound_unit"],
                q1_follows=row["q1_follows"],
                q2_differs=row["q2_differs"],
                q3_has_number=row["q3_has_number"],
                q4_can_fail=row["q4_can_fail"],
                q5_has_not_failed=row["q5_has_not_failed"],
                verdict=row["verdict"],
                citations=cits,
                caveats=row["caveats"],
                stage_note=row["stage_note"],
            )
            validate_candidate_record(rec)


# ---------------------------------------------------------------------------
# Independent Dual-Formula Numeric Recomputations
# ---------------------------------------------------------------------------


def _make_check(
    check_id: str,
    candidate_id: str,
    quantity: str,
    unit: str,
    formula_a_desc: str,
    formula_b_desc: str,
    value_a: float,
    value_b: float,
    notes: str = "",
) -> DualFormulaCheck:
    denom = max(abs(value_a), abs(value_b), 1.0e-300)
    rel_diff = abs(value_a - value_b) / denom
    chk = DualFormulaCheck(
        check_id=check_id,
        candidate_id=candidate_id,
        quantity=quantity,
        unit=unit,
        formula_a_desc=formula_a_desc,
        formula_b_desc=formula_b_desc,
        value_a=value_a,
        value_b=value_b,
        rel_diff=rel_diff,
        notes=notes,
    )
    validate_dual_formula_check(chk)
    return chk


def compute_independent_recomputations() -> tuple[list[DualFormulaCheck], dict[str, Any]]:
    """Recompute every derived physical quantity via two independent algebraic formulas."""
    checks: list[DualFormulaCheck] = []

    # Derived Planck quantities
    l_p_unred = math.sqrt(HBAR_SI * G_SI / (C_SI**3))
    l_p_red = math.sqrt(8.0 * math.pi * HBAR_SI * G_SI / (C_SI**3))
    t_p = math.sqrt(HBAR_SI * G_SI / (C_SI**5))
    m_p_planck = math.sqrt(HBAR_SI * C_SI / G_SI)
    h0_s_inv = (H0_PLANCK18_KM_S_MPC * 1_000.0) / MPC_M
    r_hubble = C_SI / h0_s_inv
    r_ds = r_hubble / math.sqrt(OMEGA_LAMBDA_PLANCK18)

    # --- Candidate A: GQuEST 5 m peak ASD, strain ASD, QUEST 2025 ratio ---
    # Exact CODATA reduced Planck length
    l_gquest = 5.0
    s_l_5m_a = (1.0 * l_p_red * (l_gquest**2)) / (8.0 * (math.pi**2) * C_SI)
    var_5m = (1.0 * l_p_red * l_gquest) / (4.0 * math.pi)
    t_light_5m = l_gquest / (2.0 * math.pi * C_SI)
    s_l_5m_b = var_5m * t_light_5m
    checks.append(
        _make_check(
            check_id="cand_a_gquest_5m_peak_asd_codata",
            candidate_id="A",
            quantity="GQuEST 5 m peak displacement ASD at alpha=1 (CODATA l_p)",
            unit="m / sqrt(Hz)",
            formula_a_desc="sqrt(alpha * l_p * L^2 / (8 * pi^2 * c))",
            formula_b_desc="sqrt((alpha * l_p * L / (4 * pi)) * (L / (2 * pi * c)))",
            value_a=math.sqrt(s_l_5m_a),
            value_b=math.sqrt(s_l_5m_b),
            notes="Matches arXiv:2404.07524 Eq. (3) printed 2.9e-22 m/sqrt(Hz)",
        )
    )

    # Printed l_p = 8.1e-35 m (GeontropicInterferometry.lean exact parity)
    s_l_5m_pr_a = (1.0 * LP_GQUEST_PRINTED_M * (l_gquest**2)) / (8.0 * (math.pi**2) * C_SI)
    s_l_5m_pr_b = ((1.0 * LP_GQUEST_PRINTED_M * l_gquest) / (4.0 * math.pi)) * (
        l_gquest / (2.0 * math.pi * C_SI)
    )
    checks.append(
        _make_check(
            check_id="cand_a_gquest_5m_peak_asd_printed_lp",
            candidate_id="A",
            quantity="GQuEST 5 m peak displacement ASD at alpha=1 (printed l_p=8.1e-35 m)",
            unit="m / sqrt(Hz)",
            formula_a_desc="sqrt(l_p_printed * L^2 / (8 * pi^2 * c))",
            formula_b_desc="sqrt(pixellonVariance * L / (2 * pi * c))",
            value_a=math.sqrt(s_l_5m_pr_a),
            value_b=math.sqrt(s_l_5m_pr_b),
            notes="Falls inside GeontropicInterferometry.lean interval [2.85e-22, 2.95e-22]",
        )
    )

    # QUEST 2025 PSD ratio at L = 1.83 m
    l_quest = 1.83
    quest_asd = 3.0e-20
    s_l_quest_pr = (1.0 * LP_GQUEST_PRINTED_M * (l_quest**2)) / (8.0 * (math.pi**2) * C_SI)
    quest_psd_ratio_a = (quest_asd**2) / s_l_quest_pr
    quest_psd_ratio_b = ((quest_asd / l_quest) ** 2) / (
        LP_GQUEST_PRINTED_M / (8.0 * (math.pi**2) * C_SI)
    )
    checks.append(
        _make_check(
            check_id="cand_a_quest_2025_psd_ratio",
            candidate_id="A",
            quantity="QUEST 2025 nominal displacement PSD / alpha=1 peak PSD (L=1.83 m)",
            unit="dimensionless",
            formula_a_desc="ASD_QUEST^2 / S_L(alpha=1, 1.83 m)",
            formula_b_desc="(ASD_QUEST / L)^2 / S_h(alpha=1)",
            value_a=quest_psd_ratio_a,
            value_b=quest_psd_ratio_b,
            notes="Inside GeontropicInterferometry.lean proved band (75000, 82000); amplitude ratio ~280.2x",
        )
    )

    checks.append(
        _make_check(
            check_id="cand_a_reduced_vs_unreduced_lp_sq_ratio",
            candidate_id="A",
            quantity="Squared ratio (l_p_reduced / l_P_unreduced)^2",
            unit="dimensionless",
            formula_a_desc="(sqrt(8*pi*hbar*G/c^3) / sqrt(hbar*G/c^3))^2",
            formula_b_desc="8 * pi",
            value_a=(l_p_red / l_p_unred) ** 2,
            value_b=8.0 * math.pi,
            notes="Matches GeontropicInterferometry.reduced_vs_unreduced_planck_length_square_ratio (25.1..25.2)",
        )
    )

    # --- Candidate B: Baryon white-noise CSL heating rates vs |xi_b| ---
    lambda_bar_p = HBAR_SI / (M_PROTON_SI * C_SI)
    majorana_rate = 0.494  # s^-1 m^-2 (95% CL, arXiv:2202.01343)
    xenon_90_rate = 3.0e-3  # s^-1 m^-2 (90% CL, arXiv:2506.05507)
    xenon_95_rate = 3.7e-3  # s^-1 m^-2 (95% CL, arXiv:2506.05507)

    xi_maj_a = (3.0 * (HBAR_SI**2) * majorana_rate) / (4.0 * (M_PROTON_SI**2) * (C_SI**2))
    xi_maj_b = 0.75 * (lambda_bar_p**2) * majorana_rate
    checks.append(
        _make_check(
            check_id="cand_b_csl_majorana_95cl_xi",
            candidate_id="B",
            quantity="Majorana 95% CL white-noise CSL baryon heating rate |xi_CSL| (wrong sign for +Lambda)",
            unit="s^-1",
            formula_a_desc="3 * hbar^2 * (lambda/r_C^2) / (4 * m_p^2 * c^2)",
            formula_b_desc="(3/4) * (hbar / (m_p * c))^2 * (lambda/r_C^2)",
            value_a=xi_maj_a,
            value_b=xi_maj_b,
            notes="3.94% of ASSUME-3b |xi_b| (3.81% of arXiv:1604.04183 4.3e-31 s^-1), opposite sign",
        )
    )

    xi_xen95_a = (3.0 * (HBAR_SI**2) * xenon_95_rate) / (4.0 * (M_PROTON_SI**2) * (C_SI**2))
    xi_xen95_b = 0.75 * (lambda_bar_p**2) * xenon_95_rate
    checks.append(
        _make_check(
            check_id="cand_b_csl_xenonnt_95cl_xi",
            candidate_id="B",
            quantity="XENONnT SR0 95% CL white-noise CSL baryon heating rate |xi_CSL| (wrong sign)",
            unit="s^-1",
            formula_a_desc="3 * hbar^2 * (lambda/r_C^2)_95 / (4 * m_p^2 * c^2)",
            formula_b_desc="(3/4) * (hbar / (m_p * c))^2 * (lambda/r_C^2)_95",
            value_a=xi_xen95_a,
            value_b=xi_xen95_b,
            notes="0.0295% of ASSUME-3b |xi_b| (0.0285% of 4.3e-31 s^-1), opposite sign",
        )
    )

    xi_xen90_a = (3.0 * (HBAR_SI**2) * xenon_90_rate) / (4.0 * (M_PROTON_SI**2) * (C_SI**2))
    xi_xen90_b = 0.75 * (lambda_bar_p**2) * xenon_90_rate
    checks.append(
        _make_check(
            check_id="cand_b_csl_xenonnt_90cl_xi",
            candidate_id="B",
            quantity="XENONnT SR0 90% CL white-noise CSL baryon heating rate |xi_CSL| (wrong sign)",
            unit="s^-1",
            formula_a_desc="3 * hbar^2 * (lambda/r_C^2)_90 / (4 * m_p^2 * c^2)",
            formula_b_desc="(3/4) * (hbar / (m_p * c))^2 * (lambda/r_C^2)_90",
            value_a=xi_xen90_a,
            value_b=xi_xen90_b,
            notes="0.0239% of ASSUME-3b |xi_b|, opposite sign",
        )
    )

    # --- Candidate C: f(R) = R + (a_2/2) R^2 at |alpha| = 1/3 ---
    hbar_c_ev_m = (HBAR_SI * C_SI) / E_CHARGE_SI
    lam_eot = 54.0e-6  # m (Eot-Wash 2020 at |alpha|=1/3, 95% CL, arXiv:2002.11761 Fig. 5)
    lam_hust = 57.5e-6  # m (HUST-2020 at |alpha|=1/3, 95% CL, arXiv:2002.11761 Fig. 5 / 2605.18212)

    a2_eot_a = (lam_eot**2) / 3.0
    m0_eot_ev_a = (HBAR_SI / (lam_eot * C_SI)) * (C_SI**2) / E_CHARGE_SI
    m0_eot_ev_b = hbar_c_ev_m / lam_eot
    a2_eot_b = ((hbar_c_ev_m / m0_eot_ev_b) ** 2) / 3.0
    checks.append(
        _make_check(
            check_id="cand_c_eotwash_a2_at_one_third",
            candidate_id="C",
            quantity="Eot-Wash 2020 upper bound on |a_2| at |alpha|=1/3 (lambda_R < 54.0 um, 95% CL)",
            unit="m^2",
            formula_a_desc="lambda_R^2 / 3",
            formula_b_desc="((hbar * c / e) / m_0_eV)^2 / 3",
            value_a=a2_eot_a,
            value_b=a2_eot_b,
            notes="a = |a_2|/2 < 4.86e-10 m^2; >2x tighter than 2007 bound ~2e-9 m^2 in arXiv:1104.0819",
        )
    )
    checks.append(
        _make_check(
            check_id="cand_c_eotwash_scalaron_mass_mev",
            candidate_id="C",
            quantity="Eot-Wash 2020 lower bound on scalaron mass m_0 at |alpha|=1/3 (95% CL)",
            unit="meV",
            formula_a_desc="(hbar / (lambda_R * c)) * c^2 / e * 1e3",
            formula_b_desc="((hbar * c) / e) / lambda_R * 1e3",
            value_a=m0_eot_ev_a * 1.0e3,
            value_b=m0_eot_ev_b * 1.0e3,
            notes="m_0 > 3.654 meV",
        )
    )

    a2_hust_a = (lam_hust**2) / 3.0
    m0_hust_ev_b = hbar_c_ev_m / lam_hust
    a2_hust_b = ((hbar_c_ev_m / m0_hust_ev_b) ** 2) / 3.0
    checks.append(
        _make_check(
            check_id="cand_c_hust2020_a2_at_one_third",
            candidate_id="C",
            quantity="HUST-2020 upper bound on |a_2| at |alpha|=1/3 (lambda_R < 57.5 um, 95% CL)",
            unit="m^2",
            formula_a_desc="lambda_R_HUST^2 / 3",
            formula_b_desc="((hbar * c / e) / m_0_HUST_eV)^2 / 3",
            value_a=a2_hust_a,
            value_b=a2_hust_b,
            notes="m_0 > 3.432 meV; corroborates Eot-Wash 2020 within 14% (13.4% higher)",
        )
    )

    # ASSUME-7 exact Lee et al. 2020 PRL 124, 101101 Supplemental Material p. 7 strength-1/3 grid rows
    alpha_lee56_a = (EOTWASH2020_LAMBDA_TWOSIDED_ONE_THIRD_M**2) / 3.0
    alpha_lee56_b = 3136.0 / 3.0e12
    m0_lee56_mev = (hbar_c_ev_m / EOTWASH2020_LAMBDA_TWOSIDED_ONE_THIRD_M) * 1.0e3
    checks.append(
        _make_check(
            check_id="cand_c_lee2020_supp_56um_twosided_alpha",
            candidate_id="C",
            quantity="Lee et al. 2020 Supp. Mat. p. 7 two-sided |alpha95|=0.30 < 1/3 bound on alpha (56 um)",
            unit="m^2",
            formula_a_desc="lambda_56^2 / 3",
            formula_b_desc="3136 / (3 * 10^12)",
            value_a=alpha_lee56_a,
            value_b=alpha_lee56_b,
            notes="Matches HigherCurvatureWeakFieldYukawa.lean exact bound 3136/3 x 10^-12 m^2 (~1.045e-9 m^2, m_0 >= 3.52 meV)",
        )
    )

    alpha_lee63_a = (EOTWASH2020_LAMBDA_POS_ONE_THIRD_M**2) / 3.0
    alpha_lee63_b = 1323.0 / 1.0e12
    m0_lee63_mev = (hbar_c_ev_m / EOTWASH2020_LAMBDA_POS_ONE_THIRD_M) * 1.0e3
    checks.append(
        _make_check(
            check_id="cand_c_lee2020_supp_63um_pos_alpha",
            candidate_id="C",
            quantity="Lee et al. 2020 Supp. Mat. p. 7 positive +alpha95=0.251 < 1/3 bound on alpha (63 um)",
            unit="m^2",
            formula_a_desc="lambda_63^2 / 3",
            formula_b_desc="1323 / 10^12",
            value_a=alpha_lee63_a,
            value_b=alpha_lee63_b,
            notes="Matches HigherCurvatureWeakFieldYukawa.lean exact bound 1.323e-9 m^2 (m_0 >= 3.13 meV)",
        )
    )

    alpha_sep = 1.0e-9
    lam_sep_a = math.sqrt(3.0 * alpha_sep)
    lam_sep_b = math.exp(0.5 * math.log(3.0 * alpha_sep))
    checks.append(
        _make_check(
            check_id="cand_c_assume7_separator_alpha_1e9_range",
            candidate_id="C",
            quantity="Yukawa range sqrt(3*alpha) at ASSUME-7 separating witness alpha = 10^-9 m^2",
            unit="m",
            formula_a_desc="sqrt(3 * 1e-9)",
            formula_b_desc="exp(0.5 * ln(3 * 1e-9))",
            value_a=lam_sep_a,
            value_b=lam_sep_b,
            notes="54.772 um lies strictly between strength-1 limit 38.6 um and strength-1/3 grid rows 56/63 um",
        )
    )

    # --- Candidate D: Janse et al. (arXiv:2403.08912) benchmark FOM_D2 & 172 kDa Na ---
    m_gisler = 9.30e-15
    n_gisler = 2.79e11
    sqrt_sf_gisler = 9.60e-21
    sqrt_sa_gisler_exact = sqrt_sf_gisler / m_gisler
    fom_gisler_a = (sqrt_sa_gisler_exact**2) * n_gisler
    fom_gisler_b = ((sqrt_sf_gisler**2) / (m_gisler**2)) * n_gisler
    checks.append(
        _make_check(
            check_id="cand_d_janse_gisler22_fom_d2",
            candidate_id="D",
            quantity="Janse et al. tightest direct Earth FOM_D2 (Gisler '22 Si3N4 nanowire)",
            unit="m^2 s^-3",
            formula_a_desc="(sqrt(S_F) / m)^2 * N",
            formula_b_desc="(S_F / m^2) * N",
            value_a=fom_gisler_a,
            value_b=fom_gisler_b,
            notes="Matches arXiv:2403.08912 Table I printed 2.98e-1 m^2 s^-3 within 3-digit rounding",
        )
    )

    # 172 kDa Na mass conversion (arXiv:2507.21211)
    m_na_172kda_a = 172_000.0 * AMU_SI
    m_na_172kda_b = (172.0 * 1.0e3) * (1.0 / (6.022_140_76e23 * 1.0e3)) * (
        AMU_SI * 6.022_140_76e26
    )
    checks.append(
        _make_check(
            check_id="cand_d_na_172kda_mass_kg",
            candidate_id="D",
            quantity="Mean mass of 172 kDa Na nanoparticles (arXiv:2507.21211)",
            unit="kg",
            formula_a_desc="172000 * u",
            formula_b_desc="(172 kg/mol / N_A) * (u * N_A * 1e3)",
            value_a=m_na_172kda_a,
            value_b=m_na_172kda_b,
            notes="~2.86e-22 kg (~286x heavier than 1e-24 kg fullerenes)",
        )
    )

    # --- Candidate E: Single-sprinkling causal-set smearing floor ---
    lk_35_a = (l_p_unred**0.4) * (r_hubble**0.6)
    lk_35_b = math.exp(0.4 * math.log(l_p_unred) + 0.6 * math.log(r_hubble))
    checks.append(
        _make_check(
            check_id="cand_e_single_point_smearing_alpha_3_5",
            candidate_id="E",
            quantity="Single-point cosmological curvature smearing floor l_P^(2/5) * R_H^(3/5) (alpha=3/5)",
            unit="m",
            formula_a_desc="l_P^(2/5) * R_H^(3/5)",
            formula_b_desc="exp((2/5)*ln(l_P) + (3/5)*ln(R_H))",
            value_a=lk_35_a,
            value_b=lk_35_b,
            notes="Planck 2018 R_H = c/H_0 = 1.373e26 m gives 58.35 m; R_dS = R_H/sqrt(Omega_L) gives 65.38 m",
        )
    )

    lk_23_a = (l_p_unred ** (1.0 / 3.0)) * (r_hubble ** (2.0 / 3.0))
    lk_23_b = math.exp((1.0 / 3.0) * math.log(l_p_unred) + (2.0 / 3.0) * math.log(r_hubble))
    checks.append(
        _make_check(
            check_id="cand_e_single_point_smearing_lean_alpha_2_3",
            candidate_id="E",
            quantity="Single-point smearing floor at old alpha=2/3 boundary l_P^(1/3) * R_H^(2/3) (Planck 2018)",
            unit="m",
            formula_a_desc="l_P^(1/3) * R_H^(2/3)",
            formula_b_desc="exp((1/3)*ln(l_P) + (2/3)*ln(R_H))",
            value_a=lk_23_a,
            value_b=lk_23_b,
            notes="6.73e5 m (~673 km) with Planck 2018 R_H; supersedes to 58.3 m at ASSUME-5 sharp alpha=3/5 edge",
        )
    )

    lk_35_assume5_a = (LP_UNREDUCED_LEAN_M**0.4) * (RH_ASSUME5_LEAN_M**0.6)
    lk_35_assume5_b = math.exp(0.4 * math.log(LP_UNREDUCED_LEAN_M) + 0.6 * math.log(RH_ASSUME5_LEAN_M))
    checks.append(
        _make_check(
            check_id="cand_e_assume5_hardcoded_smearing_3_5",
            candidate_id="E",
            quantity="ASSUME-5 witness scale l_P^(2/5) * R_H^(3/5) (hardcoded 1.616255e-35 m, 1.37e26 m)",
            unit="m",
            formula_a_desc="planckLengthSI^(2/5) * hubbleRadiusSI^(3/5)",
            formula_b_desc="exp(0.4 * ln(planckLengthSI) + 0.6 * ln(hubbleRadiusSI))",
            value_a=lk_35_assume5_a,
            value_b=lk_35_assume5_b,
            notes="58.27 m inside SingleSetSmearingThreshold.witness_single_set_smearing_threshold band (58, 59) m",
        )
    )

    lk_23_assume5_a = (LP_UNREDUCED_LEAN_M ** (1.0 / 3.0)) * (RH_ASSUME5_LEAN_M ** (2.0 / 3.0))
    lk_23_assume5_b = math.exp(
        (1.0 / 3.0) * math.log(LP_UNREDUCED_LEAN_M) + (2.0 / 3.0) * math.log(RH_ASSUME5_LEAN_M)
    )
    checks.append(
        _make_check(
            check_id="cand_e_assume5_hardcoded_smearing_2_3",
            candidate_id="E",
            quantity="ASSUME-5 witness old 2/3 scale l_P^(1/3) * R_H^(2/3) (hardcoded constants)",
            unit="m",
            formula_a_desc="planckLengthSI^(1/3) * hubbleRadiusSI^(2/3)",
            formula_b_desc="exp((1/3) * ln(planckLengthSI) + (2/3) * ln(hubbleRadiusSI))",
            value_a=lk_23_assume5_a,
            value_b=lk_23_assume5_b,
            notes="671.9 km inside SingleSetSmearingThreshold.witness_single_set_smearing_threshold band (671000, 672000) m",
        )
    )

    # --- Candidate F1: Pairwise LOCC (KTM) minimum decoherence rate ---
    c_ktm = 0.47
    m_rb87 = M_RB87_AMU * AMU_SI
    dx_54cm = 0.54
    g_earth = GM_EARTH_SI / (R_EARTH_SI**2)
    gamma_ktm_a = c_ktm * (GM_EARTH_SI * m_rb87 / (HBAR_SI * (R_EARTH_SI**3))) * (dx_54cm**2)
    gamma_ktm_b = c_ktm * (g_earth / R_EARTH_SI) * (m_rb87 * (dx_54cm**2) / HBAR_SI)
    checks.append(
        _make_check(
            check_id="cand_f1_ktm_rb87_54cm_decoherence_rate",
            candidate_id="F1",
            quantity="Pairwise LOCC minimum decoherence rate Gamma_KTM for 87Rb at dx=54 cm (C=0.47)",
            unit="s^-1",
            formula_a_desc="C * (G * M_earth * m_Rb / (hbar * R_earth^3)) * dx^2",
            formula_b_desc="C * (g_earth / R_earth) * (m_Rb * dx^2 / hbar)",
            value_a=gamma_ktm_a,
            value_b=gamma_ktm_b,
            notes="Excluded by 87Rb interferometry (visibilities exceed ceiling by 2.5 to 1e18x, arXiv:1612.07735)",
        )
    )

    # --- Candidate F2: Relational optimal-clock energy decoherence ---
    t_lab_hr = 1.0e4  # s
    e_p_ev = math.sqrt(HBAR_SI * (C_SI**5) / G_SI) / E_CHARGE_SI
    de_gpp_a = (HBAR_SI * (t_p ** (-2.0 / 3.0)) * (t_lab_hr ** (-1.0 / 3.0))) / E_CHARGE_SI
    de_gpp_b = e_p_ev * math.exp((-1.0 / 3.0) * math.log(t_lab_hr / t_p))
    checks.append(
        _make_check(
            check_id="cand_f2_gpp_clock_required_delta_e_ev",
            candidate_id="F2",
            quantity="Required coherent energy splitting Delta E for O(1) clock decoherence over T=1e4 s",
            unit="eV",
            formula_a_desc="hbar * t_P^(-2/3) * T^(-1/3) / e",
            formula_b_desc="E_P_eV * exp((-1/3) * ln(T / t_P))",
            value_a=de_gpp_a,
            value_b=de_gpp_b,
            notes="~2.14e12 eV (exact unit-prefactor exponent; arXiv:gr-qc/0603090 Sec. IV quotes ~1e10 eV scale)",
        )
    )

    # --- Candidate F3: Two-oscillator classical-gravity heating floor ---
    rho_osmium = 2.26e4  # kg m^-3 (arXiv:2501.13030 Table I)
    f_torsion = 1.0e-4  # Hz (Omega / (2*pi) = 0.1 mHz)
    omega_torsion = 2.0 * math.pi * f_torsion
    beta_sep = 1.0
    t_cryo = 0.01  # K (10 mK)
    r_sub = 0.01  # 1% thermal subtraction

    gamma_g_a = (math.pi * G_SI * rho_osmium) / (12.0 * (beta_sep**3) * omega_torsion)
    gamma_g_b = (G_SI * rho_osmium) / (24.0 * (beta_sep**3) * f_torsion)
    checks.append(
        _make_check(
            check_id="cand_f3_osmium_heating_floor_hz",
            candidate_id="F3",
            quantity="Parameter-free minimum phonon heating rate Gamma_G for osmium at 0.1 mHz, beta=1",
            unit="s^-1",
            formula_a_desc="pi * G * rho / (12 * beta^3 * Omega)",
            formula_b_desc="G * rho / (24 * beta^3 * f)",
            value_a=gamma_g_a,
            value_b=gamma_g_b,
            notes="6.285e-4 s^-1 (~0.63 mHz; matches arXiv:2501.13030 Eq. (149) printed 0.6 mHz)",
        )
    )

    q_req_eq150_a = (r_sub * KB_SI * t_cryo) / (HBAR_SI * gamma_g_a)
    q_req_eq150_b = (24.0 * (beta_sep**3) * f_torsion * r_sub * KB_SI * t_cryo) / (
        HBAR_SI * G_SI * rho_osmium
    )
    checks.append(
        _make_check(
            check_id="cand_f3_osmium_required_q_factor",
            candidate_id="F3",
            quantity="Required mechanical Q at T=10 mK, r=0.01 (Gamma_G = r * k_B * T / (hbar * Q))",
            unit="dimensionless",
            formula_a_desc="r * k_B * T / (hbar * Gamma_G)",
            formula_b_desc="24 * beta^3 * f * r * k_B * T / (hbar * G * rho)",
            value_a=q_req_eq150_a,
            value_b=q_req_eq150_b,
            notes="2.08e10 (matches arXiv:2501.13030 Table I printed Q = 2e10; >2e4x above demonstrated Q ~ 1e6)",
        )
    )

    # --- Dead Row D2: Logarithm of horizon area 4 * l_P^2 / A for 1 M_sun BH ---
    r_s_sun = (2.0 * GM_SUN_SI) / (C_SI**2)
    area_1msun = 4.0 * math.pi * (r_s_sun**2)
    m_sun_kg = GM_SUN_SI / G_SI
    log_shift_a = (4.0 * (l_p_unred**2)) / area_1msun
    log_shift_b = (1.0 / (4.0 * math.pi)) * ((m_p_planck / m_sun_kg) ** 2)
    checks.append(
        _make_check(
            check_id="dead_d2_log_area_1msun_shift",
            candidate_id="D2",
            quantity="Log-area fractional shift 4 * l_P^2 / A for 1 M_sun Schwarzschild black hole (gamma_log=1)",
            unit="dimensionless",
            formula_a_desc="4 * l_P^2 / (4 * pi * (2 * GM_sun / c^2)^2)",
            formula_b_desc="(1 / (4 * pi)) * (m_P / M_sun)^2",
            value_a=log_shift_a,
            value_b=log_shift_b,
            notes="9.53e-78 (~1e-77), >72 orders below Cassini PPN gamma uncertainty 2.3e-5",
        )
    )

    # --- Sensitivity Matrix (forge-campaign.md Rule 4) ---
    lam_eot_alpha1 = 38.6e-6  # m (Eot-Wash 2020 at |alpha|=1, NOT 1/3)
    lk_35_rds = (l_p_unred**0.4) * (r_ds**0.6)
    lk_35_lpred = (l_p_red**0.4) * (r_hubble**0.6)
    xi_maj_amu = (3.0 * (HBAR_SI**2) * majorana_rate) / (4.0 * (AMU_SI**2) * (C_SI**2))
    xi_maj_sys = (3.0 * (HBAR_SI**2) * 0.509) / (4.0 * (M_PROTON_SI**2) * (C_SI**2))
    lhc_2p5_tev_m = hbar_c_ev_m / 2.5e12
    lhc_3p0_tev_m = hbar_c_ev_m / 3.0e12

    sensitivities: dict[str, Any] = {
        "derived_planck_and_cosmo_scales": {
            "l_P_unreduced_m": l_p_unred,
            "l_p_reduced_codata_m": l_p_red,
            "l_p_reduced_gquest_printed_m": LP_GQUEST_PRINTED_M,
            "t_P_s": t_p,
            "m_P_kg": m_p_planck,
            "H0_s_inv": h0_s_inv,
            "R_H_m": r_hubble,
            "R_dS_m": r_ds,
            "r_s_1msun_m": r_s_sun,
            "A_1msun_m2": area_1msun,
        },
        "cand_a_lp_convention_sensitivity": {
            "gquest_5m_asd_codata_m_rtHz": math.sqrt(s_l_5m_a),
            "gquest_5m_asd_printed_8p1e35_m_rtHz": math.sqrt(s_l_5m_pr_a),
            "rel_shift_printed_vs_codata": abs(math.sqrt(s_l_5m_pr_a) - math.sqrt(s_l_5m_a))
            / math.sqrt(s_l_5m_a),
            "strain_asd_alpha1_printed_rtHz_inv": math.sqrt(
                LP_GQUEST_PRINTED_M / (8.0 * (math.pi**2) * C_SI)
            ),
            "quest_2025_amplitude_ratio_printed": math.sqrt(quest_psd_ratio_a),
        },
        "cand_b_csl_shares_and_sensitivity": {
            "majorana_95cl_share_vs_assume3b_signed": -xi_maj_a / ASSUME3B_BARYON_XI_HADRON_S_INV,
            "majorana_95cl_share_vs_1604_signed": -xi_maj_a / JPS_1604_BARYON_XI_HADRON_S_INV,
            "majorana_plus1sigma_sys_share_vs_assume3b_signed": -xi_maj_sys
            / ASSUME3B_BARYON_XI_HADRON_S_INV,
            "majorana_amu_share_vs_assume3b_signed": -xi_maj_amu / ASSUME3B_BARYON_XI_HADRON_S_INV,
            "xenonnt_95cl_share_vs_assume3b_signed": -xi_xen95_a / ASSUME3B_BARYON_XI_HADRON_S_INV,
            "xenonnt_90cl_share_vs_assume3b_signed": -xi_xen90_a / ASSUME3B_BARYON_XI_HADRON_S_INV,
            "xenonnt_95cl_improvement_factor_over_majorana": majorana_rate / xenon_95_rate,
            "sign_note": "Negative signed share denotes matter energy GAIN (Delta_Lambda < 0, opposite to Lambda_obs > 0)",
        },
        "cand_c_alpha_reading_sensitivity": {
            "eotwash_at_alpha_one_third_lambda_m": lam_eot,
            "eotwash_at_alpha_one_third_abs_a2_m2": a2_eot_a,
            "eotwash_at_alpha_one_third_a_starobinsky_m2": a2_eot_a / 2.0,
            "eotwash_at_alpha_one_third_m0_mev": m0_eot_ev_a * 1.0e3,
            "lee2020_supp_56um_twosided_lambda_m": EOTWASH2020_LAMBDA_TWOSIDED_ONE_THIRD_M,
            "lee2020_supp_56um_twosided_alpha_m2": alpha_lee56_a,
            "lee2020_supp_56um_twosided_m0_mev": m0_lee56_mev,
            "lee2020_supp_63um_pos_lambda_m": EOTWASH2020_LAMBDA_POS_ONE_THIRD_M,
            "lee2020_supp_63um_pos_alpha_m2": alpha_lee63_a,
            "lee2020_supp_63um_pos_m0_mev": m0_lee63_mev,
            "assume7_separator_alpha_1e9_range_m": lam_sep_a,
            "berry_gair_2011_abs_a2_m2": BERRY_GAIR_2011_A2_BOUND_M2,
            "hust2020_at_alpha_one_third_lambda_m": lam_hust,
            "hust2020_at_alpha_one_third_abs_a2_m2": a2_hust_a,
            "hust2020_at_alpha_one_third_m0_mev": m0_hust_ev_b * 1.0e3,
            "misread_at_alpha_one_lambda_m": lam_eot_alpha1,
            "misread_at_alpha_one_abs_a2_m2": (lam_eot_alpha1**2) / 3.0,
            "overtightening_factor_if_misread_at_alpha_one": a2_eot_a
            / ((lam_eot_alpha1**2) / 3.0),
            "overtightening_factor_lee56_vs_alpha_one": alpha_lee56_a
            / ((lam_eot_alpha1**2) / 3.0),
            "convention_note": (
                "ASSUME-7 coupling alpha (lambda = sqrt(3*alpha)) equals a_2 in Berry & Gair 2011 "
                "(f(R) = R + (a_2/2) R^2, PRD 83, 104022) and 2*a in Starobinsky convention (R + a R^2)."
            ),
        },
        "cand_d_janse_key_rows": {
            "gisler22_direct_nanowire_fom_m2_s3": fom_gisler_a,
            "armano18_lpf_diff_fom_m2_s3": ((3.35e-15 / 1.93) ** 2) * 5.89e24,
            "asenbaum17_rb_diff_fom_m2_s3": ((7.08e-28 / 1.44e-19) ** 2) * 1.00e6,
            "cavendish1798_baseline_fom_m2_s3": 1.0e14,
            "direct_improvement_decades_over_cavendish": math.log10(1.0e14 / fom_gisler_a),
            "na_172kda_mass_ratio_over_1e24kg_fullerene": m_na_172kda_a / 1.0e-24,
            "assume4b_recomputation_status": "PENDING CLAUDE RECOMPUTATION",
        },
        "cand_e_smearing_sensitivity": {
            "lk_alpha_3_5_R_H_unred_m": lk_35_a,
            "lk_alpha_3_5_assume5_hardcoded_m": lk_35_assume5_a,
            "lk_alpha_3_5_R_dS_unred_m": lk_35_rds,
            "lk_alpha_3_5_R_H_red_lp_m": lk_35_lpred,
            "lk_alpha_2_3_lean_proved_R_H_m": lk_23_a,
            "lk_alpha_2_3_assume5_hardcoded_m": lk_23_assume5_a,
            "assume5_upright_hubble_diamond_lower_bound_m": 10.0,
            "analytic_lhc_8tev_2p5tev_length_m": lhc_2p5_tev_m,
            "analytic_lhc_8tev_3p0tev_length_m": lhc_3p0_tev_m,
            "non_analytic_transfer_valid": False,
            "non_analytic_transfer_note": (
                "Continuum optomechanical (Belenchia et al. PRL 116, 161303, arXiv:1512.02083) and "
                "LHC exponential-propagator (arXiv:1407.3331) bounds test analytic continuum nonlocal "
                "wave equations and do NOT transfer directly to non-analytic retarded causal-set Box_rho "
                "without a separate argument (branch cut k^2 <= 0; sole author Alessio Belenchia "
                "arXiv:1512.08485; arXiv:1611.07959 Eq. (2); arXiv:1605.03973 Eq. (4))."
            ),
        },
        "cand_f1_f2_f3_benchmarks": {
            "f1_rb87_54cm_gamma_s_inv": gamma_ktm_a,
            "f1_rb87_8p2cm_gamma_s_inv": c_ktm
            * (GM_EARTH_SI * m_rb87 / (HBAR_SI * (R_EARTH_SI**3)))
            * (0.082**2),
            "f2_clock_required_delta_e_ev_t1e4s": de_gpp_a,
            "f3_osmium_gamma_g_s_inv": gamma_g_a,
            "f3_osmium_q_req_r1_no_subtraction": (KB_SI * t_cryo) / (HBAR_SI * gamma_g_a),
            "f3_osmium_q_req_r0p01_1pct_subtraction": q_req_eq150_a,
            "f3_gap_factor_over_demo_q_1e6": q_req_eq150_a / 1.0e6,
        },
        "dead_d2_cassini_comparison": {
            "log_area_shift_1msun": log_shift_a,
            "cassini_ppn_gamma_uncertainty": CASSINI_PPN_GAMMA_UNC,
            "decades_below_cassini": math.log10(CASSINI_PPN_GAMMA_UNC / log_shift_a),
        },
    }

    return checks, sensitivities


# ---------------------------------------------------------------------------
# Canonical Master Table Construction
# ---------------------------------------------------------------------------


def build_core_candidates(sensitivities: Mapping[str, Any]) -> list[CandidateRecord]:
    """Construct the locked Core 5 candidate rows (A, B, C, D, E)."""
    ca = sensitivities["cand_a_lp_convention_sensitivity"]
    cb = sensitivities["cand_b_csl_shares_and_sensitivity"]
    cc = sensitivities["cand_c_alpha_reading_sensitivity"]
    cd = sensitivities["cand_d_janse_key_rows"]
    ce = sensitivities["cand_e_smearing_sensitivity"]

    return [
        CandidateRecord(
            candidate_id="A",
            tier="core",
            name="Horizon entropy variance equals mean (Verlinde-Zurek / GQuEST)",
            assumption_short="Var(-log rho) = <-log rho> = S on a local horizon or causal diamond",
            information_reading=(
                "Modular Hamiltonian K = -log rho obeys Var_rho(K) = <K> = S; ASSUME-2a separates "
                "this from S = A/(4G) because microstate count d permits both V/S -> 0 and V/S -> 1."
            ),
            extra_assumptions=(
                "Var_rho(-log rho) = S on a horizon/causal diamond (independent of S = A/(4G), ASSUME-2a)",
                "4D flat-space finite causal-diamond holography (arXiv:1902.08207 Sec. 3 Postulate 1)",
                "Stochastic operator gravitational backreaction Phi_hat ~ Delta K_hat (arXiv:1911.02018 Eq. (67))",
                "Quadratic horizon-shift and 4-point-to-2-point factorization <delta L^2> ~ l_p L (arXiv:1911.02018 Eqs. (82)-(87))",
                "Local isotropic breathing-mode pixellon metric with c_s = 1/sqrt(3) (arXiv:2404.07524 Eq. (1); arXiv:2209.07543 Eqs. (23)-(26))",
                "High-occupation thermal Bose-Einstein pixellon state with unfixed alpha = 6*pi*a (arXiv:2209.07543 Eqs. (16)-(21), (65))",
                "Long-range low-l transverse angular coherence (arXiv:1902.08207 Sec. 7; arXiv:2312.06757)",
                "Ad hoc IR cutoff regulator at c/L and coherent Fabry-Perot accumulation (arXiv:2209.07543 Sec. IV.C-D)",
            ),
            has_free_constant=True,
            changed_equation_and_lean=(
                "No modified Einstein equation in Lean; two arithmetic/QI modules on PhysProof/main: "
                "PhysProof/Physics/QuantumGravity/EntropyFluctuationBound.lean "
                "(modularVariance_le_of_uniformEntropyGap, nearUniform_fluctuation_asymptotics, "
                "spikyUniformState_gap_and_fluctuationRatio_tendsto_one, modularVariance_le_tailSplit, "
                "nearUniform_fluctuation_oneNat_asymptotics, spikyUniformStateParam_gap_and_fluctuationRatio_tendsto_c, "
                "entropy_fluctuation_sharp_oneNat_threshold; ASSUME-2a) and "
                "PhysProof/Validation/QuantumGravity/GeontropicInterferometry.lean "
                "(pixellonDisplacementPSD, gquest_eq3_5m_displacement_psd_in_published_interval, "
                "quest_2025_nominal_peak_ratio_band)."
            ),
            predicted_number_summary=(
                f"Benchmark alpha=1 with l_p=8.1e-35 m: GQuEST 5 m peak ASD = "
                f"{ca['gquest_5m_asd_printed_8p1e35_m_rtHz']:.3e} m/sqrt(Hz) "
                f"(CODATA l_p gives {ca['gquest_5m_asd_codata_m_rtHz']:.3e} m/sqrt(Hz); "
                f"strain ASD = {ca['strain_asd_alpha1_printed_rtHz_inv']:.3e} Hz^(-1/2) at "
                "f_pk ~ 15.6 MHz = 0.26 c / L per arXiv:2404.07524). "
                "arXiv:2404.07524 Sec. II.B treats alpha as a free O(1) parameter."
            ),
            measured_data_summary=(
                f"Published rough 3-sigma pixellon recasts (arXiv:2209.07543 Fig. 6; arXiv:2404.07524 Sec. II.C): "
                "Holometer alpha <= 0.7 with IR cutoff (<= 0.6 without); aLIGO O3 alpha <= 3 with IR cutoff "
                "(<= 0.1 without). QUEST 2025 (arXiv:2410.09175) 3e-20 m/sqrt(Hz) is "
                f"{ca['quest_2025_amplitude_ratio_printed']:.1f}x above alpha=1 ASD. "
                "Funded GQuEST projects 3-sigma alpha < 0.6 (60 h) and alpha < 0.1 (2160 h)."
            ),
            exclusion_status="excluded_benchmark_under_pressure",
            measured_bound_value=0.7,
            measured_bound_unit="alpha_upper_3sigma_holometer_with_ir_cutoff",
            q1_follows=False,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=False,
            verdict=(
                "fails at question 1 because reaching the interferometer PSD (arXiv:2404.07524 Eq. (3)) "
                "from Var(-log rho) = mean adds at least six non-informational physical assumptions beyond "
                "the map; also fails question 3 (free O(1) alpha and IR cutoff choice) and question 5 for "
                "the rigid alpha = 1 benchmark (Holometer 3-sigma alpha <= 0.7 with / 0.6 without IR cutoff; "
                "aLIGO O3 alpha <= 0.1 without IR cutoff)."
            ),
            citations=(
                CitationRef("arXiv:2404.07524", "Secs. II.A-C, IV.G, Eqs. (1)-(4), (19), Table I, pp. 2-3, 7, 10"),
                CitationRef("arXiv:2209.07543", "Secs. II, IV.C-D, Eqs. (16)-(26), (47), (58)-(65), Fig. 6, pp. 4, 10-13"),
                CitationRef("arXiv:1902.08207", "Sec. 3 Postulates 1-2, Sec. 7, Eqs. (16)-(29), pp. 2-5"),
                CitationRef("arXiv:1911.02018", "Secs. III.C, IV.A-D, Eqs. (57)-(87), pp. 17-23"),
                CitationRef("arXiv:2410.09175", "pp. 1, 3-5, Fig. 2 (QUEST 2025 initial run)"),
                CitationRef("arXiv:1703.08503", "pp. 4-5, Eq. (2), Figs. 2-3 (Holometer 704 h)"),
                CitationRef("arXiv:2312.06757", "Eqs. (26)-(27), p. 6 (astronomical blurring)"),
                CitationRef("arXiv:1807.07357", "Sec. 3.1, Eqs. (3.47)-(3.53)"),
                CitationRef("arXiv:1811.05382", "Sec. 1"),
                CitationRef("PhysProof/Physics/QuantumGravity/EntropyFluctuationBound.lean", "L315-L2253"),
                CitationRef("PhysProof/Validation/QuantumGravity/GeontropicInterferometry.lean", "L11-L296"),
            ),
            caveats=(
                "The bare quantum-information statement Var(-log rho) = S contradicts neither QM nor GR; "
                "only the full pixellon model with alpha > 0 contradicts GR + constant Lambda. "
                "Holometer/LIGO limits are phenomenological 3-sigma pixellon recasts."
            ),
            stage_note="Stage 2 final (ASSUME-2a sharp 1-nat threshold on PhysProof/main, ASSUME-2b, and SCOUT-2).",
        ),
        CandidateRecord(
            candidate_id="B",
            tier="core",
            name="Energy non-conservation leaking into Lambda (unimodular / trace-free gravity)",
            assumption_short="Relax local conservation (L19) with an integrable current dJ = 0 leaking into Lambda",
            information_reading=(
                "Unique candidate that removes an existing map assumption (L19: div T = 0) rather than "
                "adding a force; replacing L19 with an integrable flux current dJ = 0 lets lost matter/"
                "radiation energy accumulate in Lambda(t)."
            ),
            extra_assumptions=(
                "Replace exact local conservation (L19) with an integrable energy-flux current dJ = 0 "
                "feeding Lambda(t) (kinematic relaxation; predictive completion further needs a leak "
                "mechanism, start redshift z_max, and Lambda_{-infty} = 0)",
            ),
            has_free_constant=True,
            changed_equation_and_lean=(
                "G_ab + (Lambda_0 + eps*phi) g_ab = 8*pi*G T_ab iff local Clausius holds and "
                "8*pi*G * div T = eps * d phi: PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean "
                "(variable_lambda_iff_clausius_and_flux, variable_lambda_separates_from_gr, "
                "variable_lambda_separates_from_all_gr); FLRW exact integral Delta_Lambda = 8*pi*G * int xi*rho dt "
                "and growing/falling/zero-leak dust witnesses landed on PhysProof/main in "
                "PhysProof/Physics/Gravity/VariableLambdaEnergyLeak.lean "
                "(flrw_variable_lambda_integral_and_bounds, flrw_variable_lambda_witnesses_and_controls; ASSUME-3a)."
            ),
            predicted_number_summary=(
                "ASSUME-3b Planck 2018 four-sector xi_needed(z_max): baryons 4.159e-31 s^-1 at z_hadron=7e11 "
                "(7.621e-22 at z_rec, 7.278e-34 at z_ew; 1.05e12x span); photons 1.060e-21 (z_rec) to "
                "3.292e-45 s^-1 (z_ew; 3.22e23x span; causal-set n_gamma 6.894e-19 at z_rec); neutrinos "
                "1.533e-21 (z_rec) to 4.758e-45 s^-1 (z_ew); dark matter 1.421e-22 (z_rec) to 7.753e-32 s^-1 (z_hadron)."
            ),
            measured_data_summary=(
                f"Mechanism-specific bounds (NOT model-independent): white-noise CSL X-rays cap baryon "
                f"heating at {cb['majorana_95cl_share_vs_assume3b_signed']*100:.2f}% (Majorana 95% CL, arXiv:2202.01343) "
                f"and {cb['xenonnt_95cl_share_vs_assume3b_signed']*100:.4f}% (XENONnT SR0 95% CL, arXiv:2506.05507) "
                "with WRONG SIGN (energy gain -> Delta Lambda < 0). Causal-set post-decoupling photons allow "
                "<= +0.143% endothermic (-0.271% exothermic, arXiv:0810.5591); late-time unimodular steps allow "
                "<= +2.90% (arXiv:2211.07424). Planck+DESI DR2 IDE (arXiv:2503.23225, arXiv:2510.11363, "
                "arXiv:2404.15232) and DCDM (arXiv:2203.07440, 893.6x at z_rec) leave dark-matter, neutrino, "
                "and early-epoch leaks open."
            ),
            exclusion_status="split_by_mechanism",
            measured_bound_value=3.7e-3,
            measured_bound_unit="s^-1 m^-2 (XENONnT SR0 95% CL white-noise CSL lambda/r_C^2; mechanism-specific)",
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because neither information nor unimodular gravity fixes the leak "
                "rate xi (or coupling alpha), start redshift z_max (1e12x to 3e23x span), or initial "
                "constant Lambda_{-infty}; white-noise CSL fails on sign and size (-3.94% Majorana, "
                "-0.030% XENONnT SR0 95% CL), post-decoupling causal-set light allows <= 0.143%, while "
                "dark-matter, neutrino, and early-epoch leaks stay open."
            ),
            citations=(
                CitationRef("arXiv:1604.04183", "Eqs. (7), (10)-(15), pp. 2-3"),
                CitationRef("arXiv:1711.05183", "Eqs. (8), (13)-(15), pp. 3-4"),
                CitationRef("arXiv:2202.01343", "pp. 4-5 (Majorana Demonstrator 95% CL)"),
                CitationRef("arXiv:2506.05507", "pp. 4-5, Fig. 2, Eq. (S1) (XENONnT SR0)"),
                CitationRef("arXiv:2501.08971", "pp. 2, 4, Fig. 2 (LPF rotational noise)"),
                CitationRef("arXiv:astro-ph/9605054", "Table 2, pp. 24-27 (COBE/FIRAS)"),
                CitationRef("arXiv:2404.15232", "Table I, pp. 2, 5 (DESI DR1 + RSD)"),
                CitationRef("arXiv:2503.23225", "Sec. IV.A, Table II, pp. 4-5 (Planck + DESI DR2)"),
                CitationRef("arXiv:2510.11363", "Eqs. (1)-(3), Tables II-III, pp. 2-8"),
                CitationRef("arXiv:2203.07440", "DCDM lifetime 249.6 Gyr 95% CL"),
                CitationRef("arXiv:2211.07424", "Table 1 late-time unimodular step"),
                CitationRef("PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean", "L2289-L2494"),
                CitationRef("PhysProof/Physics/Gravity/VariableLambdaEnergyLeak.lean", "L458-L1172"),
            ),
            caveats=(
                "Q1 holds strictly for the kinematic relaxation of L19 (variable_lambda_iff_clausius_and_flux); "
                "predictive microphysical completion adds >1 non-informational choices (leak law, z_max, Lambda_{-infty}). "
                "Constant-xi early leaks (z_max >= 1e9) freeze before recombination (< 4e-7 post-recombination change). "
                "Every experimental bound is mechanism-specific, never model-independent."
            ),
            stage_note=(
                f"Stage 2 final (ASSUME-3a VariableLambdaEnergyLeak on PhysProof/main, ASSUME-3b raw JSON "
                f"sha256 {ASSUME3B_RAW_SHA256[:16]}..., and SCOUT-2 XENONnT SR0 / DESI DR2 updates)."
            ),
        ),
        CandidateRecord(
            candidate_id="C",
            tier="core",
            name="Curvature-dependent horizon entropy (f(R) = R + (a_2/2) R^2)",
            assumption_short="Horizon entropy density acquires a linear curvature term proportional to R",
            information_reading=(
                "Local horizon entropy generalizes S = eta * A to S = eta * (A + alpha * R * A) (Wald-type "
                "curvature dependence of entropy density, alpha = a_2 in Berry-Gair convention), yielding "
                "modified fourth-order field equations."
            ),
            extra_assumptions=(
                "Horizon entropy density carries a linear scalar-curvature correction proportional to alpha * R "
                "(higherCurvature_iff_modified_einstein)",
            ),
            has_free_constant=True,
            changed_equation_and_lean=(
                "Ric - (R/2)g + alpha * Q_fR + Lambda*g = 8*pi*G T: "
                "PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean "
                "(higherCurvature_iff_modified_einstein, higherCurvature_separates_from_gr) and "
                "ASSUME-7 PhysProof/Physics/Gravity/HigherCurvatureWeakFieldYukawa.lean (grade E0, "
                "5-mode blind-audited @ 3b5feac40): higherCurvature_linearized_from_solutions "
                "(+ curved witness higherCurvature_linearized_from_solutions_witness), "
                "staticIsotropic_linHigherCurvatureOp_eq, higherCurvature_static_spherical_yukawa_family, "
                "higherCurvature_static_dust_body_yukawa_strength (derives lambda = sqrt(3*alpha), cPhi = cPsi = GM, "
                "bPsi = -bPhi, and exact finite-body amplitude bPhi in [(1/3)GM, (1/3)GM * sinh(R_0/lambda)/(R_0/lambda)] "
                "squeezing to +1/3 as R_0 -> 0+ with zero hardcoded 3 in premises), and "
                "higherCurvature_yukawa_force_strength_relaxation_and_bounds (radial force relaxation for s = 1/3 < 1 "
                "and Lee 2020 Supplemental Material p. 7 strength-1/3 grid bounds)."
            ),
            predicted_number_summary=(
                "Compact static dust-body Yukawa amplitude squeezes to +1/3 of Newtonian gravity as R_0 -> 0+ "
                "(with zero hardcoded 3 in premises), at range lambda = sqrt(3*alpha), but information theory "
                "and horizon thermodynamics do not fix the coupling alpha (a_2) or scalaron mass m_0 = hbar/(lambda c)."
            ),
            measured_data_summary=(
                f"Read specifically at |alpha_Y| = 1/3 (95% CL): Lee et al. 2020 (arXiv:2002.11761, PRL 124, 101101) "
                f"Supplemental Material p. 7 discrete grid rows give 56 um two-sided (|alpha95|=0.30 < 1/3) -> "
                f"alpha <= 3136/3 x 10^-12 m^2 ({cc['lee2020_supp_56um_twosided_alpha_m2']:.3e} m^2, "
                f"m_0 >= {cc['lee2020_supp_56um_twosided_m0_mev']:.2f} meV) and 63 um positive signed (+alpha95=0.251 < 1/3) -> "
                f"alpha <= {cc['lee2020_supp_63um_pos_alpha_m2']:.3e} m^2 (m_0 >= {cc['lee2020_supp_63um_pos_m0_mev']:.2f} meV), "
                f"vs abstract strength-1 limit < 38.6 um (separating alpha = 10^-9 m^2 where sqrt(3*alpha) = "
                f"{cc['assume7_separator_alpha_1e9_range_m']*1e6:.2f} um); Fig. 5 bottom curve reading gives ~54.0 um "
                f"(|a_2| < {cc['eotwash_at_alpha_one_third_abs_a2_m2']:.2e} m^2) and HUST-2020 gives 57.5 um "
                f"(|a_2| < {cc['hust2020_at_alpha_one_third_abs_a2_m2']:.2e} m^2). Earlier Berry & Gair 2011 "
                f"(arXiv:1104.0819, PRD 83, 104022): |a_2| < {cc['berry_gair_2011_abs_a2_m2']:.0e} m^2; "
                "large-lambda: GP-B a <= 5e11 m^2 (arXiv:1004.2014), Mercury |a_2| <= 1.3e18 m^2 2-sigma."
            ),
            exclusion_status="not_excluded",
            measured_bound_value=56.0e-6,
            measured_bound_unit="m (Lee et al. 2020 PRL 124 101101 Supp. Mat. p. 7 two-sided 95% CL grid row at |alpha|=1/3; 63 um positive signed)",
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because information theory / horizon thermodynamics does not fix the "
                "curvature-entropy coupling alpha (a_2) or Yukawa range lambda = sqrt(3*alpha); ASSUME-7 "
                "derives Yukawa strength squeezing to 1/3 for a compact dust body (zero hardcoded 3) and maps "
                "Lee et al. 2020 Supplemental Material p. 7 strength-1/3 grid rows to alpha <= 1.045e-9 m^2 "
                "(56 um two-sided) and alpha <= 1.323e-9 m^2 (63 um positive signed), leaving all smaller alpha > 0 unexcluded."
            ),
            citations=(
                CitationRef("arXiv:2002.11761", "PRL 124, 101101: Supplemental Material p. 7 grid rows (56 um two-sided, 63 um positive) & Fig. 5 bottom, p. 4"),
                CitationRef("arXiv:1104.0819", "PRD 83, 104022: Eqs. (30)-(31), (105), (153), Sec. VIII.C, Tables I-II, pp. 5, 10, 15"),
                CitationRef("arXiv:2605.18212", "Figs. 3 & 8, pp. 9, 13-14 (HUST-2020 compilation)"),
                CitationRef("arXiv:1004.2014", "Secs. VI.A-B, pp. 9-10 (GP-B and binary pulsars)"),
                CitationRef("PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean", "L1650-L1951"),
                CitationRef("PhysProof/Physics/Gravity/HigherCurvatureWeakFieldYukawa.lean", "L561-L2805"),
            ),
            caveats=(
                "ASSUME-7 covers linearized zero-Lambda fields, exterior Yukawa matching, and hardcoded table "
                "constants only (grade E0; interior PDE existence for a smooth dust body is not constructed in-file, "
                "no raw torsion-balance data are fitted). Reading Eot-Wash at |alpha|=1 (38.6 um) instead of 1/3 "
                f"over-tightens alpha by {cc['overtightening_factor_lee56_vs_alpha_one']:.2f}x relative to the 56 um row "
                f"({cc['overtightening_factor_if_misread_at_alpha_one']:.2f}x relative to 54 um). Arbitrarily small alpha -> 0 escapes every torsion balance."
            ),
            stage_note="Stage 2 final (integrates 5-mode blind-audited ASSUME-7 HigherCurvatureWeakFieldYukawa.lean @ 3b5feac40, grade E0).",
        ),
        CandidateRecord(
            candidate_id="D",
            tier="core",
            name="Classical spacetime metric / postquantum gravity (Oppenheim tradeoff)",
            assumption_short="Metric carries classical information only, enforcing a decoherence-diffusion tradeoff",
            information_reading=(
                "No quantum entanglement is mediated across classical gravitational states; the null-vector / "
                "tangent-cone condition (IsConditionallyCompletelyPositive) on hybrid classical-quantum "
                "evolution forces a matrix decoherence-diffusion tradeoff (discrete D_1 D_0^(-1) D_1^H <= 2 D_2; "
                "continuous exact 1/4 block-PSD and two-mass Newtonian (m_2 Delta_a)^2 / 8 <= D_2(p,p) * Gamma "
                "in ASSUME-4a normalization)."
            ),
            extra_assumptions=(
                "Spacetime metric carries classical information only under hybrid dynamics obeying "
                "the null-vector / tangent-cone condition (IsConditionallyCompletelyPositive) "
                "(OppenheimDecoherenceTradeoff.lean & ContinuousClassicalQuantumTradeoff.lean)",
            ),
            has_free_constant=True,
            changed_equation_and_lean=(
                "Discrete finite-jump Schur-complement tradeoff in PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean "
                "(oppenheim_matrix_schur_tradeoff, oppenheim_scalar_tradeoff, oppenheim_tradeoff_sharp_witness, "
                "non_cp_negative_control_violates_tradeoff) PLUS continuous-noise Lindblad/GKSL tradeoff and "
                "two-mass bound in ASSUME-4a PhysProof/Physics/QuantumGravity/ContinuousClassicalQuantumTradeoff.lean "
                "(PASSED Claude review, claude/r7d @ 8aca89ace, grade E0: continuousCQ_ccp_iff_block_psd_and_tradeoffs, "
                "twoMass_newtonian_jitter_decoherence_bound, continuousCQ_witnesses_and_negative_controls)."
            ),
            predicted_number_summary=(
                "Predicts a two-sided diffusion-decoherence window rather than a single number: published "
                "arXiv:2403.08912 Eqs. (4)-(5) quote 10^-16 >= (l_P^3/m_P) D_2 >= 10^-25 kg s (ultra-local discrete) "
                "and 10^-24 >= l_P^2 D_2 >= 10^-35 kg^2 s m^-1 (non-local continuous) under direct Earth bounds. "
                "Resonant two-oscillator subclass F3 yields a parameter-free floor (out of reach at Q = 2.1e10)."
            ),
            measured_data_summary=(
                f"Ultra-local continuous without strong Phi_b suppression is reported ruled out in "
                f"arXiv:2203.01982 Eq. (44) (pending independent check). "
                f"Published arXiv:2403.08912 Table I direct Earth floor is Gisler '22 Si3N4 nanowire "
                f"FOM_D2 = {cd['gisler22_direct_nanowire_fom_m2_s3']:.3f} m^2 s^-3 "
                f"({cd['direct_improvement_decades_over_cavendish']:.1f} decades below Cavendish 1e14); "
                f"differential LISA Pathfinder reaches {cd['armano18_lpf_diff_fom_m2_s3']:.2e} and Rb atom "
                f"interferometry {cd['asenbaum17_rb_diff_fom_m2_s3']:.2e} m^2 s^-3 (with relative-motion & Phi_b caveats). "
                "172 kDa Na interferometry (arXiv:2507.21211, V=0.10+/-0.01, mu=15.45) upgrades mass-superposition reach. "
                "HOLD: independent full-46-experiment arXiv:2403.08912 recomputation (ASSUME-4b) is PENDING CLAUDE RECOMPUTATION; "
                "zero unapproved ASSUME-4b survival/exclusion numbers are cited or relied upon here."
            ),
            exclusion_status="not_excluded",
            measured_bound_value=0.298,
            measured_bound_unit="m^2 s^-3 (published arXiv:2403.08912 Table I direct Earth FOM_D2, Gisler '22 Si3N4 nanowire)",
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because the general classical-metric tradeoff gives a model-dependent "
                "two-sided window (plus discrete-jump GPSL escape in arXiv:2502.04996) rather than a single "
                "fixed number; ultra-local continuous without Phi_b suppression is reported ruled out in "
                "arXiv:2203.01982 Eq. (44) (pending independent check), and independent arXiv:2403.08912 "
                "recomputation (ASSUME-4b) is PENDING CLAUDE RECOMPUTATION."
            ),
            citations=(
                CitationRef("arXiv:1811.03116", "Abstract & framework"),
                CitationRef("arXiv:2203.01982", "Eq. (44), p. 12"),
                CitationRef("arXiv:2403.08912", "Eqs. (1)-(6), Fig. 1, Table I, pp. 1-6"),
                CitationRef("arXiv:2507.21211", "Fig. 2, p. 3; Methods p. 6 (172 kDa Na interferometry)"),
                CitationRef("arXiv:2501.13030", "Eqs. (143), (148)-(150), Table I, pp. 17-20"),
                CitationRef("arXiv:2309.09105", "Eq. (8), pp. 3, 5"),
                CitationRef("arXiv:2502.04996", "Eqs. (1), (12), (28), pp. 2, 5, 8 (GPSL discrete jumps)"),
                CitationRef("PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean", "L1-L693"),
                CitationRef("PhysProof/Physics/QuantumGravity/ContinuousClassicalQuantumTradeoff.lean", "L1643-L2599"),
            ),
            caveats=(
                "Only core candidate that must either show up or die across its continuous/Markovian parameter "
                "window. ASSUME-4a covers non-relativistic constant-coefficient finite-mode generators only (grade E0; "
                "relativistic field backreaction stays open). Concrete spacetime models add kernel locality, Phi_b, "
                "and Markovianity choices; discrete-jump GPSL (arXiv:2502.04996) evades vacuum field noise. "
                "ASSUME-4b 46-experiment numerical recomputation is PENDING CLAUDE RECOMPUTATION (held out of this table)."
            ),
            stage_note=(
                "Stage 2 final with ASSUME-4a (PASSED Claude review, claude/r7d @ 8aca89ace); "
                "ASSUME-4b arXiv:2403.08912 recomputation explicitly marked PENDING CLAUDE RECOMPUTATION."
            ),
        ),
        CandidateRecord(
            candidate_id="E",
            tier="core",
            name="Single-sprinkling 4D causal-set nonlocal wave-equation smearing",
            assumption_short="One fixed Planck-density Poisson sprinkling rules a smeared wave operator Box_rho",
            information_reading=(
                "Discrete causal order at Planck density replaces continuum wave propagation via the smeared "
                "Benincasa-Dowker operator Box_rho with intermediate nonlocality length l_k = l_P * eps^(-1/4)."
            ),
            extra_assumptions=(
                "One fixed Planck-density Poisson sprinkling governs scalar wave evolution via smeared "
                "retarded causal-set d'Alembertian Box_rho (SingleSetSmearingThreshold.lean)",
            ),
            has_free_constant=True,
            changed_equation_and_lean=(
                "Sharp alpha = 3/5 single-set smearing threshold on one flat-sliced 4D de Sitter chart in "
                "ASSUME-5 PhysProof/Foundations/Pregeometry/SingleSetSmearingThreshold.lean (grade E0, "
                "5-mode blind-audited @ 36abaf4d9; supersedes alpha > 2/3 in DeSitterFourDimensionalSingleSetConcentration.lean): "
                "variance_smearedSprinkledOperator4_sharp_le, smearedSprinkledOperator4_above_threeFifths_limit "
                "(L^2, prob, dyadic a.s. on 3/5 < alpha < 1), smearedSprinkledOperator4_const_one_lower_threshold "
                "(Var -> +infty on [0, 3/5), Var >= c_0/H^2 at alpha = 3/5 while mean -> -R/2 on [0, 1)), "
                "single_point_smearing_length_threshold (single-set Var <= kappa/R^4 requires l_k >= C_lo * ell^(2/5) R^(3/5), "
                "whereas multiSetAverage4 N meets kappa/R^4 for any l_k >= ell with unchanged mean), and "
                "witness_single_set_smearing_threshold (58 < l_P^(2/5) R_H^(3/5) < 59 m, old 2/3 scale 671-672 km, "
                "and l_k > 10 m on concrete upright Hubble diamond if Var <= (6/R_H^2)^2)."
            ),
            predicted_number_summary=(
                f"l_k is an unfixed intermediate scale l_k >> l_P (arXiv:1611.07959 Sec. I p. 2). On one "
                f"flat-sliced 4D de Sitter chart (phi = 1), single-point reading from one random set forces "
                f"l_k >= C_lo * ell^(2/5) * R^(3/5): scale = {ce['lk_alpha_3_5_assume5_hardcoded_m']:.2f} m "
                f"(in Lean's (58, 59) m band with hardcoded 1.616255e-35 m and 1.37e26 m; "
                f"{ce['lk_alpha_3_5_R_H_unred_m']:.2f} m with Planck 2018 c/H_0; {ce['lk_alpha_3_5_R_dS_unred_m']:.2f} m "
                f"with R_dS; > 10 m on the concrete upright Hubble diamond vs old 2/3 scale 671.9 km). "
                "Multi-set averages (multiSetAverage4 N) avoid the smearing floor down to the grain and yield nothing measurable."
            ),
            measured_data_summary=(
                "NO direct published measurement yet bounds non-analytic retarded Box_rho: continuum optomechanical "
                "Al drumhead (l_k < 2e-15 m, Belenchia et al. PRL 116, 161303, arXiv:1512.02083 p. 4) and LEP2/LHC "
                f"8 TeV Drell-Yan (M >= 2.5-3.0 TeV, l_k <= {ce['analytic_lhc_8tev_3p0tev_length_m']:.2e}-"
                f"{ce['analytic_lhc_8tev_2p5tev_length_m']:.2e} m, arXiv:1407.3331 Fig. 2) test analytic continuum "
                "nonlocal wave equations and do NOT transfer directly to non-analytic retarded causal-set Box_rho "
                "without a separate argument (branch cut k^2 <= 0; sole author Alessio Belenchia arXiv:1512.08485; "
                "arXiv:1611.07959 Eq. (2)). Non-analytic 20Na 11 MeV gamma-decay test (arXiv:1605.03973 Eq. (12)) is proposed only."
            ),
            exclusion_status="regime_split_no_direct_nonanalytic_bound",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because the smearing length l_k is a free intermediate parameter "
                "(arXiv:1611.07959 Sec. I, p. 2); ASSUME-5 establishes a sharp alpha = 3/5 edge on one "
                "flat-sliced 4D de Sitter chart (dead for single-point reading from one random set: forces "
                "macroscopic ~58.3 m scale and > 10 m on the concrete Hubble witness diamond), while multi-set "
                "averages avoid the floor down to the grain and yield nothing measurable (fails Q2/Q3/Q4); "
                "continuum collider/optomechanical bounds (Belenchia et al. arXiv:1512.02083; Belenchia "
                "arXiv:1512.08485) do not transfer without a separate argument."
            ),
            citations=(
                CitationRef("arXiv:1512.02083", "PRL 116, 161303: Eqs. (1)-(5), pp. 2, 4 (Belenchia et al., analytic optomechanical)"),
                CitationRef("arXiv:1512.08485", "p. 5 fn. e (sole author Alessio Belenchia; non-analyticity of Box_rho)"),
                CitationRef("arXiv:1611.07959", "Sec. I Eq. (2) p. 2; Sec. IV.A pp. 9-10"),
                CitationRef("arXiv:1605.03973", "Eqs. (1)-(5), (12), pp. 2-4 (non-analytic 20Na proposal)"),
                CitationRef("arXiv:1407.3331", "Eqs. (3.31), (4.56)-(4.58), Fig. 2, pp. 10, 14-17 (analytic LHC)"),
                CitationRef("arXiv:2108.10524", "Fig. 1, p. 3 (13 TeV analytic projection)"),
                CitationRef("PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalSingleSetConcentration.lean", "L1-L5334"),
                CitationRef("PhysProof/Foundations/Pregeometry/SingleSetSmearingThreshold.lean", "L5652-L9358"),
            ),
            caveats=(
                "Scope is strictly single-point curvature reading on one flat-sliced 4D de Sitter chart "
                "(phi = 1 for the lower bound; not other curved spacetimes or the full causal-set action). "
                "Dead for single-point reading from one random set (~58.3 m scale, > 10 m on concrete Hubble diamond); "
                "nothing measurable for multi-set averages (multiSetAverage4 N avoids the floor down to the grain). "
                "Collider/optomechanical bounds on continuum nonlocal wave equations (Belenchia et al. arXiv:1512.02083; "
                "sole author Alessio Belenchia arXiv:1512.08485) do NOT transfer without a separate argument."
            ),
            stage_note="Stage 2 final (integrates 5-mode blind-audited ASSUME-5 SingleSetSmearingThreshold.lean @ 36abaf4d9, grade E0).",
        ),
    ]


def build_scout_candidates(sensitivities: Mapping[str, Any]) -> list[CandidateRecord]:
    """Construct up to 3 closest parameter-free scout candidates (F1, F2, F3) from SCOUT-1."""
    fb = sensitivities["cand_f1_f2_f3_benchmarks"]
    return [
        CandidateRecord(
            candidate_id="F1",
            tier="scout",
            name="Pairwise local classical-channel (LOCC) gravity (Kafri-Taylor-Milburn)",
            assumption_short="Gravity acts pairwise between masses via a minimal-noise classical LOCC channel",
            information_reading=(
                "Sharpens Candidate D from a field-diffusion window to a parameter-free pairwise classical "
                "measurement-and-feedback (LOCC) channel incapable of generating entanglement."
            ),
            extra_assumptions=(
                "Newtonian attraction acts pairwise via an entanglement-breaking classical LOCC channel "
                "(arXiv:1401.0946 Eqs. (14)-(16); arXiv:1612.07735 Eqs. (1)-(7))",
            ),
            has_free_constant=False,
            changed_equation_and_lean=(
                "Non-unitary position decoherence floor Gamma >= C * (G * M_earth * m / (hbar * R_earth^3)) * dx^2 "
                "with C ~= 0.47 for a homogeneous Earth sphere (arXiv:1612.07735 Eqs. (6)-(7); no dedicated Lean file)."
            ),
            predicted_number_summary=(
                f"Zero free parameters (C ~= 0.47): for 87Rb at dx = 54 cm, Gamma_KTM_min = "
                f"{fb['f1_rb87_54cm_gamma_s_inv']:.3f} s^-1 "
                f"({fb['f1_rb87_8p2cm_gamma_s_inv']:.4f} s^-1 at dx = 8.2 cm)."
            ),
            measured_data_summary=(
                "Published 87Rb large-momentum-transfer atom-fountain visibilities (8.2 cm and 54 cm) "
                "exceed the parameter-free LOCC ceiling V_KTM^max by factors of 2.5 to 1e18 even if "
                "down-scaled to C = 0.1 (arXiv:1612.07735 Sec. II, Fig. 1, p. 3)."
            ),
            exclusion_status="excluded",
            measured_bound_value=2.5,
            measured_bound_unit="min_visibility_exceedance_factor_over_LOCC_ceiling_87Rb",
            q1_follows=True,
            q2_differs=True,
            q3_has_number=True,
            q4_can_fail=True,
            q5_has_not_failed=False,
            verdict=(
                "fails at question 5 because published 87Rb atom-interferometer visibilities exceed the "
                "parameter-free pairwise LOCC ceiling by factors of 2.5 to 1e18 even when down-scaled to "
                "C = 0.1 (arXiv:1612.07735 Sec. II, Fig. 1, p. 3)."
            ),
            citations=(
                CitationRef("arXiv:1401.0946", "Eqs. (14)-(16) (Kafri-Taylor-Milburn 2014)"),
                CitationRef("arXiv:1612.07735", "Sec. I.A, Sec. II, Eqs. (1)-(7), Fig. 1, p. 3"),
            ),
            caveats=(
                "Q1 is conditional on an atomic probe in Earth's field; composite-body self-energy "
                "requires specifying elementary constituents (arXiv:1612.07735 Sec. I.A)."
            ),
            stage_note="Stage 1 complete (from SCOUT-1).",
        ),
        CandidateRecord(
            candidate_id="F2",
            tier="scout",
            name="Relational optimal-clock fundamental energy decoherence (Gambini-Porto-Pullin)",
            assumption_short="Quantum evolution is conditioned relationally on a Salecker-Wigner/horizon-optimal clock",
            information_reading=(
                "Conditioning unitary evolution on an optimal physical quantum clock whose time uncertainty "
                "saturates delta T ~ t_P (T / t_P)^(1/3) induces intrinsic energy-basis decoherence."
            ),
            extra_assumptions=(
                "Quantum evolution is conditioned relationally on a single global physical clock saturating "
                "the Salecker-Wigner / Schwarzschild bound (arXiv:gr-qc/0603090 Secs. III-IV)",
            ),
            has_free_constant=False,
            changed_equation_and_lean=(
                "Energy-eigenbasis decoherence rho_nm(T) = rho_nm(0) exp(-i omega_nm T) "
                "exp(-omega_nm^2 * t_P^(4/3) * T^(2/3)) (arXiv:gr-qc/0603090 Eq. (18); no dedicated Lean file)."
            ),
            predicted_number_summary=(
                f"Fixed scaling omega^2 t_P^(4/3) T^(2/3) up to O(1) clock-saturation factor; O(1) decoherence "
                f"over T = 1e4 s needs coherent energy splitting Delta E = {fb['f2_clock_required_delta_e_ev_t1e4s']:.2e} eV "
                "(~1e10 eV order-of-magnitude benchmark quoted in arXiv:gr-qc/0603090 Sec. IV, p. 5)."
            ),
            measured_data_summary=(
                "No existing or funded experiment prepares coherent macroscopic energy superpositions at "
                "Delta E ~ 1e10-2e12 eV over hour timescales; unexcluded by all current measurements."
            ),
            exclusion_status="not_excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=True,
            q3_has_number=True,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 4 because hour-scale O(1) energy decoherence requires an unreachable "
                "coherent energy superposition of Delta E ~ 1e10-2e12 eV (arXiv:gr-qc/0603090 Sec. IV, p. 5; "
                "Q1 is also borderline due to the non-covariant single global clock assumption)."
            ),
            citations=(
                CitationRef("arXiv:hep-th/0406260", "Eqs. (1)-(2) (Gambini-Porto-Pullin 2004)"),
                CitationRef("arXiv:gr-qc/0603090", "Eqs. (14), (18), Secs. III-IV, p. 5"),
            ),
            caveats=(
                "Borderline on Q1: combines relational Page-Wootters conditioning on one non-covariant global "
                "clock with black-hole horizon spread saturation."
            ),
            stage_note="Stage 1 complete (from SCOUT-1).",
        ),
        CandidateRecord(
            candidate_id="F3",
            tier="scout",
            name="Two-oscillator classical-gravity separability heating floor (Angeli et al. / Braccini et al.)",
            assumption_short="Galilei-covariant Markovian classical gravity between two harmonic traps (resonant subclass of D)",
            information_reading=(
                "Restricts Candidate D's classical-gravity non-entanglement postulate to Galilei-covariant "
                "Markovian dynamics reproducing unsmeared linearized Newtonian gravity at resonance omega = Omega, "
                "collapsing the two-experiment window into a parameter-free phonon heating floor."
            ),
            extra_assumptions=(
                "Galilei-covariant Markovian non-entangling classical gravity reproducing unsmeared linearized "
                "Newtonian coupling between two harmonic traps (subclass of D, arXiv:2501.13030 Sec. V)",
            ),
            has_free_constant=False,
            changed_equation_and_lean=(
                "Quadrature diffusion bound gamma_11 + m^2 omega^2 gamma_33 >= G m^2 / (hbar d^3) and resonant "
                "phonon heating floor Gamma_G >= pi * G * rho / (12 * beta^3 * Omega) (arXiv:2501.13030 Eqs. (143), "
                "(148)-(149); complements PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean)."
            ),
            predicted_number_summary=(
                f"Zero free parameters for osmium (rho = 2.26e4 kg/m^3, f = 0.1 mHz, beta = 1): "
                f"Gamma_G = {fb['f3_osmium_gamma_g_s_inv']*1e3:.3f} mHz; resolving Gamma_G at r = 0.01 of "
                f"10 mK thermal noise requires Q = {fb['f3_osmium_q_req_r0p01_1pct_subtraction']:.2e} "
                f"(Q = {fb['f3_osmium_q_req_r1_no_subtraction']:.2e} without subtraction)."
            ),
            measured_data_summary=(
                f"Demonstrated 0.1-1 mHz torsion pendulums reach Q ~ 1e6, leaving a gap of "
                f"{fb['f3_gap_factor_over_demo_q_1e6']:.1e}x (>= 1e4x) below Q = 2e10 at 10 mK "
                "(arXiv:2501.13030 Sec. VI, pp. 19-20, Table I). LISA Pathfinder lies ~1e5x in amplitude above "
                "the millimetre-bounded floor (arXiv:2611.38148 pp. 1-2)."
            ),
            exclusion_status="not_excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=True,
            q3_has_number=True,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 4 because resolving the parameter-free osmium heating floor "
                "(Gamma_G = 0.63 mHz at 0.1 mHz) at 1% of 10 mK thermal noise requires Q = 2.1e10, "
                "at least 1e4x beyond demonstrated Q ~ 1e6 torsion pendulums (arXiv:2501.13030 Sec. VI, "
                "pp. 19-20, Table I; LISA Pathfinder is ~1e5x above the mm-bounded floor in arXiv:2611.38148)."
            ),
            citations=(
                CitationRef("arXiv:2501.13030", "Eqs. (143), (148)-(150), Sec. VI, Table I, pp. 17-20"),
                CitationRef("arXiv:2611.38148", "Secs. IV-V, pp. 1-2"),
            ),
            caveats=(
                "Belongs to Candidate D's family; closes D's free-parameter window specifically under "
                "Galilei-covariant Markovian dynamics without short-range smearing below separation d."
            ),
            stage_note="Stage 1 complete (from SCOUT-1 and SCOUT-2).",
        ),
    ]


def build_dead_or_out_of_reach_rows(sensitivities: Mapping[str, Any]) -> list[CandidateRecord]:
    """Construct the 5 pre-registered dead-or-out-of-reach one-line reference rows (D1..D5)."""
    d2 = sensitivities["dead_d2_cassini_comparison"]
    return [
        CandidateRecord(
            candidate_id="D1",
            tier="dead_or_out_of_reach",
            name="Area with extra power (Barrow entropy S = (A/A_0)^(1+Delta/2))",
            assumption_short="Horizon entropy scales as a fractional power of area with free exponent Delta",
            information_reading="Fractal horizon area deformation S_B = (A/A_0)^(1+Delta/2) with free 0 <= Delta <= 1.",
            extra_assumptions=("Replace S = A/(4G hbar) with power-law Barrow entropy S = (A/A_0)^(1+Delta/2)",),
            has_free_constant=True,
            changed_equation_and_lean="Modified Friedmann equations with Delta-dependent extra terms (arXiv:2010.00986; no Lean file).",
            predicted_number_summary="Free exponent Delta in [0, 1]; unfixed by information theory.",
            measured_data_summary="Big Bang Nucleosynthesis freeze-out temperature leaves room for at most Delta <= 1.4e-4 (arXiv:2010.00986 Abstract).",
            exclusion_status="not_excluded",
            measured_bound_value=1.4e-4,
            measured_bound_unit="dimensionless_barrow_exponent_Delta_BBN_upper_bound",
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=True,
            verdict="fails at question 3 because the Barrow power exponent Delta is a free parameter (BBN restricts Delta <= 1.4e-4, arXiv:2010.00986 Abstract).",
            citations=(CitationRef("arXiv:2010.00986", "Abstract (Phys. Lett. B 815 (2021) 136134)"),),
            caveats="One-line reference row per Round 7 plan; arbitrarily small Delta > 0 survives.",
            stage_note="Locked one-line reference row.",
        ),
        CandidateRecord(
            candidate_id="D2",
            tier="dead_or_out_of_reach",
            name="Logarithm of horizon area (S = A/(4G hbar) + gamma_log ln A)",
            assumption_short="Add logarithmic area correction gamma_log * ln(A) to horizon entropy",
            information_reading="Quantum loop / microstate logarithmic correction adds fractional shift 4 * gamma_log * l_P^2 / A.",
            extra_assumptions=("Add gamma_log * ln(A) to Bekenstein-Hawking entropy (logAreaEntropy)",),
            has_free_constant=True,
            changed_equation_and_lean=(
                "Single constant area rescales G identically (logArea_constant_area_eq_gr_rescaled_G); "
                "two distinct areas run G_eff (logArea_separates_at_fixed_G_and_two_scales); "
                "logArea_ratio_below_cassini_uncertainty in PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean."
            ),
            predicted_number_summary=(
                f"For 1 M_sun Schwarzschild black hole (gamma_log=1), 4*l_P^2/A = {d2['log_area_shift_1msun']:.2e} "
                f"(~1e-77), {d2['decades_below_cassini']:.1f} orders below Cassini PPN uncertainty 2.3e-5."
            ),
            measured_data_summary="Unreachable by any existing or funded test (Cassini PPN gamma uncertainty is 2.3e-5).",
            exclusion_status="not_excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because gamma_log is model-dependent and fails at question 4 because "
                f"4*l_P^2/A = {d2['log_area_shift_1msun']:.2e} (~1e-77) for a 1 M_sun black hole lies "
                ">72 orders below Cassini precision (ChainObservationalEquivalence.lean)."
            ),
            citations=(
                CitationRef("PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean", "L2575-L2895"),
            ),
            caveats="One-line reference row per Round 7 plan.",
            stage_note="Locked one-line reference row.",
        ),
        CandidateRecord(
            candidate_id="D3",
            tier="dead_or_out_of_reach",
            name="Extra entropy from shear with GR viscosity",
            assumption_short="Add internal horizon entropy production proportional to Einstein tensor (GR viscosity)",
            information_reading="Non-equilibrium Clausius relation with conserved dissipation D = G_ab (Einstein tensor).",
            extra_assumptions=("Internal horizon entropy production with dissipation tensor proportional to Einstein tensor",),
            has_free_constant=True,
            changed_equation_and_lean=(
                "PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean "
                "(nonEquilibrium_einsteinDissipation_eq_gr_rescaled_G): exact equality with "
                "NonlinearGRSolutions U (G / (1 - 4*G*hbar*zeta))."
            ),
            predicted_number_summary="Identical to GR with rescaled gravitational constant G' = G / (1 - 4*G*hbar*zeta).",
            measured_data_summary="Indistinguishable from classical GR because G' is measured empirically.",
            exclusion_status="not_applicable_identical_to_gr",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=False,
            q3_has_number=False,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 2 because the solution set is identically general relativity with "
                "rescaled G (nonEquilibrium_einsteinDissipation_eq_gr_rescaled_G in ChainObservationalEquivalence.lean)."
            ),
            citations=(
                CitationRef("PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean", "L2235-L2287"),
            ),
            caveats="One-line reference row per Round 7 plan.",
            stage_note="Locked one-line reference row.",
        ),
        CandidateRecord(
            candidate_id="D4",
            tier="dead_or_out_of_reach",
            name="Whole-bit horizons (H14, Bekenstein-Mukhanov area quantization)",
            assumption_short="Black-hole horizon area is quantized in discrete multiples A_n = alpha * l_P^2 * n",
            information_reading="Horizon microstate degeneracy g(n) = k^n enforces discrete area quantum alpha = 4 ln(k).",
            extra_assumptions=("Quantize horizon area in discrete uniform steps A_n = alpha * l_P^2 * n",),
            has_free_constant=True,
            changed_equation_and_lean=(
                "Discrete absorption/emission lines, suppressed tidal heating, and post-merger reflectivity "
                "(arXiv:gr-qc/9505012; arXiv:2007.13761; registered as H14, no dedicated Lean derivation)."
            ),
            predicted_number_summary="Area spacing alpha depends on degeneracy integer k (e.g. 4 ln 2 or 8 pi); observable imprints wait for LISA / future GW detectors.",
            measured_data_summary="No existing detector resolves the discrete tidal-heating or echo spectrum; waits for LISA / future detectors (arXiv:2007.13761 Abstract).",
            exclusion_status="not_excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=True,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=False,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 3 because the area quantum spacing alpha depends on an unfixed degeneracy "
                "choice and fails at question 4 because direct gravitational-wave tests wait for LISA / future "
                "detectors (H14; arXiv:gr-qc/9505012; arXiv:2007.13761 Abstract)."
            ),
            citations=(
                CitationRef("arXiv:gr-qc/9505012", "Abstract (Phys. Lett. B 360 (1995) 7-12)"),
                CitationRef("arXiv:2007.13761", "Abstract (Phys. Rev. Lett. 126, 041302 (2021))"),
            ),
            caveats="One-line reference row per Round 7 plan (H14).",
            stage_note="Locked one-line reference row.",
        ),
        CandidateRecord(
            candidate_id="D5",
            tier="dead_or_out_of_reach",
            name="Entropy with volume part (de Sitter volume-law entropy displacement, Verlinde)",
            assumption_short="Add thermal volume-law de Sitter entropy, memory displacement, and elastic dark force",
            information_reading=(
                "Competes area-law entanglement against a thermal de Sitter volume-law entropy with sub-Hubble "
                "memory effects and an elastic dark gravitational response at scale a_0 = c H_0."
            ),
            extra_assumptions=(
                "Thermal volume-law de Sitter entropy contribution overtaking the area law at the cosmological horizon",
                "Sub-Hubble non-thermalization memory / entropy displacement caused by baryonic matter",
                "Elastic medium response producing an additional dark gravitational force (arXiv:1611.02269 Abstract)",
            ),
            has_free_constant=True,
            changed_equation_and_lean="Elastic dark-gravity modification scaling with a_0 = c H_0 (arXiv:1611.02269; no Lean file).",
            predicted_number_summary="Additional dark force estimated in terms of baryonic mass, G, and a_0 = c H_0.",
            measured_data_summary="Multi-assumption dark-matter-alternative framework beyond a single information postulate.",
            exclusion_status="not_excluded",
            measured_bound_value=None,
            measured_bound_unit=None,
            q1_follows=False,
            q2_differs=True,
            q3_has_number=False,
            q4_can_fail=True,
            q5_has_not_failed=True,
            verdict=(
                "fails at question 1 because reaching the dark-gravity force requires multiple extra "
                "assumptions beyond L10 (de Sitter volume-law entropy, non-thermalized entropy displacement, "
                "and elastic medium response; arXiv:1611.02269 Abstract)."
            ),
            citations=(
                CitationRef("arXiv:1611.02269", "Abstract (SciPost Phys. 2, 016 (2017))"),
            ),
            caveats="One-line reference row per Round 7 plan.",
            stage_note="Locked one-line reference row.",
        ),
    ]


def build_scout_one_line_drops() -> list[dict[str, Any]]:
    """Summary of the 12 SCOUT-1 candidates dropped immediately (free constant, >1 assumption, or GR=const Lambda)."""
    return [
        {
            "drop_id": "S01",
            "name": "Cohen-Kaplan-Nelson (CKN) UV/IR cutoff in electron (g-2)_e",
            "citations": ["arXiv:hep-th/9803132", "arXiv:2103.04509", "arXiv:1911.05778", "arXiv:2107.03530", "arXiv:2209.13084"],
            "reason": "Drops on Q1/Q3/Q4: needs CKN bound plus non-unique truncation rule, unfixed O(1) constant, and lies below Delta a_e = 1.3e-13.",
        },
        {
            "drop_id": "S02",
            "name": "CKN Hubble-horizon running dark energy",
            "citations": ["arXiv:2406.09964", "arXiv:2504.15332"],
            "reason": "Drops on Q1/Q3: combines CKN saturation, Hubble IR cutoff, matter non-conservation, bare Lambda_0, and unfixed prefactor nu.",
        },
        {
            "drop_id": "S03",
            "name": "Future-event-horizon holographic & vacuum-entanglement dark energy",
            "citations": ["arXiv:hep-th/0403127", "arXiv:hep-th/0701199", "arXiv:2610.01430"],
            "reason": "Drops on Q1/Q3/Q5: multiple assumptions plus unfixed lattice ratio, and C = 1 is excluded by SN+OHD+DESI DR2+CMB (C = 0.781 +0.026/-0.030).",
        },
        {
            "drop_id": "S04",
            "name": "Principle of Least Decoherence for classical-field gravity",
            "citations": ["arXiv:1706.01856"],
            "reason": "Drops on Q3: recovers Diosi-Penrose kernel only up to an unfixed regularization length sigma >> l_P.",
        },
        {
            "drop_id": "S05",
            "name": "Planck-scale informational Quantum Cellular Automaton electrodynamics",
            "citations": ["arXiv:1407.6928", "arXiv:2402.06009"],
            "reason": "Drops on Q1/Q4/Q5: multi-assumption Z^3 BCC Weyl QCA; linear LIV constrained by LHAASO GRB 221009A while quadratic LIV is ~1e8x out of reach.",
        },
        {
            "drop_id": "S06",
            "name": "Holographic spacetime foam (alpha = 2/3)",
            "citations": ["arXiv:1411.7262"],
            "reason": "Drops on Q1/Q5: needs cubic 1-bit cell, blind readout, and wavefront accumulation; excluded by Fermi/Cherenkov quasar imaging (alpha >= 0.72 > 2/3).",
        },
        {
            "drop_id": "S07",
            "name": "Cosmic Information postulate (CosmIn, I_c = 4*pi)",
            "citations": ["arXiv:1703.06144"],
            "reason": "Drops on Q1/Q2/Q3: late-time dynamics is exact FLRW GR + constant Lambda, and primordial link carries unfixed O(1) factor c_1^(-6).",
        },
        {
            "drop_id": "S08",
            "name": "Discrete-tick intrinsic decoherence",
            "citations": ["arXiv:gr-qc/0308021"],
            "reason": "Drops on Q3/Q4: free semigroup tick parameter nu; setting nu = t_Pl makes atomic-clock dephasing cosmological.",
        },
        {
            "drop_id": "S09",
            "name": "Covariant Shannon-bandlimited QFT in inflation",
            "citations": ["arXiv:1612.06445", "arXiv:1803.01483"],
            "reason": "Drops on Q1/Q3: CMB oscillations depend on unknown L_Planck/L_Hubble, cutoff sharpness, and mode-decoherence timing.",
        },
        {
            "drop_id": "S10",
            "name": "Single-photon Planck-translation dielectric block",
            "citations": ["arXiv:1211.3816", "arXiv:1304.7271"],
            "reason": "Drops on Q1/Q3: assumes whole-block coupling without 1/N suppression and leaves anomalous reflection probability pi_* unfixed.",
        },
        {
            "drop_id": "S11",
            "name": "Thermodynamically consistent nonextensive horizon entropies",
            "citations": ["arXiv:2307.01768"],
            "reason": "Drops on Q2/Q3: enforcing Clausius with linear mass-horizon relation reduces Tsallis/Renyi/Barrow forces to Bekenstein-Hawking unless parameterized law added.",
        },
        {
            "drop_id": "S12",
            "name": "Holographic dark information energy from stellar baryons",
            "citations": ["arXiv:1204.4680"],
            "reason": "Drops on Q1/Q3: combines empirical baryon-temperature fits with ad hoc N_bits ~ a^2 and direct N k_B T ln 2 assignment without horizon Clausius derivation.",
        },
    ]


def run_synthetic_controls() -> dict[str, Any]:
    """Positive & negative synthetic controls verifying the guard stack itself (forge-campaign.md Rule 3)."""
    passing_synthetic = CandidateRecord(
        candidate_id="SYNTH-PASS",
        tier="scout",
        name="Synthetic passing control (not a physical proposal)",
        assumption_short="Single synthetic parameter-free information assumption",
        information_reading="Control entry checking that a valid all-True record is accepted.",
        extra_assumptions=("Exactly one synthetic information assumption",),
        has_free_constant=False,
        changed_equation_and_lean="Synthetic control equation",
        predicted_number_summary="1.0 exact synthetic unit",
        measured_data_summary="Synthetic detector sensitivity 0.1 unit; unexcluded",
        exclusion_status="not_excluded",
        measured_bound_value=None,
        measured_bound_unit=None,
        q1_follows=True,
        q2_differs=True,
        q3_has_number=True,
        q4_can_fail=True,
        q5_has_not_failed=True,
        verdict="passes",
        citations=(CitationRef("arXiv:2404.07524", "Synthetic control citation test"),),
        caveats="Synthetic positive control only.",
        stage_note="Control check.",
    )
    validate_candidate_record(passing_synthetic)

    # Planted-fault synthetic negative check: free constant with verdict="passes" MUST raise.
    caught_free_const = False
    try:
        validate_candidate_record(
            CandidateRecord(
                **{
                    **asdict(passing_synthetic),
                    "candidate_id": "SYNTH-FAIL-FREE-CONST",
                    "has_free_constant": True,
                    "citations": passing_synthetic.citations,
                }
            )
        )
    except ExtraAssumptionsGuardError:
        caught_free_const = True

    if not caught_free_const:
        raise ExtraAssumptionsGuardError("Synthetic negative control failed to trigger free-constant guard")

    return {
        "synthetic_all_five_pass_accepted": True,
        "synthetic_planted_free_constant_caught": caught_free_const,
    }


def build_master_table_payload(*, include_negative_controls: bool = True) -> dict[str, Any]:
    """Build, cross-check, and fail-closed validate the full ASSUME-6 master table JSON payload."""
    recomps, sensitivities = compute_independent_recomputations()
    core = build_core_candidates(sensitivities)
    scout = build_scout_candidates(sensitivities)
    dead = build_dead_or_out_of_reach_rows(sensitivities)
    drops = build_scout_one_line_drops()
    controls = (
        run_synthetic_controls()
        if include_negative_controls
        else {"synthetic_all_five_pass_accepted": True, "synthetic_planted_free_constant_caught": None}
    )

    all_evaluated = core + scout
    passing_ids = [r.candidate_id for r in all_evaluated if r.verdict == "passes"]
    dead_passing_ids = [r.candidate_id for r in dead if r.verdict == "passes"]

    payload: dict[str, Any] = {
        "schema": EXTRA_ASSUMPTIONS_SCHEMA,
        "lane_id": LANE_ID,
        "epistemic_status": EPISTEMIC_STATUS,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_units_used": COMPUTE_UNITS_USED,
        "preregistration_plan_path": PREREG_PLAN_PATH,
        "preregistration_commit_sha": PREREG_COMMIT_SHA,
        "stage": "stage_2_final_round7_with_assume4b_hold",
        "pending_upstream_recomputations": {
            "ASSUME-4b": (
                "PENDING CLAUDE RECOMPUTATION — deferred by Claude (6f941bd61) until he recomputes "
                "the arXiv:2403.08912 46-experiment survival/exclusion numbers after landing; zero "
                "unapproved ASSUME-4b numbers are cited or relied upon in this master table."
            ),
        },
        "integrated_upstream_artifacts": {
            "ASSUME-1": "PhysProof/Physics/Gravity/ClausiusLocalCurvatureInvariance.lean (joined Part 30 gemini/r7-part-assume-1 @ ada6bfc15, PASSED Claude review, claude/r7d)",
            "ASSUME-2a": "PhysProof/Physics/QuantumGravity/EntropyFluctuationBound.lean (PhysProof/main & gemini/r7-assume-2a @ 3007bee05, sharp 1-nat threshold)",
            "ASSUME-2b": "Candidate A reading of arXiv:2404.07524 (19 opened primary sources)",
            "ASSUME-3a": "PhysProof/Physics/Gravity/VariableLambdaEnergyLeak.lean (PhysProof/main & gemini/r7-assume-3a @ 7c5875fc3)",
            "ASSUME-3b": f"Four-sector unimodular energy-leak budget (raw output sha256 {ASSUME3B_RAW_SHA256})",
            "ASSUME-4a": "PhysProof/Physics/QuantumGravity/ContinuousClassicalQuantumTradeoff.lean (gemini/r7-assume-4a @ 8aca89ace, PASSED Claude review, claude/r7d)",
            "ASSUME-5": "PhysProof/Foundations/Pregeometry/SingleSetSmearingThreshold.lean (gemini/r7-assume-5 @ 36abaf4d9, 5-mode blind-audited, grade E0)",
            "ASSUME-7": "PhysProof/Physics/Gravity/HigherCurvatureWeakFieldYukawa.lean (gemini/r7-assume-7 @ 3b5feac40, 5-mode blind-audited, grade E0)",
            "SCOUT-1": "Literature scan (3 parameter-free candidates F1-F3 + 12 one-line drops, 28 opened sources)",
            "SCOUT-2": "Primary-source experimental bounds across Candidates A-E (2020-2026 + baseline datasets)",
        },
        "summary_counts": {
            "core_candidates": len(core),
            "scout_candidates": len(scout),
            "dead_or_out_of_reach_rows": len(dead),
            "scout_one_line_drops": len(drops),
            "total_evaluated_rows": len(core) + len(scout) + len(dead),
            "passing_all_five_count": len(passing_ids) + len(dead_passing_ids),
            "passing_candidate_ids": passing_ids + dead_passing_ids,
            "dual_formula_checks_passed": len(recomps),
            "max_dual_formula_rel_diff": max(c.rel_diff for c in recomps),
        },
        "core_candidates": [asdict(r) for r in core],
        "scout_candidates": [asdict(r) for r in scout],
        "dead_or_out_of_reach_rows": [asdict(r) for r in dead],
        "scout_one_line_drops": drops,
        "recomputations": [asdict(c) for c in recomps],
        "sensitivities": sensitivities,
        "synthetic_controls": controls,
    }

    validate_master_payload(payload)
    return payload


def write_master_table_json(out_path: Path) -> tuple[dict[str, Any], str]:
    """Generate, validate, write deterministic JSON, and return (payload, sha256_hex)."""
    payload = build_master_table_payload()
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encoded)
    return payload, hashlib.sha256(encoded).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and validate the Round 7 ASSUME-6 extra-assumptions master table."
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for deterministic raw JSON artifact.",
    )
    args = parser.parse_args(argv)

    if args.json_out is not None:
        payload, digest = write_master_table_json(args.json_out)
        print(
            f"ASSUME-6 OK: wrote {args.json_out} "
            f"(passing={payload['summary_counts']['passing_all_five_count']}/"
            f"{payload['summary_counts']['total_evaluated_rows']}, "
            f"recomputations={payload['summary_counts']['dual_formula_checks_passed']}, "
            f"max_rel_diff={payload['summary_counts']['max_dual_formula_rel_diff']:.2e}, "
            f"sha256={digest})"
        )
    else:
        payload = build_master_table_payload()
        print(json.dumps(payload["summary_counts"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
