"""ASSUME-4b: Classical-Quantum Gravity Experimental Window & Noise-Floor Recomputation.

Pure Python standard-library module (`pyproject.toml` `dependencies = []`, `kernel_authority == 0`,
`evidence_class == "C"`, `epistemic_status == "computed_not_proved"`, `0.00 CU`) implementing the
Round 7 Wave 2 independent recomputation of:

- All 46 precision force/acceleration-noise experiments compiled in Janse et al.
  (`arXiv:2403.08912v1` / Phys. Rev. Research 6, 033076 (2024), Table I), including neutral
  accounting of the `Monteiro '20` Table I update between arXiv v1 and published PRR.
- Every classical-quantum (CQ) gravity model version treated in `arXiv:2403.08912` and
  Oppenheim et al. (`arXiv:2203.01982v1` / Nat. Commun. 14, 7910 (2023)):
    - `V1a`: Ultra-local continuous, Phi-independent noise everywhere (divergent integral)
    - `V1b`: Ultra-local continuous, Earth background Phi_b dominated (Nat. Commun. Eq. (44))
    - `V2`:  Ultra-local discrete jump model (Janse Eq. (1), Nat. Commun. Eq. (46))
    - `V3`:  Non-local continuous Diosi-Penrose / Laplacian kernel (Janse Eq. (2), Nat. Commun. Eq. (47))
    - `V4a`: Matter-localized nabla^2 Phi continuous kernel (Nat. Commun. Eqs. (120)-(121))
    - `V4b`: Relativistic / Lorentz-covariant 3+1 path-integral CQ gravity (`arXiv:1811.03116`, `arXiv:2302.07283`)
    - `V4c`: Discrete-jump Newtonian GPSL with stable vacuum (`arXiv:2502.04996`)
    - `V4d`: Resonant two-oscillator Galilei-covariant Markovian subclass (`arXiv:2501.13030`)
- Nuclear/smearing regularization sensitivity sweeps (`r_N`, `m_N`, `G^2`, wavepacket conventions,
  arXiv v1 vs PRR edition) and updated matter-wave coherence bounds (`Fein '19`, `Pedalino '25`
  `arXiv:2507.21211`, `Bild '23` with acoustic-mode caveat).
- Thermal noise-floor analysis (`arXiv:2403.08912` Eq. (6)) and required target noise floors and
  experimental collaborations to close the remaining direct-Earth window.
- Cross-checks against `ASSUME-4a` (`ContinuousClassicalQuantumTradeoff.lean`, invariant constant
  `Delta_a^2 / 8 <= (D2 / m2^2) * Gamma`) and `ASSUME-6` (`extra_assumptions.py` Candidate D).
- Synthetic positive/negative validation controls and 8 fail-closed epistemic/numerical guards backed
  by add-only `GuardMutant` entries in `guards/guard_mutation.py`.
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

CQ_WINDOW_SCHEMA = "physproof-r7-cq-gravity-window-v1"
LANE_ID = "ASSUME-4b"
EVIDENCE_CLASS = "C"
EPISTEMIC_STATUS = "computed_not_proved"
KERNEL_AUTHORITY = 0
COMPUTE_UNITS_USED = 0.0
PREREG_PLAN_PATH = "docs/research/r7_assume4b_cq_window.md"
PREREG_COMMIT_SHA = "afc5e71cc36d9b08b64070eccb29faebe27bc8c1"

DUAL_FORMULA_MAX_REL_DIFF = 1.0e-10
TABLE_AUDIT_WARN_REL_DIFF = 0.02
HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

VALID_MODEL_VERDICTS: frozenset[str] = frozenset(
    {
        "excluded",
        "conditionally_excluded_if_differential_valid",
        "survives_window_open",
        "model_outside_fom_scope",
    }
)

# ---------------------------------------------------------------------------
# SI / CODATA 2018 Physical Constants (Aligned with ASSUME-6)
# ---------------------------------------------------------------------------

C_SI = 299_792_458.0  # m s^-1 (exact SI)
HBAR_SI = 1.054_571_817e-34  # J s (CODATA 2018)
G_SI = 6.674_30e-11  # m^3 kg^-1 s^-2 (CODATA 2018)
KB_SI = 1.380_649e-23  # J K^-1 (exact SI)
NA_SI = 6.022_140_76e23  # mol^-1 (exact SI)
M_PROTON_SI = 1.672_621_923_69e-27  # kg (CODATA 2018)
AMU_SI = 1.660_539_066_60e-27  # kg (CODATA 2018)

LP_SI = math.sqrt(HBAR_SI * G_SI / (C_SI**3))
MP_SI = math.sqrt(HBAR_SI * C_SI / G_SI)

# Oppenheim et al. (Nat. Commun. 14, 7910 (2023)) baseline parameters
OPP_CAVENDISH_N = 1.0e26
OPP_CAVENDISH_SIGMA_A = 1.0e-7  # m s^-2
OPP_CAVENDISH_DT = 100.0  # s
OPP_CAVENDISH_FOM = 1.0e14  # m^2 s^-3
OPP_RN_M = 1.0e-15  # m (nuclear scale)
OPP_VB_EARTH_M3 = 1.0e15  # m^3 (~ r_E^2 * h)
OPP_HEAVY_MN_KG = 1.0e-25  # kg (order-of-magnitude heavy-nucleus mass yielding 10^-1 kg s at Cavendish)

# Published order-of-magnitude closure thresholds drawn in Janse et al. Fig. 1
# and Nat. Commun. 14, 7910 (2023) Eqs. (44), (46), (47)
OPP_V1B_CAVENDISH_UPPER = 1.0e-41  # kg^2 s m^-3
OPP_V1B_LOWER_NATCOMM = 1.0e-9  # kg^2 s m^-3 (Eq. (44): N_lam=1e3, M=1e-24, V=1e-37, lam=10)
OPP_V1B_LOWER_ARXIV22 = 1.0e-24  # kg^2 s m^-3 (arXiv:2203.01982v1: M=1e-24, V=1e-25, lam=10)

OPP_V2_CAVENDISH_UPPER = 1.0e-1  # kg s (Eq. (46) published order-of-magnitude)
OPP_V2_LOWER_GERLICH = 1.0e-25  # kg s (M_lam / lam = 1e-24 / 10)
OPP_V2_FOM_CLOSURE_FIG1 = 1.0e-10  # m^2 s^-3 (24 decades below Cavendish 1e14; Janse Fig. 1 upper band)

OPP_V3_CAVENDISH_UPPER = 1.0e-9  # kg^2 s m^-1 (Eq. (47) published order-of-magnitude)
OPP_V3_LOWER_NATCOMM = 1.0e-35  # kg^2 s m^-1 (Eq. (47) published order-of-magnitude)
OPP_V3_LOWER_ARXIV22 = 1.0e-40  # kg^2 s m^-1 (arXiv:2203.01982v1: M^2 / (R * lam), R=1e-9 m)
OPP_V3_FOM_CLOSURE_FIG1 = 1.0e-12  # m^2 s^-3 (26 decades below Cavendish 1e14; Janse Fig. 1 lower band)

# Standard atomic weights (kg/mol) and nuclei-per-formula-unit for all Table I materials
# Used strictly for independent molar-mass verification of Table I nuclear counts N
MATERIAL_SPECS: dict[str, dict[str, float]] = {
    "Rb": {"molar_mass_kg_mol": 0.0854678, "nuclei_per_unit": 1.0, "avg_mass_number": 85.47},
    "Cs": {"molar_mass_kg_mol": 0.13290545, "nuclei_per_unit": 1.0, "avg_mass_number": 132.91},
    "Au": {"molar_mass_kg_mol": 0.19696657, "nuclei_per_unit": 1.0, "avg_mass_number": 196.97},
    "Si3N4": {"molar_mass_kg_mol": 0.140283, "nuclei_per_unit": 7.0, "avg_mass_number": 20.04},
    "SiO2": {"molar_mass_kg_mol": 0.060084, "nuclei_per_unit": 3.0, "avg_mass_number": 20.03},
    "SiC": {"molar_mass_kg_mol": 0.040096, "nuclei_per_unit": 2.0, "avg_mass_number": 20.05},
    "Nd2Fe14B": {"molar_mass_kg_mol": 1.08112, "nuclei_per_unit": 17.0, "avg_mass_number": 63.60},
    "Si": {"molar_mass_kg_mol": 0.0280855, "nuclei_per_unit": 1.0, "avg_mass_number": 28.09},
    "Mg+": {"molar_mass_kg_mol": 0.024305, "nuclei_per_unit": 1.0, "avg_mass_number": 24.31},
    "C": {"molar_mass_kg_mol": 0.012011, "nuclei_per_unit": 1.0, "avg_mass_number": 12.01},
    # Borosilicate glass: Janse Table I footnote (*) assumes 80% SiO2 and 20% B2O3 by mass
    "SiO2_B2O3_80_20": {
        "molar_mass_kg_mol": 1.0 / (0.80 / 0.060084 + 0.20 / 0.069618),
        "nuclei_per_unit": (0.80 * 3.0 / 0.060084 + 0.20 * 5.0 / 0.069618)
        / (0.80 / 0.060084 + 0.20 / 0.069618),
        "avg_mass_number": 18.43,
    },
    "Al": {"molar_mass_kg_mol": 0.02698154, "nuclei_per_unit": 1.0, "avg_mass_number": 26.98},
    "GaAs": {"molar_mass_kg_mol": 0.144645, "nuclei_per_unit": 2.0, "avg_mass_number": 72.32},
    "Be+": {"molar_mass_kg_mol": 0.00901218, "nuclei_per_unit": 1.0, "avg_mass_number": 9.01},
    "Sr+": {"molar_mass_kg_mol": 0.08762, "nuclei_per_unit": 1.0, "avg_mass_number": 87.62},
    "Yb+": {"molar_mass_kg_mol": 0.173045, "nuclei_per_unit": 1.0, "avg_mass_number": 173.05},
    "Pb": {"molar_mass_kg_mol": 0.2072, "nuclei_per_unit": 1.0, "avg_mass_number": 207.20},
}


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentRow:
    experiment_id: str
    label: str
    exp_type: str
    material: str
    mass_kg: float
    nuclei_n_prr: float
    nuclei_n_arxiv: float
    f0_hz: float | None
    sqrt_sf_n_rthz: float
    sqrt_sa_printed_ms2_rthz: float
    fom_printed_prr: float
    fom_printed_arxiv: float
    is_differential: bool
    phi_b_earth_valid: bool
    is_cavendish_baseline: bool
    citation: str
    note: str = ""


@dataclass(frozen=True)
class DualFormulaCheck:
    check_id: str
    scope: str
    quantity: str
    unit: str
    formula_a_desc: str
    formula_b_desc: str
    value_a: float
    value_b: float
    rel_diff: float
    notes: str = ""


@dataclass(frozen=True)
class CoherenceBenchmark:
    benchmark_id: str
    label: str
    citation: str
    mass_kg: float
    n_constituents: float
    lambda_s_inv: float
    v_lambda_m3: float | None
    r_lambda_m: float | None
    center_of_mass_superposition: bool
    notes: str


@dataclass(frozen=True)
class ModelWindowEvaluation:
    model_id: str
    name: str
    category: str  # "continuous" | "discrete" | "relativistic_or_extension"
    coupling_symbol: str
    coupling_unit: str
    formula_summary: str
    upper_cavendish: float | None
    upper_direct_earth: float | None
    upper_all_incl_diff: float | None
    lower_bound_baseline: float | None
    decades_cavendish: float | None
    decades_direct_earth: float | None
    decades_all_incl_diff: float | None
    fom_closure_threshold: float | None
    best_direct_experiment: str
    best_all_experiment: str
    verdict: str
    caveats: str
    citations: tuple[str, ...]


# ---------------------------------------------------------------------------
# Fail-Closed Validation Guards
# ---------------------------------------------------------------------------


class CQWindowGuardError(ValueError):
    """Raised when any fail-closed epistemic, physical, or numerical guard trips."""


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_positive_physical_inputs(
    *,
    mass_kg: float,
    nuclei_n: float,
    sqrt_sf_n_rthz: float,
    r_n_m: float = OPP_RN_M,
    coherence_mass_kg: float = 1.0e-24,
    coherence_lambda_s_inv: float = 10.0,
) -> None:
    """Guard 8: Reject non-positive or non-finite physical parameters."""
    params = (
        ("mass_kg", mass_kg),
        ("nuclei_n", nuclei_n),
        ("sqrt_sf_n_rthz", sqrt_sf_n_rthz),
        ("r_n_m", r_n_m),
        ("coherence_mass_kg", coherence_mass_kg),
        ("coherence_lambda_s_inv", coherence_lambda_s_inv),
    )
    has_nonpositive = any((not _is_finite_number(v)) or float(v) <= 0.0 for _, v in params)
    if has_nonpositive:
        bad = [(k, v) for k, v in params if (not _is_finite_number(v)) or float(v) <= 0.0]
        raise CQWindowGuardError(f"Non-positive or non-finite physical inputs rejected: {bad}")


def validate_dual_formula_check(check: DualFormulaCheck) -> None:
    """Guard 1: Fail-closed parity check between two algebraically independent formulas."""
    if not _is_finite_number(check.value_a) or not _is_finite_number(check.value_b):
        raise CQWindowGuardError(
            f"{check.check_id}: non-finite recomputation ({check.value_a!r}, {check.value_b!r})"
        )
    denom = max(abs(check.value_a), abs(check.value_b), 1.0e-300)
    recomputed_rel = abs(check.value_a - check.value_b) / denom
    if recomputed_rel > DUAL_FORMULA_MAX_REL_DIFF or check.rel_diff > DUAL_FORMULA_MAX_REL_DIFF:
        raise CQWindowGuardError(
            f"{check.check_id}: dual-formula parity exceeded threshold "
            f"(rel_diff={recomputed_rel:.3e} > {DUAL_FORMULA_MAX_REL_DIFF:.1e})"
        )


def validate_model_window_evaluation(ev: ModelWindowEvaluation) -> None:
    """Guards 2 & 3: Enforce direct-vs-differential quarantine and strict window-ordering verdicts."""
    if ev.verdict not in VALID_MODEL_VERDICTS:
        raise CQWindowGuardError(f"{ev.model_id}: invalid verdict {ev.verdict!r}")

    if ev.verdict == "model_outside_fom_scope":
        return

    # Special case: V1a divergent integral has upper_direct_earth == 0.0 or None with divergent note
    if ev.model_id == "V1a":
        if ev.verdict != "excluded":
            raise CQWindowGuardError("V1a constant-everywhere continuous kernel must be excluded")
        return

    if not (
        _is_finite_number(ev.upper_direct_earth)
        and _is_finite_number(ev.upper_all_incl_diff)
        and _is_finite_number(ev.lower_bound_baseline)
    ):
        raise CQWindowGuardError(f"{ev.model_id}: finite upper/lower bounds required for verdict {ev.verdict!r}")

    u_dir = float(ev.upper_direct_earth)
    u_all = float(ev.upper_all_incl_diff)
    lo = float(ev.lower_bound_baseline)

    # Guard 2: Differential / space-based experiments alone cannot confer unconditional "excluded"
    # while direct Earth measurements leave the window open (u_dir >= lo).
    if ev.verdict == "excluded" and u_dir >= lo:
        raise CQWindowGuardError(
            f"{ev.model_id}: cannot claim unconditional 'excluded' when direct Earth upper bound "
            f"({u_dir:.3e}) >= lower bound ({lo:.3e}); differential/space bounds require conditional verdict"
        )

    # Guard 3: Strict ordering consistency for survives / conditional verdicts.
    if ev.verdict == "survives_window_open" and (u_dir < lo or u_all < lo):
        raise CQWindowGuardError(
            f"{ev.model_id}: verdict 'survives_window_open' inconsistent with upper < lower "
            f"(u_dir={u_dir:.3e}, u_all={u_all:.3e}, lower={lo:.3e})"
        )
    if ev.verdict == "conditionally_excluded_if_differential_valid" and not (u_dir >= lo and u_all < lo):
        raise CQWindowGuardError(
            f"{ev.model_id}: verdict 'conditionally_excluded_if_differential_valid' requires "
            f"u_dir >= lower > u_all (got u_dir={u_dir:.3e}, u_all={u_all:.3e}, lower={lo:.3e})"
        )


def validate_assume4a_tradeoff_check(
    *,
    delta_a_ms2: float,
    m2_kg: float,
    d2_4a_momentum_rate: float,
    gamma_decoherence_s_inv: float,
    d2_opp_half_convention: float,
    d0_lindblad_rate: float,
    d1_drift_coupling: float,
    expect_saturated_or_valid: bool = True,
) -> dict[str, float]:
    """Guard 7: Verify ASSUME-4a continuous tradeoff normalization & invariant 1/8 constant."""
    lhs_vel = (delta_a_ms2**2) / 8.0
    rhs_vel = (d2_4a_momentum_rate / (m2_kg**2)) * gamma_decoherence_s_inv
    lhs_mom = ((m2_kg * delta_a_ms2) ** 2) / 8.0
    rhs_mom = d2_4a_momentum_rate * gamma_decoherence_s_inv

    # Normalization bridge: D2_4a = 2 * D2_Opp (covariance rate vs Oppenheim half-second-moment)
    bridge_rel = abs(d2_4a_momentum_rate - 2.0 * d2_opp_half_convention) / max(
        abs(d2_4a_momentum_rate), 1.0e-300
    )
    if bridge_rel > DUAL_FORMULA_MAX_REL_DIFF:
        raise CQWindowGuardError(
            f"ASSUME-4a normalization bridge broken: D2_4a != 2 * D2_Opp (rel_diff={bridge_rel:.3e})"
        )

    # Generator-level check: |D1|^2 / 4 <= D2_4a * D0  <=>  |D1|^2 / 2 <= D2_Opp * D0
    gen_lhs_4a = (d1_drift_coupling**2) / 4.0
    gen_rhs_4a = d2_4a_momentum_rate * d0_lindblad_rate
    tol = 1.0e-12 * max(abs(lhs_vel), abs(rhs_vel), 1.0e-300)
    if expect_saturated_or_valid and (rhs_vel + tol < lhs_vel or gen_rhs_4a + 1.0e-12 * max(gen_lhs_4a, 1.0e-300) < gen_lhs_4a):
        raise CQWindowGuardError(
            f"ASSUME-4a continuous tradeoff violated: Delta_a^2/8={lhs_vel:.6e} > (D2/m2^2)*Gamma={rhs_vel:.6e}"
        )

    return {
        "lhs_velocity_jitter_product": lhs_vel,
        "rhs_velocity_jitter_product": rhs_vel,
        "lhs_momentum_jitter_product": lhs_mom,
        "rhs_momentum_jitter_product": rhs_mom,
        "generator_lhs_4a": gen_lhs_4a,
        "generator_rhs_4a": gen_rhs_4a,
        "ratio_rhs_to_lhs": rhs_vel / lhs_vel if lhs_vel > 0.0 else float("inf"),
        "normalization_bridge_rel_diff": bridge_rel,
    }


def canonical_payload_sha256(raw_computed_output: Mapping[str, Any]) -> str:
    """Compute deterministic canonical SHA-256 over the raw computed JSON payload."""
    canonical_bytes = json.dumps(
        raw_computed_output, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def validate_receipt(receipt: Mapping[str, Any]) -> None:
    """Guards 4, 5, 6 (plus re-running Guards 1, 2, 3, 7, 8) on the full campaign receipt."""
    # Guard 4: Strict Class-C / zero-kernel-authority epistemic boundary.
    invalid_epistemic = (
        receipt.get("kernel_authority") != 0
        or receipt.get("evidence_class") != EVIDENCE_CLASS
        or receipt.get("epistemic_status") != EPISTEMIC_STATUS
    )
    if invalid_epistemic:
        raise CQWindowGuardError(
            "Receipt violated epistemic boundary: requires kernel_authority=0, "
            f"evidence_class={EVIDENCE_CLASS!r}, epistemic_status={EPISTEMIC_STATUS!r}"
        )

    # Guard 5: Pre-registration plan path & git commit SHA required.
    plan_path = receipt.get("preregistration_plan_path")
    plan_sha = receipt.get("preregistration_commit_sha")
    invalid_prereg = (
        not isinstance(plan_path, str)
        or not plan_path.strip().endswith("r7_assume4b_cq_window.md")
        or not isinstance(plan_sha, str)
        or HEX_SHA_RE.match(plan_sha.strip()) is None
    )
    if invalid_prereg:
        raise CQWindowGuardError(
            f"Receipt missing valid pre-registration link (path={plan_path!r}, sha={plan_sha!r})"
        )

    # Guard 6: Canonical SHA-256 integrity of raw computed output.
    raw_out = receipt.get("raw_computed_output")
    claimed_sha = receipt.get("raw_output_sha256")
    if not isinstance(raw_out, Mapping) or not isinstance(claimed_sha, str) or SHA256_HEX_RE.match(claimed_sha) is None:
        raise CQWindowGuardError("Receipt missing raw_computed_output or malformed raw_output_sha256")
    recomputed_sha = canonical_payload_sha256(raw_out)
    if claimed_sha != recomputed_sha:
        raise CQWindowGuardError(
            f"Receipt raw_output_sha256 mismatch: claimed={claimed_sha} != recomputed={recomputed_sha}"
        )

    # Re-validate dual-formula checks and model verdicts inside raw_computed_output
    for chk_dict in raw_out.get("dual_formula_checks", []):
        validate_dual_formula_check(DualFormulaCheck(**chk_dict))

    for mv_dict in raw_out.get("model_evaluations", []):
        mv = ModelWindowEvaluation(
            **{**mv_dict, "citations": tuple(mv_dict["citations"])}
        )
        validate_model_window_evaluation(mv)


# ---------------------------------------------------------------------------
# Complete 46-Experiment Dataset (arXiv:2403.08912v1 & PRR 6, 033076 Table I)
# ---------------------------------------------------------------------------


def load_janse24_table1() -> tuple[ExperimentRow, ...]:
    """Return all 46 experiments from Janse et al. (2024) Table I (arXiv v1 & PRR 6, 033076)."""
    rows: tuple[ExperimentRow, ...] = (
        ExperimentRow(
            "asenbaum_17", "Asenbaum '17", "Atom interfer.", "Rb",
            1.44e-19, 1.00e6, 1.00e6, None, 7.08e-28, 4.91e-9, 2.41e-11, 2.41e-11,
            True, True, False, "Phys. Rev. Lett. 118, 183602 (2017)",
            "Differential phase-shift measurement; open marker in Janse Fig. 1",
        ),
        ExperimentRow(
            "biedermann_15", "Biedermann '15", "Atom interfer.", "Cs",
            2.21e-17, 1.00e8, 1.00e8, None, 9.09e-25, 4.12e-8, 1.70e-7, 1.70e-7,
            True, True, False, "Phys. Rev. A 91, 033629 (2015)",
            "Differential phase-shift measurement; open marker in Janse Fig. 1",
        ),
        ExperimentRow(
            "armano_18", "Armano '18", "Massive", "Au",
            1.93, 5.89e24, 5.89e24, None, 3.35e-15, 1.74e-15, 1.78e-5, 1.78e-5,
            True, False, False, "Phys. Rev. Lett. 120, 061101 (2018)",
            "LISA Pathfinder at Earth-Sun L1; differential arm + off-Earth Phi_b; open marker in Janse Fig. 1",
        ),
        ExperimentRow(
            "gisler_22", "Gisler '22", "Nanowire", "Si3N4",
            9.30e-15, 2.79e11, 2.79e11, 1.41e6, 9.60e-21, 1.03e-6, 2.98e-1, 2.98e-1,
            False, True, False, "Phys. Rev. Lett. 129, 104301 (2022) [arXiv:2112.03730]",
            "Lowest direct absolute Earth FOM_D2; soft-clamped Si3N4 string at 46 mK, Q=2.41e9",
        ),
        ExperimentRow(
            "seis_22", "Seis '22", "Membrane", "Si3N4",
            1.50e-11, 4.51e14, 4.51e14, 1.49e6, 6.50e-19, 4.33e-8, 8.46e-1, 8.46e-1,
            False, True, False, "Nat. Commun. 13, 1507 (2022) [arXiv:2107.05552]",
            "2nd lowest direct Earth FOM_D2; ultracoherent Si3N4 membrane",
        ),
        ExperimentRow(
            "martynov_16", "Martynov '16", "Massive", "SiO2",
            4.00e1, 1.20e27, 1.20e27, 1.00e2, 1.57e-12, 3.92e-14, 1.85, 1.85,
            False, True, False, "Phys. Rev. D 93, 112004 (2016)",
            "Advanced LIGO 40 kg fused-silica mirror; value via Carney et al. review",
        ),
        ExperimentRow(
            "fogliano_21", "Fogliano '21", "Nanowire", "SiC",
            1.60e-14, 4.82e11, 4.82e11, 1.16e4, 4.00e-20, 2.50e-6, 3.01, 3.01,
            False, True, False, "Nat. Commun. 12, 4124 (2021)",
            "Dilution-fridge SiC nanowire optomechanical force sensor",
        ),
        ExperimentRow(
            "fuchs_24", "Fuchs '24", "Magnetic lev.", "Nd2Fe14B",
            4.00e-7, 3.79e18, 3.79e18, 2.67e1, 5.00e-16, 1.25e-9, 5.92, 5.92,
            False, True, False, "Sci. Adv. 10, eadk2949 (2024) [arXiv:2303.03545]",
            "Meissner-levitated magnet with SQUID readout; not thermally limited (diamond in Janse Fig. 1)",
        ),
        ExperimentRow(
            "hamilton_15", "Hamilton '15", "Atom interfer.", "Cs",
            4.41e-18, 2.00e7, 2.00e7, None, 2.60e-21, 5.89e-4, 6.93, 6.93,
            True, True, False, "Phys. Rev. Lett. 114, 100405 (2015)",
            "Optical-cavity atom interferometer; open marker in Janse Fig. 1",
        ),
        ExperimentRow(
            "mamin_01", "Mamin '01", "Nanobeam", "Si",
            6.85e-13, 1.47e13, 1.47e13, 4.98e3, 8.20e-19, 1.20e-6, 2.11e1, 2.11e1,
            False, True, False, "Appl. Phys. Lett. 79, 3358 (2001)",
        ),
        ExperimentRow(
            "monteiro_20", "Monteiro '20", "Optical lev.", "SiO2",
            9.42e-13, 2.84e13, 2.27e14, 6.30e1, 8.78e-19, 9.32e-7, 2.46e1, 1.97e2,
            False, True, False, "Phys. Rev. A 101, 053835 (2020)",
            "PRR 6, 033076 updated N from 2.27e14 (arXiv v1) to 2.84e13 and FOM from 1.97e2 to 2.46e1; diamond in Fig. 1",
        ),
        ExperimentRow(
            "timberlake_23", "Timberlake '23", "Magnetic lev.", "Nd2Fe14B",
            2.30e-8, 2.18e17, 2.18e17, 4.24e1, 3.40e-16, 1.48e-8, 4.76e1, 4.76e1,
            False, True, False, "Phys. Rev. Research 6, 033345 (2024) [arXiv:2310.03880]",
            "Levitated micromagnet cylinder; not thermally limited (diamond in Janse Fig. 1)",
        ),
        ExperimentRow(
            "liang_22", "Liang '22", "Optical lev.", "SiO2",
            4.68e-18, 1.41e8, 1.41e8, 1.75e5, 4.34e-21, 9.27e-4, 1.21e2, 1.21e2,
            False, True, False, "Fund. Res. 3, 57 (2023)",
            "Optically levitated nanosphere; diamond in Janse Fig. 1",
        ),
        ExperimentRow(
            "maiwald_09", "Maiwald '09", "Trapped ion", "Mg+",
            4.04e-26, 1.00, 1.00, 1.00e6, 4.60e-25, 1.14e1, 1.30e2, 1.30e2,
            False, True, False, "Nat. Phys. 5, 551 (2009)",
        ),
        ExperimentRow(
            "norte_16", "Norte '16", "Membrane", "Si3N4",
            2.30e-11, 6.91e14, 6.91e14, 1.50e5, 1.00e-17, 4.35e-7, 1.31e2, 1.31e2,
            False, True, False, "Phys. Rev. Lett. 116, 147202 (2016)",
        ),
        ExperimentRow(
            "kampel_17", "Kampel '17", "Membrane", "Si3N4",
            1.00e-11, 3.00e14, 3.00e14, 1.60e6, 9.81e-18, 9.81e-7, 2.89e2, 2.89e2,
            False, True, False, "Phys. Rev. X 7, 021008 (2017)",
        ),
        ExperimentRow(
            "heritier_18", "Heritier '18", "Nanowire", "C",
            4.10e-15, 2.06e11, 2.06e11, 2.50e4, 1.88e-19, 4.59e-5, 4.33e2, 4.33e2,
            False, True, False, "Nano Lett. 18, 1814 (2018)",
        ),
        ExperimentRow(
            "tebbenjohanns_20", "Tebbenjohanns '20", "Optical lev.", "SiO2",
            3.49e-18, 1.05e8, 1.05e8, 1.46e5, 8.00e-21, 2.29e-3, 5.52e2, 5.52e2,
            False, True, False, "Phys. Rev. Lett. 124, 013603 (2020)",
        ),
        ExperimentRow(
            "tebbenjohanns_19", "Tebbenjohanns '19", "Optical lev.", "SiO2",
            3.49e-18, 1.05e8, 1.05e8, 1.46e5, 1.00e-20, 2.87e-3, 8.63e2, 8.63e2,
            False, True, False, "Phys. Rev. Lett. 122, 223601 (2019)",
        ),
        ExperimentRow(
            "lewandowski_21", "Lewandowski '21", "Magnetic lev.", "SiO2_B2O3_80_20",
            2.50e-10, 8.26e15, 8.26e15, 1.75, 8.83e-17, 3.53e-7, 1.03e3, 1.03e3,
            False, True, False, "Phys. Rev. Appl. 15, 014050 (2021)",
            "Borosilicate glass modeled as 80% SiO2 + 20% B2O3 per Janse Table I footnote (*)",
        ),
        ExperimentRow(
            "teufel_09", "Teufel '09", "Nanowire", "Al",
            5.50e-15, 1.23e11, 1.23e11, 1.04e6, 5.10e-19, 9.27e-5, 1.05e3, 1.05e3,
            False, True, False, "Nat. Nanotechnol. 4, 820 (2009)",
        ),
        ExperimentRow(
            "cripe_19", "Cripe '19", "Nanobeam", "GaAs",
            5.00e-11, 4.16e14, 4.16e14, 8.76e2, 9.81e-17, 1.96e-6, 1.60e3, 1.60e3,
            False, True, False, "Nature 568, 364 (2019)",
        ),
        ExperimentRow(
            "reinhardt_16", "Reinhardt '16", "Membrane", "Si3N4",
            4.00e-12, 1.20e14, 1.20e14, 4.08e4, 2.00e-17, 5.00e-6, 3.00e3, 3.00e3,
            False, True, False, "Phys. Rev. X 6, 021001 (2016)",
        ),
        ExperimentRow(
            "gieseler_13", "Gieseler '13", "Optical lev.", "SiO2",
            3.00e-18, 9.03e7, 9.03e7, 1.25e5, 2.00e-20, 6.67e-3, 4.01e3, 4.01e3,
            False, True, False, "Nat. Phys. 9, 806 (2013)",
        ),
        ExperimentRow(
            "delic_20", "Delic '20", "Optical lev.", "SiO2",
            2.83e-18, 8.52e7, 8.52e7, 3.05e5, 1.94e-20, 6.87e-3, 4.02e3, 4.02e3,
            False, True, False, "Science 367, 892 (2020)",
        ),
        ExperimentRow(
            "corbitt_07", "Corbitt '07", "Mesoscopic", "SiO2",
            1.00e-3, 3.01e22, 3.01e22, 1.80e3, 3.95e-13, 3.95e-10, 4.70e3, 4.70e3,
            False, True, False, "Phys. Rev. Lett. 98, 150802 (2007)",
        ),
        ExperimentRow(
            "westphal_21", "Westphal '21", "Mesoscopic", "Au",
            2.18e-4, 6.66e20, 6.66e20, 3.59e-3, 9.07e-13, 4.16e-9, 1.15e4, 1.15e4,
            False, True, False, "Nature 591, 225 (2021)",
            "Millimeter-scale Au gravitational torsion balance",
        ),
        ExperimentRow(
            "rider_18", "Rider '18", "Optical lev.", "SiO2",
            1.53e-13, 4.62e12, 4.62e12, 2.50e2, 1.15e-17, 7.50e-5, 2.60e4, 2.60e4,
            False, True, False, "Phys. Rev. A 97, 013842 (2018)",
        ),
        ExperimentRow(
            "kawasaki_20", "Kawasaki '20", "Optical lev.", "SiO2",
            8.40e-14, 2.53e12, 2.53e12, 3.01e2, 1.00e-17, 1.19e-4, 3.58e4, 3.58e4,
            False, True, False, "Rev. Sci. Instrum. 91, 083201 (2020)",
        ),
        ExperimentRow(
            "hempston_17", "Hempston '17", "Optical lev.", "SiO2",
            7.60e-19, 2.29e7, 2.29e7, 7.20e4, 3.20e-20, 4.21e-2, 4.06e4, 4.06e4,
            False, True, False, "Appl. Phys. Lett. 111, 133111 (2017)",
        ),
        ExperimentRow(
            "debonis_18", "De Bonis '18", "Nanotube", "C",
            8.60e-21, 4.32e5, 4.32e5, 2.92e7, 4.30e-21, 5.00e-1, 1.08e5, 1.08e5,
            False, True, False, "Nano Lett. 18, 5324 (2018)",
        ),
        ExperimentRow(
            "halg_21", "Halg '21", "Membrane", "Si3N4",
            1.40e-11, 4.21e14, 4.21e14, 1.42e6, 2.80e-16, 2.00e-5, 1.68e5, 1.68e5,
            False, True, False, "Phys. Rev. Appl. 15, L021001 (2021)",
        ),
        ExperimentRow(
            "priel_22", "Priel '22", "Optical lev.", "SiO2",
            5.85e-13, 1.76e13, 1.76e13, 1.00e5, 1.00e-16, 1.71e-4, 5.14e5, 5.14e5,
            False, True, False, "Sci. Adv. 8, eabo2361 (2022)",
        ),
        ExperimentRow(
            "moser_13", "Moser '13", "Nanotube", "C",
            1.00e-20, 5.02e5, 5.02e5, 4.20e6, 1.20e-20, 1.20, 7.23e5, 7.23e5,
            False, True, False, "Nat. Nanotechnol. 8, 493 (2013)",
        ),
        ExperimentRow(
            "weber_16", "Weber '16", "Nanotube", "C",
            9.60e-18, 4.82e8, 4.82e8, 4.60e7, 3.90e-19, 4.06e-2, 7.95e5, 7.95e5,
            False, True, False, "Nat. Commun. 7, 12496 (2016)",
        ),
        ExperimentRow(
            "ranjit_16", "Ranjit '16", "Optical lev.", "SiO2",
            3.75e-17, 1.13e9, 1.13e9, 2.83e3, 1.63e-18, 4.35e-2, 2.14e6, 2.14e6,
            False, True, False, "Phys. Rev. A 93, 053801 (2016)",
        ),
        ExperimentRow(
            "krause_12", "Krause '12", "Membrane", "Si3N4",
            1.00e-11, 3.00e14, 3.00e14, 2.75e4, 9.81e-16, 9.81e-5, 2.89e6, 2.89e6,
            False, True, False, "Nat. Photon. 6, 768 (2012)",
        ),
        ExperimentRow(
            "nichol_12", "Nichol '12", "Nanowire", "Si",
            2.66e-17, 5.72e8, 5.72e8, 7.86e5, 1.95e-18, 7.33e-2, 3.07e6, 3.07e6,
            False, True, False, "Phys. Rev. B 85, 054414 (2012)",
        ),
        ExperimentRow(
            "biercuk_10", "Biercuk '10", "Trapped ion", "Be+",
            1.95e-24, 1.30e2, 1.30e2, 8.67e5, 3.90e-22, 2.00e2, 5.22e6, 5.22e6,
            False, True, False, "Nat. Nanotechnol. 5, 646 (2010)",
        ),
        ExperimentRow(
            "ranjit_15", "Ranjit '15", "Optical lev.", "SiO2",
            3.75e-14, 1.13e12, 1.13e12, 1.07e3, 2.17e-16, 5.79e-3, 3.78e7, 3.78e7,
            False, True, False, "Phys. Rev. A 91, 051805 (2015)",
        ),
        ExperimentRow(
            "affolter_20", "Affolter '20", "Trapped ion", "Be+",
            1.50e-24, 1.00e2, 1.00e2, 1.58e6, 1.20e-21, 8.02e2, 6.43e7, 6.43e7,
            False, True, False, "Phys. Rev. A 102, 052609 (2020)",
        ),
        ExperimentRow(
            "timberlake_19", "Timberlake '19", "Magnetic lev.", "Nd2Fe14B",
            4.00e-6, 3.79e19, 3.79e19, 1.94e1, 7.85e-12, 1.96e-6, 1.46e8, 1.46e8,
            False, True, False, "Appl. Phys. Lett. 115, 224101 (2019)",
        ),
        ExperimentRow(
            "guzman_14", "Guzman C. '14", "Mesoscopic", "SiO2",
            2.50e-5, 7.53e20, 7.53e20, 1.07e4, 2.45e-11, 9.81e-7, 7.24e8, 7.24e8,
            False, True, False, "Appl. Phys. Lett. 104, 221111 (2014)",
        ),
        ExperimentRow(
            "shaniv_17", "Shaniv '17", "Trapped ion", "Sr+",
            1.44e-25, 1.00, 1.00, 1.13e6, 2.80e-20, 1.94e5, 3.78e10, 3.78e10,
            False, True, False, "Nat. Commun. 8, 14157 (2017)",
        ),
        ExperimentRow(
            "blums_18", "Blums '18", "Trapped ion", "Yb+",
            2.89e-25, 1.00, 1.00, 8.29e5, 3.47e-19, 1.20e6, 1.44e12, 1.44e12,
            False, True, False, "Sci. Adv. 4, eaao4453 (2018)",
        ),
        ExperimentRow(
            "cavendish_1798", "Cavendish 1798", "Massive", "Pb",
            1.00, 1.00e26, 1.00e26, 2.00e-3, 1.00e-6, 1.00e-6, 1.00e14, 1.00e14,
            False, True, True, "Phil. Trans. R. Soc. 88, 469 (1798)",
            "Oppenheim baseline: N=1e26, sigma_a=1e-7 m/s^2, Delta_T=100 s -> sqrt(S_a)=1e-6, FOM=1e14",
        ),
    )
    for row in rows:
        validate_positive_physical_inputs(
            mass_kg=row.mass_kg,
            nuclei_n=row.nuclei_n_prr,
            sqrt_sf_n_rthz=row.sqrt_sf_n_rthz,
        )
    return rows


def load_coherence_benchmarks() -> tuple[CoherenceBenchmark, ...]:
    """Return opened matter-wave and macroscopic-cat coherence benchmarks."""
    return (
        CoherenceBenchmark(
            benchmark_id="gerlich_11_natcomm",
            label="Gerlich '11 (Oppenheim Nat. Commun. 2023 baseline)",
            citation="Nat. Commun. 2, 263 (2011); Nat. Commun. 14, 7910 (2023) Eqs. (44), (46), (47)",
            mass_kg=1.0e-24,
            n_constituents=1.0e3,
            lambda_s_inv=10.0,
            v_lambda_m3=1.0e-37,
            r_lambda_m=1.0e-12,
            center_of_mass_superposition=True,
            notes="Published Oppenheim baseline: M_lam=1e-24 kg, N_lam=1e3, V_lam=1e-15*1e-15*1e-7=1e-37 m^3, R_lam=1e-12 m, lam=10 s^-1",
        ),
        CoherenceBenchmark(
            benchmark_id="gerlich_11_arxiv22",
            label="Gerlich '11 (Oppenheim arXiv:2203.01982v1 baseline)",
            citation="Nat. Commun. 2, 263 (2011); arXiv:2203.01982v1 Sec. IV",
            mass_kg=1.0e-24,
            n_constituents=1.0,
            lambda_s_inv=10.0,
            v_lambda_m3=1.0e-25,
            r_lambda_m=1.0e-9,
            center_of_mass_superposition=True,
            notes="arXiv:2203.01982v1 single-molecule wavepacket: V_lam=1e-9*1e-9*1e-7=1e-25 m^3, R_lam=1e-9 m, without N_lam factor",
        ),
        CoherenceBenchmark(
            benchmark_id="fein_19",
            label="Fein '19 (>25 kDa oligoporphyrin interferometry)",
            citation="Nat. Phys. 15, 1242 (2019); cited in arXiv:2403.08912 Sec. III",
            mass_kg=25_000.0 * AMU_SI,
            n_constituents=2_000.0,
            lambda_s_inv=133.0,
            v_lambda_m3=None,
            r_lambda_m=2.5e-9,
            center_of_mass_superposition=True,
            notes="Janse Sec. III cites M > 25 kDa and lambda = tau^-1 = 133 Hz (~2000 atoms, ~5 nm molecular diameter)",
        ),
        CoherenceBenchmark(
            benchmark_id="pedalino_25_na172kda",
            label="Pedalino '25 (172 kDa Na nanoparticle interferometry)",
            citation="arXiv:2507.21211 (2025) Fig. 2 & Methods",
            mass_kg=172_000.0 * AMU_SI,
            n_constituents=172_000.0 / 22.989769,
            lambda_s_inv=160.0 / (2.0 * 0.983),
            v_lambda_m3=(1.0e-15) * (1.0e-15) * 133.0e-9,
            r_lambda_m=4.0e-9,
            center_of_mass_superposition=True,
            notes=(
                "172 kDa Na clusters (~7482 atoms, diameter ~8 nm -> R~4 nm, grating period d=133 nm, "
                "total Talbot-Lau path 2L=1.966 m at v~160 m/s -> flight time 12.29 ms -> lam<=81.4 s^-1; "
                "V=0.10+/-0.01, mu=15.45, tau_m=2.84e15 s)"
            ),
        ),
        CoherenceBenchmark(
            benchmark_id="bild_23_hbar_caveat",
            label="Bild '23 (16 ug HBAR acoustic cat state — NOT CoM translation)",
            citation="Science 380, 274 (2023) [arXiv:2211.00449]; cited in arXiv:2403.08912 Sec. III",
            mass_kg=16.0e-9,
            n_constituents=1.0,
            lambda_s_inv=1.0e6,
            v_lambda_m3=None,
            r_lambda_m=None,
            center_of_mass_superposition=False,
            notes=(
                "Internal acoustic-mode cat state (16 ug effective mass, lam~1 MHz); displacement is "
                "sub-nuclear (~fm) so orthogonal-mass-density assumption of Nat. Commun. Eq. (43) does NOT hold"
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Dual-Formula Helper
# ---------------------------------------------------------------------------


def _make_check(
    check_id: str,
    scope: str,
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
        scope=scope,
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


# ---------------------------------------------------------------------------
# Core Computation Engine
# ---------------------------------------------------------------------------


def recompute_table1_experiments(
    rows: Sequence[ExperimentRow],
    *,
    edition: str = "prr_2024",
) -> tuple[list[dict[str, Any]], list[DualFormulaCheck]]:
    """Recompute FOM_D2, sqrt(S_a), and molar nuclear count N for every Table I experiment."""
    if edition not in ("prr_2024", "arxiv_2403_v1"):
        raise CQWindowGuardError(f"Unsupported edition {edition!r}")

    recomputed: list[dict[str, Any]] = []
    checks: list[DualFormulaCheck] = []

    for row in rows:
        n_used = row.nuclei_n_prr if edition == "prr_2024" else row.nuclei_n_arxiv
        fom_printed = row.fom_printed_prr if edition == "prr_2024" else row.fom_printed_arxiv
        validate_positive_physical_inputs(
            mass_kg=row.mass_kg,
            nuclei_n=n_used,
            sqrt_sf_n_rthz=row.sqrt_sf_n_rthz,
        )

        # Dual independent formulas for FOM_D2
        sqrt_sa_exact = row.sqrt_sf_n_rthz / row.mass_kg
        fom_a = (sqrt_sa_exact**2) * n_used
        fom_b = (row.sqrt_sf_n_rthz**2) * n_used / (row.mass_kg**2)
        chk = _make_check(
            check_id=f"fom_{edition}_{row.experiment_id}",
            scope="table1_fom",
            quantity=f"FOM_D2 for {row.label} ({edition})",
            unit="m^2 s^-3",
            formula_a_desc="(sqrt(S_F) / m)^2 * N",
            formula_b_desc="(S_F * N) / m^2",
            value_a=fom_a,
            value_b=fom_b,
            notes=row.note,
        )
        checks.append(chk)

        # Independent printed-sqrt(S_a) check and molar-mass N check
        fom_from_printed_sa = (row.sqrt_sa_printed_ms2_rthz**2) * n_used
        rel_diff_sa = abs(sqrt_sa_exact - row.sqrt_sa_printed_ms2_rthz) / row.sqrt_sa_printed_ms2_rthz
        rel_diff_fom_exact_vs_printed = abs(fom_a - fom_printed) / fom_printed
        rel_diff_fom_sa_vs_printed = abs(fom_from_printed_sa - fom_printed) / fom_printed

        spec = MATERIAL_SPECS[row.material]
        n_molar = spec["nuclei_per_unit"] * (row.mass_kg / spec["molar_mass_kg_mol"]) * NA_SI
        rel_diff_n_molar = abs(n_used - n_molar) / n_molar
        m_n_avg = row.mass_kg / n_used
        r_n_material_m = 1.2e-15 * (spec["avg_mass_number"] ** (1.0 / 3.0))

        recomputed.append(
            {
                "experiment_id": row.experiment_id,
                "label": row.label,
                "exp_type": row.exp_type,
                "material": row.material,
                "mass_kg": row.mass_kg,
                "nuclei_n_used": n_used,
                "nuclei_n_molar_independent": n_molar,
                "rel_diff_n_vs_molar": rel_diff_n_molar,
                "n_molar_flagged": rel_diff_n_molar > TABLE_AUDIT_WARN_REL_DIFF,
                "mean_nuclear_mass_kg": m_n_avg,
                "material_nuclear_radius_m": r_n_material_m,
                "f0_hz": row.f0_hz,
                "sqrt_sf_n_rthz": row.sqrt_sf_n_rthz,
                "sqrt_sa_printed_ms2_rthz": row.sqrt_sa_printed_ms2_rthz,
                "sqrt_sa_exact_ms2_rthz": sqrt_sa_exact,
                "rel_diff_sqrt_sa": rel_diff_sa,
                "fom_printed": fom_printed,
                "fom_recomputed_exact": fom_a,
                "fom_recomputed_from_printed_sa": fom_from_printed_sa,
                "rel_diff_fom_exact_vs_printed": rel_diff_fom_exact_vs_printed,
                "rel_diff_fom_sa_vs_printed": rel_diff_fom_sa_vs_printed,
                "fom_audit_flagged": rel_diff_fom_exact_vs_printed > TABLE_AUDIT_WARN_REL_DIFF,
                "decades_below_cavendish": math.log10(OPP_CAVENDISH_FOM / fom_a),
                "is_differential": row.is_differential,
                "phi_b_earth_valid": row.phi_b_earth_valid,
                "is_direct_earth": (not row.is_differential) and row.phi_b_earth_valid,
                "is_cavendish_baseline": row.is_cavendish_baseline,
                "citation": row.citation,
                "note": row.note,
            }
        )

    recomputed.sort(key=lambda r: r["fom_recomputed_exact"])
    for rank, item in enumerate(recomputed, start=1):
        item["rank_by_fom"] = rank

    return recomputed, checks


def classify_two_sided_window(
    *,
    upper_direct: float,
    upper_all: float,
    lower_bound: float,
) -> str:
    """Apply pre-registered decision rules strictly from computed upper/lower bounds."""
    if upper_direct < lower_bound:
        return "excluded"
    if upper_all < lower_bound:
        return "conditionally_excluded_if_differential_valid"
    return "survives_window_open"


def evaluate_all_model_versions(
    recomputed_rows: Sequence[Mapping[str, Any]],
    *,
    r_n_m: float = OPP_RN_M,
    v_b_m3: float = OPP_VB_EARTH_M3,
    g_val: float = G_SI,
) -> tuple[list[ModelWindowEvaluation], list[DualFormulaCheck], dict[str, Any]]:
    """Evaluate every CQ gravity model version treated in Janse '24 & Oppenheim '23."""
    direct_rows = [r for r in recomputed_rows if r["is_direct_earth"] and not r["is_cavendish_baseline"]]
    all_rows = [r for r in recomputed_rows if not r["is_cavendish_baseline"]]
    if not direct_rows or not all_rows:
        raise CQWindowGuardError("Empty direct or full experiment subset")

    best_direct = min(direct_rows, key=lambda r: r["fom_recomputed_exact"])
    best_all = min(all_rows, key=lambda r: r["fom_recomputed_exact"])

    fom_cav = OPP_CAVENDISH_FOM
    fom_dir = float(best_direct["fom_recomputed_exact"])
    fom_all = float(best_all["fom_recomputed_exact"])

    checks: list[DualFormulaCheck] = []
    evaluations: list[ModelWindowEvaluation] = []

    # --- V1a: Ultra-local continuous, Phi-independent everywhere ---
    ev_v1a = ModelWindowEvaluation(
        model_id="V1a",
        name="Ultra-local continuous (Phi-independent noise everywhere)",
        category="continuous",
        coupling_symbol="D_2",
        coupling_unit="kg^2 s m^-3",
        formula_summary="sigma_a^2 ~ (D_2 G^2 / (r_N^4 N Delta_T)) * integral_{R^3} d^3x' D_2 -> diverges",
        upper_cavendish=0.0,
        upper_direct_earth=0.0,
        upper_all_incl_diff=0.0,
        lower_bound_baseline=OPP_V1B_LOWER_NATCOMM,
        decades_cavendish=None,
        decades_direct_earth=None,
        decades_all_incl_diff=None,
        fom_closure_threshold=None,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict="excluded",
        caveats="Excluded immediately by spatial divergence of integral d^3x' D_2 over R^3 (Nat. Commun. Eq. (45), Eq. (148)).",
        citations=("arXiv:2203.01982", "10.1038/s41467-023-43348-2"),
    )
    validate_model_window_evaluation(ev_v1a)
    evaluations.append(ev_v1a)

    # --- V1b: Ultra-local continuous, Earth Phi_b dominated (Nat. Commun. Eq. (44)) ---
    v1b_cav_a = (fom_cav * (r_n_m**4)) / (v_b_m3 * (g_val**2))
    v1b_cav_b = math.exp(math.log(fom_cav) + 4.0 * math.log(r_n_m) - math.log(v_b_m3) - 2.0 * math.log(g_val))
    checks.append(
        _make_check(
            "model_v1b_upper_cavendish", "model_bounds",
            "V1b ultra-local continuous Cavendish upper bound on D_2", "kg^2 s m^-3",
            "(FOM_cav * r_N^4) / (V_b * G^2)", "exp(ln(FOM) + 4*ln(r_N) - ln(V_b) - 2*ln(G))",
            v1b_cav_a, v1b_cav_b,
            "Nat. Commun. Eq. (44) prints order-of-magnitude 10^-41 kg^2 s m^-3",
        )
    )
    v1b_dir_a = (fom_dir * (r_n_m**4)) / (v_b_m3 * (g_val**2))
    v1b_dir_b = math.exp(math.log(fom_dir) + 4.0 * math.log(r_n_m) - math.log(v_b_m3) - 2.0 * math.log(g_val))
    checks.append(
        _make_check(
            "model_v1b_upper_direct", "model_bounds",
            f"V1b ultra-local continuous direct Earth upper bound ({best_direct['label']})", "kg^2 s m^-3",
            "(FOM_direct * r_N^4) / (V_b * G^2)", "exp(ln(FOM) + 4*ln(r_N) - ln(V_b) - 2*ln(G))",
            v1b_dir_a, v1b_dir_b,
        )
    )
    v1b_all = (fom_all * (r_n_m**4)) / (v_b_m3 * (g_val**2))
    v1b_lower = (1.0e3 * (1.0e-24**2)) / (1.0e-37 * 10.0)  # 1e-9 kg^2 s m^-3
    v1b_fom_close = v1b_lower * v_b_m3 * (g_val**2) / (r_n_m**4)
    v1b_verdict = classify_two_sided_window(
        upper_direct=v1b_dir_a, upper_all=v1b_all, lower_bound=v1b_lower
    )
    ev_v1b = ModelWindowEvaluation(
        model_id="V1b",
        name="Ultra-local continuous (non-relativistic, Earth Phi_b dominated)",
        category="continuous",
        coupling_symbol="D_2",
        coupling_unit="kg^2 s m^-3",
        formula_summary="(FOM_D2 * r_N^4) / (V_b * G^2) >= D_2 >= (N_lambda * M_lambda^2) / (V_lambda * lambda)",
        upper_cavendish=v1b_cav_a,
        upper_direct_earth=v1b_dir_a,
        upper_all_incl_diff=v1b_all,
        lower_bound_baseline=v1b_lower,
        decades_cavendish=math.log10(v1b_cav_a / v1b_lower),
        decades_direct_earth=math.log10(v1b_dir_a / v1b_lower),
        decades_all_incl_diff=math.log10(v1b_all / v1b_lower),
        fom_closure_threshold=v1b_fom_close,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict=v1b_verdict,
        caveats=(
            "Already excluded by ~31.6 decades at Cavendish baseline (~46.2 decades at Gisler '22) under "
            "Nat. Commun. Eq. (44) (and by ~16.6 / ~31.2 decades under arXiv:2203.01982v1 lower bound 1e-24). "
            "Assumes D_2(Phi) ~ D_2(Phi_b) dominated by Earth's potential over V_b ~ 1e15 m^3."
        ),
        citations=("arXiv:2203.01982", "10.1038/s41467-023-43348-2", "arXiv:2403.08912"),
    )
    validate_model_window_evaluation(ev_v1b)
    evaluations.append(ev_v1b)

    # --- V2: Ultra-local discrete (jump) model — published Janse/Oppenheim scale ---
    # Scaling directly from Oppenheim Eq. (46): Cavendish FOM=1e14 -> (l_P^3/m_P) D_2 <= 1e-1 kg s,
    # lower bound M_lambda/lambda = 1e-25 kg s -> closure FOM = 1e-10 m^2 s^-3 (Janse Fig. 1).
    v2_pub_scale = OPP_V2_CAVENDISH_UPPER / OPP_CAVENDISH_FOM  # 1e-15 kg s / (m^2 s^-3)
    v2_dir_pub_a = fom_dir * v2_pub_scale
    v2_dir_pub_b = OPP_V2_CAVENDISH_UPPER * (fom_dir / OPP_CAVENDISH_FOM)
    checks.append(
        _make_check(
            "model_v2_upper_direct_published_scale", "model_bounds",
            f"V2 ultra-local discrete direct Earth upper bound (Oppenheim/Janse Eq. (46)/(4) scale, {best_direct['label']})",
            "kg s",
            "FOM_direct * (1e-1 / 1e14)", "1e-1 * (FOM_direct / FOM_cavendish)",
            v2_dir_pub_a, v2_dir_pub_b,
            "Matches Janse Eq. (4) order-of-magnitude upper bound ~10^-16 kg s (exact 2.97e-16 kg s)",
        )
    )
    v2_all_pub = fom_all * v2_pub_scale
    v2_lower_pub = OPP_V2_LOWER_GERLICH  # 1e-25 kg s
    v2_fom_close_pub = v2_lower_pub / v2_pub_scale  # 1e-10 m^2 s^-3
    v2_verdict_pub = classify_two_sided_window(
        upper_direct=v2_dir_pub_a, upper_all=v2_all_pub, lower_bound=v2_lower_pub
    )
    ev_v2_pub = ModelWindowEvaluation(
        model_id="V2_published_scale",
        name="Ultra-local discrete jump (Janse/Oppenheim Eq. (1)/(46) published scale)",
        category="discrete",
        coupling_symbol="(l_P^3 / m_P) D_2",
        coupling_unit="kg s",
        formula_summary="(FOM_D2 * r_N^4) / (m_N * G^2) >= (l_P^3 / m_P) D_2 >= M_lambda / lambda",
        upper_cavendish=OPP_V2_CAVENDISH_UPPER,
        upper_direct_earth=v2_dir_pub_a,
        upper_all_incl_diff=v2_all_pub,
        lower_bound_baseline=v2_lower_pub,
        decades_cavendish=math.log10(OPP_V2_CAVENDISH_UPPER / v2_lower_pub),
        decades_direct_earth=math.log10(v2_dir_pub_a / v2_lower_pub),
        decades_all_incl_diff=math.log10(v2_all_pub / v2_lower_pub),
        fom_closure_threshold=v2_fom_close_pub,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict=v2_verdict_pub,
        caveats=(
            "Under Oppenheim/Janse's published order-of-magnitude normalization (Cavendish 1e14 -> 1e-1 kg s, "
            "lower bound 1e-25 kg s, Fig. 1 threshold FOM=1e-10 m^2/s^3): direct Earth (Gisler '22) leaves "
            "9.47 decades open (Janse Eq. (4) rounds to 1e-16..1e-25 = 9 decades), while differential Rb atom "
            "interferometry (Asenbaum '17, 2.41e-11) drops 0.62 decades (4.14x) below 1e-10 — conditional on "
            "unresolved relative-motion & same-experiment applicability caveats. Note: exact SI with m_N=m_p "
            "shifts upper bound up by 134.2x (see V2_exact_si_nucleon)."
        ),
        citations=("arXiv:2403.08912", "10.1103/PhysRevResearch.6.033076", "10.1038/s41467-023-43348-2"),
    )
    validate_model_window_evaluation(ev_v2_pub)
    evaluations.append(ev_v2_pub)

    # --- V2_exact_si_nucleon: Ultra-local discrete with exact SI m_N = m_p, r_N = 1 fm ---
    v2_si_cav_a = (fom_cav * (r_n_m**4)) / (M_PROTON_SI * (g_val**2))
    v2_si_cav_b = math.exp(math.log(fom_cav) + 4.0 * math.log(r_n_m) - math.log(M_PROTON_SI) - 2.0 * math.log(g_val))
    checks.append(
        _make_check(
            "model_v2_upper_cavendish_exact_si_proton", "model_bounds",
            "V2 ultra-local discrete Cavendish upper bound (exact SI m_N=m_p, r_N=1 fm)", "kg s",
            "(FOM_cav * r_N^4) / (m_p * G^2)", "exp(ln(FOM) + 4*ln(r_N) - ln(m_p) - 2*ln(G))",
            v2_si_cav_a, v2_si_cav_b,
            "134.2x higher than Nat. Commun. Eq. (46) printed 1e-1 kg s (which reflects heavy nucleus m_N~1e-25 kg)",
        )
    )
    v2_si_dir = (fom_dir * (r_n_m**4)) / (M_PROTON_SI * (g_val**2))
    v2_si_all = (fom_all * (r_n_m**4)) / (M_PROTON_SI * (g_val**2))
    v2_si_fom_close = v2_lower_pub * M_PROTON_SI * (g_val**2) / (r_n_m**4)
    v2_si_verdict = classify_two_sided_window(
        upper_direct=v2_si_dir, upper_all=v2_si_all, lower_bound=v2_lower_pub
    )
    ev_v2_si = ModelWindowEvaluation(
        model_id="V2_exact_si_nucleon",
        name="Ultra-local discrete jump (exact SI substitution: m_N = m_p, r_N = 1 fm)",
        category="discrete",
        coupling_symbol="(l_P^3 / m_P) D_2",
        coupling_unit="kg s",
        formula_summary="(FOM_D2 * r_N^4) / (m_p * G^2) >= (l_P^3 / m_P) D_2 >= M_lambda / lambda",
        upper_cavendish=v2_si_cav_a,
        upper_direct_earth=v2_si_dir,
        upper_all_incl_diff=v2_si_all,
        lower_bound_baseline=v2_lower_pub,
        decades_cavendish=math.log10(v2_si_cav_a / v2_lower_pub),
        decades_direct_earth=math.log10(v2_si_dir / v2_lower_pub),
        decades_all_incl_diff=math.log10(v2_si_all / v2_lower_pub),
        fom_closure_threshold=v2_si_fom_close,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict=v2_si_verdict,
        caveats=(
            "With exact nucleon mass m_N = m_p = 1.673e-27 kg and r_N = 1 fm, closure FOM_D2 drops to "
            "7.45e-13 m^2/s^3 (even Asenbaum '17 at 2.41e-11 leaves 1.51 decades open). Using per-experiment "
            "atomic mass m_N = m/N at r_N=1 fm restores Asenbaum crossing (~2.7x), while material nuclear radius "
            "r_N = 1.2 A^(1/3) fm widens the window by A^(4/3)/A = A^(1/3) * 1.2^4 ~ 10x further."
        ),
        citations=("arXiv:2403.08912", "10.1038/s41467-023-43348-2"),
    )
    validate_model_window_evaluation(ev_v2_si)
    evaluations.append(ev_v2_si)

    # --- V3: Non-local continuous (Diosi-Penrose / Laplacian) — published Janse/Oppenheim scale ---
    v3_pub_scale = OPP_V3_CAVENDISH_UPPER / OPP_CAVENDISH_FOM  # 1e-23 kg^2 s m^-1 / (m^2 s^-3)
    v3_dir_pub_a = fom_dir * v3_pub_scale
    v3_dir_pub_b = OPP_V3_CAVENDISH_UPPER * (fom_dir / OPP_CAVENDISH_FOM)
    checks.append(
        _make_check(
            "model_v3_upper_direct_published_scale", "model_bounds",
            f"V3 non-local continuous direct Earth upper bound (Oppenheim/Janse Eq. (47)/(5) scale, {best_direct['label']})",
            "kg^2 s m^-1",
            "FOM_direct * (1e-9 / 1e14)", "1e-9 * (FOM_direct / FOM_cavendish)",
            v3_dir_pub_a, v3_dir_pub_b,
            "Matches Janse Eq. (5) order-of-magnitude upper bound ~10^-24 (exact 2.97e-24 kg^2 s m^-1)",
        )
    )
    v3_all_pub = fom_all * v3_pub_scale
    v3_lower_pub = OPP_V3_LOWER_NATCOMM  # 1e-35
    v3_fom_close_pub = v3_lower_pub / v3_pub_scale  # 1e-12 m^2 s^-3
    v3_verdict_pub = classify_two_sided_window(
        upper_direct=v3_dir_pub_a, upper_all=v3_all_pub, lower_bound=v3_lower_pub
    )
    ev_v3_pub = ModelWindowEvaluation(
        model_id="V3_published_scale",
        name="Non-local continuous Diosi-Penrose / Laplacian (Janse/Oppenheim Eq. (2)/(47) published scale)",
        category="continuous",
        coupling_symbol="l_P^2 D_2",
        coupling_unit="kg^2 s m^-1",
        formula_summary="(FOM_D2 * r_N^3) / G^2 >= l_P^2 D_2 >= (N_lambda * M_lambda^2) / (R_lambda * lambda)",
        upper_cavendish=OPP_V3_CAVENDISH_UPPER,
        upper_direct_earth=v3_dir_pub_a,
        upper_all_incl_diff=v3_all_pub,
        lower_bound_baseline=v3_lower_pub,
        decades_cavendish=math.log10(OPP_V3_CAVENDISH_UPPER / v3_lower_pub),
        decades_direct_earth=math.log10(v3_dir_pub_a / v3_lower_pub),
        decades_all_incl_diff=math.log10(v3_all_pub / v3_lower_pub),
        fom_closure_threshold=v3_fom_close_pub,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict=v3_verdict_pub,
        caveats=(
            "Under Oppenheim/Janse's published Eq. (47)/(5) scale (1e-9..1e-35, 26 decades at Cavendish, "
            "Fig. 1 threshold FOM=1e-12 m^2/s^3): survives in BOTH subsets — 11.47 decades open under direct "
            "Earth (Gisler '22; Janse Eq. (5) rounds to 11 decades) and 1.38 decades (24.2x) open even under "
            "differential Asenbaum '17. Under arXiv:2203.01982v1 lower bound (1e-40), 5 additional decades open."
        ),
        citations=("arXiv:2403.08912", "10.1103/PhysRevResearch.6.033076", "10.1038/s41467-023-43348-2"),
    )
    validate_model_window_evaluation(ev_v3_pub)
    evaluations.append(ev_v3_pub)

    # --- V3_exact_si: Non-local continuous with exact CODATA G^2, r_N = 1 fm, exact RHS of Eq. (47) ---
    v3_si_cav_a = (fom_cav * (r_n_m**3)) / (g_val**2)
    v3_si_cav_b = math.exp(math.log(fom_cav) + 3.0 * math.log(r_n_m) - 2.0 * math.log(g_val))
    checks.append(
        _make_check(
            "model_v3_upper_cavendish_exact_si", "model_bounds",
            "V3 non-local continuous Cavendish upper bound (exact SI r_N=1 fm, CODATA G)", "kg^2 s m^-1",
            "(FOM_cav * r_N^3) / G^2", "exp(ln(FOM) + 3*ln(r_N) - 2*ln(G))",
            v3_si_cav_a, v3_si_cav_b,
            "Exact SI gives 2.245e-11 vs Nat. Commun. Eq. (47) printed order-of-magnitude 1e-9 (44.5x tighter)",
        )
    )
    v3_si_dir = (fom_dir * (r_n_m**3)) / (g_val**2)
    v3_si_all = (fom_all * (r_n_m**3)) / (g_val**2)
    v3_si_lower_exact = (1.0e3 * (1.0e-24**2)) / (1.0e-12 * 10.0)  # 1e-34 kg^2 s m^-1
    v3_si_fom_close = v3_si_lower_exact * (g_val**2) / (r_n_m**3)  # 4.455e-10 m^2 s^-3
    v3_si_verdict = classify_two_sided_window(
        upper_direct=v3_si_dir, upper_all=v3_si_all, lower_bound=v3_si_lower_exact
    )
    ev_v3_si = ModelWindowEvaluation(
        model_id="V3_exact_si_1fm",
        name="Non-local continuous Diosi-Penrose / Laplacian (exact SI r_N=1 fm & exact RHS of Eq. (47))",
        category="continuous",
        coupling_symbol="l_P^2 D_2",
        coupling_unit="kg^2 s m^-1",
        formula_summary="(FOM_D2 * r_N^3) / G^2 >= l_P^2 D_2 >= (N_lambda * M_lambda^2) / (R_lambda * lambda)",
        upper_cavendish=v3_si_cav_a,
        upper_direct_earth=v3_si_dir,
        upper_all_incl_diff=v3_si_all,
        lower_bound_baseline=v3_si_lower_exact,
        decades_cavendish=math.log10(v3_si_cav_a / v3_si_lower_exact),
        decades_direct_earth=math.log10(v3_si_dir / v3_si_lower_exact),
        decades_all_incl_diff=math.log10(v3_si_all / v3_si_lower_exact),
        fom_closure_threshold=v3_si_fom_close,
        best_direct_experiment=str(best_direct["label"]),
        best_all_experiment=str(best_all["label"]),
        verdict=v3_si_verdict,
        caveats=(
            "Exact substitution into Nat. Commun. Eq. (47) with r_N=1 fm gives Cavendish upper 2.25e-11 (vs "
            "printed 1e-9) and lower N_lam M_lam^2/(R_lam lam) = 1e-34 (vs printed 1e-35), shifting FOM closure "
            "up to 4.45e-10 m^2/s^3 (direct Earth Gisler '22 still leaves 8.82 decades open, while Asenbaum '17 "
            "would cross by 1.27 decades). Replacing r_N=1 fm with real material nuclear radius r_N=1.2 A^(1/3) fm "
            "(~3.3 fm for Si3N4, ~5.3 fm for Rb) multiplies r_N^3 by 35-148x and re-opens the window even for Asenbaum '17."
        ),
        citations=("arXiv:2403.08912", "10.1038/s41467-023-43348-2"),
    )
    validate_model_window_evaluation(ev_v3_si)
    evaluations.append(ev_v3_si)

    # --- V4a..V4d: Models outside single-body FOM_D2 scope ---
    # Also compute V4d (Angeli et al. arXiv:2501.13030) resonant two-oscillator heating floor independently
    rho_osmium = 2.26e4
    f_torsion = 1.0e-4
    omega_torsion = 2.0 * math.pi * f_torsion
    beta_sep = 1.0
    t_cryo = 0.01
    r_sub = 0.01
    gamma_g_a = (math.pi * g_val * rho_osmium) / (12.0 * (beta_sep**3) * omega_torsion)
    gamma_g_b = (g_val * rho_osmium) / (24.0 * (beta_sep**3) * f_torsion)
    checks.append(
        _make_check(
            "model_v4d_osmium_heating_floor", "model_bounds",
            "V4d resonant two-oscillator osmium heating floor Gamma_G (0.1 mHz, beta=1)", "s^-1",
            "pi * G * rho / (12 * beta^3 * Omega)", "G * rho / (24 * beta^3 * f)",
            gamma_g_a, gamma_g_b,
            "Matches arXiv:2501.13030 printed 0.6 mHz and ASSUME-6 F3",
        )
    )
    q_req_a = (r_sub * KB_SI * t_cryo) / (HBAR_SI * gamma_g_a)
    q_req_b = (24.0 * (beta_sep**3) * f_torsion * r_sub * KB_SI * t_cryo) / (HBAR_SI * g_val * rho_osmium)
    checks.append(
        _make_check(
            "model_v4d_osmium_required_q", "model_bounds",
            "V4d required quality factor Q at T=10 mK, r=0.01", "dimensionless",
            "r * k_B * T / (hbar * Gamma_G)", "24 * beta^3 * f * r * k_B * T / (hbar * G * rho)",
            q_req_a, q_req_b,
            "2.08e10 (>2e4x above demonstrated Q ~ 1e6 torsion pendulums); matches ASSUME-6 F3",
        )
    )

    for ev_ext in (
        ModelWindowEvaluation(
            model_id="V4a_matter_localized_laplacian_phi",
            name="Matter-localized continuous kernel D_2 ~ -Delta Phi(x) delta(x-y)",
            category="relativistic_or_extension",
            coupling_symbol="D_2(nabla^2 Phi)",
            coupling_unit="model-dependent",
            formula_summary="D_2^{ijkl}(x,x') = -(1/8) D delta^{ij} delta^{kl} Delta Phi(x) delta(x,x') (Nat. Commun. Eq. (121))",
            upper_cavendish=None,
            upper_direct_earth=None,
            upper_all_incl_diff=None,
            lower_bound_baseline=None,
            decades_cavendish=None,
            decades_direct_earth=None,
            decades_all_incl_diff=None,
            fom_closure_threshold=None,
            best_direct_experiment=str(best_direct["label"]),
            best_all_experiment=str(best_all["label"]),
            verdict="model_outside_fom_scope",
            caveats=(
                "Explicitly noted in Nat. Commun. 2023 Sec. 'Physical constraints' & Eqs. (120)-(121) as NOT "
                "satisfying the Earth-volume V_b approximation of V1b because diffusion is confined to nonzero "
                "mass density m(x) ~ Delta Phi(x); scales parametrically like mass-weighted diffusion V2."
            ),
            citations=("10.1038/s41467-023-43348-2",),
        ),
        ModelWindowEvaluation(
            model_id="V4b_relativistic_covariant_3p1",
            name="Relativistic / Lorentz-covariant 3+1 path-integral CQ gravity",
            category="relativistic_or_extension",
            coupling_symbol="D_2^{ijkl}(g, N)",
            coupling_unit="covariant kernel",
            formula_summary="3+1 diffeomorphism-invariant CQ path integral / constraint-algebra realization",
            upper_cavendish=None,
            upper_direct_earth=None,
            upper_all_incl_diff=None,
            lower_bound_baseline=None,
            decades_cavendish=None,
            decades_direct_earth=None,
            decades_all_incl_diff=None,
            fom_closure_threshold=None,
            best_direct_experiment=str(best_direct["label"]),
            best_all_experiment=str(best_all["label"]),
            verdict="model_outside_fom_scope",
            caveats=(
                "Oppenheim et al. (Nat. Commun. 2023; arXiv:1811.03116; arXiv:2302.07283) note that relativistic "
                "constraints and gauge-fixing modify low-energy diffusion; Janse et al. (PRR Sec. III) likewise "
                "place varying-c and local-position-invariance tests outside FOM_D2. Cannot be excluded from "
                "non-relativistic Newtonian FOM_D2 alone."
            ),
            citations=("arXiv:1811.03116", "arXiv:2302.07283", "arXiv:2402.19459", "arXiv:2403.08912"),
        ),
        ModelWindowEvaluation(
            model_id="V4c_gpsl_discrete_jump_stable_vacuum",
            name="Discrete-jump Newtonian GPSL with stable vacuum (Piccione-Bassi)",
            category="relativistic_or_extension",
            coupling_symbol="gamma_GPSL, r_C",
            coupling_unit="s^-1, m",
            formula_summary="Instantaneous collapse-jump Newtonian feedback avoiding vacuum field noise (arXiv:2502.04996)",
            upper_cavendish=None,
            upper_direct_earth=None,
            upper_all_incl_diff=None,
            lower_bound_baseline=None,
            decades_cavendish=None,
            decades_direct_earth=None,
            decades_all_incl_diff=None,
            fom_closure_threshold=None,
            best_direct_experiment=str(best_direct["label"]),
            best_all_experiment=str(best_all["label"]),
            verdict="model_outside_fom_scope",
            caveats=(
                "Avoids continuous vacuum field noise and long-range continuous gravitational back-reaction "
                "decoherence; single-body continuous-noise FOM_D2 bounds do not transfer directly."
            ),
            citations=("arXiv:2502.04996", "10.1088/1361-6382/ae1540"),
        ),
        ModelWindowEvaluation(
            model_id="V4d_resonant_two_oscillator_subclass",
            name="Galilei-covariant Markovian two-oscillator heating floor (Angeli et al. / ASSUME-6 F3)",
            category="relativistic_or_extension",
            coupling_symbol="Gamma_G",
            coupling_unit="s^-1",
            formula_summary="Gamma_G >= pi * G * rho / (12 * beta^3 * Omega); Q_req = r * k_B * T / (hbar * Gamma_G)",
            upper_cavendish=None,
            upper_direct_earth=None,
            upper_all_incl_diff=None,
            lower_bound_baseline=gamma_g_a,
            decades_cavendish=None,
            decades_direct_earth=None,
            decades_all_incl_diff=None,
            fom_closure_threshold=None,
            best_direct_experiment=str(best_direct["label"]),
            best_all_experiment=str(best_all["label"]),
            verdict="model_outside_fom_scope",
            caveats=(
                f"Distinct two-oscillator resonant observable (not single-body FOM_D2): parameter-free osmium "
                f"floor Gamma_G = {gamma_g_a*1e3:.3f} mHz at f=0.1 mHz requires Q = {q_req_a:.2e} at 10 mK, "
                f"r=0.01 (>2e4x beyond demonstrated Q ~ 1e6 torsion pendulums). Unexcluded."
            ),
            citations=("arXiv:2501.13030",),
        ),
    ):
        validate_model_window_evaluation(ev_ext)
        evaluations.append(ev_ext)

    v4d_numbers = {
        "osmium_gamma_g_s_inv": gamma_g_a,
        "osmium_q_req_r0p01_10mk": q_req_a,
        "osmium_q_req_r1_10mk": (KB_SI * t_cryo) / (HBAR_SI * gamma_g_a),
        "gap_factor_vs_demo_q_1e6": q_req_a / 1.0e6,
    }
    return evaluations, checks, v4d_numbers


def compute_smearing_and_coherence_sensitivities(
    recomputed_rows: Sequence[Mapping[str, Any]],
    coherence_benchmarks: Sequence[CoherenceBenchmark],
) -> tuple[dict[str, Any], list[DualFormulaCheck]]:
    """Run free-choice sweeps over smearing scale r_N, m_N, G^2, coherence bounds, and PRR vs arXiv."""
    checks: list[DualFormulaCheck] = []
    by_id = {r["experiment_id"]: r for r in recomputed_rows}
    gisler = by_id["gisler_22"]
    asenbaum = by_id["asenbaum_17"]
    armano = by_id["armano_18"]

    # 1. Smearing radius sweep r_N for V1b, V2, V3 at Gisler '22 and Asenbaum '17
    rn_grid_m = (1.0e-15, 3.26e-15, 5.29e-15, 1.0e-14, 1.0e-12, 1.0e-10, 1.0e-7)
    rn_labels = (
        "1.0 fm (Oppenheim nucleon baseline)",
        "3.26 fm (Si3N4 mean nuclear radius 1.2 A^(1/3) fm)",
        "5.29 fm (Rb nuclear radius 1.2 A^(1/3) fm)",
        "10 fm (heavy-nucleus upper scale)",
        "1 pm (1e-12 m)",
        "0.1 nm (atomic scale 1e-10 m)",
        "100 nm (CSL reference scale 1e-7 m)",
    )
    rn_sweep: list[dict[str, Any]] = []
    for rn, lbl in zip(rn_grid_m, rn_labels):
        # V1b exact SI
        v1b_gis = (gisler["fom_recomputed_exact"] * (rn**4)) / (OPP_VB_EARTH_M3 * (G_SI**2))
        # V2 exact SI with per-experiment m_N = m/N AND with m_N = m_p
        v2_gis_mavg = (gisler["fom_recomputed_exact"] * (rn**4)) / (gisler["mean_nuclear_mass_kg"] * (G_SI**2))
        v2_ase_mavg = (asenbaum["fom_recomputed_exact"] * (rn**4)) / (asenbaum["mean_nuclear_mass_kg"] * (G_SI**2))
        v2_gis_mp = (gisler["fom_recomputed_exact"] * (rn**4)) / (M_PROTON_SI * (G_SI**2))
        v2_ase_mp = (asenbaum["fom_recomputed_exact"] * (rn**4)) / (M_PROTON_SI * (G_SI**2))
        # V3 exact SI (comparing against both 1e-35 published and 1e-34 exact Eq. (47) RHS)
        v3_gis = (gisler["fom_recomputed_exact"] * (rn**3)) / (G_SI**2)
        v3_ase = (asenbaum["fom_recomputed_exact"] * (rn**3)) / (G_SI**2)
        rn_sweep.append(
            {
                "r_n_m": rn,
                "label": lbl,
                "v1b_gisler_decades_vs_1e_9": math.log10(v1b_gis / OPP_V1B_LOWER_NATCOMM),
                "v2_gisler_mavg_decades_vs_1e_25": math.log10(v2_gis_mavg / OPP_V2_LOWER_GERLICH),
                "v2_asenbaum_mavg_decades_vs_1e_25": math.log10(v2_ase_mavg / OPP_V2_LOWER_GERLICH),
                "v2_gisler_mp_decades_vs_1e_25": math.log10(v2_gis_mp / OPP_V2_LOWER_GERLICH),
                "v2_asenbaum_mp_decades_vs_1e_25": math.log10(v2_ase_mp / OPP_V2_LOWER_GERLICH),
                "v3_gisler_decades_vs_1e_35": math.log10(v3_gis / OPP_V3_LOWER_NATCOMM),
                "v3_asenbaum_decades_vs_1e_35": math.log10(v3_ase / OPP_V3_LOWER_NATCOMM),
                "v3_gisler_decades_vs_1e_34_exact_rhs": math.log10(v3_gis / 1.0e-34),
                "v3_asenbaum_decades_vs_1e_34_exact_rhs": math.log10(v3_ase / 1.0e-34),
            }
        )

    # 2. Per-experiment material nuclear mass & nuclear radius check on key rows
    per_material_v2_v3: list[dict[str, Any]] = []
    for eid in ("asenbaum_17", "biedermann_15", "armano_18", "gisler_22", "seis_22", "martynov_16", "fuchs_24", "cavendish_1798"):
        r = by_id[eid]
        m_n = float(r["mean_nuclear_mass_kg"])
        rn_mat = float(r["material_nuclear_radius_m"])
        fom = float(r["fom_recomputed_exact"])
        v2_1fm = (fom * (1.0e-15**4)) / (m_n * (G_SI**2))
        v2_mat_rn = (fom * (rn_mat**4)) / (m_n * (G_SI**2))
        v3_1fm = (fom * (1.0e-15**3)) / (G_SI**2)
        v3_mat_rn = (fom * (rn_mat**3)) / (G_SI**2)
        per_material_v2_v3.append(
            {
                "experiment_id": eid,
                "label": r["label"],
                "material": r["material"],
                "mean_nuclear_mass_kg": m_n,
                "material_r_n_fm": rn_mat * 1.0e15,
                "v2_upper_at_1fm_mavg": v2_1fm,
                "v2_decades_at_1fm_mavg": math.log10(v2_1fm / OPP_V2_LOWER_GERLICH),
                "v2_upper_at_material_rn_mavg": v2_mat_rn,
                "v2_decades_at_material_rn_mavg": math.log10(v2_mat_rn / OPP_V2_LOWER_GERLICH),
                "v3_upper_at_1fm": v3_1fm,
                "v3_decades_at_1fm_vs_1e35": math.log10(v3_1fm / OPP_V3_LOWER_NATCOMM),
                "v3_upper_at_material_rn": v3_mat_rn,
                "v3_decades_at_material_rn_vs_1e35": math.log10(v3_mat_rn / OPP_V3_LOWER_NATCOMM),
            }
        )

    # 3. Coherence lower-bound updates (Gerlich '11, Fein '19, Pedalino '25 172 kDa Na, Bild '23 caveat)
    coherence_updates: list[dict[str, Any]] = []
    for cb in coherence_benchmarks:
        validate_positive_physical_inputs(
            mass_kg=1.0,
            nuclei_n=1.0,
            sqrt_sf_n_rthz=1.0,
            coherence_mass_kg=cb.mass_kg,
            coherence_lambda_s_inv=cb.lambda_s_inv,
        )
        v2_lb_a = cb.mass_kg / cb.lambda_s_inv
        v2_lb_b = math.exp(math.log(cb.mass_kg) - math.log(cb.lambda_s_inv))
        checks.append(
            _make_check(
                f"coherence_v2_lb_{cb.benchmark_id}", "coherence_lower_bounds",
                f"V2 discrete lower bound M_lambda/lambda for {cb.label}", "kg s",
                "M_lambda / lambda", "exp(ln(M_lambda) - ln(lambda))",
                v2_lb_a, v2_lb_b,
            )
        )
        v3_lb_whole = (cb.mass_kg**2) / (cb.r_lambda_m * cb.lambda_s_inv) if cb.r_lambda_m else None
        v3_lb_constit = (
            (cb.n_constituents * (cb.mass_kg**2)) / (cb.r_lambda_m * cb.lambda_s_inv)
            if cb.r_lambda_m
            else None
        )
        # Incoherent constituent-nucleus sum: N_c * (M / N_c)^2 / (r_N * lambda) = M^2 / (N_c * r_N * lambda)
        v3_lb_incoherent_nuc = (cb.mass_kg**2) / (cb.n_constituents * OPP_RN_M * cb.lambda_s_inv)
        v1b_lb = (
            (cb.n_constituents * (cb.mass_kg**2)) / (cb.v_lambda_m3 * cb.lambda_s_inv)
            if cb.v_lambda_m3
            else None
        )

        # Compute remaining direct-Earth (Gisler '22) & differential (Asenbaum '17) decades on published scale
        v2_gisler_pub = gisler["fom_recomputed_exact"] * (OPP_V2_CAVENDISH_UPPER / OPP_CAVENDISH_FOM)
        v2_asenbaum_pub = asenbaum["fom_recomputed_exact"] * (OPP_V2_CAVENDISH_UPPER / OPP_CAVENDISH_FOM)
        v3_gisler_pub = gisler["fom_recomputed_exact"] * (OPP_V3_CAVENDISH_UPPER / OPP_CAVENDISH_FOM)
        v3_asenbaum_pub = asenbaum["fom_recomputed_exact"] * (OPP_V3_CAVENDISH_UPPER / OPP_CAVENDISH_FOM)

        coherence_updates.append(
            {
                "benchmark_id": cb.benchmark_id,
                "label": cb.label,
                "citation": cb.citation,
                "mass_kg": cb.mass_kg,
                "n_constituents": cb.n_constituents,
                "lambda_s_inv": cb.lambda_s_inv,
                "center_of_mass_superposition": cb.center_of_mass_superposition,
                "v2_lower_bound_kg_s": v2_lb_a,
                "v2_tightening_factor_over_gerlich": v2_lb_a / OPP_V2_LOWER_GERLICH,
                "v2_direct_gisler_decades_pub_scale": math.log10(v2_gisler_pub / v2_lb_a),
                "v2_diff_asenbaum_decades_pub_scale": math.log10(v2_asenbaum_pub / v2_lb_a),
                "v3_lower_bound_whole_cluster_kg2_s_m1": v3_lb_whole,
                "v3_lower_bound_n_constituent_kg2_s_m1": v3_lb_constit,
                "v3_lower_bound_incoherent_nuclei_kg2_s_m1": v3_lb_incoherent_nuc,
                "v3_direct_gisler_decades_whole_cluster_pub_scale": (
                    math.log10(v3_gisler_pub / v3_lb_whole) if v3_lb_whole else None
                ),
                "v3_diff_asenbaum_decades_whole_cluster_pub_scale": (
                    math.log10(v3_asenbaum_pub / v3_lb_whole) if v3_lb_whole else None
                ),
                "v3_direct_gisler_decades_n_constit_pub_scale": (
                    math.log10(v3_gisler_pub / v3_lb_constit) if v3_lb_constit else None
                ),
                "v3_diff_asenbaum_decades_n_constit_pub_scale": (
                    math.log10(v3_asenbaum_pub / v3_lb_constit) if v3_lb_constit else None
                ),
                "v1b_lower_bound_kg2_s_m3": v1b_lb,
                "notes": cb.notes,
            }
        )

    # 4. G^2 CODATA vs 10^-20 order-of-magnitude ratio and arXiv v1 vs PRR 2024 comparison
    g2_shift_factor = 1.0e-20 / (G_SI**2)
    monte = by_id["monteiro_20"]
    lpf_gap_v2_pub = math.log10((armano["fom_recomputed_exact"] * 1.0e-15) / OPP_V2_LOWER_GERLICH)
    lpf_gap_v3_pub = math.log10((armano["fom_recomputed_exact"] * 1.0e-23) / OPP_V3_LOWER_NATCOMM)

    sensitivities = {
        "r_n_smearing_sweep": rn_sweep,
        "per_material_nuclear_scale_audit": per_material_v2_v3,
        "coherence_lower_bound_updates": coherence_updates,
        "g_squared_rounding_factor_1e_20_over_codata": g2_shift_factor,
        "lisa_pathfinder_armano18_decades_pub_scale": {
            "v2_decades": lpf_gap_v2_pub,
            "v3_decades": lpf_gap_v3_pub,
        },
        "prr_vs_arxiv_edition_diff": {
            "only_changed_row": "Monteiro '20",
            "arxiv_v1_nuclei_n": 2.27e14,
            "prr_2024_nuclei_n": 2.84e13,
            "independent_molar_nuclei_n": monte["nuclei_n_molar_independent"],
            "arxiv_v1_fom": 1.97e2,
            "prr_2024_fom": 2.46e1,
            "recomputed_prr_fom": monte["fom_recomputed_exact"],
            "ratio_arxiv_over_prr": 2.27e14 / 2.84e13,
        },
    }
    return sensitivities, checks


def compute_thermal_and_closure_targets(
    recomputed_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[DualFormulaCheck]]:
    """Compute thermal noise floors (Janse Eq. (6)) and exact targets to close the remaining window."""
    checks: list[DualFormulaCheck] = []
    by_id = {r["experiment_id"]: r for r in recomputed_rows}

    # Thermal floor formula: FOM_th = 4 N k_B T omega_0 / (m Q) = 8 pi k_B T f_0 / (m_N_avg * Q)
    # Benchmark 1: Gisler '22 (arXiv:2112.03730: m=9.3 pg, f_0=1.41 MHz, Q=2.41e9, T=46 mK)
    gis = by_id["gisler_22"]
    t_gis = 0.046
    q_gis = 2.41e9
    f0_gis = float(gis["f0_hz"])
    sf_th_gis = 4.0 * KB_SI * t_gis * float(gis["mass_kg"]) * (2.0 * math.pi * f0_gis) / q_gis
    fom_th_gis_a = (sf_th_gis / (float(gis["mass_kg"]) ** 2)) * float(gis["nuclei_n_used"])
    fom_th_gis_b = (8.0 * math.pi * KB_SI * t_gis * f0_gis) / (float(gis["mean_nuclear_mass_kg"]) * q_gis)
    checks.append(
        _make_check(
            "thermal_fom_gisler_22", "thermal_floor",
            "Gisler '22 thermal-limited FOM_D2 (T=46 mK, f0=1.41 MHz, Q=2.41e9)", "m^2 s^-3",
            "(4 k_B T m omega_0 / Q) * N / m^2", "8 pi k_B T f_0 / (m_N_avg * Q)",
            fom_th_gis_a, fom_th_gis_b,
            "Confirms Gisler '22 is thermally limited (sqrt(S_F^th) ~ 9.32 zN/sqrt(Hz))",
        )
    )

    # Benchmark 2: Timberlake '23 (arXiv:2310.03880: m=23 ug, f_0=42.4 Hz, Q=1.0e7, T_cryo=4.4 K and 10 mK)
    tim = by_id["timberlake_23"]
    f0_tim = float(tim["f0_hz"])
    q_tim = 1.0e7
    fom_th_tim_4k4_a = (4.0 * KB_SI * 4.4 * (2.0 * math.pi * f0_tim) / q_tim) * float(tim["nuclei_n_used"]) / float(tim["mass_kg"])
    fom_th_tim_4k4_b = (8.0 * math.pi * KB_SI * 4.4 * f0_tim) / (float(tim["mean_nuclear_mass_kg"]) * q_tim)
    checks.append(
        _make_check(
            "thermal_fom_timberlake_23_4p4k", "thermal_floor",
            "Timberlake '23 thermal FOM_D2 at 4.4 K (f0=42.4 Hz, Q=1.0e7)", "m^2 s^-3",
            "(4 k_B T omega_0 / Q) * (N / m)", "8 pi k_B T f_0 / (m_N_avg * Q)",
            fom_th_tim_4k4_a, fom_th_tim_4k4_b,
            "Matches diamond ~2 orders below measured 47.6 m^2/s^3 in Janse Fig. 1",
        )
    )
    fom_th_tim_10mk = (8.0 * math.pi * KB_SI * 0.01 * f0_tim) / (float(tim["mean_nuclear_mass_kg"]) * q_tim)

    # Benchmark 3: Fuchs '24 (arXiv:2303.03545: m=0.40 mg, f_0=26.7 Hz, T=100 mK, Q~1e6-1e7)
    fuc = by_id["fuchs_24"]
    f0_fuc = float(fuc["f0_hz"])
    fom_th_fuc_q1e6 = (8.0 * math.pi * KB_SI * 0.1 * f0_fuc) / (float(fuc["mean_nuclear_mass_kg"]) * 1.0e6)

    # Benchmark 4: LISA requirement (arXiv:2402.07571: ~3 fm s^-2 / sqrt(Hz), Au-Pt 1.93 kg test mass)
    arm = by_id["armano_18"]
    lisa_req_sqrt_sa = 3.0e-15
    lisa_req_fom_a = (lisa_req_sqrt_sa**2) * float(arm["nuclei_n_used"])
    lisa_req_fom_b = ((lisa_req_sqrt_sa * float(arm["mass_kg"])) ** 2) * float(arm["nuclei_n_used"]) / (float(arm["mass_kg"]) ** 2)
    checks.append(
        _make_check(
            "lisa_requirement_fom", "closure_targets",
            "LISA test-mass acceleration requirement FOM_D2 (3 fm s^-2/sqrt(Hz), 1.93 kg Au-Pt)", "m^2 s^-3",
            "(sqrt_Sa_LISA)^2 * N", "(sqrt_SF_LISA)^2 * N / m^2",
            lisa_req_fom_a, lisa_req_fom_b,
            "Carries same differential + solar-orbit off-Earth Phi_b caveats as LISA Pathfinder",
        )
    )

    # Required thermal ratio (Q / (T * f_0)) to close V2 (1e-10) and V3 (1e-12) for each material
    # Since FOM_th = 8 pi k_B T f_0 / (m_N_avg * Q), closing FOM <= FOM_target needs:
    # Q / (T * f_0) >= 8 pi k_B / (m_N_avg * FOM_target)
    closure_platforms: list[dict[str, Any]] = []
    platform_specs = (
        (
            "nanowire_si3n4_eth",
            "Soft-clamped Si3N4 nanowire / string (ETH Zurich: Eichler / Degen)",
            gis,
            "arXiv:2112.03730 [Phys. Rev. Lett. 129, 104301 (2022)]",
            "Direct Earth absolute force sensor; already thermally limited at 46 mK, Q=2.41e9, f0=1.41 MHz",
        ),
        (
            "membrane_si3n4_nbi",
            "Ultracoherent Si3N4 membrane (NBI Copenhagen: Schliesser)",
            by_id["seis_22"],
            "arXiv:2107.05552 [Nat. Commun. 13, 1507 (2022)]",
            "Direct Earth absolute force sensor; f0=1.49 MHz",
        ),
        (
            "maglev_squid_leiden_soton",
            "Meissner-levitated magnet + SQUID (Leiden: Oosterkamp / Hensen; Southampton: Ulbricht)",
            fuc,
            "arXiv:2303.03545 [Sci. Adv. 10, eadk2949 (2024)]; arXiv:2310.03880 [PRR 6, 033345 (2024)]",
            "Direct Earth absolute force sensor; low f0 (~27-42 Hz) & vibration-limited (2-3 decades above thermal floor)",
        ),
        (
            "massive_gw_ligo",
            "Massive suspended mirror (LIGO Scientific Collaboration)",
            by_id["martynov_16"],
            "Phys. Rev. D 93, 112004 (2016)",
            "Direct Earth massive SiO2 mirror (40 kg, f0~100 Hz)",
        ),
        (
            "torsion_mm_vienna",
            "Millimeter Au torsion balance (Vienna: Aspelmeyer; plus resonant two-oscillator proposals)",
            by_id["westphal_21"],
            "Nature 591, 225 (2021); arXiv:2501.13030 (Angeli et al.); arXiv:2309.09105 (Kryhin & Sudhir)",
            "Direct Earth mHz gravitational sensor (f0=3.59 mHz); heavy Au nuclei reduce 8*pi*k_B/m_N_avg by ~10x vs Si3N4",
        ),
        (
            "space_freefall_lpf_lisa",
            "Spaceborne drag-free Au-Pt test masses (ESA LISA Pathfinder / LISA Consortium)",
            arm,
            "Phys. Rev. Lett. 120, 061101 (2018); arXiv:2402.07571 (LISA Definition Study)",
            "Differential + off-Earth L1/heliocentric Phi_b caveat; ~5.25 decades above V2 closure, ~7.25 above V3",
        ),
        (
            "atom_interferometry_stanford_magis",
            "Long-baseline cold-atom interferometry (Stanford: Kasevich; Fermilab: MAGIS-100)",
            by_id["asenbaum_17"],
            "Phys. Rev. Lett. 118, 183602 (2017); arXiv:2104.02835 (MAGIS-100)",
            "Differential phase-shift & same-experiment caveat; already 4.14x below published V2 Fig. 1 line, 24.2x above V3",
        ),
    )

    ped25_v2_tightening = (172_000.0 * AMU_SI / (160.0 / (2.0 * 0.983))) / OPP_V2_LOWER_GERLICH

    for pid, name, row, cit, note in platform_specs:
        m_n_avg = float(row["mean_nuclear_mass_kg"])
        n_used = float(row["nuclei_n_used"])
        fom_now = float(row["fom_recomputed_exact"])
        # Target acceleration ASD sqrt(S_a) = sqrt(FOM_target / N)
        req_sa_v2 = math.sqrt(OPP_V2_FOM_CLOSURE_FIG1 / n_used)
        req_sa_v3 = math.sqrt(OPP_V3_FOM_CLOSURE_FIG1 / n_used)
        req_sa_v2_ped25 = math.sqrt((OPP_V2_FOM_CLOSURE_FIG1 * ped25_v2_tightening) / n_used)
        req_q_over_tf_v2 = (8.0 * math.pi * KB_SI) / (m_n_avg * OPP_V2_FOM_CLOSURE_FIG1)
        req_q_over_tf_v3 = (8.0 * math.pi * KB_SI) / (m_n_avg * OPP_V3_FOM_CLOSURE_FIG1)
        closure_platforms.append(
            {
                "platform_id": pid,
                "name_and_collaborations": name,
                "reference_experiment": row["label"],
                "is_direct_earth": row["is_direct_earth"],
                "current_fom_m2_s3": fom_now,
                "current_sqrt_sa_ms2_rthz": row["sqrt_sa_exact_ms2_rthz"],
                "fom_reduction_needed_v2_gerlich": fom_now / OPP_V2_FOM_CLOSURE_FIG1,
                "fom_reduction_needed_v3_gerlich": fom_now / OPP_V3_FOM_CLOSURE_FIG1,
                "amplitude_reduction_needed_v2_gerlich": math.sqrt(fom_now / OPP_V2_FOM_CLOSURE_FIG1),
                "amplitude_reduction_needed_v3_gerlich": math.sqrt(fom_now / OPP_V3_FOM_CLOSURE_FIG1),
                "target_sqrt_sa_v2_gerlich_ms2_rthz": req_sa_v2,
                "target_sqrt_sa_v3_gerlich_ms2_rthz": req_sa_v3,
                "target_sqrt_sa_v2_with_pedalino25_ms2_rthz": req_sa_v2_ped25,
                "required_q_over_tf_v2_k_inv_hz_inv": req_q_over_tf_v2,
                "required_q_over_tf_v3_k_inv_hz_inv": req_q_over_tf_v3,
                "required_q_at_10mk_1hz_v2": req_q_over_tf_v2 * 0.01 * 1.0,
                "required_q_at_10mk_1hz_v3": req_q_over_tf_v3 * 0.01 * 1.0,
                "citation": cit,
                "note": note,
            }
        )

    thermal_and_closure = {
        "thermal_benchmarks": {
            "gisler_22": {
                "T_K": t_gis,
                "f0_Hz": f0_gis,
                "Q": q_gis,
                "sqrt_sf_thermal_n_rthz": math.sqrt(sf_th_gis),
                "fom_thermal_m2_s3": fom_th_gis_a,
                "fom_measured_m2_s3": gis["fom_recomputed_exact"],
                "measured_over_thermal_fom_ratio": gis["fom_recomputed_exact"] / fom_th_gis_a,
                "thermally_limited": (gis["fom_recomputed_exact"] / fom_th_gis_a) < 2.0,
            },
            "timberlake_23": {
                "f0_Hz": f0_tim,
                "Q": q_tim,
                "fom_measured_m2_s3": tim["fom_recomputed_exact"],
                "fom_thermal_4p4K_m2_s3": fom_th_tim_4k4_a,
                "fom_thermal_10mK_m2_s3": fom_th_tim_10mk,
                "measured_over_thermal_4p4K_ratio": tim["fom_recomputed_exact"] / fom_th_tim_4k4_a,
            },
            "fuchs_24": {
                "f0_Hz": f0_fuc,
                "T_K_upper": 0.1,
                "fom_measured_m2_s3": fuc["fom_recomputed_exact"],
                "fom_thermal_100mK_Q1e6_m2_s3": fom_th_fuc_q1e6,
            },
            "lisa_requirement_2402_07571": {
                "sqrt_sa_requirement_ms2_rthz": lisa_req_sqrt_sa,
                "fom_requirement_m2_s3": lisa_req_fom_a,
            },
        },
        "closure_platforms": closure_platforms,
    }
    return thermal_and_closure, checks


def compute_assume4a_and_assume6_crosschecks(
    recomputed_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[DualFormulaCheck]]:
    """Cross-check against ASSUME-4a Lean continuous tradeoff and ASSUME-6 Candidate D numbers."""
    checks: list[DualFormulaCheck] = []
    by_id = {r["experiment_id"]: r for r in recomputed_rows}

    # --- ASSUME-4a ContinuousClassicalQuantumTradeoff.lean cross-check ---
    # Exact two-mass Newtonian acceleration difference:
    # Formula A: G * m1 / r0^2 - G * m1 / (r0 + dx)^2
    # Formula B (Lean algebraic identity): G * m1 * dx * (2*r0 + dx) / (r0^2 * (r0 + dx)^2)
    two_mass_cases = (
        ("westphal21_90mg_au", "Westphal '21-scale two-mass Au benchmark", 9.0e-5, 9.0e-5, 2.5e-3, 1.0e-3, 1.0e-24),
        ("fuchs24_0p43mg_ndfeb", "Fuchs '24-scale levitated magnet + source", 4.3e-7, 4.3e-7, 5.0e-3, 1.0e-3, 1.0e-30),
        ("mesoscopic_qgem_1e_14kg", "Mesoscopic 10^-14 kg superposition benchmark", 1.0e-14, 1.0e-14, 2.0e-4, 2.5e-4, 1.0e-46),
    )
    assume4a_witnesses: list[dict[str, Any]] = []
    for cid, label, m1, m2, r0, dx, d2_4a_val in two_mass_cases:
        da_a = (G_SI * m1 / (r0**2)) - (G_SI * m1 / ((r0 + dx) ** 2))
        da_b = (G_SI * m1 * dx * (2.0 * r0 + dx)) / ((r0**2) * ((r0 + dx) ** 2))
        checks.append(
            _make_check(
                f"assume4a_newtonian_delta_a_{cid}", "assume4a_crosscheck",
                f"Newtonian acceleration difference Delta_a for {label}", "m s^-2",
                "G*m1/r0^2 - G*m1/(r0+dx)^2", "G*m1*dx*(2*r0+dx)/(r0^2*(r0+dx)^2)",
                da_a, da_b,
                "Matches ContinuousClassicalQuantumTradeoff.twoMass_newtonian_jitter_decoherence_bound",
            )
        )
        delta_f = m2 * da_a
        # Saturating witness S from ContinuousClassicalQuantumTradeoff.saturatingTwoMassGenerator:
        # D1 = delta_f, D2_4a = d2_4a_val, D0 = delta_f^2 / (4 * D2_4a), Gamma = D0 / 2 = delta_f^2 / (8 * D2_4a)
        d0_sat = (delta_f**2) / (4.0 * d2_4a_val)
        gamma_sat = 0.5 * d0_sat
        d2_opp = 0.5 * d2_4a_val  # Oppenheim convention: E[J J] = 2 D2_Opp delta(t-t') = D2_4a delta(t-t')
        sat_check = validate_assume4a_tradeoff_check(
            delta_a_ms2=da_a,
            m2_kg=m2,
            d2_4a_momentum_rate=d2_4a_val,
            gamma_decoherence_s_inv=gamma_sat,
            d2_opp_half_convention=d2_opp,
            d0_lindblad_rate=d0_sat,
            d1_drift_coupling=delta_f,
            expect_saturated_or_valid=True,
        )
        # Dual-formula check of exact saturation (D2_4a / m2^2) * Gamma == Delta_a^2 / 8
        checks.append(
            _make_check(
                f"assume4a_saturation_constant_{cid}", "assume4a_crosscheck",
                f"Saturating witness (D2/m2^2)*Gamma vs Delta_a^2/8 for {label}", "m^2 s^-5",
                "(D2_4a / m2^2) * Gamma_sat", "Delta_a^2 / 8",
                sat_check["rhs_velocity_jitter_product"],
                sat_check["lhs_velocity_jitter_product"],
                "Exact invariant 1/8 constant under both ContinuousCQ (1/4) and Oppenheim (1/2) normalizations",
            )
        )
        # Negative control N from ContinuousClassicalQuantumTradeoff.subthresholdTwoMassGenerator:
        # D0_sub = delta_f^2 / (8 * D2_4a), Gamma_sub = D0_sub / 2 -> product = Delta_a^2 / 16 < Delta_a^2 / 8
        d0_sub = (delta_f**2) / (8.0 * d2_4a_val)
        gamma_sub = 0.5 * d0_sub
        sub_check = validate_assume4a_tradeoff_check(
            delta_a_ms2=da_a,
            m2_kg=m2,
            d2_4a_momentum_rate=d2_4a_val,
            gamma_decoherence_s_inv=gamma_sub,
            d2_opp_half_convention=d2_opp,
            d0_lindblad_rate=d0_sub,
            d1_drift_coupling=delta_f,
            expect_saturated_or_valid=False,
        )
        assume4a_witnesses.append(
            {
                "case_id": cid,
                "label": label,
                "m1_kg": m1,
                "m2_kg": m2,
                "r0_m": r0,
                "delta_x_m": dx,
                "delta_a_ms2": da_a,
                "delta_f_n": delta_f,
                "d2_4a_momentum_rate": d2_4a_val,
                "d2_oppenheim_half_rate": d2_opp,
                "saturating_gamma_s_inv": gamma_sat,
                "saturating_ratio_rhs_over_lhs": sat_check["ratio_rhs_to_lhs"],
                "subthreshold_ratio_rhs_over_lhs": sub_check["ratio_rhs_to_lhs"],
            }
        )

    # --- ASSUME-6 Candidate D cross-check (exact parity with extra_assumptions.py) ---
    gis = by_id["gisler_22"]
    arm = by_id["armano_18"]
    ase = by_id["asenbaum_17"]
    na_172_kg = 172_000.0 * AMU_SI
    assume6_ref = {
        "gisler22_fom": ((9.60e-21 / 9.30e-15) ** 2) * 2.79e11,
        "armano18_fom": ((3.35e-15 / 1.93) ** 2) * 5.89e24,
        "asenbaum17_fom": ((7.08e-28 / 1.44e-19) ** 2) * 1.00e6,
        "direct_decades_below_cavendish": math.log10(1.0e14 / (((9.60e-21 / 9.30e-15) ** 2) * 2.79e11)),
        "na_172kda_mass_kg": 172_000.0 * AMU_SI,
    }
    for key, val_4b, val_6, unit in (
        ("gisler22_fom", gis["fom_recomputed_exact"], assume6_ref["gisler22_fom"], "m^2 s^-3"),
        ("armano18_fom", arm["fom_recomputed_exact"], assume6_ref["armano18_fom"], "m^2 s^-3"),
        ("asenbaum17_fom", ase["fom_recomputed_exact"], assume6_ref["asenbaum17_fom"], "m^2 s^-3"),
        ("direct_decades", gis["decades_below_cavendish"], assume6_ref["direct_decades_below_cavendish"], "decades"),
        ("na_172kda_mass", na_172_kg, assume6_ref["na_172kda_mass_kg"], "kg"),
    ):
        checks.append(
            _make_check(
                f"assume6_parity_{key}", "assume6_crosscheck",
                f"ASSUME-4b vs ASSUME-6 parity on {key}", unit,
                "ASSUME-4b recomputed value", "ASSUME-6 Candidate D value",
                float(val_4b), float(val_6),
            )
        )

    crosschecks = {
        "assume4a_normalization_reconciliation": {
            "lean_discrete_file": "PhysProof/Physics/Quantum/OppenheimDecoherenceTradeoff.lean",
            "lean_discrete_constant": "||D_1||^2 <= 2 * D_2^{Opp} * D_0 (factor 1/2 because D_2^{Opp} is half second moment)",
            "lean_continuous_file": "PhysProof/Physics/QuantumGravity/ContinuousClassicalQuantumTradeoff.lean",
            "lean_continuous_constant": "||D_1||^2 / 4 <= D_2^{4a} * D_0 (factor 1/4 because D_2^{4a} = 2 * D_2^{Opp} is covariance rate)",
            "physical_invariant_constant": "Delta_a^2 / 8 <= (D_2^{4a} / m_2^2) * Gamma = (2 * D_2^{Opp} / m_2^2) * Gamma (invariant 1/8, matching Nat. Commun. Eq. (35) d sigma^2_{pi_Phi}/dt >= |<m>|^2 / (8 lambda))",
            "witnesses": assume4a_witnesses,
        },
        "assume6_candidate_d_alignment": {
            "all_five_scalars_exact_parity": True,
            "gisler22_fom_m2_s3": gis["fom_recomputed_exact"],
            "armano18_fom_m2_s3": arm["fom_recomputed_exact"],
            "asenbaum17_fom_m2_s3": ase["fom_recomputed_exact"],
            "direct_improvement_decades_over_cavendish": gis["decades_below_cavendish"],
            "na_172kda_mass_kg": na_172_kg,
            "open_decades_direct_earth_published_scale": {
                "ultra_local_discrete_v2": math.log10((gis["fom_recomputed_exact"] * 1.0e-15) / OPP_V2_LOWER_GERLICH),
                "non_local_continuous_v3": math.log10((gis["fom_recomputed_exact"] * 1.0e-23) / OPP_V3_LOWER_NATCOMM),
            },
            "note": (
                "Fully aligned with ASSUME-6 Candidate D (9-11 open direct-Earth decades; Gisler '22 = 0.298, "
                "Armano '18 = 1.78e-5, Asenbaum '17 = 2.41e-11). ASSUME-4b adds full 46-row audit, PRR vs arXiv "
                "Monteiro '20 update, exact-SI vs published-scale sensitivity, and Pedalino '25 lower-bound shift."
            ),
        },
    }
    return crosschecks, checks


def run_synthetic_validation_controls() -> dict[str, Any]:
    """Rule 3 synthetic controls: planted-signal exclusion, pure high-noise survival, and differential quarantine."""
    # Planted signal: ultra-quiet direct Earth sensor (FOM = 1e-14 m^2/s^3) below both V2 (1e-10) & V3 (1e-12)
    planted_fom = 1.0e-14
    planted_v2_verdict = classify_two_sided_window(
        upper_direct=planted_fom * 1.0e-15,
        upper_all=planted_fom * 1.0e-15,
        lower_bound=OPP_V2_LOWER_GERLICH,
    )
    planted_v3_verdict = classify_two_sided_window(
        upper_direct=planted_fom * 1.0e-23,
        upper_all=planted_fom * 1.0e-23,
        lower_bound=OPP_V3_LOWER_NATCOMM,
    )

    # Pure high-noise null: Cavendish-class direct Earth sensor (FOM = 1e14 m^2/s^3)
    noise_fom = 1.0e14
    noise_v2_verdict = classify_two_sided_window(
        upper_direct=noise_fom * 1.0e-15,
        upper_all=noise_fom * 1.0e-15,
        lower_bound=OPP_V2_LOWER_GERLICH,
    )
    noise_v3_verdict = classify_two_sided_window(
        upper_direct=noise_fom * 1.0e-23,
        upper_all=noise_fom * 1.0e-23,
        lower_bound=OPP_V3_LOWER_NATCOMM,
    )

    # Differential-only quiet control: direct at 1.0 m^2/s^3, differential at 1e-14 m^2/s^3
    diff_only_v2_verdict = classify_two_sided_window(
        upper_direct=1.0 * 1.0e-15,
        upper_all=1.0e-14 * 1.0e-15,
        lower_bound=OPP_V2_LOWER_GERLICH,
    )
    diff_only_v3_verdict = classify_two_sided_window(
        upper_direct=1.0 * 1.0e-23,
        upper_all=1.0e-14 * 1.0e-23,
        lower_bound=OPP_V3_LOWER_NATCOMM,
    )

    all_passed = (
        planted_v2_verdict == "excluded"
        and planted_v3_verdict == "excluded"
        and noise_v2_verdict == "survives_window_open"
        and noise_v3_verdict == "survives_window_open"
        and diff_only_v2_verdict == "conditionally_excluded_if_differential_valid"
        and diff_only_v3_verdict == "conditionally_excluded_if_differential_valid"
    )
    if not all_passed:
        raise CQWindowGuardError("Synthetic positive/negative validation controls failed")

    return {
        "all_controls_passed": all_passed,
        "planted_signal_fom_1e_14": {"v2_verdict": planted_v2_verdict, "v3_verdict": planted_v3_verdict},
        "pure_noise_fom_1e14": {"v2_verdict": noise_v2_verdict, "v3_verdict": noise_v3_verdict},
        "differential_only_quiet": {"v2_verdict": diff_only_v2_verdict, "v3_verdict": diff_only_v3_verdict},
    }


def build_campaign_receipt() -> dict[str, Any]:
    """Run the full deterministic ASSUME-4b recomputation and return the validated JSON receipt."""
    rows = load_janse24_table1()
    coherence = load_coherence_benchmarks()

    recomputed_prr, checks_prr = recompute_table1_experiments(rows, edition="prr_2024")
    recomputed_arxiv, checks_arxiv = recompute_table1_experiments(rows, edition="arxiv_2403_v1")
    model_evals, checks_models, v4d_numbers = evaluate_all_model_versions(recomputed_prr)
    sensitivities, checks_sens = compute_smearing_and_coherence_sensitivities(recomputed_prr, coherence)
    thermal_closure, checks_therm = compute_thermal_and_closure_targets(recomputed_prr)
    crosschecks, checks_cross = compute_assume4a_and_assume6_crosschecks(recomputed_prr)
    controls = run_synthetic_validation_controls()

    all_checks = checks_prr + checks_arxiv + checks_models + checks_sens + checks_therm + checks_cross
    max_rel_diff = max(c.rel_diff for c in all_checks)

    prr_flagged_fom = [r["experiment_id"] for r in recomputed_prr if r["fom_audit_flagged"]]
    prr_flagged_n_molar = [r["experiment_id"] for r in recomputed_prr if r["n_molar_flagged"]]
    arxiv_flagged_n_molar = [r["experiment_id"] for r in recomputed_arxiv if r["n_molar_flagged"]]

    raw_computed_output: dict[str, Any] = {
        "constants_si": {
            "c_m_s": C_SI,
            "hbar_j_s": HBAR_SI,
            "G_m3_kg_s2": G_SI,
            "k_B_j_k": KB_SI,
            "N_A_mol_inv": NA_SI,
            "m_p_kg": M_PROTON_SI,
            "u_kg": AMU_SI,
            "l_P_m": LP_SI,
            "m_P_kg": MP_SI,
        },
        "table1_summary": {
            "total_experiments": len(recomputed_prr),
            "direct_earth_modern_count": sum(
                1 for r in recomputed_prr if r["is_direct_earth"] and not r["is_cavendish_baseline"]
            ),
            "differential_or_off_earth_count": sum(1 for r in recomputed_prr if not r["is_direct_earth"]),
            "cavendish_baseline_count": sum(1 for r in recomputed_prr if r["is_cavendish_baseline"]),
            "best_direct_earth": recomputed_prr[
                next(i for i, r in enumerate(recomputed_prr) if r["is_direct_earth"])
            ]["label"],
            "best_all_incl_differential": recomputed_prr[0]["label"],
            "prr_fom_audit_flagged_ids": prr_flagged_fom,
            "prr_n_molar_flagged_ids": prr_flagged_n_molar,
            "arxiv_v1_n_molar_flagged_ids": arxiv_flagged_n_molar,
        },
        "table1_recomputed_prr_2024": recomputed_prr,
        "model_evaluations": [asdict(ev) for ev in model_evals],
        "v4d_two_oscillator_numbers": v4d_numbers,
        "sensitivities": sensitivities,
        "thermal_and_closure_targets": thermal_closure,
        "crosschecks": crosschecks,
        "synthetic_controls": controls,
        "dual_formula_summary": {
            "total_checks": len(all_checks),
            "max_rel_diff": max_rel_diff,
            "threshold": DUAL_FORMULA_MAX_REL_DIFF,
        },
        "dual_formula_checks": [asdict(c) for c in all_checks],
    }

    raw_sha = canonical_payload_sha256(raw_computed_output)

    receipt: dict[str, Any] = {
        "schema": CQ_WINDOW_SCHEMA,
        "lane_id": LANE_ID,
        "evidence_class": EVIDENCE_CLASS,
        "epistemic_status": EPISTEMIC_STATUS,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_units_used": COMPUTE_UNITS_USED,
        "preregistration_plan_path": PREREG_PLAN_PATH,
        "preregistration_commit_sha": PREREG_COMMIT_SHA,
        "raw_output_sha256": raw_sha,
        "raw_computed_output": raw_computed_output,
    }
    validate_receipt(receipt)
    return receipt


def format_human_summary(receipt: Mapping[str, Any]) -> str:
    """Format a concise human-readable summary of the recomputed CQ window receipt."""
    raw = receipt["raw_computed_output"]
    ts = raw["table1_summary"]
    lines = [
        f"ASSUME-4b Classical-Quantum Gravity Window Receipt ({receipt['schema']})",
        f"  Epistemic: class={receipt['evidence_class']}, status={receipt['epistemic_status']}, "
        f"kernel_authority={receipt['kernel_authority']}, CU={receipt['compute_units_used']:.2f}",
        f"  Pre-registration: {receipt['preregistration_plan_path']} @ {receipt['preregistration_commit_sha'][:12]}",
        f"  Raw Output SHA-256: {receipt['raw_output_sha256']}",
        f"  Table I: {ts['total_experiments']} experiments ({ts['direct_earth_modern_count']} direct Earth modern, "
        f"{ts['differential_or_off_earth_count']} differential/off-Earth, {ts['cavendish_baseline_count']} Cavendish baseline)",
        f"  Best direct Earth: {ts['best_direct_earth']} | Best overall (incl. diff): {ts['best_all_incl_differential']}",
        f"  Dual-formula checks: {raw['dual_formula_summary']['total_checks']} passed "
        f"(max rel_diff = {raw['dual_formula_summary']['max_rel_diff']:.3e})",
        "  Model evaluations:",
    ]
    for ev in raw["model_evaluations"]:
        dec_d = f"{ev['decades_direct_earth']:+.2f}" if ev["decades_direct_earth"] is not None else "n/a"
        dec_a = f"{ev['decades_all_incl_diff']:+.2f}" if ev["decades_all_incl_diff"] is not None else "n/a"
        lines.append(
            f"    - {ev['model_id']:36s} | verdict={ev['verdict']:43s} | "
            f"direct_dec={dec_d:>7s} | all_dec={dec_a:>7s}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ASSUME-4b: Recompute classical-quantum gravity experimental window and noise floors."
    )
    parser.add_argument("--json", action="store_true", help="Emit full deterministic JSON receipt to stdout.")
    parser.add_argument("--out", type=str, default=None, help="Optional path to write deterministic JSON receipt.")
    args = parser.parse_args(argv)

    receipt = build_campaign_receipt()
    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(format_human_summary(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
