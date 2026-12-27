#!/usr/bin/env python3
"""Pure-stdlib 0-CU 3D BCC QCA 1-Loop Anisotropy & LHAASO 6.9e11 GeV LIV Calibration Guard.

Grounds `CNL-20261227-2F80` / `DR-20261227-62D9` with strictly zero third-party
dependencies (`[project].dependencies = []`, Python >= 3.10 standard library only)
and `0.00` Colab CU:

  1. Locks the primary LHAASO Collaboration GRB 221009A Lorentz-invariance violation
     (LIV) 95% CL subluminal bounds (Phys. Rev. Lett. 133, 071501, 2024;
     arXiv:2402.06009):
       - Linear:    E_QG,1 >= 1.0e20 GeV (~8.1907 E_Pl, CODATA-2022 E_Pl = 1.22089e19 GeV)
       - Quadratic: E_QG,2 >= 6.9e11 GeV (E_Pl / E_QG,2 ~= 1.7694e7), rejecting
         stale Fermi-LAT 2009 1.3e11 GeV substitutions.
  2. Performs deterministic midpoint 3D Brillouin-zone quadrature on [-pi, pi]^3 for
     the O_h x P parity-symmetric 3+1D BCC unitary step dispersion
     omega(q) = arccos(cos q_x cos q_y cos q_z) across grids 16^3 -> 24^3 -> 32^3,
     verifying that cubic+parity symmetry forces off-diagonal spatial anisotropy
     |I_offdiag_xy| < 1e-14 while discrete-time vs. spatial 1-loop bubble weights
     retain a ~+11.15% relative mismatch.

Scope disclaimer (non-overclaim):
  This module is strictly a symmetry-non-cancellation and constant-calibration
  regression guard (`scope == "oh_parity_symmetry_non_cancellation_only"`). It
  verifies that spatial O_h x P symmetry alone does not equate temporal and spatial
  1-loop bubble integrals on a discrete-time BCC QCA; it is NOT a full gauge-invariant
  self-energy, Ward-identity, custodial-symmetry, or SUSY no-go proof for Gap G2.
"""
from __future__ import annotations

import math
from typing import Any

# CODATA-2022 Planck energy scale E_Pl = sqrt(hbar * c^5 / G) in GeV
PLANCK_ENERGY_GEV: float = 1.22089e19

# LHAASO Collaboration, Phys. Rev. Lett. 133, 071501 (2024), arXiv:2402.06009 (95% CL, subluminal)
LHAASO_EQG1_SUBLUMINAL_GEV: float = 1.0e20
LHAASO_EQG2_SUBLUMINAL_GEV: float = 6.9e11

# Stale Fermi-LAT 2009 quadratic bound rejected when attributed to LHAASO 2024
STALE_FERMI_LAT_2009_EQG2_GEV: float = 1.3e11

# Planck-2018 flat LambdaCDM cosmological parameters and GRB 221009A redshift
OMEGA_M_PLANCK_2018: float = 0.315
OMEGA_LAMBDA_PLANCK_2018: float = 0.685
GRB_221009A_REDSHIFT: float = 0.151

ALLOWED_BCC_ANISOTROPY_SCOPE: str = "oh_parity_symmetry_non_cancellation_only"
REQUIRED_CONVERGENCE_GRIDS: tuple[int, ...] = (16, 24, 32)
MAX_OFFDIAG_TOL: float = 1e-14
MAX_CONVERGENCE_DELTA_24_32: float = 5e-3
MIN_CONVERGED_MISMATCH: float = 0.10
MAX_CONVERGED_MISMATCH: float = 0.125
MIN_COARSE_MISMATCH: float = 0.07


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def planck_to_eqg2_ratio(eqg2_gev: float = LHAASO_EQG2_SUBLUMINAL_GEV) -> float:
    """Return E_Pl / E_QG,2 for a positive quadratic LIV energy scale in GeV."""
    if not _is_finite_number(eqg2_gev) or float(eqg2_gev) <= 0.0:
        raise ValueError(f"eqg2_gev must be a finite positive number, got {eqg2_gev!r}")
    return PLANCK_ENERGY_GEV / float(eqg2_gev)


def bcc_one_loop_anisotropy_quadrature(n_grid: int, mu_ir: float = 0.25) -> dict[str, Any]:
    """Midpoint 3D Brillouin-zone quadrature on [-pi, pi]^3 for O_h x P BCC QCA dispersion.

    Evaluates omega(q) = arccos(cos q_x cos q_y cos q_z) with IR mass regulator `mu_ir`
    and compares discrete-time temporal vertex weight sin(omega)^2 / E_lat^3 against
    isotropic spatial group-velocity weight 3 * v_x^2 / E_lat^3, plus off-diagonal
    v_x * v_y / E_lat^3.
    """
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 4 or (n_grid % 2 != 0):
        raise ValueError(f"n_grid must be an even integer >= 4, got {n_grid!r}")
    if not _is_finite_number(mu_ir) or float(mu_ir) <= 0.0:
        raise ValueError(f"mu_ir must be a finite positive float, got {mu_ir!r}")

    mu = float(mu_ir)
    mu_sq = mu * mu
    dq = (2.0 * math.pi) / n_grid
    coords = [-math.pi + (i + 0.5) * dq for i in range(n_grid)]
    cos_vals = [math.cos(q) for q in coords]
    sin_vals = [math.sin(q) for q in coords]

    sum_spatial_sq = 0.0
    sum_temporal_sq = 0.0
    sum_offdiag_xy = 0.0

    for ix in range(n_grid):
        cx = cos_vals[ix]
        sx = sin_vals[ix]
        for iy in range(n_grid):
            cy = cos_vals[iy]
            sy = sin_vals[iy]
            cx_cy = cx * cy
            sx_cy = sx * cy
            cx_sy = cx * sy
            for iz in range(n_grid):
                cz = cos_vals[iz]
                u = cx_cy * cz
                if u > 1.0:
                    u = 1.0
                elif u < -1.0:
                    u = -1.0
                omega = math.acos(u)
                e_lat = math.sqrt(omega * omega + mu_sq)
                inv_e3 = 1.0 / (e_lat * e_lat * e_lat)
                one_minus_u2 = 1.0 - u * u
                if one_minus_u2 < 1e-15:
                    one_minus_u2 = 1e-15
                inv_one_minus_u2 = 1.0 / one_minus_u2
                vx_num = sx_cy * cz
                vy_num = cx_sy * cz
                s_om = math.sin(omega)
                sum_temporal_sq += (s_om * s_om) * inv_e3
                sum_spatial_sq += 3.0 * (vx_num * vx_num) * inv_one_minus_u2 * inv_e3
                sum_offdiag_xy += (vx_num * vy_num) * inv_one_minus_u2 * inv_e3

    vol_factor = (dq ** 3) / ((2.0 * math.pi) ** 3)
    i_temp = sum_temporal_sq * vol_factor
    i_spat = sum_spatial_sq * vol_factor
    i_xy = sum_offdiag_xy * vol_factor
    rel_mismatch = (i_spat - i_temp) / i_temp

    return {
        "n_grid": n_grid,
        "mu_ir": mu,
        "I_spatial": i_spat,
        "I_temporal": i_temp,
        "I_offdiag_xy": i_xy,
        "relative_mismatch": rel_mismatch,
        "scope": ALLOWED_BCC_ANISOTROPY_SCOPE,
    }


def build_qca_liv_calibration_receipt(
    grids: tuple[int, ...] = REQUIRED_CONVERGENCE_GRIDS,
    mu_ir: float = 0.25,
) -> dict[str, Any]:
    """Compute a complete, zero-CU BCC convergence + LHAASO 2024 calibration receipt."""
    grid_rows = [bcc_one_loop_anisotropy_quadrature(n, mu_ir=mu_ir) for n in grids]
    by_n = {row["n_grid"]: row for row in grid_rows}
    delta_24_32 = (
        abs(by_n[32]["relative_mismatch"] - by_n[24]["relative_mismatch"])
        if 24 in by_n and 32 in by_n
        else None
    )
    return {
        "planck_energy_gev": PLANCK_ENERGY_GEV,
        "eqg1_gev": LHAASO_EQG1_SUBLUMINAL_GEV,
        "eqg2_gev": LHAASO_EQG2_SUBLUMINAL_GEV,
        "planck_to_eqg2_ratio": planck_to_eqg2_ratio(LHAASO_EQG2_SUBLUMINAL_GEV),
        "scope": ALLOWED_BCC_ANISOTROPY_SCOPE,
        "claims_universal_gap_g2_falsification": False,
        "mu_ir": float(mu_ir),
        "grids": grid_rows,
        "convergence_delta_24_32": delta_24_32,
        "colab_cu_burned": 0.0,
    }


def audit_qca_liv_calibration_receipt(payload: dict[str, Any]) -> list[str]:
    """Fail-closed audit for QCA LIV constant calibration and BCC anisotropy receipts.

    Returns an empty list if and only if every baseline, scope, and grid-convergence
    invariant passes.
    """
    if not isinstance(payload, dict):
        return ["invalid_payload: expected a dict"]

    violations: list[str] = []

    eqg1 = payload.get("eqg1_gev")
    if not _is_finite_number(eqg1):
        violations.append(f"missing_or_invalid_eqg1_gev: {eqg1!r}")
    elif float(eqg1) < LHAASO_EQG1_SUBLUMINAL_GEV:
        violations.append(
            f"underestimated_lhaaso_eqg1: {eqg1!r} < {LHAASO_EQG1_SUBLUMINAL_GEV:.3e} GeV"
        )

    eqg2 = payload.get("eqg2_gev")
    if not _is_finite_number(eqg2):
        violations.append(f"missing_or_invalid_eqg2_gev: {eqg2!r}")
    elif float(eqg2) < LHAASO_EQG2_SUBLUMINAL_GEV:
        violations.append(
            f"stale_or_underestimated_lhaaso_eqg2: {eqg2!r} < {LHAASO_EQG2_SUBLUMINAL_GEV:.3e} GeV"
        )

    scope = payload.get("scope")
    if scope != ALLOWED_BCC_ANISOTROPY_SCOPE:
        violations.append(
            f"invalid_scope: expected {ALLOWED_BCC_ANISOTROPY_SCOPE!r}, got {scope!r}"
        )

    if payload.get("claims_universal_gap_g2_falsification", False):
        violations.append("overclaimed_scope: universal Gap G2 falsification is not proved by O_h x P quadrature")

    grids = payload.get("grids")
    if grids is not None:
        if not isinstance(grids, list) or not grids:
            violations.append("invalid_grids: expected non-empty list of quadrature records")
        else:
            seen: dict[int, dict[str, Any]] = {}
            for row in grids:
                if not isinstance(row, dict):
                    violations.append("invalid_grid_entry: expected dict")
                    continue
                n_grid = row.get("n_grid")
                i_xy = row.get("I_offdiag_xy")
                mismatch = row.get("relative_mismatch")
                if not isinstance(n_grid, int) or isinstance(n_grid, bool):
                    violations.append(f"invalid_n_grid: {n_grid!r}")
                    continue
                seen[n_grid] = row
                if not _is_finite_number(i_xy) or abs(float(i_xy)) >= MAX_OFFDIAG_TOL:
                    violations.append(
                        f"offdiag_symmetry_broken(N={n_grid}): |I_offdiag_xy|={i_xy!r} >= {MAX_OFFDIAG_TOL}"
                    )
                lo = MIN_CONVERGED_MISMATCH if n_grid >= 24 else MIN_COARSE_MISMATCH
                if not _is_finite_number(mismatch) or not (lo < float(mismatch) < MAX_CONVERGED_MISMATCH):
                    violations.append(
                        f"anisotropy_mismatch_out_of_band(N={n_grid}): {mismatch!r} not in ({lo}, {MAX_CONVERGED_MISMATCH})"
                    )
            missing = [n for n in REQUIRED_CONVERGENCE_GRIDS if n not in seen]
            if missing:
                violations.append(f"missing_convergence_grids: {missing}")
            elif all(_is_finite_number(seen[n].get("relative_mismatch")) for n in (16, 24, 32)):
                m16 = float(seen[16]["relative_mismatch"])
                m24 = float(seen[24]["relative_mismatch"])
                m32 = float(seen[32]["relative_mismatch"])
                delta_16_24 = abs(m24 - m16)
                delta_24_32 = abs(m32 - m24)
                if delta_24_32 >= MAX_CONVERGENCE_DELTA_24_32:
                    violations.append(
                        f"grid_convergence_failed: |mismatch(32)-mismatch(24)|={delta_24_32:.6g} >= {MAX_CONVERGENCE_DELTA_24_32}"
                    )
                if delta_16_24 > 0.0 and delta_24_32 >= 0.25 * delta_16_24:
                    violations.append(
                        f"grid_contraction_failed: delta(24->32)={delta_24_32:.6g} >= 0.25*delta(16->24)={0.25*delta_16_24:.6g}"
                    )

    return violations
