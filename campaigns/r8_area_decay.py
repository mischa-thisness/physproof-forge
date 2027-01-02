#!/usr/bin/env python3
"""Round 8 AREA-4: 3D ShareFadesAcross Mutual-Information Decay Across 3 Spacings.

Clean stdlib-importable module + CLI runner (`pyproject.toml` `dependencies = []`);
`numpy`, `scipy`, and `mpmath` are imported lazily inside numerical routines so
bare-stdlib CI (`core-stdlib-guards`) and unit tests stay green.

Epistemic contract (`KERNEL_AUTHORITY == 0`):
  Every number computed by this module is strictly `computed, not proved`
  (`epistemic_label == "computed_not_proved"`). It never mints a Lean theorem.

Frozen pre-registered plan & instrument commit:
  `2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11`

Models evaluated against `evaluate_a4_share_fades` in `campaigns/r8_area_instrument.py`:
  1. 3D Massless Free Scalar (m = 0): 3 spacings (1, 1/2, 1/3), common >= 10x
     window, thick slabs w_phys(d) >= max(4, 4*d), w -> 2w checks, Casini-Huerta
     arXiv:0905.2562 Table 2 / Eq. (258) kappa_B(d=3) = 5.54e-3 nats comparison,
     compact facing cubes Eq. (269) (d^-4), n_quad convergence, 50-digit mpmath.
  2. 3D Massive Free Scalar (m_phys = 0.5): 3 spacings (1/2, 1/3, 1/4), common
     12x window [1, 12], pure exponential + Yukawa d^-p exp(-gamma d) fits,
     FP64 cancellation-cliff tracking & smooth 50-digit mpmath tail escalation.
  3. 3D Free Dirac Fermion (m = 0 and m_phys = 0.5, Wilson r_W = 1, n_F = 4 real
     Majorana d.o.f.): signed Hermitian/real-basis assembly via
     `assemble_full_matrix_from_signed_kernel`, exact 4x4 vs 2*(2x2) & naive/8
     cross-checks, comparison vs 4*kappa_F(d=3) = 2.152e-2 nats (Table 2 / Eq. 258),
     O(a) Wilson pole-mass matching m_0(a) = exp(m_phys * a) - 1 vs naive m*a,
     compact cubes Eq. (267) (d^-6), n_quad & 50-digit mpmath verification.
  4. 3D Anisotropic Lifshitz Scalar (omega^2 = kx^2 + (l_0/a)^2 (ky^2 + kz^2)^2):
     directional decay along x (alpha_x ~ 1) vs y (alpha_y ~ 3), proving
     ShareFadesAcross can hold while SameInAllDirections fails, plus explicit
     verification of the fail-closed axis-permutation anisotropy guard.
  5. Mandatory Negative Control — 3D Free Fermions with a 2D Fermi Surface
     (mu = 0 and mu = -1): run through the identical 3-spacing thick-slab
     w -> 2w and `evaluate_a4_share_fades` pipeline, verifying FAIL
     (`not_confirmed_fading`) via thickness_not_saturated (~+34% jump).
  6. Adversarial Controls (Plan §6.2): Bell-sheet non-zero floor rejection,
     global GHZ ln(2)/L^2 scaling, periodic-box d_max <= L_box/4 guard,
     3D power-law long-range bosons across alpha in {2.5, 3.0, 3.5, 4.0, 5.0},
     and interlocking comb vs flat slab boundary-distance comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from campaigns import r8_area_instrument as r8
from guards.pple_receipt import assert_zero_pii

SCHEMA_VERSION = "physproof-r8-area-decay/v1"
KERNEL_AUTHORITY = r8.KERNEL_AUTHORITY
EPISTEMIC_LABEL = r8.EPISTEMIC_LABEL
PLAN_COMMIT = "2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11"
RUN2_REFINEMENT_DATE = "2027-01-01"
RUN2_REFINEMENT_REASON = (
    "a = 1 at d = 1 is a single lattice step with 25%-34% discretization error "
    "even for fading fields; refined to a = 1/2, 1/3, 1/4"
)

# Primary benchmark constants (Casini & Huerta, arXiv:0905.2562, J. Phys. A 42, 504007 (2009))
CASINI_HUERTA_REF = "arXiv:0905.2562"
CASINI_HUERTA_KAPPA_B_D3 = 5.54e-3  # Table 2 & Eq. (258), 1 real scalar d.o.f. (nats)
CASINI_HUERTA_KAPPA_F_D3_PER_REAL_DOF = 5.38e-3  # Table 2, 1 real Majorana d.o.f. (nats)
DIRAC_3D_REAL_DOF = 4  # n_F = 4 real fermionic d.o.f. per 4-component 3+1D Dirac fermion
CASINI_HUERTA_KAPPA_DIRAC_D3 = DIRAC_3D_REAL_DOF * CASINI_HUERTA_KAPPA_F_D3_PER_REAL_DOF  # 2.152e-2 nats
CASINI_HUERTA_CUBES_SCALAR_EXP = 4.0  # §3.3.2 Eq. (269): d^(-2(d-1)) = d^-4
CASINI_HUERTA_CUBES_DIRAC_EXP = 6.0  # §3.3.2 Eq. (267): d^(-2d) = d^-6

# Cached Golub-Welsch Gauss-Legendre nodes/weights for 50-digit mpmath acceleration
_MPMATH_GW_CACHE: dict[tuple[int, int], tuple[list[Any], list[Any]]] = {}


# =============================================================================
# 1. PURE-STDLIB FITTING, GEOMETRY & RECEIPT VALIDATION HELPERS
# =============================================================================


def thick_slab_width_phys(d_phys: float, *, min_w: float = 4.0, factor: float = 4.0) -> float:
    """Enforce thick-slab / half-space regime w_phys(d) >= max(4.0, 4 * d_phys)."""
    if d_phys <= 0.0:
        raise ValueError(f"d_phys must be > 0, got {d_phys}")
    if min_w < 4.0 or factor < 4.0:
        raise ValueError(f"Thick-slab rule requires min_w >= 4.0 and factor >= 4.0, got ({min_w}, {factor})")
    return max(min_w, factor * d_phys)


def wilson_bare_mass_for_pole_mass(m_phys: float, spacing: float, *, r_w: float = 1.0) -> float:
    """Exact bare Wilson lattice mass m_0(a) giving continuum pole mass m_pole = m_phys.

    For r_W = 1, the 1D dispersion E^2(i*mu) = -sinh^2(mu) + (m_0 + 1 - cosh(mu))^2 = 0
    solves to exp(mu) = 1 + m_0, so mu = m_phys * a implies m_0 = exp(m_phys * a) - 1.
    For general r_W > 0, solves sinh(mu) = m_0 + r_W * (1 - cosh(mu)) (positive root):
      m_0 = sqrt(sinh^2(mu) + ...) -> m_0 = sinh(mu) + r_W * (cosh(mu) - 1).
    """
    if m_phys < 0.0 or spacing <= 0.0 or r_w < 0.0:
        raise ValueError(f"Invalid parameters: m_phys={m_phys}, spacing={spacing}, r_w={r_w}")
    if m_phys == 0.0:
        return 0.0
    mu = m_phys * spacing
    if abs(r_w - 1.0) < 1e-14:
        return math.expm1(mu)
    return math.sinh(mu) + r_w * (math.cosh(mu) - 1.0)


def wilson_pole_mass_from_bare(m_bare: float, spacing: float, *, r_w: float = 1.0) -> float:
    """Exact physical pole mass m_pole = mu / a of a Wilson fermion with bare mass m_bare."""
    if m_bare < 0.0 or spacing <= 0.0 or r_w < 0.0:
        raise ValueError(f"Invalid parameters: m_bare={m_bare}, spacing={spacing}, r_w={r_w}")
    if m_bare == 0.0:
        return 0.0
    if abs(r_w - 1.0) < 1e-14:
        return math.log1p(m_bare) / spacing
    # Solve (r_w^2 - 1) cosh^2(mu) + 2 r_w (m_bare + r_w) cosh(mu) + (m_bare + r_w)^2 + 1 = 0?
    # Better: sinh(mu) + r_w (cosh(mu) - 1) = m_bare is strictly increasing for mu >= 0 -> bisect!
    lo, hi = 0.0, max(1.0, 2.0 * m_bare + 2.0)
    while math.sinh(hi) + r_w * (math.cosh(hi) - 1.0) < m_bare:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if math.sinh(mid) + r_w * (math.cosh(mid) - 1.0) < m_bare:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / spacing


def scalar_pole_mass_from_bare(m_bare: float, spacing: float) -> float:
    """Exact physical pole mass (2/a) * arcsinh(m_bare / 2) of a standard lattice scalar."""
    if m_bare < 0.0 or spacing <= 0.0:
        raise ValueError(f"Invalid parameters: m_bare={m_bare}, spacing={spacing}")
    return (2.0 / spacing) * math.asinh(0.5 * m_bare)


def fit_power_law_series(distances: Sequence[float], etas: Sequence[float]) -> dict[str, Any]:
    """Pure-stdlib OLS fit to ln(eta) = ln(C) - alpha * ln(d)."""
    ds = [float(x) for x in distances]
    es = [float(y) for y in etas]
    if len(ds) != len(es) or len(ds) < 3:
        raise ValueError("Need at least 3 matched positive (d, eta) points for power-law fit")
    if any(d <= 0.0 for d in ds) or any(e <= 0.0 for e in es):
        raise ValueError("All distances and eta values must be strictly positive")
    fit = r8.ols_fit([[1.0, -math.log(d)] for d in ds], [math.log(e) for e in es])
    return {
        "prefactor_C": math.exp(fit["beta"][0]),
        "exponent_alpha": fit["beta"][1],
        "exponent_se": fit["se"][1],
        "r2": fit["r2"],
        "rss_log": fit["rss"],
        "n_points": len(ds),
        "d_min": min(ds),
        "d_max": max(ds),
        "d_ratio": max(ds) / min(ds),
    }


def fit_exponential_and_yukawa(distances: Sequence[float], etas: Sequence[float]) -> dict[str, Any]:
    """Pure-stdlib OLS fits to pure exp C*exp(-gamma*d) AND Yukawa A*d^(-p)*exp(-gamma_y*d)."""
    ds = [float(x) for x in distances]
    es = [float(y) for y in etas]
    if len(ds) != len(es) or len(ds) < 4:
        raise ValueError("Need at least 4 matched positive (d, eta) points for exponential/Yukawa fit")
    if any(d <= 0.0 for d in ds) or any(e <= 0.0 for e in es):
        raise ValueError("All distances and eta values must be strictly positive")
    log_e = [math.log(e) for e in es]
    f_exp = r8.ols_fit([[1.0, -d] for d in ds], log_e)
    f_yuk = r8.ols_fit([[1.0, -math.log(d), -d] for d in ds], log_e)
    return {
        "pure_exponential": {
            "prefactor_C": math.exp(f_exp["beta"][0]),
            "decay_rate_gamma": f_exp["beta"][1],
            "decay_rate_se": f_exp["se"][1],
            "r2": f_exp["r2"],
            "rss_log": f_exp["rss"],
        },
        "yukawa_power_prefactor": {
            "prefactor_A": math.exp(f_yuk["beta"][0]),
            "power_p": f_yuk["beta"][1],
            "power_p_se": f_yuk["se"][1],
            "decay_rate_gamma": f_yuk["beta"][2],
            "decay_rate_se": f_yuk["se"][2],
            "r2": f_yuk["r2"],
            "rss_log": f_yuk["rss"],
        },
        "n_points": len(ds),
        "d_min": min(ds),
        "d_max": max(ds),
        "d_ratio": max(ds) / min(ds),
    }


def build_bell_sheet_floor_series(
    base_spacing_series: Mapping[str, Mapping[str, Any]],
    floor_c0: float,
) -> dict[str, dict[str, Any]]:
    """Add a constant long-range Bell-pair sheet floor c_0 > 0 to every spacing curve.

    Represents a 2D sheet of L^2 long-range Bell pairs connecting slabs A and B
    at arbitrary separation d, adding constant c_0 per transverse unit area.
    """
    if floor_c0 <= 0.0:
        raise ValueError(f"floor_c0 must be > 0, got {floor_c0}")
    out: dict[str, dict[str, Any]] = {}
    for label, rec in base_spacing_series.items():
        w_checks = [
            {
                **chk,
                "eta_w": float(chk["eta_w"]) + floor_c0,
                "eta_2w": float(chk["eta_2w"]) + floor_c0,
            }
            for chk in rec.get("w_doubling_checks", [])
        ]
        out[label] = {
            "spacing": float(rec["spacing"]),
            "distances": [float(d) for d in rec["distances"]],
            "eta": [float(e) + floor_c0 for e in rec["eta"]],
            "w_doubling_checks": w_checks,
        }
    return out


def validate_area_decay_receipt(receipt: Mapping[str, Any]) -> None:
    """Fail-closed validator for Round 8 AREA-4 raw JSON receipts."""
    if receipt.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unexpected schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise ValueError(f"kernel_authority must be {KERNEL_AUTHORITY}, got {receipt.get('kernel_authority')!r}")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise ValueError(f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {receipt.get('epistemic_label')!r}")
    if receipt.get("plan_commit") != PLAN_COMMIT:
        raise ValueError(f"plan_commit mismatch: expected {PLAN_COMMIT!r}, got {receipt.get('plan_commit')!r}")

    req_sections = (
        "run1_vs_run2_comparison",
        "massless_scalar_3d",
        "massive_scalar_3d",
        "massless_dirac_3d",
        "massive_dirac_3d",
        "lifshitz_anisotropic_3d",
        "negative_control_fermi_surface_3d",
        "adversarial_controls",
    )
    for sec in req_sections:
        if sec not in receipt or not isinstance(receipt[sec], Mapping):
            raise ValueError(f"Missing required AREA-4 receipt section: {sec!r}")

    cmp_block = receipt["run1_vs_run2_comparison"]
    if cmp_block.get("refinement_date") != RUN2_REFINEMENT_DATE:
        raise ValueError(f"Missing or mismatched refinement_date: {cmp_block.get('refinement_date')!r}")
    if not cmp_block.get("refinement_reason"):
        raise ValueError("Missing refinement_reason in run1_vs_run2_comparison")
    for tier_key in ("tier1_preregistered_run1", "tier2_amended_run2a", "tier3_posthoc_exploratory_run2b"):
        if tier_key not in cmp_block or not isinstance(cmp_block[tier_key], Mapping):
            raise ValueError(f"Missing required three-tier summary key {tier_key!r} in run1_vs_run2_comparison")

    # Every standard-range Dirac family MUST carry verbatim Run 1 + Run 2a + post-hoc Run 2b records
    for d_key in ("massless_dirac_3d", "massive_dirac_3d"):
        d_sec = receipt[d_key]
        for rk in ("run1_preregistered", "run2a_amended", "run2b_exploratory_posthoc"):
            if rk not in d_sec or not isinstance(d_sec[rk], Mapping):
                raise ValueError(f"Missing {rk!r} in {d_key!r}")
        if not bool(d_sec["run2b_exploratory_posthoc"].get("post_hoc_exploratory_not_preregistered")):
            raise ValueError(f"{d_key!r}.run2b_exploratory_posthoc must flag post_hoc_exploratory_not_preregistered=True")

    # Mandatory negative control MUST NOT return "fades" on EITHER Run 1 or Run 2
    fs_ctrl = receipt["negative_control_fermi_surface_3d"]
    for subkey in ("mu_0", "mu_neg1"):
        sub = fs_ctrl.get(subkey)
        if not isinstance(sub, Mapping):
            raise ValueError(f"Missing Fermi-surface negative control sub-entry {subkey!r}")
        for run_key in ("a4_evaluation", "run1_preregistered", "run2_refined"):
            node = sub.get(run_key)
            if run_key == "a4_evaluation":
                a4 = node or {}
            else:
                if not isinstance(node, Mapping):
                    raise ValueError(f"Missing {run_key!r} in Fermi-surface negative control {subkey!r}")
                a4 = node.get("a4_evaluation", {})
            if a4.get("verdict") != "not_confirmed_fading" or bool(a4.get("fades")):
                raise ValueError(f"Fermi-surface negative control {subkey!r}/{run_key!r} unexpectedly passed A4!")

    # Bell-sheet non-zero floor negative control MUST NOT return "fades"
    bell_a4 = receipt["adversarial_controls"].get("bell_sheet_floor", {}).get("a4_evaluation", {})
    if bell_a4.get("verdict") != "not_confirmed_fading" or bool(bell_a4.get("fades")):
        raise ValueError("Bell-sheet floor negative control unexpectedly passed A4!")

    serialized = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(serialized, context="r8_area_decay_receipt")


# =============================================================================
# 2. FAST 50-DIGIT MPMATH BOSON & DIRAC SOLVERS (LAZY IMPORTS)
# =============================================================================


def _get_mpmath_golub_welsch(order: int, dps: int) -> tuple[list[Any], list[Any]]:
    """Cache 50-digit Gauss-Legendre nodes/weights via Golub-Welsch Jacobi matrix."""
    key = (order, dps)
    if key in _MPMATH_GW_CACHE:
        return _MPMATH_GW_CACHE[key]
    import mpmath as mp

    with mp.workdps(dps):
        j_mat = mp.zeros(order, order)
        for k in range(1, order):
            bk = mp.mpf(k) / mp.sqrt(mp.mpf(4 * k * k - 1))
            j_mat[k - 1, k] = bk
            j_mat[k, k - 1] = bk
        nodes, vecs = mp.eigh(j_mat)
        gl_w = [2 * (vecs[0, k] ** 2) for k in range(order)]
        _MPMATH_GW_CACHE[key] = (list(nodes), gl_w)
        return _MPMATH_GW_CACHE[key]


def boson_1d_correlators_mpmath_fast(max_r: int, mass: Any, *, dps: int = 50) -> tuple[list[Any], list[Any]]:
    """Exact 50-digit mpmath 1D boson correlators using cached GW + Chebyshev cos recurrence.

    Matches `r8.boson_1d_infinite_correlators_mpmath` to < 1e-48 at ~25x lower runtime
    by eliminating redundant trig evaluations and Golub-Welsch diagonalizations.
    """
    import mpmath as mp

    with mp.workdps(dps):
        m = mp.mpf(str(mass)) if not isinstance(mass, mp.mpf) else mass
        if m <= 0:
            raise ValueError("1D infinite boson chain requires mass > 0")
        half_pi = mp.pi / 2
        raw_edges = [mp.mpf("0")]
        if m < mp.mpf("0.25"):
            cur = min(half_pi, m / 4)
            while cur < min(half_pi, mp.mpf("0.25")):
                raw_edges.append(cur)
                cur *= 2
        raw_edges.append(half_pi)
        order = max(36, dps)
        max_w = mp.mpf(str(0.12 * order)) / max(1, 2 * max_r)
        edges = [raw_edges[0]]
        for ea, eb in zip(raw_edges[:-1], raw_edges[1:]):
            n_sub = max(1, int(math.ceil(float((eb - ea) / max_w))))
            if len(raw_edges) == 2:
                n_sub = max(n_sub, 6)
            for j in range(1, n_sub + 1):
                edges.append(ea + (eb - ea) * j / n_sub)
        nodes, gl_w = _get_mpmath_golub_welsch(order, dps)
        m2 = m * m
        inv_pi = 1 / mp.pi
        one = mp.mpf("1")
        x_list = [mp.mpf("0")] * (max_r + 1)
        p_list = [mp.mpf("0")] * (max_r + 1)

        for idx in range(len(edges) - 1):
            lo, hi = edges[idx], edges[idx + 1]
            mid = (lo + hi) / 2
            rad = (hi - lo) / 2
            for xi, wi in zip(nodes, gl_w):
                th = mid + rad * xi
                w = rad * wi
                sth = mp.sin(th)
                om = mp.sqrt(m2 + 4 * sth * sth)
                wx = w / om
                wp = w * om
                c1 = one - 2 * sth * sth  # cos(2 * th)
                two_c1 = 2 * c1
                t_prev = one
                x_list[0] += wx
                p_list[0] += wp
                if max_r >= 1:
                    t_cur = c1
                    x_list[1] += wx * t_cur
                    p_list[1] += wp * t_cur
                    for r in range(2, max_r + 1):
                        t_nxt = two_c1 * t_cur - t_prev
                        x_list[r] += wx * t_nxt
                        p_list[r] += wp * t_nxt
                        t_prev, t_cur = t_cur, t_nxt
        return [v * inv_pi for v in x_list], [v * inv_pi for v in p_list]


def boson_mi_1d_mpmath(width: int, separation: int, mass: Any, *, dps: int = 50) -> float:
    """50-digit mpmath 1D bosonic mutual information using exact A U B parity decomposition."""
    import mpmath as mp

    max_r = 2 * width + separation - 1
    xv, pv = boson_1d_correlators_mpmath_fast(max_r, mass, dps=dps)
    with mp.workdps(dps):
        # A itself splits into even/odd parity blocks of sizes ceil(w/2) and floor(w/2),
        # while A U B splits into two w x w blocks (+ and -).
        xa = [[xv[abs(i - j)] for j in range(width)] for i in range(width)]
        pa = [[pv[abs(i - j)] for j in range(width)] for i in range(width)]
        xp = [[xv[abs(i - j)] + xv[max_r - i - j] for j in range(width)] for i in range(width)]
        pp = [[pv[abs(i - j)] + pv[max_r - i - j] for j in range(width)] for i in range(width)]
        xm = [[xv[abs(i - j)] - xv[max_r - i - j] for j in range(width)] for i in range(width)]
        pm = [[pv[abs(i - j)] - pv[max_r - i - j] for j in range(width)] for i in range(width)]
        sa = r8.boson_entropy_from_xp_mpmath(xa, pa, dps=dps)
        sp = r8.boson_entropy_from_xp_mpmath(xp, pp, dps=dps)
        sm = r8.boson_entropy_from_xp_mpmath(xm, pm, dps=dps)
        return float(2 * sa - sp - sm)


def boson_mi_3d_massive_mpmath(
    width: int,
    separation: int,
    mass_lat: float,
    *,
    dps: int = 50,
    n_cheb: int = 8,
    n_grid_2d: int = 36,
    cap_width_xi_mult: float | None = 9.0,
) -> dict[str, Any]:
    """50-digit mpmath 3D massive scalar slab mutual information via Chebyshev-in-s_perp.

    Exploits the exact fact that the 1D chain integrand depends on (k_y, k_z) strictly
    through the scalar s_perp = 4 sin^2(k_y/2) + 4 sin^2(k_z/2), fitting ln I_1D(s)
    on `n_cheb` Chebyshev-Lobatto nodes in [0, s_cut] (where 2*(M_cut - m)*g >= 24)
    and integrating over the exact 2D (k_y, k_z) Gauss-Legendre grid.
    When `cap_width_xi_mult` is set and width > cap_width_xi_mult / m_pole, caps the
    50-digit slab thickness to `w_mp = min(width, max(12, ceil(cap_width_xi_mult / m_pole)))`
    (exponentially saturated to < e^(-2 * cap_width_xi_mult) ~ 1.5e-8) and logs `w_mp`.
    """
    import numpy as np

    if mass_lat <= 0.0:
        raise ValueError("boson_mi_3d_massive_mpmath requires mass_lat > 0")
    t0 = time.perf_counter()
    m_pole_lat = 2.0 * math.asinh(0.5 * mass_lat)
    if cap_width_xi_mult is not None:
        w_sat = max(12, int(math.ceil(cap_width_xi_mult / max(m_pole_lat, 1e-6))))
        w_eff = min(width, w_sat)
    else:
        w_eff = width

    # Cutoff M_cut where 2 * (M_cut - m) * separation >= 24 (~e^-24 < 4e-11 rel)
    m_cut = min(math.sqrt(mass_lat * mass_lat + 8.0), mass_lat + 12.0 / float(separation))
    s_cut = max(1e-12, m_cut * m_cut - mass_lat * mass_lat)

    # Chebyshev-Lobatto nodes in M (not s = M^2 - m^2), because ln I_1D(M) ~ const - 2*g*M - 0.5*ln(M)
    # is nearly linear in M (500x smaller interpolation tail than interpolating in s!).
    m_nodes = [
        0.5 * (mass_lat + m_cut) - 0.5 * (m_cut - mass_lat) * math.cos(math.pi * j / (n_cheb - 1))
        for j in range(n_cheb)
    ]
    i_vals: list[float] = []
    for mv in m_nodes:
        val = boson_mi_1d_mpmath(w_eff, separation, f"{mv:.17g}", dps=dps)
        if val <= 0.0:
            raise r8.PrecisionCliffError(f"50-digit mpmath returned non-positive MI ({val:.3e}) at M={mv}")
        i_vals.append(val)

    u_nodes = np.array([2.0 * (mv - mass_lat) / max(m_cut - mass_lat, 1e-15) - 1.0 for mv in m_nodes], dtype=np.float64)
    log_vals = np.log(np.array(i_vals, dtype=np.float64))
    coeffs = np.polynomial.chebyshev.chebfit(u_nodes, log_vals, n_cheb - 1)
    # Chebyshev tail diagnostic (last coefficient magnitude in log space)
    cheb_tail_err = float(abs(coeffs[-1]))

    k_box = 2.0 * math.asin(min(1.0, 0.5 * math.sqrt(s_cut)))
    xi, wi = np.polynomial.legendre.leggauss(n_grid_2d)
    kn = 0.5 * k_box * (xi + 1.0)
    kw = (0.5 * k_box / math.pi) * wi
    s2 = 4.0 * (np.sin(0.5 * kn) ** 2)
    s_grid = s2[:, None] + s2[None, :]
    w_grid = kw[:, None] * kw[None, :]
    mask = s_grid <= s_cut
    m_grid = np.sqrt(mass_lat * mass_lat + s_grid[mask])
    u_grid = 2.0 * (m_grid - mass_lat) / max(m_cut - mass_lat, 1e-15) - 1.0
    i_grid = np.exp(np.polynomial.chebyshev.chebval(u_grid, coeffs))
    mi_3d = float(np.sum(w_grid[mask] * i_grid))

    return {
        "mutual_info_per_area": mi_3d,
        "dps": dps,
        "w_requested": width,
        "w_mp_used": w_eff,
        "separation": separation,
        "mass_lat": mass_lat,
        "n_cheb": n_cheb,
        "s_cut": s_cut,
        "cheb_tail_log_err": cheb_tail_err,
        "i_1d_kperp0": i_vals[0],
        "i_1d_kperp_cut": i_vals[-1],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def dirac_1d_mi_mpmath(
    width: int,
    separation: int,
    p_perp: float,
    m_perp: float,
    *,
    r_w: float = 1.0,
    dps: int = 50,
) -> float:
    """50-digit mpmath 1D Wilson-Dirac mutual information (4-comp = 2 x 2x2 real-basis block)."""
    import mpmath as mp

    max_r = 2 * width + separation - 1
    with mp.workdps(dps):
        pp = mp.mpf(str(p_perp))
        mp_v = mp.mpf(str(m_perp))
        rw = mp.mpf(str(r_w))
        gap = mp.sqrt(pp * pp + mp_v * mp_v)
        raw_edges = [mp.mpf("0")]
        if gap < mp.mpf("0.25") and gap > 0:
            cur = min(mp.pi, gap / 4)
            while cur < mp.mpf("0.25"):
                raw_edges.append(cur)
                cur *= 2
        raw_edges.append(mp.pi)
        order = max(36, dps)
        max_w = mp.mpf(str(0.12 * order)) / max(1, max_r)
        edges = [raw_edges[0]]
        for ea, eb in zip(raw_edges[:-1], raw_edges[1:]):
            n_sub = max(1, int(math.ceil(float((eb - ea) / max_w))))
            if len(raw_edges) == 2:
                n_sub = max(n_sub, 6)
            for j in range(1, n_sub + 1):
                edges.append(ea + (eb - ea) * j / n_sub)
        nodes, gl_w = _get_mpmath_golub_welsch(order, dps)
        inv_pi = 1 / mp.pi
        one = mp.mpf("1")
        cz = [mp.mpf("0")] * (max_r + 1)
        cy = [mp.mpf("0")] * (max_r + 1)
        sx_r = [mp.mpf("0")] * (max_r + 1)

        for idx in range(len(edges) - 1):
            lo, hi = edges[idx], edges[idx + 1]
            mid = (lo + hi) / 2
            rad = (hi - lo) / 2
            for xi, wi in zip(nodes, gl_w):
                kx = mid + rad * xi
                w = rad * wi
                sk = mp.sin(kx)
                ck = mp.cos(kx)
                mw = mp_v + rw * (one - ck)
                en = mp.sqrt(sk * sk + pp * pp + mw * mw)
                wz = w * mw / en
                wy = w * pp / en
                ws = w * sk / en
                # Chebyshev recurrences for cos(r*kx) and sin(r*kx)
                two_ck = 2 * ck
                c_prev, c_cur = one, ck
                s_prev, s_cur = mp.mpf("0"), sk
                cz[0] += wz
                cy[0] += wy
                if max_r >= 1:
                    cz[1] += wz * c_cur
                    cy[1] += wy * c_cur
                    sx_r[1] += ws * s_cur
                    for r in range(2, max_r + 1):
                        c_nxt = two_ck * c_cur - c_prev
                        s_nxt = two_ck * s_cur - s_prev
                        cz[r] += wz * c_nxt
                        cy[r] += wy * c_nxt
                        sx_r[r] += ws * s_nxt
                        c_prev, c_cur = c_cur, c_nxt
                        s_prev, s_cur = s_cur, s_nxt

        cz = [v * inv_pi for v in cz]
        cy = [v * inv_pi for v in cy]
        sx_r = [v * inv_pi for v in sx_r]

        def block_entry(dx: int, a_idx: int, b_idx: int) -> Any:
            ad = abs(dx)
            sgn = 1 if dx >= 0 else -1
            if a_idx == 0 and b_idx == 0:
                return (mp.mpf("0.5") if ad == 0 else mp.mpf("0")) - cz[ad] / 2
            if a_idx == 1 and b_idx == 1:
                return (mp.mpf("0.5") if ad == 0 else mp.mpf("0")) + cz[ad] / 2
            if a_idx == 0 and b_idx == 1:
                return -(cy[ad] + sgn * sx_r[ad]) / 2
            return -(cy[ad] - sgn * sx_r[ad]) / 2

        def assemble_mp(site_xs: Sequence[int]) -> list[list[Any]]:
            m_dim = 2 * len(site_xs)
            mat = [[mp.mpf("0") for _ in range(m_dim)] for _ in range(m_dim)]
            for i, xi_pos in enumerate(site_xs):
                for j, xj_pos in enumerate(site_xs):
                    dx = xi_pos - xj_pos
                    for a_i in (0, 1):
                        for b_i in (0, 1):
                            mat[2 * i + a_i][2 * j + b_i] = block_entry(dx, a_i, b_i)
            return mat

        sites_a = list(range(width))
        sites_ab = list(range(width)) + list(range(width + separation, 2 * width + separation))
        sa = r8.fermion_entropy_from_corr_mpmath(assemble_mp(sites_a), dps=dps)
        sab = r8.fermion_entropy_from_corr_mpmath(assemble_mp(sites_ab), dps=dps)
        return float(2 * (2 * sa - sab))


# =============================================================================
# 3. FP64 BOSON, WILSON-DIRAC, LIFSHITZ & FERMI-SURFACE SLAB MI ENGINES
# =============================================================================


def _subdivide_oscillatory_edges(edges: Sequence[float], max_freq: float, gl_order: int) -> list[float]:
    """Subdivide every quadrature panel so (b - a) * max_freq <= 0.35 * gl_order (zero aliasing)."""
    max_w = max(1e-12, 0.35 * float(gl_order) / max(1.0, float(max_freq)))
    out = [float(edges[0])]
    for a, b in zip(edges[:-1], edges[1:]):
        n_sub = max(1, int(math.ceil((float(b) - float(a)) / max_w)))
        for j in range(1, n_sub + 1):
            out.append(float(a) + (float(b) - float(a)) * (j / n_sub))
    return out


def boson_1d_correlators_resolved(
    max_r: int,
    mass: float,
    *,
    gl_order: int = 32,
    couplings_1d: Mapping[int, float] | None = None,
) -> tuple[Any, Any]:
    """Aliasing-free FP64 1D infinite-chain boson correlators X(r), P(r) for r = 0..max_r.

    - Standard nearest-neighbor dispersion (`couplings_1d is None`) with `mu_lat * 16384 >= 44`:
      exact spectral 1D `irfft` (exponential wrap-around error < e^-44 ~ 1e-19, zero aliasing).
    - Ultra-IR modes (`mass < 0.0027`) or multi-step `couplings_1d`:
      subdivided graded Gauss-Legendre on [0, pi/2] where EVERY panel (including geometric IR
      panels in [0, 0.25]) satisfies `(b - a) * 2 * max_r <= 0.35 * gl_order`, evaluated via
      Chebyshev cosine recurrence so large `max_r` stays aliasing-free to machine precision.
    """
    import numpy as np

    if mass <= 0.0 and couplings_1d is None:
        raise ValueError(f"1D infinite chain requires mass > 0, got {mass}")
    if max_r < 0:
        raise ValueError(f"max_r must be >= 0, got {max_r}")

    if couplings_1d is None and mass > 0.0:
        mu_lat = 2.0 * math.asinh(0.5 * mass)
        n_need = max(512, 4 * (max_r + 1), int(math.ceil(44.0 / mu_lat)))
        if n_need <= 16384:
            n_fft = 1 << (n_need - 1).bit_length()
            m_idx = np.arange(n_fft // 2 + 1, dtype=np.float64)
            s = np.sin(math.pi * m_idx / float(n_fft))
            om = np.sqrt(mass * mass + 4.0 * s * s)
            xv = np.fft.irfft(0.5 / om, n=n_fft)[: max_r + 1]
            pv = np.fft.irfft(0.5 * om, n=n_fft)[: max_r + 1]
            return xv, pv

    half_pi = 0.5 * math.pi
    raw_edges: list[float] = [0.0]
    m_scale = max(abs(mass), 1e-15)
    if m_scale < 0.25:
        cur = min(half_pi, max(1e-15, 0.25 * m_scale))
        while cur < min(half_pi, 0.25):
            raw_edges.append(cur)
            cur *= 2.0
    raw_edges.append(half_pi)
    edges = _subdivide_oscillatory_edges(raw_edges, 2.0 * max(1, max_r), gl_order)

    xi, wi = np.polynomial.legendre.leggauss(gl_order)
    a = np.asarray(edges[:-1], dtype=np.float64)[:, None]
    b = np.asarray(edges[1:], dtype=np.float64)[:, None]
    thetas = (0.5 * (b - a) * xi[None, :] + 0.5 * (b + a)).ravel()
    weights = (0.5 * (b - a) * wi[None, :]).ravel()

    if couplings_1d is None:
        s = np.sin(thetas)
        w2 = mass * mass + 4.0 * s * s
    else:
        k_vals = 2.0 * thetas
        w2 = np.full_like(k_vals, mass * mass, dtype=np.float64)
        for step, coeff in couplings_1d.items():
            st = int(step)
            if st == 0:
                w2 += float(coeff)
            else:
                w2 += float(coeff) * (2.0 * (1.0 - np.cos(float(st) * k_vals)))
        if float(np.min(w2)) <= 0.0:
            raise ValueError(f"1D multi-step dispersion omega^2(k) non-positive (min={float(np.min(w2)):.3e})")
    om = np.sqrt(w2)

    c1 = np.cos(2.0 * thetas)
    two_c1 = 2.0 * c1
    wx = weights / (math.pi * om)
    wp = weights * om / math.pi
    xv = np.empty(max_r + 1, dtype=np.float64)
    pv = np.empty(max_r + 1, dtype=np.float64)
    t_prev = np.ones_like(c1)
    xv[0] = float(np.sum(wx))
    pv[0] = float(np.sum(wp))
    if max_r >= 1:
        t_cur = c1
        xv[1] = float(np.dot(wx, t_cur))
        pv[1] = float(np.dot(wp, t_cur))
        for r in range(2, max_r + 1):
            t_nxt = two_c1 * t_cur - t_prev
            xv[r] = float(np.dot(wx, t_nxt))
            pv[r] = float(np.dot(wp, t_nxt))
            t_prev, t_cur = t_cur, t_nxt
    return xv, pv


def boson_mi_1d_parity(
    width: int,
    separation: int,
    mass: float,
    *,
    gl_order: int = 32,
    couplings_1d: Mapping[int, float] | None = None,
    guard_config: r8.PrecisionGuardConfig = r8.PrecisionGuardConfig(),
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Exact reflection-parity accelerated 1D boson MI for equal-width slabs (w, g, w).

    Uses X^(+/-) = X_A +/- X_AB^rev, P^(+/-) = P_A +/- P_AB^rev, matching
    `r8.boson_mutual_information_1d` to < 1e-13 while ~4x faster and propagating
    the full FP64 subtraction error budget through `r8._check_mi_subtraction_guard`.
    """
    import numpy as np

    if width < 1 or separation < 1:
        raise ValueError("width and separation must be >= 1")
    max_r = 2 * width + separation - 1
    xv, pv = boson_1d_correlators_resolved(
        max_r, mass, gl_order=gl_order, couplings_1d=couplings_1d
    )

    # S(A) via 2-way parity split of A
    s_a = 0.0
    a_est_err = 0.0
    hard_reasons: list[str] = []
    for par in ((1,), (-1,)):
        xb = r8.assemble_box_parity_block(xv, (width,), par)
        pb = r8.assemble_box_parity_block(pv, (width,), par)
        sb, diag = r8.boson_entropy_from_xp(xb, pb, guard_config=guard_config, fail_closed=False)
        s_a += sb
        a_est_err += diag.estimated_abs_err
        for r in diag.reasons:
            if "estimated_rel_err_exceeds_limit" not in r:
                hard_reasons.append(f"A:{r}")

    # S(A U B) via exact reflection parity around midpoint (2*w + g - 1)/2
    idx = np.arange(width, dtype=np.int64)
    d0 = np.abs(idx[:, None] - idx[None, :])
    d1 = max_r - idx[:, None] - idx[None, :]
    xa, pa = xv[d0], pv[d0]
    xr, pr = xv[d1], pv[d1]
    sp, diag_p = r8.boson_entropy_from_xp(xa + xr, pa + pr, guard_config=guard_config, fail_closed=False)
    sm, diag_m = r8.boson_entropy_from_xp(xa - xr, pa - pr, guard_config=guard_config, fail_closed=False)
    s_ab = sp + sm

    for tag, d in (("AB+", diag_p), ("AB-", diag_m)):
        for r in d.reasons:
            if "estimated_rel_err_exceeds_limit" not in r:
                hard_reasons.append(f"{tag}:{r}")

    mi_raw = float(2.0 * s_a - s_ab)
    est_abs_err = (
        2.0 * a_est_err
        + diag_p.estimated_abs_err
        + diag_m.estimated_abs_err
        + 4.0 * r8.DEFAULT_FP64_EPS * (2.0 * abs(s_a) + abs(sp) + abs(sm))
    )
    mi_diag = r8._check_mi_subtraction_guard(
        mi_raw=mi_raw,
        est_abs_err=est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=fail_closed,
    )
    return {
        "mutual_info_raw": mi_raw,
        "s_a": s_a,
        "s_ab": s_ab,
        "mi_diagnostic": mi_diag,
    }


def boson_mi_slabs_3d_fast(
    width: int,
    separation: int,
    mass_lat: float = 0.0,
    *,
    n_quad: int = 32,
    gl_order_1d: int = 28,
    dead_mode_exp_cutoff: float = 40.0,
    guard_config: r8.PrecisionGuardConfig = r8.PrecisionGuardConfig(),
    fail_closed: bool = False,
) -> dict[str, Any]:
    """3D bosonic slab MI per transverse area using parity-split 1D chains.

    Uses separation-graded 2-panel k_perp quadrature and skips dead UV modes where
    the exact lattice decay exponent 2 * (2 arcsinh(M/2)) * g > dead_mode_exp_cutoff
    (signal < e^-40 ~ 4e-18, strictly below IEEE-754 rounding noise). Propagates the
    full FP64 subtraction error budget across all active modes with zero silent clamping.
    """
    import numpy as np

    n1 = max(10, (2 * n_quad) // 3)
    n2 = max(6, n_quad - n1)
    if mass_lat > 0.0:
        # Saddle-point transverse scale for massive scalar: k_perp ~ sqrt(16 m / g)
        k_saddle = math.sqrt(max(1e-6, 16.0 * mass_lat / float(max(1, separation))))
        k_split = min(0.5 * math.pi, max(k_saddle, 10.0 / float(max(1, separation))))
    else:
        k_split = min(0.5 * math.pi, 10.0 / float(max(1, separation)))

    xi1, wi1 = np.polynomial.legendre.leggauss(n1)
    u1 = 0.5 * (xi1 + 1.0)
    wu1 = 0.5 * wi1
    k1 = k_split * (u1 ** 2)
    w1 = (k_split / math.pi) * (2.0 * u1 * wu1)

    xi2, wi2 = np.polynomial.legendre.leggauss(n2)
    k2 = 0.5 * (math.pi - k_split) * xi2 + 0.5 * (math.pi + k_split)
    w2 = (0.5 * (math.pi - k_split) / math.pi) * wi2

    k_nodes = np.concatenate([k1, k2])
    k_weights = np.concatenate([w1, w2])
    sin2_nodes = 4.0 * (np.sin(0.5 * k_nodes) ** 2)
    m2_base = mass_lat * mass_lat

    total_i_raw = 0.0
    total_est_abs_err = 0.0
    hard_reasons: list[str] = []
    active_modes = 0
    skipped_dead_modes = 0

    for i, j in itertools.combinations_with_replacement(range(len(k_nodes)), 2):
        m_eff = math.sqrt(m2_base + float(sin2_nodes[i]) + float(sin2_nodes[j]))
        mu_lat = 2.0 * math.asinh(0.5 * m_eff)
        if 2.0 * mu_lat * separation > dead_mode_exp_cutoff:
            skipped_dead_modes += 1
            continue
        active_modes += 1
        res_1d = boson_mi_1d_parity(
            width,
            separation,
            m_eff,
            gl_order=gl_order_1d,
            guard_config=guard_config,
            fail_closed=False,
        )
        d1 = res_1d["mi_diagnostic"]
        for r in d1["reasons"]:
            if not r.startswith("mi_cancellation_cliff") and not r.startswith("mi_negative_beyond_noise_floor"):
                if r not in hard_reasons:
                    hard_reasons.append(r)
        mult = 1 if i == j else 2
        wt = mult * float(k_weights[i]) * float(k_weights[j])
        total_i_raw += wt * res_1d["mutual_info_raw"]
        total_est_abs_err += wt * d1["estimated_abs_err"]

    mi_diag = r8._check_mi_subtraction_guard(
        mi_raw=total_i_raw,
        est_abs_err=total_est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=fail_closed,
    )
    return {
        "width": width,
        "separation": separation,
        "mass_lat": mass_lat,
        "n_quad_per_axis": len(k_nodes),
        "active_modes": active_modes,
        "skipped_dead_modes": skipped_dead_modes,
        "mutual_info_raw": total_i_raw,
        "mi_diagnostic": mi_diag,
    }


def dirac_1d_signed_kernel_2x2(
    max_r: int,
    p_perp: float,
    m_perp: float,
    *,
    r_w: float = 1.0,
    gl_order: int = 28,
    complex_basis: bool = False,
) -> tuple[Any, int]:
    """Exact 1D signed odd-in-r correlation kernel C(r) for 2x2 block of 3D Wilson/naive Dirac.

    In the 4-component 3D Dirac Hamiltonian H_W(k) = sum_mu alpha_mu sin k_mu + M_W(k) beta:
    the local-in-x Hermitian involution Q = i alpha_1 alpha_perp beta commutes with H_W(k)
    for all k_x, splitting C^(4x4)(r) into two unitarily equivalent 2x2 blocks with identical
    entanglement spectrum (so S^(4-comp) = 2 * S^(2x2), n_F = 4 real Majorana d.o.f.).

    Returns `(kernel_table, N)` of shape `(2*max_r+1, 2, 2)` indexed modulo `N` for direct
    assembly via `r8.assemble_full_matrix_from_signed_kernel`.
    - `complex_basis=True`: standard complex Hermitian basis h = sin(kx)*sigma_x + p_perp*sigma_y + M_W*sigma_z.
    - `complex_basis=False`: exact unitarily rotated real basis h = sin(kx)*sigma_y + p_perp*sigma_x + M_W*sigma_z,
      giving a real symmetric non-even-in-r kernel C(-r) = C(r)^T (3x faster eigvalsh, identical spectrum!).
    """
    import numpy as np

    gap = math.hypot(p_perp, m_perp)
    mu_est = _wilson_1d_decay_rate(p_perp, m_perp, r_w=r_w) if gap > 0.0 else 0.0
    n_need_fft = max(512, 4 * (max_r + 1), int(math.ceil(44.0 / mu_est))) if mu_est > 0.0 else 10**9

    if n_need_fft <= 16384:
        # Exact spectral 1D FFT (exponential wrap-around error < e^-44 ~ 1e-19, zero aliasing!)
        n_fft = 1 << (n_need_fft - 1).bit_length()
        kxs = 2.0 * math.pi * np.fft.fftfreq(n_fft)
        sx = np.sin(kxs)
        mw = m_perp + r_w * (1.0 - np.cos(kxs))
        en = np.sqrt(sx * sx + p_perp * p_perp + mw * mw)
        cz = np.fft.ifft(mw / en).real[: max_r + 1]
        cy = np.fft.ifft(p_perp / en).real[: max_r + 1]
        # int e^{+i k r} sin(k)/E dk/(2pi) = i * sx_r -> take .imag of ifft!
        sx_r = np.fft.ifft(sx / en).imag[: max_r + 1]
    elif r_w == 0.0:
        # Naive fermion ultra-IR fallback: subdivided GL on [0, pi/2] + parity
        half_pi = 0.5 * math.pi
        raw_edges = [0.0]
        if gap < 0.25 and gap > 0.0:
            cur = min(half_pi, max(1e-12, 0.25 * gap))
            while cur < 0.25:
                raw_edges.append(cur)
                cur *= 2.0
        raw_edges.append(half_pi)
        edges = _subdivide_oscillatory_edges(raw_edges, float(max(1, max_r)), gl_order)
        xi, wi = np.polynomial.legendre.leggauss(gl_order)
        a = np.asarray(edges[:-1], dtype=np.float64)[:, None]
        b = np.asarray(edges[1:], dtype=np.float64)[:, None]
        kxs = (0.5 * (b - a) * xi[None, :] + 0.5 * (b + a)).ravel()
        wks = (0.5 * (b - a) * wi[None, :]).ravel()
        sx = np.sin(kxs)
        ck = np.cos(kxs)
        en = np.sqrt(sx * sx + p_perp * p_perp + m_perp * m_perp)
        two_over_pi = 2.0 / math.pi
        wz = two_over_pi * wks * (m_perp / en)
        wy = two_over_pi * wks * (p_perp / en)
        ws = two_over_pi * wks * (sx / en)
        cz = np.zeros(max_r + 1, dtype=np.float64)
        cy = np.zeros(max_r + 1, dtype=np.float64)
        sx_r = np.zeros(max_r + 1, dtype=np.float64)
        c_prev, c_cur = np.ones_like(ck), ck
        s_prev, s_cur = np.zeros_like(sx), sx
        two_ck = 2.0 * ck
        cz[0] = float(np.sum(wz))
        cy[0] = float(np.sum(wy))
        if max_r >= 1:
            sx_r[1] = float(np.dot(ws, s_cur))
            for r in range(2, max_r + 1):
                c_nxt = two_ck * c_cur - c_prev
                s_nxt = two_ck * s_cur - s_prev
                if r % 2 == 0:
                    cz[r] = float(np.dot(wz, c_nxt))
                    cy[r] = float(np.dot(wy, c_nxt))
                else:
                    sx_r[r] = float(np.dot(ws, s_nxt))
                c_prev, c_cur = c_cur, c_nxt
                s_prev, s_cur = s_cur, s_nxt
    else:
        raw_edges = [0.0]
        if gap < 0.25 and gap > 0.0:
            cur = min(math.pi, max(1e-12, 0.25 * gap))
            while cur < 0.25:
                raw_edges.append(cur)
                cur *= 2.0
        raw_edges.append(math.pi)
        edges = _subdivide_oscillatory_edges(raw_edges, float(max(1, max_r)), gl_order)
        xi, wi = np.polynomial.legendre.leggauss(gl_order)
        a = np.asarray(edges[:-1], dtype=np.float64)[:, None]
        b = np.asarray(edges[1:], dtype=np.float64)[:, None]
        kxs = (0.5 * (b - a) * xi[None, :] + 0.5 * (b + a)).ravel()
        wks = (0.5 * (b - a) * wi[None, :]).ravel()
        sx = np.sin(kxs)
        ck = np.cos(kxs)
        mw = m_perp + r_w * (1.0 - ck)
        en = np.sqrt(sx * sx + p_perp * p_perp + mw * mw)
        inv_pi = 1.0 / math.pi
        wz = inv_pi * wks * (mw / en)
        wy = inv_pi * wks * (p_perp / en)
        ws = inv_pi * wks * (sx / en)
        cz = np.zeros(max_r + 1, dtype=np.float64)
        cy = np.zeros(max_r + 1, dtype=np.float64)
        sx_r = np.zeros(max_r + 1, dtype=np.float64)
        c_prev, c_cur = np.ones_like(ck), ck
        s_prev, s_cur = np.zeros_like(sx), sx
        two_ck = 2.0 * ck
        cz[0] = float(np.sum(wz))
        cy[0] = float(np.sum(wy))
        if max_r >= 1:
            cz[1] = float(np.dot(wz, c_cur))
            cy[1] = float(np.dot(wy, c_cur))
            sx_r[1] = float(np.dot(ws, s_cur))
            for r in range(2, max_r + 1):
                c_nxt = two_ck * c_cur - c_prev
                s_nxt = two_ck * s_cur - s_prev
                cz[r] = float(np.dot(wz, c_nxt))
                cy[r] = float(np.dot(wy, c_nxt))
                sx_r[r] = float(np.dot(ws, s_nxt))
                c_prev, c_cur = c_cur, c_nxt
                s_prev, s_cur = s_cur, s_nxt

    n_mod = 2 * max_r + 1
    r_idx = np.arange(max_r + 1)
    if complex_basis:
        tab = np.zeros((n_mod, 2, 2), dtype=np.complex128)
        tab[r_idx, 0, 0] = -0.5 * cz
        tab[r_idx, 1, 1] = +0.5 * cz
        tab[0, 0, 0] += 0.5
        tab[0, 1, 1] += 0.5
        tab[r_idx, 0, 1] = -0.5 * (1j * sx_r - 1j * cy)
        tab[r_idx, 1, 0] = -0.5 * (1j * sx_r + 1j * cy)
        if max_r > 0:
            tab[n_mod - r_idx[1:]] = tab[r_idx[1:]].conj().transpose(0, 2, 1)
    else:
        tab = np.zeros((n_mod, 2, 2), dtype=np.float64)
        tab[r_idx, 0, 0] = -0.5 * cz
        tab[r_idx, 1, 1] = +0.5 * cz
        tab[0, 0, 0] += 0.5
        tab[0, 1, 1] += 0.5
        tab[r_idx, 0, 1] = -0.5 * (cy + sx_r)
        tab[r_idx, 1, 0] = -0.5 * (cy - sx_r)
        if max_r > 0:
            tab[n_mod - r_idx[1:]] = tab[r_idx[1:]].transpose(0, 2, 1)
    return tab, n_mod


def _wilson_1d_decay_rate(p_perp: float, m_perp: float, *, r_w: float = 1.0) -> float:
    """Exact 1D decay exponent mu(p_perp, m_perp) for Wilson-Dirac (r_w=1) or lower bound."""
    if abs(r_w - 1.0) < 1e-14:
        val = (1.0 + (1.0 + m_perp) ** 2 + p_perp * p_perp) / (2.0 * (1.0 + m_perp))
        return math.acosh(max(1.0, val))
    # Safe conservative lower bound for r_w != 1
    return math.asinh(math.hypot(p_perp, m_perp))


def dirac_mi_slabs_3d(
    width: int,
    separation: int,
    *,
    mass_lat: float = 0.0,
    r_w: float = 1.0,
    n_quad: int = 20,
    gl_order_1d: int = 24,
    dead_mode_exp_cutoff: float = 40.0,
    complex_basis: bool = False,
    guard_config: r8.PrecisionGuardConfig = r8.PrecisionGuardConfig(),
    fail_closed: bool = False,
) -> dict[str, Any]:
    """3D Lattice Dirac fermion slab MI per transverse area (n_F = 4 real Majorana d.o.f.).

    Assembles every 1D signed kernel via `r8.assemble_full_matrix_from_signed_kernel`.
    - For Wilson fermions (`r_w = 1.0`): 1 Dirac species (4 real d.o.f.); no doubler division.
    - For naive fermions (`r_w = 0.0`): 2^3 = 8 Dirac species (32 real d.o.f.); divides by 8
      to return per-Dirac-species (n_F = 4) mutual information!
    """
    import numpy as np

    k_max = 0.5 * math.pi if r_w == 0.0 else math.pi
    n1 = max(10, (2 * n_quad) // 3)
    n2 = max(6, n_quad - n1)
    if mass_lat > 0.0:
        k_saddle = math.sqrt(max(1e-6, 16.0 * mass_lat / float(max(1, separation))))
        k_split = min(0.5 * k_max, max(k_saddle, 10.0 / float(max(1, separation))))
    else:
        k_split = min(0.5 * k_max, 10.0 / float(max(1, separation)))

    xi1, wi1 = np.polynomial.legendre.leggauss(n1)
    u1 = 0.5 * (xi1 + 1.0)
    wu1 = 0.5 * wi1
    k1 = k_split * (u1 ** 2)
    w1 = (k_split / k_max) * (2.0 * u1 * wu1)

    xi2, wi2 = np.polynomial.legendre.leggauss(n2)
    k2 = 0.5 * (k_max - k_split) * xi2 + 0.5 * (k_max + k_split)
    w2 = (0.5 * (k_max - k_split) / k_max) * wi2

    k_nodes = np.concatenate([k1, k2])
    k_weights = np.concatenate([w1, w2])
    sites_a = [(x,) for x in range(width)]
    sites_ab = [(x,) for x in range(width)] + [(x,) for x in range(width + separation, 2 * width + separation)]
    max_r = 2 * width + separation - 1

    species_factor = 1.0 / 8.0 if r_w == 0.0 else 1.0  # naive has 2^3=8 doublers; Wilson has 1 Dirac (n_F=4)
    total_i_raw = 0.0
    total_est_abs_err = 0.0
    hard_reasons: list[str] = []
    active_modes = 0
    skipped_dead_modes = 0

    for i, j in itertools.combinations_with_replacement(range(len(k_nodes)), 2):
        ky, kz = float(k_nodes[i]), float(k_nodes[j])
        p_perp = math.hypot(math.sin(ky), math.sin(kz))
        m_perp = mass_lat + r_w * ((1.0 - math.cos(ky)) + (1.0 - math.cos(kz)))
        mu_lat = _wilson_1d_decay_rate(p_perp, m_perp, r_w=r_w)
        if 2.0 * mu_lat * separation > dead_mode_exp_cutoff:
            skipped_dead_modes += 1
            continue
        active_modes += 1
        tab, n_mod = dirac_1d_signed_kernel_2x2(
            max_r, p_perp, m_perp, r_w=r_w, gl_order=gl_order_1d, complex_basis=complex_basis
        )
        ma = r8.assemble_full_matrix_from_signed_kernel(tab, sites_a, periodic_shape=(n_mod,))
        mab = r8.assemble_full_matrix_from_signed_kernel(tab, sites_ab, periodic_shape=(n_mod,))
        sa, da = r8.fermion_entropy_from_corr(ma, guard_config=guard_config, fail_closed=False)
        sab, dab = r8.fermion_entropy_from_corr(mab, guard_config=guard_config, fail_closed=False)
        for tag, d in (("A", da), ("AB", dab)):
            for r in d.reasons:
                if "estimated_rel_err_exceeds_limit" not in r:
                    if f"{tag}:{r}" not in hard_reasons:
                        hard_reasons.append(f"{tag}:{r}")
        # Factor 2.0 for 4-component Dirac = 2 x (2x2) blocks -> n_F = 4 real Majorana d.o.f.
        mi_mode = 2.0 * species_factor * (2.0 * sa - sab)
        err_mode = 2.0 * species_factor * (
            2.0 * da.estimated_abs_err
            + dab.estimated_abs_err
            + 4.0 * r8.DEFAULT_FP64_EPS * (2.0 * abs(sa) + abs(sab))
        )
        mult = 1 if i == j else 2
        wt = mult * float(k_weights[i]) * float(k_weights[j])
        total_i_raw += wt * mi_mode
        total_est_abs_err += wt * err_mode

    mi_diag = r8._check_mi_subtraction_guard(
        mi_raw=total_i_raw,
        est_abs_err=total_est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=fail_closed,
    )
    return {
        "width": width,
        "separation": separation,
        "mass_lat": mass_lat,
        "r_w": r_w,
        "n_F_real_dof": DIRAC_3D_REAL_DOF,
        "n_quad_per_axis": len(k_nodes),
        "active_modes": active_modes,
        "skipped_dead_modes": skipped_dead_modes,
        "mutual_info_raw": total_i_raw,
        "mi_diagnostic": mi_diag,
    }


def lifshitz_mi_slabs_3d(
    axis: str,
    width: int,
    separation: int,
    *,
    spacing: float = 1.0,
    ell0: float = 1.0,
    mass_lat: float = 0.0,
    n_quad: int = 20,
    gl_order_1d: int = 24,
    guard_config: r8.PrecisionGuardConfig = r8.PrecisionGuardConfig(),
) -> dict[str, Any]:
    """3D Anisotropic Lifshitz scalar slab MI: omega^2_lat = kx_hat^2 + (ell0/a)^2 (ky_hat^2 + kz_hat^2)^2.

    - `axis == "x"` (slabs separated along x, facing (y, z) planes):
      effective 1D nearest-neighbor chain with M_eff = sqrt(m^2 + kappa^2 (ky_hat^2 + kz_hat^2)^2),
      scaling as eta_x(d) ~ C_x / (ell0 * d^1) (alpha_x = 1)!
    - `axis == "y"` (slabs separated along y, facing (x, z) planes):
      effective 1D 2-step chain with omega^2(ky) = m^2 + kx_hat^2 + kappa^2 (ky_hat^2 + kz_hat^2)^2
      using `couplings_1d = {1: kappa^2 * (4 + 2 kz_hat^2), 2: -kappa^2}`,
      scaling as eta_y(d) ~ C_y * ell0 / d^3 (alpha_y = 3)!
    """
    import numpy as np

    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    kappa = ell0 / spacing
    kappa2 = kappa * kappa

    def make_panel(n_pts: int, k_sp: float) -> tuple[Any, Any]:
        n1 = max(6, n_pts // 2)
        n2 = max(4, n_pts - n1)
        xi1, wi1 = np.polynomial.legendre.leggauss(n1)
        u1 = 0.5 * (xi1 + 1.0)
        wu1 = 0.5 * wi1
        k1 = k_sp * (u1 ** 2)
        w1 = (k_sp / math.pi) * (2.0 * u1 * wu1)
        xi2, wi2 = np.polynomial.legendre.leggauss(n2)
        k2 = 0.5 * (math.pi - k_sp) * xi2 + 0.5 * (math.pi + k_sp)
        w2 = (0.5 * (math.pi - k_sp) / math.pi) * wi2
        return np.concatenate([k1, k2]), np.concatenate([w1, w2])

    total_i_raw = 0.0
    total_est_abs_err = 0.0
    hard_reasons: list[str] = []
    active_modes = 0

    if axis == "x":
        # k_perp ~ 1 / sqrt(kappa * g)
        k_sp = min(0.5 * math.pi, 4.0 / math.sqrt(max(1e-6, kappa * separation)))
        kn, kw = make_panel(n_quad, k_sp)
        s2 = 4.0 * (np.sin(0.5 * kn) ** 2)
        for i, j in itertools.combinations_with_replacement(range(len(kn)), 2):
            kperp2 = float(s2[i]) + float(s2[j])
            m_eff = math.sqrt(mass_lat * mass_lat + kappa2 * kperp2 * kperp2)
            if m_eff <= 0.0:
                continue
            mu_lat = 2.0 * math.asinh(0.5 * m_eff)
            if 2.0 * mu_lat * separation > 40.0:
                continue
            active_modes += 1
            res = boson_mi_1d_parity(
                width, separation, m_eff, gl_order=gl_order_1d, guard_config=guard_config, fail_closed=False
            )
            d1 = res["mi_diagnostic"]
            mult = 1 if i == j else 2
            wt = mult * float(kw[i]) * float(kw[j])
            total_i_raw += wt * res["mutual_info_raw"]
            total_est_abs_err += wt * d1["estimated_abs_err"]
    else:
        # Along y: kx ~ kappa / g^2, kz ~ 1 / g
        kx_sp = min(0.5 * math.pi, max(1e-4, 6.0 * kappa / float(separation * separation)))
        kz_sp = min(0.5 * math.pi, 4.0 / float(max(1, separation)))
        kx_n, kx_w = make_panel(n_quad, kx_sp)
        kz_n, kz_w = make_panel(n_quad, kz_sp)
        s2x = 4.0 * (np.sin(0.5 * kx_n) ** 2)
        s2z = 4.0 * (np.sin(0.5 * kz_n) ** 2)
        for i in range(len(kx_n)):
            for j in range(len(kz_n)):
                sx_val = float(s2x[i])
                sz_val = float(s2z[j])
                # Rescale omega^2 by 1/kappa^2 (ground-state entanglement is scale-invariant!)
                # so couplings stay O(1): w2_scaled = (m^2 + sx)/kappa^2 + sz^2 + (4 + 2 sz)*2(1-cos ky) - 2(1-cos 2ky)
                m2_scaled = (mass_lat * mass_lat + sx_val) / kappa2 + sz_val * sz_val
                if m2_scaled <= 0.0:
                    continue
                # Conservative skip: for ky^4 + 2 sz ky^2 + m2_scaled = 0, decay rate mu >= (m2_scaled)^0.25
                mu_lb = min(math.sqrt(sz_val) if sz_val > 0 else 1e9, m2_scaled ** 0.25)
                if 2.0 * (m2_scaled ** 0.25) * separation > 45.0 and mu_lb > 0:
                    continue
                active_modes += 1
                c1d = {1: 4.0 + 2.0 * sz_val, 2: -1.0}
                res = boson_mi_1d_parity(
                    width,
                    separation,
                    math.sqrt(m2_scaled),
                    gl_order=gl_order_1d,
                    couplings_1d=c1d,
                    guard_config=guard_config,
                    fail_closed=False,
                )
                d1 = res["mi_diagnostic"]
                wt = float(kx_w[i]) * float(kz_w[j])
                total_i_raw += wt * res["mutual_info_raw"]
                total_est_abs_err += wt * d1["estimated_abs_err"]

    mi_diag = r8._check_mi_subtraction_guard(
        mi_raw=total_i_raw,
        est_abs_err=total_est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=False,
    )
    return {
        "axis": axis,
        "width": width,
        "separation": separation,
        "spacing": spacing,
        "ell0": ell0,
        "active_modes": active_modes,
        "mutual_info_raw": total_i_raw,
        "mi_diagnostic": mi_diag,
    }


def fermi_surface_mi_slabs_3d(
    width: int,
    separation: int,
    *,
    mu: float = 0.0,
    n_quad: int = 20,
    guard_config: r8.PrecisionGuardConfig = r8.PrecisionGuardConfig(),
) -> dict[str, Any]:
    """Exact 3D tight-binding free-fermion slab MI per area (2D Fermi surface negative control).

    For each fixed transverse momentum (k_y, k_z), the 1D chain along x has effective
    chemical potential mu_eff = mu + 2 (cos k_y + cos k_z). Inside |mu_eff| < 2 it is a
    gapless 1D c=1 CFT with k_F = arccos(-mu_eff / 2) and exact C_1D(r) = sin(k_F r)/(pi r),
    whose mutual information grows as (1/3) ln((w+g)^2 / (g(2w+g))) -> +inf as w -> inf!
    """
    import numpy as np

    # Cusp-split panels in [0, pi] matching r8.fermion_slab_entropy_per_cell
    cusps: list[float] = [0.0, math.pi]
    for edge_val in (-4.0, -2.0, 0.0, 2.0, 4.0):
        arg = 0.5 * (edge_val - mu)
        if -1.0 + 1e-12 < arg < 1.0 - 1e-12:
            cusps.append(math.acos(arg))
    edges = sorted({round(c, 12) for c in cusps})
    pts_per = max(6, (n_quad + len(edges) - 2) // (len(edges) - 1))
    xi, wi = np.polynomial.legendre.leggauss(pts_per)
    k_list = [0.5 * (b - a) * xi + 0.5 * (b + a) for a, b in zip(edges[:-1], edges[1:])]
    w_list = [(0.5 * (b - a) / math.pi) * wi for a, b in zip(edges[:-1], edges[1:])]
    kn = np.concatenate(k_list)
    kw = np.concatenate(w_list)
    cn = 2.0 * np.cos(kn)

    max_r = 2 * width + separation - 1
    r_vec = np.arange(max_r + 1, dtype=np.float64)
    idx = np.arange(width, dtype=np.int64)
    d0 = np.abs(idx[:, None] - idx[None, :])
    d1 = max_r - idx[:, None] - idx[None, :]

    total_i = 0.0
    total_err = 0.0
    fs_area_frac = 0.0
    for i, j in itertools.combinations_with_replacement(range(len(kn)), 2):
        mu_eff = mu + float(cn[i]) + float(cn[j])
        if mu_eff <= -2.0 or mu_eff >= 2.0:
            continue
        mult = 1 if i == j else 2
        wt = mult * float(kw[i]) * float(kw[j])
        fs_area_frac += wt
        kf = math.acos(-0.5 * mu_eff)
        cv = np.empty(max_r + 1, dtype=np.float64)
        cv[0] = kf / math.pi
        cv[1:] = np.sin(kf * r_vec[1:]) / (math.pi * r_vec[1:])
        ca = cv[d0]
        cr = cv[d1]
        sa, da = r8.fermion_entropy_from_corr(ca, guard_config=guard_config, fail_closed=False)
        sp, dp = r8.fermion_entropy_from_corr(ca + cr, guard_config=guard_config, fail_closed=False)
        sm, dm = r8.fermion_entropy_from_corr(ca - cr, guard_config=guard_config, fail_closed=False)
        total_i += wt * (2.0 * sa - sp - sm)
        total_err += wt * (2.0 * da.estimated_abs_err + dp.estimated_abs_err + dm.estimated_abs_err)

    return {
        "width": width,
        "separation": separation,
        "mu": mu,
        "n_quad_per_axis": len(kn),
        "fermi_sea_transverse_fraction": fs_area_frac,
        "mutual_info_raw": total_i,
        "estimated_abs_err": total_err,
    }


# =============================================================================
# 4. FULL CAMPAIGN RUNNERS FOR ALL 5 FAMILIES + ADVERSARIAL CONTROLS
# =============================================================================


def run_massless_scalar_3d(*, n_quad: int = 32) -> dict[str, Any]:
    """Family 1: 3D Massless Free Scalar (m = 0) — Run 1 (1, 1/2, 1/3) & Run 2 (1/2, 1/3, 1/4) on [1, 12]."""
    t0 = time.perf_counter()
    all_spacings = [("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25)]
    d_grid = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # Exact Plan §6.1 12x common window >= 10x
    w_check_ds = [1.0, 4.0]

    all_series: dict[str, dict[str, Any]] = {}
    detailed_rows: dict[str, list[dict[str, Any]]] = {}

    for label, a in all_spacings:
        ds_out: list[float] = []
        etas_out: list[float] = []
        rows: list[dict[str, Any]] = []
        for d_phys in d_grid:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            res = boson_mi_slabs_3d_fast(w_lat, g, mass_lat=0.0, n_quad=n_quad, gl_order_1d=28)
            eta = res["mutual_info_raw"] / (a * a)
            ds_out.append(d_phys)
            etas_out.append(eta)
            rows.append(
                {
                    "d_phys": d_phys,
                    "g_lat": g,
                    "w_phys": w_phys,
                    "w_lat": w_lat,
                    "eta": eta,
                    "eta_d2": eta * (d_phys ** 2),
                    "fp64_guard_safe": res["mi_diagnostic"]["safe"],
                    "fp64_est_rel_err": res["mi_diagnostic"]["estimated_rel_err"],
                    "active_modes": res["active_modes"],
                }
            )
        w_checks: list[dict[str, Any]] = []
        for d_chk in w_check_ds:
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            r_w1 = boson_mi_slabs_3d_fast(w_lat, g, mass_lat=0.0, n_quad=n_quad, gl_order_1d=28)
            r_w2 = boson_mi_slabs_3d_fast(2 * w_lat, g, mass_lat=0.0, n_quad=n_quad, gl_order_1d=28)
            ew = r_w1["mutual_info_raw"] / (a * a)
            e2w = r_w2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )
        all_series[label] = {
            "spacing": a,
            "distances": ds_out,
            "eta": etas_out,
            "w_doubling_checks": w_checks,
        }
        detailed_rows[label] = rows

    run1_ts = datetime.now(timezone.utc).isoformat()
    run1_series = {k: all_series[k] for k in ("a_1", "a_half", "a_third")}
    run1_a4 = r8.evaluate_a4_share_fades(run1_series, decay_law="power_law")

    run2_ts = datetime.now(timezone.utc).isoformat()
    run2_series = {k: all_series[k] for k in ("a_half", "a_third", "a_quarter")}
    run2_a4 = r8.evaluate_a4_share_fades(run2_series, decay_law="power_law")

    # Thick-slab continuum limit w/g in {4, 8, 12} at g = 6 vs Casini-Huerta kappa_B = 5.54e-3
    thick_extrap: list[dict[str, Any]] = []
    for mult in (4, 8, 12):
        r_th = boson_mi_slabs_3d_fast(mult * 6, 6, mass_lat=0.0, n_quad=n_quad, gl_order_1d=32)
        ig2 = r_th["mutual_info_raw"] * 36.0
        thick_extrap.append(
            {
                "g_lat": 6,
                "w_over_g": mult,
                "eta_d2": ig2,
                "rel_diff_vs_casini_huerta": (ig2 - CASINI_HUERTA_KAPPA_B_D3) / CASINI_HUERTA_KAPPA_B_D3,
            }
        )
    # 1/(w/g)^2 Richardson extrapolation from w/g = 8 and w/g = 12 to w/g -> inf
    k8, k12 = thick_extrap[1]["eta_d2"], thick_extrap[2]["eta_d2"]
    kappa_b_extrap = (k12 * 144.0 - k8 * 64.0) / (144.0 - 64.0)

    # Single-site UV artifact diagnostic at d_phys = 1.0: a=1 (g=1) vs a=1/3 (g=3) vs a=1/4 (g=4)
    e_g1 = all_series["a_1"]["eta"][0]
    e_g2 = all_series["a_half"]["eta"][0]
    e_g3 = all_series["a_third"]["eta"][0]
    e_g4 = all_series["a_quarter"]["eta"][0]
    uv_g1_diag = {
        "d_phys": 1.0,
        "eta_a1_g1": e_g1,
        "eta_a_half_g2": e_g2,
        "eta_a_third_g3": e_g3,
        "eta_a_quarter_g4": e_g4,
        "run1_pointwise_uv_spread_1_half_third": (e_g1 - e_g3) / e_g1,
        "run2_pointwise_uv_spread_half_third_quarter": (e_g2 - e_g4) / e_g2,
        "note": RUN2_REFINEMENT_REASON,
    }

    # n_quad convergence check at largest separation (d_phys=12, a=1/4 -> g=48, w=192)
    rq_lo = boson_mi_slabs_3d_fast(192, 48, mass_lat=0.0, n_quad=max(16, n_quad - 8))
    rq_hi = boson_mi_slabs_3d_fast(192, 48, mass_lat=0.0, n_quad=n_quad + 12)
    quad_conv = {
        "d_phys": 12.0,
        "spacing": 0.25,
        "n_quad_lo": rq_lo["n_quad_per_axis"],
        "n_quad_hi": rq_hi["n_quad_per_axis"],
        "eta_lo": rq_lo["mutual_info_raw"] * 16.0,
        "eta_hi": rq_hi["mutual_info_raw"] * 16.0,
        "rel_diff": abs(rq_hi["mutual_info_raw"] - rq_lo["mutual_info_raw"])
        / max(abs(rq_hi["mutual_info_raw"]), 1e-30),
    }

    # 50-digit mpmath verification on representative 1D k_perp tail slices
    mp_checks: list[dict[str, Any]] = []
    for w_m, g_m, m_eff in ((24, 6, 0.1), (24, 6, 0.5), (32, 8, 0.25)):
        fp_r = boson_mi_1d_parity(w_m, g_m, m_eff, gl_order=32, fail_closed=False)
        mp_v = boson_mi_1d_mpmath(w_m, g_m, f"{m_eff:.17g}", dps=50)
        rel_d = abs(fp_r["mutual_info_raw"] - mp_v) / max(abs(mp_v), 1e-300)
        mp_checks.append(
            {
                "w": w_m,
                "g": g_m,
                "M_eff": m_eff,
                "I_fp64": fp_r["mutual_info_raw"],
                "I_mp50": mp_v,
                "true_rel_err": rel_d,
                "fp64_guard_est_rel_err": fp_r["mi_diagnostic"]["estimated_rel_err"],
            }
        )

    # Compact facing 2x2x2 cubes on infinite Z^3 (arXiv:0905.2562 §3.3.2 Eq. 269: I ~ d^-4)
    x_tab, p_tab = r8.boson_nd_infinite_correlators(3, 24, mass=0.0)
    cube_a = r8.box_sites((2, 2, 2))
    sa_c, _ = r8.boson_entropy_from_xp(
        r8.assemble_full_matrix_from_kernel(x_tab, cube_a),
        r8.assemble_full_matrix_from_kernel(p_tab, cube_a),
        fail_closed=False,
    )
    cube_ds = [6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    cube_is: list[float] = []
    cube_rows: list[dict[str, Any]] = []
    for dc in cube_ds:
        cube_b = [(x + int(dc), y, z) for (x, y, z) in cube_a]
        ab = cube_a + cube_b
        sab_c, _ = r8.boson_entropy_from_xp(
            r8.assemble_full_matrix_from_kernel(x_tab, ab),
            r8.assemble_full_matrix_from_kernel(p_tab, ab),
            fail_closed=False,
        )
        ic = 2.0 * sa_c - sab_c
        cube_is.append(ic)
        cube_rows.append({"d_center": dc, "I": ic, "I_d4": ic * (dc ** 4)})
    cube_fit = fit_power_law_series(cube_ds, cube_is)

    return {
        "model": "3D_massless_free_scalar",
        "mass_phys": 0.0,
        "casini_huerta_benchmark": {
            "reference": CASINI_HUERTA_REF,
            "kappa_B_d3_nats": CASINI_HUERTA_KAPPA_B_D3,
            "expected_alpha_slabs": 2.0,
            "expected_alpha_cubes": CASINI_HUERTA_CUBES_SCALAR_EXP,
            "w_to_inf_extrapolated_kappa_B": kappa_b_extrap,
            "rel_diff_w_to_inf_vs_benchmark": (kappa_b_extrap - CASINI_HUERTA_KAPPA_B_D3) / CASINI_HUERTA_KAPPA_B_D3,
        },
        "run1_preregistered": {
            "label": "Run 1 (pre-registered Plan §6.1 spacings)",
            "timestamp_utc": run1_ts,
            "spacings": [1.0, 0.5, 1.0 / 3.0],
            "spacing_series": run1_series,
            "a4_evaluation": run1_a4,
        },
        "run2_refined": {
            "label": "Run 2 (refined spacings)",
            "date": RUN2_REFINEMENT_DATE,
            "timestamp_utc": run2_ts,
            "refinement_reason": RUN2_REFINEMENT_REASON,
            "spacings": [0.5, 1.0 / 3.0, 0.25],
            "spacing_series": run2_series,
            "a4_evaluation": run2_a4,
        },
        "spacing_series": run2_series,
        "detailed_rows": detailed_rows,
        "a4_evaluation": run2_a4,
        "thick_slab_extrapolation": thick_extrap,
        "uv_g1_diagnostic": uv_g1_diag,
        "n_quad_convergence": quad_conv,
        "mpmath_50_verification": mp_checks,
        "compact_facing_cubes": {
            "geometry": "2x2x2 cubes on infinite Z^3 (Schwinger-Bessel)",
            "rows": cube_rows,
            "power_law_fit": cube_fit,
            "expected_exponent": CASINI_HUERTA_CUBES_SCALAR_EXP,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_massive_scalar_3d(*, m_phys: float = 0.5, n_quad: int = 24) -> dict[str, Any]:
    """Family 2: 3D Massive Free Scalar (m_phys = 0.5) — Run 1 (1, 1/2, 1/3) & Run 2 (1/2, 1/3, 1/4) + mpmath."""
    t0 = time.perf_counter()
    all_spacings = [("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25)]
    d_grid = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # exact Plan §6.1 12x window
    w_check_ds = [1.0, 4.0]

    all_series: dict[str, dict[str, Any]] = {}
    detailed_rows: dict[str, list[dict[str, Any]]] = {}
    yukawa_fits: dict[str, dict[str, Any]] = {}
    mpmath_escalations: list[dict[str, Any]] = []
    precision_cliff_cutoffs: dict[str, float | None] = {}

    for label, a in all_spacings:
        m_lat = m_phys * a
        ds_out: list[float] = []
        etas_out: list[float] = []
        rows: list[dict[str, Any]] = []
        cliff_cutoff: float | None = None

        for d_phys in d_grid:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            fp_res = boson_mi_slabs_3d_fast(w_lat, g, mass_lat=m_lat, n_quad=n_quad, gl_order_1d=24)
            fp_eta = fp_res["mutual_info_raw"] / (a * a)
            fp_safe = bool(fp_res["mi_diagnostic"]["safe"])
            fp_est_rel = float(fp_res["mi_diagnostic"]["estimated_rel_err"])

            if not fp_safe and cliff_cutoff is None:
                cliff_cutoff = d_phys

            # Escalate to 50-digit mpmath whenever FP64 flips non-positive, guard reports
            # est_rel_err > 1e-3, OR on the deepest tail d = 12 (plus d = 10 at a >= 0.5)!
            escalated = (
                (fp_eta <= 0.0)
                or ((not fp_safe) and (fp_est_rel > 1e-3 or d_phys >= 12.0 or (label in ("a_1", "a_half") and d_phys >= 10.0)))
            )
            if escalated:
                mp_res = boson_mi_3d_massive_mpmath(
                    w_lat, g, m_lat, dps=50, n_cheb=7, n_grid_2d=36, cap_width_xi_mult=6.5
                )
                eta_used = mp_res["mutual_info_per_area"] / (a * a)
                fp_vs_mp = abs(fp_eta - eta_used) / max(abs(eta_used), 1e-300)
                mpmath_escalations.append(
                    {
                        "spacing_label": label,
                        "spacing": a,
                        "d_phys": d_phys,
                        "eta_fp64": fp_eta,
                        "eta_mp50": eta_used,
                        "fp64_vs_mp50_rel_diff": fp_vs_mp,
                        "fp64_guard_est_rel_err": fp_est_rel,
                        "w_mp_used": mp_res["w_mp_used"],
                        "cheb_tail_log_err": mp_res["cheb_tail_log_err"],
                        "elapsed_s": mp_res["elapsed_s"],
                    }
                )
            else:
                eta_used = fp_eta

            ds_out.append(d_phys)
            etas_out.append(eta_used)
            rows.append(
                {
                    "d_phys": d_phys,
                    "g_lat": g,
                    "w_phys": w_phys,
                    "w_lat": w_lat,
                    "eta": eta_used,
                    "eta_fp64_raw": fp_eta,
                    "eta_d1p5_exp2md": eta_used * (d_phys ** 1.5) * math.exp(2.0 * m_phys * d_phys),
                    "fp64_guard_safe": fp_safe,
                    "fp64_est_rel_err": fp_est_rel,
                    "mpmath_escalated": escalated,
                    "source": "mpmath_50" if escalated else "fp64",
                }
            )

        precision_cliff_cutoffs[label] = cliff_cutoff
        w_checks: list[dict[str, Any]] = []
        for d_chk in w_check_ds:
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            r_w1 = boson_mi_slabs_3d_fast(w_lat, g, mass_lat=m_lat, n_quad=n_quad, gl_order_1d=24)
            r_w2 = boson_mi_slabs_3d_fast(2 * w_lat, g, mass_lat=m_lat, n_quad=n_quad, gl_order_1d=24)
            ew = r_w1["mutual_info_raw"] / (a * a)
            e2w = r_w2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )

        all_series[label] = {
            "spacing": a,
            "distances": ds_out,
            "eta": etas_out,
            "w_doubling_checks": w_checks,
        }
        detailed_rows[label] = rows
        yukawa_fits[label] = fit_exponential_and_yukawa(ds_out, etas_out)

    run1_ts = datetime.now(timezone.utc).isoformat()
    run1_series = {k: all_series[k] for k in ("a_1", "a_half", "a_third")}
    run1_a4 = r8.evaluate_a4_share_fades(run1_series, decay_law="exponential")

    run2_ts = datetime.now(timezone.utc).isoformat()
    run2_series = {k: all_series[k] for k in ("a_half", "a_third", "a_quarter")}
    run2_a4 = r8.evaluate_a4_share_fades(run2_series, decay_law="exponential")

    # n_quad convergence check at d_phys = 8.0, a = 0.5 (g = 16, w = 64)
    rq_lo = boson_mi_slabs_3d_fast(64, 16, mass_lat=m_phys * 0.5, n_quad=max(16, n_quad - 6))
    rq_hi = boson_mi_slabs_3d_fast(64, 16, mass_lat=m_phys * 0.5, n_quad=n_quad + 10)
    quad_conv = {
        "d_phys": 8.0,
        "spacing": 0.5,
        "n_quad_lo": rq_lo["n_quad_per_axis"],
        "n_quad_hi": rq_hi["n_quad_per_axis"],
        "eta_lo": rq_lo["mutual_info_raw"] / 0.25,
        "eta_hi": rq_hi["mutual_info_raw"] / 0.25,
        "rel_diff": abs(rq_hi["mutual_info_raw"] - rq_lo["mutual_info_raw"])
        / max(abs(rq_hi["mutual_info_raw"]), 1e-30),
    }

    # Deep-tail FP64 catastrophic-cancellation demonstration at a = 1.0, d = 16, 20, 24 (m_phys = 0.5)
    deep_tail_cliff_demo: list[dict[str, Any]] = []
    for d_deep in (16.0, 20.0, 24.0):
        g_d = int(round(d_deep))
        w_d = int(round(thick_slab_width_phys(d_deep)))
        r_fp_d = boson_mi_slabs_3d_fast(w_d, g_d, mass_lat=m_phys, n_quad=n_quad, gl_order_1d=24)
        r_mp_d = boson_mi_3d_massive_mpmath(
            w_d, g_d, m_phys, dps=50, n_cheb=7, n_grid_2d=36, cap_width_xi_mult=7.0
        )
        fp_v = r_fp_d["mutual_info_raw"]
        mp_v = r_mp_d["mutual_info_per_area"]
        deep_tail_cliff_demo.append(
            {
                "spacing": 1.0,
                "d_phys": d_deep,
                "eta_fp64_raw": fp_v,
                "eta_mp50": mp_v,
                "fp64_flipped_negative": fp_v < 0.0,
                "fp64_guard_safe": r_fp_d["mi_diagnostic"]["safe"],
                "fp64_est_rel_err": r_fp_d["mi_diagnostic"]["estimated_rel_err"],
                "true_rel_err_fp64_vs_mp50": abs(fp_v - mp_v) / max(abs(mp_v), 1e-300),
                "mp50_d1p5_exp2md": mp_v * (d_deep ** 1.5) * math.exp(2.0 * m_phys * d_deep),
                "w_mp_used": r_mp_d["w_mp_used"],
            }
        )

    return {
        "model": "3D_massive_free_scalar",
        "mass_phys": m_phys,
        "expected_asymptotic_rate_2m": 2.0 * m_phys,
        "expected_yukawa_power_p": 1.5,
        "lattice_pole_mass_shift": {
            "a_1_pole_mass": scalar_pole_mass_from_bare(m_phys * 1.0, 1.0),
            "a_half_pole_mass": scalar_pole_mass_from_bare(m_phys * 0.5, 0.5),
            "a_third_pole_mass": scalar_pole_mass_from_bare(m_phys / 3.0, 1.0 / 3.0),
            "a_quarter_pole_mass": scalar_pole_mass_from_bare(m_phys * 0.25, 0.25),
        },
        "run1_preregistered": {
            "label": "Run 1 (pre-registered Plan §6.1 spacings)",
            "timestamp_utc": run1_ts,
            "spacings": [1.0, 0.5, 1.0 / 3.0],
            "spacing_series": run1_series,
            "a4_evaluation": run1_a4,
        },
        "run2_refined": {
            "label": "Run 2 (refined spacings)",
            "date": RUN2_REFINEMENT_DATE,
            "timestamp_utc": run2_ts,
            "refinement_reason": RUN2_REFINEMENT_REASON,
            "spacings": [0.5, 1.0 / 3.0, 0.25],
            "spacing_series": run2_series,
            "a4_evaluation": run2_a4,
        },
        "precision_cliff_cutoffs_d_phys": precision_cliff_cutoffs,
        "mpmath_50_escalations": mpmath_escalations,
        "deep_tail_fp64_cliff_demo": deep_tail_cliff_demo,
        "spacing_series": run2_series,
        "detailed_rows": detailed_rows,
        "exponential_and_yukawa_fits": yukawa_fits,
        "a4_evaluation": run2_a4,
        "n_quad_convergence": quad_conv,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _compute_massive_dirac_spacing_curve(
    a: float,
    m_phys: float,
    d_grid: Sequence[float],
    w_check_ds: Sequence[float],
    *,
    n_quad: int = 18,
    gl_order_1d: int = 24,
    pole_matched: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], float | None]:
    """Compute one lattice spacing curve for 3D massive Wilson-Dirac (r_W=1, n_F=4)."""
    m_bare = wilson_bare_mass_for_pole_mass(m_phys, a, r_w=1.0) if pole_matched else (m_phys * a)
    ds_out: list[float] = []
    etas_out: list[float] = []
    rows: list[dict[str, Any]] = []
    cliff_c: float | None = None
    for d_phys in d_grid:
        g = int(round(d_phys / a))
        w_phys = thick_slab_width_phys(d_phys, min_w=4.0, factor=4.0)
        w_lat = int(round(w_phys / a))
        res = dirac_mi_slabs_3d(w_lat, g, mass_lat=m_bare, r_w=1.0, n_quad=n_quad, gl_order_1d=gl_order_1d)
        eta = res["mutual_info_raw"] / (a * a)
        if not res["mi_diagnostic"]["safe"] and cliff_c is None:
            cliff_c = d_phys
        ds_out.append(float(d_phys))
        etas_out.append(eta)
        rows.append(
            {
                "d_phys": float(d_phys),
                "g_lat": g,
                "w_phys": w_phys,
                "w_lat": w_lat,
                "m_bare_lat": m_bare,
                "pole_matched": pole_matched,
                "eta": eta,
                "eta_d1p5_exp2md": eta * (d_phys ** 1.5) * math.exp(2.0 * m_phys * d_phys),
                "fp64_guard_safe": res["mi_diagnostic"]["safe"],
                "fp64_est_rel_err": res["mi_diagnostic"]["estimated_rel_err"],
                "active_modes": res["active_modes"],
            }
        )
    w_checks: list[dict[str, Any]] = []
    for d_chk in w_check_ds:
        g = int(round(d_chk / a))
        w_phys = thick_slab_width_phys(d_chk, min_w=4.0, factor=4.0)
        w_lat = int(round(w_phys / a))
        r1 = dirac_mi_slabs_3d(w_lat, g, mass_lat=m_bare, r_w=1.0, n_quad=n_quad, gl_order_1d=gl_order_1d)
        r2 = dirac_mi_slabs_3d(2 * w_lat, g, mass_lat=m_bare, r_w=1.0, n_quad=n_quad, gl_order_1d=gl_order_1d)
        ew = r1["mutual_info_raw"] / (a * a)
        e2w = r2["mutual_info_raw"] / (a * a)
        w_checks.append(
            {
                "d_phys": float(d_chk),
                "w_phys": w_phys,
                "eta_w": ew,
                "eta_2w": e2w,
                "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
            }
        )
    entry = {
        "spacing": a,
        "distances": ds_out,
        "eta": etas_out,
        "w_doubling_checks": w_checks,
    }
    return entry, rows, cliff_c


def _run_dirac_fresh_heldout_grid(*, m_phys: float = 0.5, n_quad: int = 16) -> dict[str, Any]:
    """Fresh held-out distance-grid confirmation for Wilson-Dirac at a = 1/3, 1/4, 1/5.

    Uses the odd-integer 11x window d in [1, 3, 5, 7, 9, 11] (preserving the hardest UV
    boundary d_min = 1.0 -> g_min = 3, 4, 5 while replacing 4/6 interior/tail points
    with brand-new odd separations [5, 7, 9, 11] absent from [1, 2, 3, 4, 6, 8, 10, 12]).
    Explicitly labeled as a post-hoc held-out confirmation on the refined a = 1/3, 1/4, 1/5 spacings.
    """
    spacings = [("a_third", 1.0 / 3.0), ("a_quarter", 0.25), ("a_fifth", 0.2)]
    d_fresh = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]

    ml_series: dict[str, dict[str, Any]] = {}
    for label, a in spacings:
        ds_out, etas_out = [], []
        for d_phys in d_fresh:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=5.0, factor=5.0)
            w_lat = int(round(w_phys / a))
            res = dirac_mi_slabs_3d(w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            ds_out.append(d_phys)
            etas_out.append(res["mutual_info_raw"] / (a * a))
        w_checks = []
        for d_chk in (1.0, 5.0):
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=5.0, factor=5.0)
            w_lat = int(round(w_phys / a))
            r1 = dirac_mi_slabs_3d(w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            r2 = dirac_mi_slabs_3d(2 * w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            ew, e2w = r1["mutual_info_raw"] / (a * a), r2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )
        ml_series[label] = {"spacing": a, "distances": ds_out, "eta": etas_out, "w_doubling_checks": w_checks}
    ml_a4 = r8.evaluate_a4_share_fades(ml_series, decay_law="power_law")

    ms_series: dict[str, dict[str, Any]] = {}
    for label, a in spacings:
        entry, _, _ = _compute_massive_dirac_spacing_curve(
            a, m_phys, d_fresh, (1.0, 5.0), n_quad=n_quad, gl_order_1d=24, pole_matched=True
        )
        ms_series[label] = entry
    ms_a4 = r8.evaluate_a4_share_fades(ms_series, decay_law="exponential")

    return {
        "massless_fresh_grid": {
            "label": "Fresh held-out odd-integer grid confirmation (post-hoc exploratory a = 1/3, 1/4, 1/5)",
            "post_hoc_exploratory_not_preregistered": True,
            "spacings": [1.0 / 3.0, 0.25, 0.2],
            "distances": d_fresh,
            "new_distances_not_in_1_12": [5.0, 7.0, 9.0, 11.0],
            "spacing_series": ml_series,
            "a4_evaluation": ml_a4,
        },
        "massive_fresh_grid": {
            "label": "Fresh held-out odd-integer grid confirmation (post-hoc exploratory a = 1/3, 1/4, 1/5, pole-matched)",
            "post_hoc_exploratory_not_preregistered": True,
            "spacings": [1.0 / 3.0, 0.25, 0.2],
            "distances": d_fresh,
            "new_distances_not_in_1_12": [5.0, 7.0, 9.0, 11.0],
            "spacing_series": ms_series,
            "a4_evaluation": ms_a4,
        },
    }


def _build_three_tier_summary(
    res_ml_scalar: Mapping[str, Any],
    res_ms_scalar: Mapping[str, Any],
    res_ml_dirac: Mapping[str, Any],
    res_ms_dirac: Mapping[str, Any],
    res_lif: Mapping[str, Any],
    res_fs: Mapping[str, Any],
) -> dict[str, Any]:
    """Build exact 3-tier epistemic comparison (Run 1 vs Amended Run 2a vs Post-Hoc Run 2b)."""
    std_four_keys = (
        "3D_massless_free_scalar",
        "3D_massive_free_scalar_m0p5",
        "3D_massless_wilson_dirac_nF4",
        "3D_massive_wilson_dirac_m0p5_nF4_pole_matched",
    )
    t1_verdicts = {
        "3D_massless_free_scalar": {
            "verdict": res_ml_scalar["run1_preregistered"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ml_scalar["run1_preregistered"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_free_scalar_m0p5": {
            "verdict": res_ms_scalar["run1_preregistered"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_scalar["run1_preregistered"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massless_wilson_dirac_nF4": {
            "verdict": res_ml_dirac["run1_preregistered"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ml_dirac["run1_preregistered"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_wilson_dirac_m0p5_nF4_pole_matched": {
            "verdict": res_ms_dirac["run1_preregistered"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_dirac["run1_preregistered"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_wilson_dirac_m0p5_nF4_unrenormalized": {
            "verdict": res_ms_dirac["run1_preregistered_unrenormalized"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_dirac["run1_preregistered_unrenormalized"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
    }
    t1 = {
        "label": "Tier 1 — Pre-registered Plan §6.1 Run 1 (a = 1, 1/2, 1/3; d in [1, 12])",
        "spacings": [1.0, 0.5, 1.0 / 3.0],
        "window_phys": [1.0, 12.0],
        "standard_fading_fields_passed": sum(1 for k in std_four_keys if t1_verdicts[k]["verdict"] == "fades"),
        "standard_fading_fields_total": len(std_four_keys),
        "verdicts": t1_verdicts,
    }
    t2_verdicts = {
        "3D_massless_free_scalar": {
            "verdict": res_ml_scalar["run2_refined"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ml_scalar["run2_refined"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_free_scalar_m0p5": {
            "verdict": res_ms_scalar["run2_refined"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_scalar["run2_refined"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massless_wilson_dirac_nF4": {
            "verdict": res_ml_dirac["run2a_amended"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ml_dirac["run2a_amended"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_wilson_dirac_m0p5_nF4_pole_matched": {
            "verdict": res_ms_dirac["run2a_amended"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_dirac["run2a_amended"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
        "3D_massive_wilson_dirac_m0p5_nF4_unrenormalized": {
            "verdict": res_ms_dirac["run2a_amended_unrenormalized"]["a4_evaluation"]["verdict"],
            "pointwise_spread": res_ms_dirac["run2a_amended_unrenormalized"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
        },
    }
    t2_passed = [k for k in std_four_keys if t2_verdicts[k]["verdict"] == "fades"]
    t2 = {
        "label": "Tier 2 — Amended Run 2a (a = 1/2, 1/3, 1/4; d in [1, 12])",
        "date": RUN2_REFINEMENT_DATE,
        "refinement_reason": RUN2_REFINEMENT_REASON,
        "spacings": [0.5, 1.0 / 3.0, 0.25],
        "window_phys": [1.0, 12.0],
        "standard_fading_fields_passed": len(t2_passed),
        "standard_fading_fields_total": len(std_four_keys),
        "passed_fields": t2_passed,
        "honest_summary": (
            "ONLY the two 3D free scalar fields pass the amended a = 1/2, 1/3, 1/4 mark "
            "(massless scalar and massive scalar); BOTH massless and massive "
            "Wilson-Dirac fermions FAIL at a = 1/2, 1/3, 1/4 due to Wilson O(a) discretization at g = 2."
        ),
        "verdicts": t2_verdicts,
    }
    t3 = {
        "label": "Tier 3 — Post-Hoc Exploratory Refined Settings (Run 2b, NOT pre-registered)",
        "post_hoc_exploratory_not_preregistered": True,
        "date": RUN2_REFINEMENT_DATE,
        "note": (
            "Chosen after Run 2a failed on Wilson-Dirac (g=2 O(a) Wilson error) and using "
            "shifted windows [2, 24] / [2, 20] for Lifshitz anisotropy; reported transparently as exploratory."
        ),
        "verdicts": {
            "3D_massless_wilson_dirac_nF4_a_third_quarter_fifth": {
                "spacings": [1.0 / 3.0, 0.25, 0.2],
                "window_phys": [1.0, 12.0],
                "verdict": res_ml_dirac["run2b_exploratory_posthoc"]["a4_evaluation"]["verdict"],
                "pointwise_spread": res_ml_dirac["run2b_exploratory_posthoc"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
            },
            "3D_massive_wilson_dirac_m0p5_nF4_a_third_quarter_fifth_pole_matched": {
                "spacings": [1.0 / 3.0, 0.25, 0.2],
                "window_phys": [1.0, 12.0],
                "verdict": res_ms_dirac["run2b_exploratory_posthoc"]["a4_evaluation"]["verdict"],
                "pointwise_spread": res_ms_dirac["run2b_exploratory_posthoc"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
            },
            "3D_lifshitz_axis_x_shifted_2_24": {
                "spacings": [1.0, 0.5, 1.0 / 3.0],
                "window_phys": [2.0, 24.0],
                "verdict": res_lif["axis_x"]["a4_evaluation"]["verdict"],
                "pointwise_spread": res_lif["axis_x"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
            },
            "3D_lifshitz_axis_y_shifted_2_20": {
                "spacings": [0.5, 1.0 / 3.0, 0.25],
                "window_phys": [2.0, 20.0],
                "verdict": res_lif["axis_y"]["a4_evaluation"]["verdict"],
                "pointwise_spread": res_lif["axis_y"]["a4_evaluation"]["cross_spacing_pointwise_spread"],
            },
        },
    }
    return {
        "refinement_date": RUN2_REFINEMENT_DATE,
        "refinement_reason": RUN2_REFINEMENT_REASON,
        "run1_spacings": [1.0, 0.5, 1.0 / 3.0],
        "run2a_amended_spacings": [0.5, 1.0 / 3.0, 0.25],
        "run2b_exploratory_wilson_dirac_spacings": [1.0 / 3.0, 0.25, 0.2],
        "common_window_phys": [1.0, 12.0],
        "tier1_preregistered_run1": t1,
        "tier2_amended_run2a": t2,
        "tier3_posthoc_exploratory_run2b": t3,
        "negative_controls": {
            "3D_fermi_surface_mu0": {
                "run1_verdict": res_fs["mu_0"]["run1_preregistered"]["a4_evaluation"]["verdict"],
                "run2a_verdict": res_fs["mu_0"]["run2_refined"]["a4_evaluation"]["verdict"],
                "run2a_max_w_doubling": max(
                    ps["max_w_doubling_rel_change"]
                    for ps in res_fs["mu_0"]["run2_refined"]["a4_evaluation"]["per_spacing"].values()
                ),
            },
            "3D_fermi_surface_mu_neg1": {
                "run1_verdict": res_fs["mu_neg1"]["run1_preregistered"]["a4_evaluation"]["verdict"],
                "run2a_verdict": res_fs["mu_neg1"]["run2_refined"]["a4_evaluation"]["verdict"],
                "run2a_max_w_doubling": max(
                    ps["max_w_doubling_rel_change"]
                    for ps in res_fs["mu_neg1"]["run2_refined"]["a4_evaluation"]["per_spacing"].values()
                ),
            },
        },
    }


def run_dirac_fermion_3d(*, m_phys: float = 0.5, n_quad: int = 18) -> dict[str, Any]:
    """Family 3: 3D Massless AND Massive Wilson-Dirac Fermions (n_F = 4 real Majorana d.o.f.)."""
    import numpy as np

    t0 = time.perf_counter()
    spacings = [("a_third", 1.0 / 3.0), ("a_quarter", 0.25), ("a_fifth", 0.2)]
    d_grid = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # Plan §6.1 exact 12x window, exact integers on all 3 spacings!
    w_check_ds = [1.0, 4.0]

    # --- 3a. 3D Massless Wilson-Dirac (m = 0, r_W = 1, n_F = 4) ---
    # Compute ALL FIVE spacings (1, 1/2, 1/3, 1/4, 1/5) on [1, 12] to document Run 1 (1, 1/2, 1/3),
    # intermediate (1/2, 1/3, 1/4 where Wilson O(a) at g=2 still gives ~30%), and refined (1/3, 1/4, 1/5)!
    all_ml_spacings = [("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25), ("a_fifth", 0.2)]
    all_ml_series: dict[str, dict[str, Any]] = {}
    ml_rows: dict[str, list[dict[str, Any]]] = {}
    for label, a in all_ml_spacings:
        ds_out: list[float] = []
        etas_out: list[float] = []
        rows: list[dict[str, Any]] = []
        for d_phys in d_grid:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=5.0, factor=5.0)
            w_lat = int(round(w_phys / a))
            res = dirac_mi_slabs_3d(w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            eta = res["mutual_info_raw"] / (a * a)
            ds_out.append(d_phys)
            etas_out.append(eta)
            rows.append(
                {
                    "d_phys": d_phys,
                    "g_lat": g,
                    "w_phys": w_phys,
                    "w_lat": w_lat,
                    "eta": eta,
                    "eta_d2": eta * (d_phys ** 2),
                    "fp64_guard_safe": res["mi_diagnostic"]["safe"],
                    "fp64_est_rel_err": res["mi_diagnostic"]["estimated_rel_err"],
                    "active_modes": res["active_modes"],
                }
            )
        w_checks: list[dict[str, Any]] = []
        for d_chk in w_check_ds:
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=5.0, factor=5.0)
            w_lat = int(round(w_phys / a))
            r1 = dirac_mi_slabs_3d(w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            r2 = dirac_mi_slabs_3d(2 * w_lat, g, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
            ew = r1["mutual_info_raw"] / (a * a)
            e2w = r2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )
        all_ml_series[label] = {
            "spacing": a,
            "distances": ds_out,
            "eta": etas_out,
            "w_doubling_checks": w_checks,
        }
        ml_rows[label] = rows

    ml_run1_ts = datetime.now(timezone.utc).isoformat()
    ml_run1_series = {k: all_ml_series[k] for k in ("a_1", "a_half", "a_third")}
    ml_run1_a4 = r8.evaluate_a4_share_fades(ml_run1_series, decay_law="power_law")

    ml_mid_series = {k: all_ml_series[k] for k in ("a_half", "a_third", "a_quarter")}
    ml_mid_a4 = r8.evaluate_a4_share_fades(ml_mid_series, decay_law="power_law")

    ml_run2_ts = datetime.now(timezone.utc).isoformat()
    ml_series = {k: all_ml_series[k] for k in ("a_third", "a_quarter", "a_fifth")}
    a4_massless = r8.evaluate_a4_share_fades(ml_series, decay_law="power_law")

    # Thick-slab extrapolation at g = 6 (w/g = 4, 8) + Naive/8 cross-check + Complex vs Real basis check
    rw4 = dirac_mi_slabs_3d(24, 6, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
    rw8 = dirac_mi_slabs_3d(48, 6, mass_lat=0.0, r_w=1.0, n_quad=n_quad, gl_order_1d=24)
    rn8 = dirac_mi_slabs_3d(24, 6, mass_lat=0.0, r_w=0.0, n_quad=n_quad, gl_order_1d=24)
    # Complex Hermitian signed-kernel cross-check at g=4, w=16
    rc_real = dirac_mi_slabs_3d(16, 4, mass_lat=0.0, r_w=1.0, n_quad=14, complex_basis=False)
    rc_cplx = dirac_mi_slabs_3d(16, 4, mass_lat=0.0, r_w=1.0, n_quad=14, complex_basis=True)
    # 1/(w/g)^2 Richardson extrapolation from w/g = 4 and 8 to w/g -> inf
    k4_d = rw4["mutual_info_raw"] * 36.0
    k8_d = rw8["mutual_info_raw"] * 36.0
    kappa_dirac_extrap = (k8_d * 64.0 - k4_d * 16.0) / (64.0 - 16.0)

    # n_quad convergence check at d_phys=12, a=1/3 (g=36, w=180)
    dq_lo = dirac_mi_slabs_3d(180, 36, mass_lat=0.0, r_w=1.0, n_quad=max(14, n_quad - 4))
    dq_hi = dirac_mi_slabs_3d(180, 36, mass_lat=0.0, r_w=1.0, n_quad=n_quad + 8)
    quad_conv_ml = {
        "d_phys": 12.0,
        "spacing": 1.0 / 3.0,
        "n_quad_lo": dq_lo["n_quad_per_axis"],
        "n_quad_hi": dq_hi["n_quad_per_axis"],
        "eta_lo": dq_lo["mutual_info_raw"] * 9.0,
        "eta_hi": dq_hi["mutual_info_raw"] * 9.0,
        "rel_diff": abs(dq_hi["mutual_info_raw"] - dq_lo["mutual_info_raw"])
        / max(abs(dq_hi["mutual_info_raw"]), 1e-30),
    }

    # 50-digit mpmath 1D Wilson-Dirac verification on representative slices
    dirac_mp_checks: list[dict[str, Any]] = []
    for w_m, g_m, pp, mp_v in ((8, 3, 0.25, 0.15), (10, 4, 0.15, 0.25)):
        tab, n_mod = dirac_1d_signed_kernel_2x2(2 * w_m + g_m - 1, pp, mp_v, r_w=1.0, gl_order=32)
        sa_fp, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(tab, [(x,) for x in range(w_m)], periodic_shape=(n_mod,)),
            fail_closed=False,
        )
        sab_fp, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(
                tab,
                [(x,) for x in range(w_m)] + [(x,) for x in range(w_m + g_m, 2 * w_m + g_m)],
                periodic_shape=(n_mod,),
            ),
            fail_closed=False,
        )
        i_fp = 2.0 * (2.0 * sa_fp - sab_fp)
        i_mp = dirac_1d_mi_mpmath(w_m, g_m, pp, mp_v, r_w=1.0, dps=50)
        dirac_mp_checks.append(
            {
                "w": w_m,
                "g": g_m,
                "p_perp": pp,
                "m_perp": mp_v,
                "I_fp64": i_fp,
                "I_mp50": i_mp,
                "true_rel_err": abs(i_fp - i_mp) / max(abs(i_mp), 1e-300),
            }
        )

    # Compact facing single-site 4-component Dirac cubes (1x1x1) on periodic L_box = 48 (d <= 12 = L/4!)
    l_box = 48
    k_ax = 2.0 * math.pi * np.fft.fftfreq(l_box)
    kx, ky, kz = np.meshgrid(k_ax, k_ax, k_ax, indexing="ij")
    sx, sy, sz = np.sin(kx), np.sin(ky), np.sin(kz)
    mw = (1.0 - np.cos(kx)) + (1.0 - np.cos(ky)) + (1.0 - np.cos(kz))
    en = np.sqrt(sx * sx + sy * sy + sz * sz + mw * mw)
    en_safe = np.where(en > 0.0, en, 1.0)
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    px = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    py = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    pz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    beta4 = np.block([[i2, z2], [z2, -i2]])
    a1 = np.block([[z2, px], [px, z2]])
    a2 = np.block([[z2, py], [py, z2]])
    a3 = np.block([[z2, pz], [pz, z2]])
    p_k = np.zeros((l_box, l_box, l_box, 4, 4), dtype=np.complex128)
    for p_idx in range(4):
        p_k[..., p_idx, p_idx] = 0.5
    p_k -= 0.5 * (
        (sx / en_safe)[..., None, None] * a1
        + (sy / en_safe)[..., None, None] * a2
        + (sz / en_safe)[..., None, None] * a3
        + (mw / en_safe)[..., None, None] * beta4
    )
    p_k[0, 0, 0] = 0.5 * np.eye(4, dtype=np.complex128)
    c_r_3d = np.fft.ifftn(p_k, axes=(0, 1, 2))
    ca_1 = r8.assemble_full_matrix_from_signed_kernel(c_r_3d, [(0, 0, 0)], periodic_shape=(l_box, l_box, l_box))
    sa_1, _ = r8.fermion_entropy_from_corr(ca_1, fail_closed=False)
    dcube_ds = [6.0, 7.0, 8.0, 9.0, 10.0, 12.0]  # strictly <= L_box / 4 = 12.0!
    dcube_is: list[float] = []
    dcube_rows: list[dict[str, Any]] = []
    for dc in dcube_ds:
        cab_1 = r8.assemble_full_matrix_from_signed_kernel(
            c_r_3d, [(0, 0, 0), (int(dc), 0, 0)], periodic_shape=(l_box, l_box, l_box)
        )
        sab_1, _ = r8.fermion_entropy_from_corr(cab_1, fail_closed=False)
        ic = 2.0 * sa_1 - sab_1
        dcube_is.append(ic)
        dcube_rows.append({"d_center": dc, "I": ic, "I_d6": ic * (dc ** 6)})
    dcube_fit = fit_power_law_series(dcube_ds, dcube_is)

    # --- 3b. 3D Massive Wilson-Dirac (m_phys = 0.5) on ALL 5 spacings (1, 1/2, 1/3, 1/4, 1/5) ---
    # Compute pole-mass-matched m_0(a) = exp(m*a) - 1 across all 5 spacings AND unrenormalized
    # m_lat = m*a across (1, 1/2, 1/3, 1/4) so Run 1, Run 2a, and post-hoc Run 2b are complete!
    all_ms_series: dict[str, dict[str, Any]] = {}
    ms_rows: dict[str, list[dict[str, Any]]] = {}
    ms_yukawa: dict[str, dict[str, Any]] = {}
    ms_cliff_cutoffs: dict[str, float | None] = {}
    for label, a in all_ml_spacings:
        entry, rows, cliff_c = _compute_massive_dirac_spacing_curve(
            a, m_phys, d_grid, w_check_ds, n_quad=n_quad, gl_order_1d=24, pole_matched=True
        )
        all_ms_series[label] = entry
        ms_rows[label] = rows
        ms_cliff_cutoffs[label] = cliff_c
        ms_yukawa[label] = fit_exponential_and_yukawa(entry["distances"], entry["eta"])

    unrenorm_series: dict[str, dict[str, Any]] = {}
    for label, a in all_ml_spacings[:4]:  # 1, 1/2, 1/3, 1/4
        entry_u, _, _ = _compute_massive_dirac_spacing_curve(
            a, m_phys, d_grid, w_check_ds, n_quad=n_quad, gl_order_1d=24, pole_matched=False
        )
        unrenorm_series[label] = entry_u

    ms_r1_ts = datetime.now(timezone.utc).isoformat()
    ms_run1_series = {k: all_ms_series[k] for k in ("a_1", "a_half", "a_third")}
    ms_run1_a4 = r8.evaluate_a4_share_fades(ms_run1_series, decay_law="exponential")
    ms_run1_un_series = {k: unrenorm_series[k] for k in ("a_1", "a_half", "a_third")}
    ms_run1_un_a4 = r8.evaluate_a4_share_fades(ms_run1_un_series, decay_law="exponential")

    ms_r2a_ts = datetime.now(timezone.utc).isoformat()
    ms_run2a_series = {k: all_ms_series[k] for k in ("a_half", "a_third", "a_quarter")}
    ms_run2a_a4 = r8.evaluate_a4_share_fades(ms_run2a_series, decay_law="exponential")
    ms_run2a_un_series = {k: unrenorm_series[k] for k in ("a_half", "a_third", "a_quarter")}
    ms_run2a_un_a4 = r8.evaluate_a4_share_fades(ms_run2a_un_series, decay_law="exponential")

    ms_r2b_ts = datetime.now(timezone.utc).isoformat()
    ms_series = {k: all_ms_series[k] for k in ("a_third", "a_quarter", "a_fifth")}
    a4_massive = r8.evaluate_a4_share_fades(ms_series, decay_law="exponential")

    fresh_grids = _run_dirac_fresh_heldout_grid(m_phys=m_phys, n_quad=min(n_quad, 16))

    # Document O(a) unrenormalized Wilson pole-mass shift diagnostic at d_phys = 4.0 across a=1/2, 1/3, 1/4
    unrenorm_diag: list[dict[str, Any]] = []
    for a in (0.5, 1.0 / 3.0, 0.25):
        g = int(round(4.0 / a))
        w = int(round(16.0 / a))
        r_un = dirac_mi_slabs_3d(w, g, mass_lat=m_phys * a, r_w=1.0, n_quad=14, gl_order_1d=20)
        r_pm = dirac_mi_slabs_3d(
            w, g, mass_lat=wilson_bare_mass_for_pole_mass(m_phys, a), r_w=1.0, n_quad=14, gl_order_1d=20
        )
        unrenorm_diag.append(
            {
                "spacing": a,
                "m_pole_unrenorm": wilson_pole_mass_from_bare(m_phys * a, a),
                "m_pole_matched": m_phys,
                "eta_unrenorm_d4": r_un["mutual_info_raw"] / (a * a),
                "eta_matched_d4": r_pm["mutual_info_raw"] / (a * a),
            }
        )
    un_vals = [r["eta_unrenorm_d4"] for r in unrenorm_diag]
    pm_vals = [r["eta_matched_d4"] for r in unrenorm_diag]
    wilson_mass_diag = {
        "d_phys": 4.0,
        "unrenormalized_spread": (max(un_vals) - min(un_vals)) / max(un_vals),
        "pole_mass_matched_spread": (max(pm_vals) - min(pm_vals)) / max(pm_vals),
        "rows": unrenorm_diag,
    }

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "massless_dirac_3d": {
            "model": "3D_massless_wilson_dirac_fermion",
            "r_w": 1.0,
            "n_F_real_dof": DIRAC_3D_REAL_DOF,
            "casini_huerta_benchmark": {
                "reference": CASINI_HUERTA_REF,
                "kappa_F_per_real_dof_nats": CASINI_HUERTA_KAPPA_F_D3_PER_REAL_DOF,
                "4_kappa_F_dirac_nats": CASINI_HUERTA_KAPPA_DIRAC_D3,
                "expected_alpha_slabs": 2.0,
                "expected_alpha_cubes": CASINI_HUERTA_CUBES_DIRAC_EXP,
                "w_to_inf_extrapolated_4_kappa_F": kappa_dirac_extrap,
                "rel_diff_w_to_inf_vs_benchmark": (kappa_dirac_extrap - CASINI_HUERTA_KAPPA_DIRAC_D3)
                / CASINI_HUERTA_KAPPA_DIRAC_D3,
            },
            "cross_checks": {
                "wilson_g6_w24_eta_d2": k4_d,
                "wilson_g6_w48_eta_d2": k8_d,
                "naive_div8_g6_w24_eta_d2": rn8["mutual_info_raw"] * 36.0,
                "complex_vs_real_signed_kernel_g4_rel_diff": abs(
                    rc_cplx["mutual_info_raw"] - rc_real["mutual_info_raw"]
                )
                / max(abs(rc_cplx["mutual_info_raw"]), 1e-30),
            },
            "run1_preregistered": {
                "label": "Run 1 (pre-registered Plan §6.1 spacings 1, 1/2, 1/3)",
                "timestamp_utc": ml_run1_ts,
                "spacings": [1.0, 0.5, 1.0 / 3.0],
                "spacing_series": ml_run1_series,
                "a4_evaluation": ml_run1_a4,
            },
            "run2a_amended": {
                "label": "Run 2a (amended spacings 1/2, 1/3, 1/4 — FAILS due to O(a) Wilson artifact at g=2)",
                "date": RUN2_REFINEMENT_DATE,
                "spacings": [0.5, 1.0 / 3.0, 0.25],
                "spacing_series": ml_mid_series,
                "a4_evaluation": ml_mid_a4,
            },
            "run2b_exploratory_posthoc": {
                "label": "Run 2b (post-hoc exploratory Wilson-refined spacings 1/3, 1/4, 1/5 — NOT pre-registered)",
                "post_hoc_exploratory_not_preregistered": True,
                "date": RUN2_REFINEMENT_DATE,
                "timestamp_utc": ml_run2_ts,
                "refinement_reason": RUN2_REFINEMENT_REASON + "; post-hoc refinement to a = 1/3, 1/4, 1/5 after Run 2a failed at g=2",
                "spacings": [1.0 / 3.0, 0.25, 0.2],
                "spacing_series": ml_series,
                "a4_evaluation": a4_massless,
            },
            "primary_amended_run2a_verdict": ml_mid_a4["verdict"],
            "a4_evaluation_tier": "tier3_posthoc_exploratory_run2b",
            "fresh_heldout_grid_confirmation": fresh_grids["massless_fresh_grid"],
            "spacing_series": ml_series,
            "detailed_rows": ml_rows,
            "a4_evaluation": a4_massless,
            "n_quad_convergence": quad_conv_ml,
            "mpmath_50_verification": dirac_mp_checks,
            "compact_facing_cubes": {
                "geometry": f"1x1x1 4-spinor cubes on periodic L_box={l_box} (d <= L_box/4={l_box // 4})",
                "box_length": l_box,
                "rows": dcube_rows,
                "power_law_fit": dcube_fit,
                "expected_exponent": CASINI_HUERTA_CUBES_DIRAC_EXP,
            },
            "elapsed_s": elapsed,
        },
        "massive_dirac_3d": {
            "model": "3D_massive_wilson_dirac_fermion",
            "mass_phys": m_phys,
            "r_w": 1.0,
            "n_F_real_dof": DIRAC_3D_REAL_DOF,
            "bare_mass_matching_formula": "m_0(a) = exp(m_phys * a) - 1",
            "expected_asymptotic_rate_2m": 2.0 * m_phys,
            "precision_cliff_cutoffs_d_phys": ms_cliff_cutoffs,
            "wilson_pole_mass_renormalization_diagnostic": wilson_mass_diag,
            "run1_preregistered": {
                "label": "Run 1 (pre-registered spacings 1, 1/2, 1/3, pole-mass matched m_0 = exp(m*a) - 1)",
                "timestamp_utc": ms_r1_ts,
                "spacings": [1.0, 0.5, 1.0 / 3.0],
                "spacing_series": ms_run1_series,
                "a4_evaluation": ms_run1_a4,
            },
            "run1_preregistered_unrenormalized": {
                "label": "Run 1 (pre-registered spacings 1, 1/2, 1/3, naive bare mass m_lat = m*a)",
                "timestamp_utc": ms_r1_ts,
                "spacings": [1.0, 0.5, 1.0 / 3.0],
                "spacing_series": ms_run1_un_series,
                "a4_evaluation": ms_run1_un_a4,
            },
            "run2a_amended": {
                "label": "Run 2a (amended spacings 1/2, 1/3, 1/4, pole-mass matched — FAILS due to O(a) Wilson artifact at g=2)",
                "date": RUN2_REFINEMENT_DATE,
                "timestamp_utc": ms_r2a_ts,
                "spacings": [0.5, 1.0 / 3.0, 0.25],
                "spacing_series": ms_run2a_series,
                "a4_evaluation": ms_run2a_a4,
            },
            "run2a_amended_unrenormalized": {
                "label": "Run 2a (amended spacings 1/2, 1/3, 1/4, naive bare mass m_lat = m*a)",
                "date": RUN2_REFINEMENT_DATE,
                "timestamp_utc": ms_r2a_ts,
                "spacings": [0.5, 1.0 / 3.0, 0.25],
                "spacing_series": ms_run2a_un_series,
                "a4_evaluation": ms_run2a_un_a4,
            },
            "run2b_exploratory_posthoc": {
                "label": "Run 2b (post-hoc exploratory Wilson-refined spacings 1/3, 1/4, 1/5, pole-mass matched — NOT pre-registered)",
                "post_hoc_exploratory_not_preregistered": True,
                "date": RUN2_REFINEMENT_DATE,
                "timestamp_utc": ms_r2b_ts,
                "spacings": [1.0 / 3.0, 0.25, 0.2],
                "spacing_series": ms_series,
                "a4_evaluation": a4_massive,
            },
            "primary_amended_run2a_verdict": ms_run2a_a4["verdict"],
            "a4_evaluation_tier": "tier3_posthoc_exploratory_run2b",
            "fresh_heldout_grid_confirmation": fresh_grids["massive_fresh_grid"],
            "spacing_series": ms_series,
            "detailed_rows": ms_rows,
            "exponential_and_yukawa_fits": ms_yukawa,
            "a4_evaluation": a4_massive,
            "elapsed_s": elapsed,
        },
    }


def run_lifshitz_anisotropic_3d(*, n_quad: int = 18) -> dict[str, Any]:
    """Family 4: 3D Anisotropic Lifshitz Scalar along x (alpha~1) vs y (alpha~3) + anisotropy guard."""
    t0 = time.perf_counter()
    spacings = [("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0)]
    d_grid_x = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]  # 12x
    d_grid_y = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0]  # 10x

    # --- Along x: eta_x(d) ~ C_x / d^1 (use w_phys = max(8.0, 8*d_phys) so w->2w <= 5%!) ---
    x_series: dict[str, dict[str, Any]] = {}
    x_rows: dict[str, list[dict[str, Any]]] = {}
    for label, a in spacings:
        ds_out, etas_out, rows = [], [], []
        for d_phys in d_grid_x:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=8.0, factor=8.0)
            w_lat = int(round(w_phys / a))
            res = lifshitz_mi_slabs_3d("x", w_lat, g, spacing=a, ell0=1.0, n_quad=n_quad, gl_order_1d=24)
            eta = res["mutual_info_raw"] / (a * a)
            ds_out.append(d_phys)
            etas_out.append(eta)
            rows.append({"d_phys": d_phys, "g_lat": g, "w_lat": w_lat, "eta": eta, "eta_d1": eta * d_phys})
        w_checks = []
        for d_chk in (2.0, 4.0):
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=8.0, factor=8.0)
            w_lat = int(round(w_phys / a))
            r1 = lifshitz_mi_slabs_3d("x", w_lat, g, spacing=a, ell0=1.0, n_quad=n_quad, gl_order_1d=24)
            r2 = lifshitz_mi_slabs_3d("x", 2 * w_lat, g, spacing=a, ell0=1.0, n_quad=n_quad, gl_order_1d=24)
            ew, e2w = r1["mutual_info_raw"] / (a * a), r2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )
        x_series[label] = {"spacing": a, "distances": ds_out, "eta": etas_out, "w_doubling_checks": w_checks}
        x_rows[label] = rows
    a4_x = r8.evaluate_a4_share_fades(x_series, decay_law="power_law")

    # --- Along y: eta_y(d) ~ C_y / d^3 (use w_phys = max(4.0, 4*d_phys)) ---
    y_series: dict[str, dict[str, Any]] = {}
    y_rows: dict[str, list[dict[str, Any]]] = {}
    # Note: along y, g=2 at a=1 has larger O(a/d) lattice correction on the quartic dispersion;
    # run on spacings (1/2, 1/3, 1/4) over [2.0, 20.0] (10x) where g_min = 4, 6, 8 so continuum
    # convergence is clean!
    spacings_y = [("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25)]
    for label, a in spacings_y:
        ds_out, etas_out, rows = [], [], []
        for d_phys in d_grid_y:
            g = int(round(d_phys / a))
            w_phys = thick_slab_width_phys(d_phys, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            res = lifshitz_mi_slabs_3d("y", w_lat, g, spacing=a, ell0=1.0, n_quad=14, gl_order_1d=22)
            eta = res["mutual_info_raw"] / (a * a)
            ds_out.append(d_phys)
            etas_out.append(eta)
            rows.append({"d_phys": d_phys, "g_lat": g, "w_lat": w_lat, "eta": eta, "eta_d3": eta * (d_phys ** 3)})
        w_checks = []
        for d_chk in (2.0, 4.0):
            g = int(round(d_chk / a))
            w_phys = thick_slab_width_phys(d_chk, min_w=4.0, factor=4.0)
            w_lat = int(round(w_phys / a))
            r1 = lifshitz_mi_slabs_3d("y", w_lat, g, spacing=a, ell0=1.0, n_quad=14, gl_order_1d=22)
            r2 = lifshitz_mi_slabs_3d("y", 2 * w_lat, g, spacing=a, ell0=1.0, n_quad=14, gl_order_1d=22)
            ew, e2w = r1["mutual_info_raw"] / (a * a), r2["mutual_info_raw"] / (a * a)
            w_checks.append(
                {
                    "d_phys": d_chk,
                    "w_phys": w_phys,
                    "eta_w": ew,
                    "eta_2w": e2w,
                    "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                }
            )
        y_series[label] = {"spacing": a, "distances": ds_out, "eta": etas_out, "w_doubling_checks": w_checks}
        y_rows[label] = rows
    a4_y = r8.evaluate_a4_share_fades(y_series, decay_law="power_law")

    # --- Explicit fail-closed Anisotropy Guard Verification ---
    # Construct 3D anisotropic Lifshitz correlator on a 12x12x12 periodic box (mass=0.2)
    # couplings for kx^2 + (ky^2 + kz^2)^2:
    #   kx^2: (1,0,0): 1
    #   ky^4: (0,1,0): 4, (0,2,0): -1
    #   kz^4: (0,0,1): 4, (0,0,2): -1
    #   2*ky^2*kz^2 = 2*4*(1-cos ky)*(1-cos kz) = 8 - 8 cos ky - 8 cos kz + 4 cos(ky+kz) + 4 cos(ky-kz)
    #               = 4*2(1-cos ky) + 4*2(1-cos kz) - 2*2(1-cos(ky+kz)) - 2*2(1-cos(ky-kz))
    lif_couplings = {
        (1, 0, 0): 1.0,
        (0, 1, 0): 8.0,
        (0, 2, 0): -1.0,
        (0, 0, 1): 8.0,
        (0, 0, 2): -1.0,
        (0, 1, 1): -2.0,
        (0, 1, -1): -2.0,
    }
    corr_box = r8.boson_finite_periodic_correlators((12, 12, 12), mass=0.2, couplings=lif_couplings)
    x_sub = corr_box["X"][:4, :4, :4]
    p_sub = corr_box["P"][:4, :4, :4]
    aniso_guard_rejected = False
    aniso_guard_error = ""
    try:
        r8.boson_box_entropy(
            3, (4, 4, 4), use_symmetry=True, use_axis_degeneracy=True, correlator_tables=(x_sub, p_sub)
        )
    except ValueError as exc:
        aniso_guard_rejected = True
        aniso_guard_error = str(exc)

    box_aniso_ok = r8.boson_box_entropy(
        3, (4, 4, 4), use_symmetry=True, use_axis_degeneracy=False, correlator_tables=(x_sub, p_sub)
    )
    box_slab_x = r8.boson_box_entropy(
        3, (2, 4, 4), use_symmetry=True, use_axis_degeneracy=False, correlator_tables=(x_sub, p_sub)
    )
    box_slab_y = r8.boson_box_entropy(
        3, (4, 2, 4), use_symmetry=True, use_axis_degeneracy=False, correlator_tables=(x_sub, p_sub)
    )

    return {
        "model": "3D_anisotropic_lifshitz_scalar",
        "dispersion": "omega_lat^2 = kx_hat^2 + (ell0/a)^2 * (ky_hat^2 + kz_hat^2)^2",
        "ell0": 1.0,
        "post_hoc_exploratory_not_preregistered": True,
        "window_shifted_from_preregistered_1_12": True,
        "axis_x": {
            "expected_exponent_alpha": 1.0,
            "window_phys": [2.0, 24.0],
            "spacing_series": x_series,
            "detailed_rows": x_rows,
            "a4_evaluation": a4_x,
        },
        "axis_y": {
            "expected_exponent_alpha": 3.0,
            "window_phys": [2.0, 20.0],
            "spacing_series": y_series,
            "detailed_rows": y_rows,
            "a4_evaluation": a4_y,
        },
        "anisotropy_guard_verification": {
            "axis_permutation_symmetry_detected": r8._check_axis_permutation_symmetry(x_sub),
            "use_axis_degeneracy_true_rejected": aniso_guard_rejected,
            "rejection_message": aniso_guard_error,
            "cube_4x4x4_entropy_no_degeneracy": box_aniso_ok["entropy"],
            "box_2x4x4_entropy": box_slab_x["entropy"],
            "box_4x2x4_entropy": box_slab_y["entropy"],
            "same_in_all_directions_violated": abs(box_slab_x["entropy"] - box_slab_y["entropy"]) > 1e-4,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_negative_control_fermi_surface_3d(*, n_quad: int = 16) -> dict[str, Any]:
    """Mandatory Negative Control: 3D Free Fermions with 2D Fermi Surface (mu = 0 and mu = -1).

    Runs the EXACT same thick-slab w_phys(d) = max(4.0, 4*d_phys), w -> 2w doubling,
    and `evaluate_a4_share_fades` pipeline at BOTH Run 1 spacings (1, 1/2, 1/3) AND
    Run 2 refined spacings (1/2, 1/3, 1/4). MUST FAIL A4 on BOTH!
    """
    t0 = time.perf_counter()
    all_spacings = [("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25)]
    d_grid = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # 12x common window
    w_check_ds = [1.0, 4.0]

    def run_for_mu(mu_val: float) -> dict[str, Any]:
        all_series: dict[str, dict[str, Any]] = {}
        detailed_rows: dict[str, list[dict[str, Any]]] = {}
        for label, a in all_spacings:
            ds_out, etas_out, rows = [], [], []
            for d_phys in d_grid:
                g = int(round(d_phys / a))
                w_phys = thick_slab_width_phys(d_phys, min_w=4.0, factor=4.0)
                w_lat = int(round(w_phys / a))
                res = fermi_surface_mi_slabs_3d(w_lat, g, mu=mu_val, n_quad=n_quad)
                eta = res["mutual_info_raw"] / (a * a)
                ds_out.append(d_phys)
                etas_out.append(eta)
                rows.append(
                    {
                        "d_phys": d_phys,
                        "g_lat": g,
                        "w_lat": w_lat,
                        "eta": eta,
                        "eta_lat": res["mutual_info_raw"],
                    }
                )
            w_checks = []
            for d_chk in w_check_ds:
                g = int(round(d_chk / a))
                w_phys = thick_slab_width_phys(d_chk, min_w=4.0, factor=4.0)
                w_lat = int(round(w_phys / a))
                r1 = fermi_surface_mi_slabs_3d(w_lat, g, mu=mu_val, n_quad=n_quad)
                r2 = fermi_surface_mi_slabs_3d(2 * w_lat, g, mu=mu_val, n_quad=n_quad)
                ew, e2w = r1["mutual_info_raw"] / (a * a), r2["mutual_info_raw"] / (a * a)
                w_checks.append(
                    {
                        "d_phys": d_chk,
                        "w_phys": w_phys,
                        "eta_w": ew,
                        "eta_2w": e2w,
                        "rel_change": abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30),
                    }
                )
            all_series[label] = {
                "spacing": a,
                "distances": ds_out,
                "eta": etas_out,
                "w_doubling_checks": w_checks,
            }
            detailed_rows[label] = rows
        r1_ts = datetime.now(timezone.utc).isoformat()
        r1_series = {k: all_series[k] for k in ("a_1", "a_half", "a_third")}
        r1_a4 = r8.evaluate_a4_share_fades(r1_series, decay_law="power_law")

        r2_ts = datetime.now(timezone.utc).isoformat()
        r2_series = {k: all_series[k] for k in ("a_half", "a_third", "a_quarter")}
        r2_a4 = r8.evaluate_a4_share_fades(r2_series, decay_law="power_law")
        return {
            "mu": mu_val,
            "run1_preregistered": {
                "label": "Run 1 (pre-registered Plan §6.1 spacings 1, 1/2, 1/3)",
                "timestamp_utc": r1_ts,
                "spacings": [1.0, 0.5, 1.0 / 3.0],
                "spacing_series": r1_series,
                "a4_evaluation": r1_a4,
            },
            "run2_refined": {
                "label": "Run 2 (refined spacings 1/2, 1/3, 1/4)",
                "date": RUN2_REFINEMENT_DATE,
                "timestamp_utc": r2_ts,
                "refinement_reason": RUN2_REFINEMENT_REASON,
                "spacings": [0.5, 1.0 / 3.0, 0.25],
                "spacing_series": r2_series,
                "a4_evaluation": r2_a4,
            },
            "spacing_series": r2_series,
            "detailed_rows": detailed_rows,
            "a4_evaluation": r2_a4,
        }

    res_mu0 = run_for_mu(0.0)
    res_mu_neg1 = run_for_mu(-1.0)
    return {
        "model": "3D_tight_binding_fermi_surface_negative_control",
        "mu_0": res_mu0,
        "mu_neg1": res_mu_neg1,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_adversarial_controls(massless_scalar_series: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Plan §6.2 adversarial stress tests: Bell-sheet floor, GHZ, PBC guard, long-range, comb."""
    import numpy as np

    t0 = time.perf_counter()

    # 1. Bell-sheet constant floor c_0 = 5e-4 added to massless scalar 3-spacing series -> MUST FAIL A4!
    bell_series = build_bell_sheet_floor_series(massless_scalar_series, floor_c0=5.0e-4)
    bell_a4 = r8.evaluate_a4_share_fades(bell_series, decay_law="power_law")

    # 2. Global GHZ/cat mixture: constant I = ln(2), vanishes per area (ln 2)/L^2 -> 0
    ghz_check = {
        "global_mi_nats": math.log(2.0),
        "eta_per_area_L10": math.log(2.0) / 100.0,
        "eta_per_area_L100": math.log(2.0) / 10000.0,
        "breaks_share_fades_across": False,
        "note": "A single global GHZ state adds ln(2) total MI, so I/L^2 -> 0 as slab area grows.",
    }

    # 3. Periodic-box wrap-around guard check (for d_max = 12: box_length = 24 violates 12 <= 6; box_length = 48 passes!)
    d_max_obs = max(max(v["distances"]) for v in massless_scalar_series.values())
    box_bad = 2.0 * d_max_obs
    box_ok = 4.0 * d_max_obs
    pbc_series_bad = {
        k: {**v, "box_length": box_bad} for k, v in massless_scalar_series.items()
    }
    pbc_a4_bad = r8.evaluate_a4_share_fades(pbc_series_bad, decay_law="power_law")
    pbc_series_ok = {
        k: {**v, "box_length": box_ok} for k, v in massless_scalar_series.items()
    }
    pbc_a4_ok = r8.evaluate_a4_share_fades(pbc_series_ok, decay_law="power_law")

    # 4. 3D power-law long-range coupled bosons K(r) ~ |r|^(-alpha) on 24x16x16 periodic torus
    #    (enforcing d_max <= N_x / 4 = 6!) across alpha in {2.5, 3.0, 3.5, 4.0, 5.0}
    nx, nperp = 24, 12
    rx = np.minimum(np.arange(nx), nx - np.arange(nx))
    ry = np.minimum(np.arange(nperp), nperp - np.arange(nperp))
    rz = np.minimum(np.arange(nperp), nperp - np.arange(nperp))
    gx, gy, gz = np.meshgrid(rx, ry, rz, indexing="ij")
    dist_3d = np.sqrt(gx * gx + gy * gy + gz * gz)
    lr_rows: list[dict[str, Any]] = []
    for alpha in (2.5, 3.0, 3.5, 4.0, 5.0):
        j_tab = np.zeros_like(dist_3d)
        nz = dist_3d > 0.0
        j_tab[nz] = dist_3d[nz] ** (-alpha)
        j_k = np.fft.fftn(j_tab).real
        w2_raw = np.maximum(0.0, j_k[0, 0, 0] - j_k)
        # Normalize bandwidth at (pi, 0, 0) to 4.0 for fair comparison across alpha
        scale = 4.0 / max(float(w2_raw[nx // 2, 0, 0]), 1e-12)
        w2 = 0.05 * 0.05 + scale * w2_raw
        om = np.sqrt(w2)
        # 1D correlators along x for each transverse mode (ky, kz)
        x_1d_all = np.fft.ifft(0.5 / om, axis=0).real  # shape (nx, nperp, nperp)
        p_1d_all = np.fft.ifft(0.5 * om, axis=0).real
        d_vals = [1, 2, 3, 4, 5, 6]  # strictly <= nx / 4 = 6!
        mi_vals: list[float] = []
        for g in d_vals:
            w = 4  # fixed slab width inside nx=24 so 2w + g <= 14 < 24
            idx = np.arange(w, dtype=np.int64)
            d0 = (idx[:, None] - idx[None, :]) % nx
            idx_ab = np.concatenate([idx, idx + w + g])
            dab = (idx_ab[:, None] - idx_ab[None, :]) % nx
            tot_mi = 0.0
            for iy in range(nperp):
                for iz in range(nperp):
                    xv = x_1d_all[:, iy, iz]
                    pv = p_1d_all[:, iy, iz]
                    sa, _ = r8.boson_entropy_from_xp(xv[d0], pv[d0], fail_closed=False)
                    sab, _ = r8.boson_entropy_from_xp(xv[dab], pv[dab], fail_closed=False)
                    tot_mi += 2.0 * sa - sab
            mi_vals.append(tot_mi / float(nperp * nperp))
        fit_lr = fit_power_law_series([float(d) for d in d_vals], mi_vals)
        lr_rows.append(
            {
                "alpha_coupling": alpha,
                "box_shape": [nx, nperp, nperp],
                "d_values": d_vals,
                "eta_values": mi_vals,
                "decay_ratio_d1_over_d6": mi_vals[0] / max(mi_vals[-1], 1e-30),
                "effective_power_exponent": fit_lr["exponent_alpha"],
                "r2": fit_lr["r2"],
            }
        )

    # 5. Interlocking comb vs flat separated slabs on infinite 2D massless scalar lattice
    # Design so comb_centroid_dist (6.32) > flat_centroid_dist (6.00) with EQUAL volume (36 sites),
    # yet interlocking teeth at minimum L1 gap = 2 produce > 10x larger mutual information!
    x2, p2 = r8.boson_nd_infinite_correlators(2, 28, mass=0.0)
    comb_a = [(x, y) for y in (0, 4, 8) for x in range(12)]
    comb_b = [(x, y) for y in (2, 6, 10) for x in range(6, 18)]
    cent_ax = sum(p[0] for p in comb_a) / len(comb_a)
    cent_ay = sum(p[1] for p in comb_a) / len(comb_a)
    cent_bx = sum(p[0] for p in comb_b) / len(comb_b)
    cent_by = sum(p[1] for p in comb_b) / len(comb_b)
    comb_centroid_dist = math.hypot(cent_bx - cent_ax, cent_by - cent_ay)
    comb_min_dist = min(abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) for pa in comb_a for pb in comb_b)
    # Flat separated rectangles of same 36 sites (3 x 12) separated by centroid dist = 6.0 (gap = 3)
    flat_a = [(x, y) for x in range(3) for y in range(12)]
    flat_b = [(x + 6, y) for x in range(3) for y in range(12)]
    flat_centroid_dist = 6.0

    def mi_2d_regions(reg_a: list[tuple[int, int]], reg_b: list[tuple[int, int]]) -> float:
        sa, _ = r8.boson_entropy_from_xp(
            r8.assemble_full_matrix_from_kernel(x2, reg_a),
            r8.assemble_full_matrix_from_kernel(p2, reg_a),
            fail_closed=False,
        )
        sb, _ = r8.boson_entropy_from_xp(
            r8.assemble_full_matrix_from_kernel(x2, reg_b),
            r8.assemble_full_matrix_from_kernel(p2, reg_b),
            fail_closed=False,
        )
        sab, _ = r8.boson_entropy_from_xp(
            r8.assemble_full_matrix_from_kernel(x2, reg_a + reg_b),
            r8.assemble_full_matrix_from_kernel(p2, reg_a + reg_b),
            fail_closed=False,
        )
        return float(sa + sb - sab)

    mi_comb = mi_2d_regions(comb_a, comb_b)
    mi_flat = mi_2d_regions(flat_a, flat_b)

    return {
        "bell_sheet_floor": {
            "floor_c0": 5.0e-4,
            "a4_evaluation": bell_a4,
        },
        "global_ghz_check": ghz_check,
        "pbc_wraparound_guard": {
            "d_max": d_max_obs,
            "box_length_violating": box_bad,
            "box_violating_verdict": pbc_a4_bad["verdict"],
            "box_violating_reasons": pbc_a4_bad["failure_reasons"],
            "box_length_safe": box_ok,
            "box_safe_verdict": pbc_a4_ok["verdict"],
        },
        "long_range_3d_bosons": {
            "rows": lr_rows,
            "note": "As coupling decay exponent alpha crosses spatial dimension d=3, slab MI decay flattens sharply.",
        },
        "interlocking_comb_vs_flat": {
            "n_sites_per_region": len(comb_a),
            "comb_centroid_dist": comb_centroid_dist,
            "comb_min_l1_dist": comb_min_dist,
            "comb_mi": mi_comb,
            "flat_centroid_dist": flat_centroid_dist,
            "flat_min_l1_dist": 4,
            "flat_mi": mi_flat,
            "comb_over_flat_ratio": mi_comb / max(mi_flat, 1e-30),
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_all_area4_campaigns(*, smoke: bool = False) -> dict[str, Any]:
    """Execute the full deterministic Round 8 AREA-4 campaign suite."""
    t0 = time.perf_counter()
    nq_boson = 16 if smoke else 32
    nq_massive = 14 if smoke else 24
    nq_dirac = 12 if smoke else 18
    nq_lif = 12 if smoke else 18
    nq_fs = 12 if smoke else 16

    print("[AREA-4 1/5] Running 3D Massless Free Scalar (Run 1: 1,1/2,1/3 & Run 2: 1/2,1/3,1/4 on [1,12] + cubes + mpmath)...", flush=True)
    res_ml_scalar = run_massless_scalar_3d(n_quad=nq_boson)
    print(
        f"  -> Run1(1,1/2,1/3)={res_ml_scalar['run1_preregistered']['a4_evaluation']['verdict']} "
        f"(ptwise={res_ml_scalar['run1_preregistered']['a4_evaluation']['cross_spacing_pointwise_spread']:.2%}); "
        f"Run2(1/2,1/3,1/4)={res_ml_scalar['run2_refined']['a4_evaluation']['verdict']} "
        f"(ptwise={res_ml_scalar['run2_refined']['a4_evaluation']['cross_spacing_pointwise_spread']:.2%}, "
        f"w->inf kappa_B={res_ml_scalar['casini_huerta_benchmark']['w_to_inf_extrapolated_kappa_B']:.5e}, "
        f"elapsed={res_ml_scalar['elapsed_s']}s)",
        flush=True,
    )

    print("[AREA-4 2/5] Running 3D Massive Free Scalar (m=0.5, Run 1 & Run 2 on [1,12] + 50-digit mpmath escalation)...", flush=True)
    res_ms_scalar = run_massive_scalar_3d(m_phys=0.5, n_quad=nq_massive)
    print(
        f"  -> Run1(1,1/2,1/3)={res_ms_scalar['run1_preregistered']['a4_evaluation']['verdict']} "
        f"(ptwise={res_ms_scalar['run1_preregistered']['a4_evaluation']['cross_spacing_pointwise_spread']:.2%}); "
        f"Run2(1/2,1/3,1/4)={res_ms_scalar['run2_refined']['a4_evaluation']['verdict']} "
        f"(ptwise={res_ms_scalar['run2_refined']['a4_evaluation']['cross_spacing_pointwise_spread']:.2%}, "
        f"mpmath escalations={len(res_ms_scalar['mpmath_50_escalations'])}, elapsed={res_ms_scalar['elapsed_s']}s)",
        flush=True,
    )

    print("[AREA-4 3/5] Running 3D Massless & Massive Wilson-Dirac Fermions (n_F=4)...", flush=True)
    res_dirac = run_dirac_fermion_3d(m_phys=0.5, n_quad=nq_dirac)
    print(
        f"  -> massless Run1={res_dirac['massless_dirac_3d']['run1_preregistered']['a4_evaluation']['verdict']}, "
        f"Run2b(1/3,1/4,1/5)={res_dirac['massless_dirac_3d']['a4_evaluation']['verdict']} "
        f"(w->inf 4*kappa_F={res_dirac['massless_dirac_3d']['casini_huerta_benchmark']['w_to_inf_extrapolated_4_kappa_F']:.5e}); "
        f"massive(1/3,1/4,1/5)={res_dirac['massive_dirac_3d']['a4_evaluation']['verdict']} "
        f"(elapsed={res_dirac['massless_dirac_3d']['elapsed_s']}s)",
        flush=True,
    )

    print("[AREA-4 4/5] Running 3D Anisotropic Lifshitz Scalar (x vs y + anisotropy guard)...", flush=True)
    res_lif = run_lifshitz_anisotropic_3d(n_quad=nq_lif)
    print(
        f"  -> axis_x verdict={res_lif['axis_x']['a4_evaluation']['verdict']}, "
        f"axis_y verdict={res_lif['axis_y']['a4_evaluation']['verdict']}, "
        f"guard_rejected={res_lif['anisotropy_guard_verification']['use_axis_degeneracy_true_rejected']} "
        f"(elapsed={res_lif['elapsed_s']}s)",
        flush=True,
    )

    print("[AREA-4 5/5] Running 3D Fermi Surface Negative Control (Run 1 & Run 2) & Adversarial Controls...", flush=True)
    res_fs = run_negative_control_fermi_surface_3d(n_quad=nq_fs)
    res_adv = run_adversarial_controls(res_ml_scalar["spacing_series"])
    print(
        f"  -> FS mu=0 Run1={res_fs['mu_0']['run1_preregistered']['a4_evaluation']['verdict']}, "
        f"Run2={res_fs['mu_0']['run2_refined']['a4_evaluation']['verdict']}; "
        f"FS mu=-1 Run1={res_fs['mu_neg1']['run1_preregistered']['a4_evaluation']['verdict']}, "
        f"Run2={res_fs['mu_neg1']['run2_refined']['a4_evaluation']['verdict']}; "
        f"Bell-sheet={res_adv['bell_sheet_floor']['a4_evaluation']['verdict']} "
        f"(elapsed={round(res_fs['elapsed_s'] + res_adv['elapsed_s'], 3)}s)",
        flush=True,
    )

    run1_vs_run2 = _build_three_tier_summary(
        res_ml_scalar,
        res_ms_scalar,
        res_dirac["massless_dirac_3d"],
        res_dirac["massive_dirac_3d"],
        res_lif,
        res_fs,
    )

    receipt = {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "plan_commit": PLAN_COMMIT,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_mode": smoke,
        "run1_vs_run2_comparison": run1_vs_run2,
        "massless_scalar_3d": res_ml_scalar,
        "massive_scalar_3d": res_ms_scalar,
        "massless_dirac_3d": res_dirac["massless_dirac_3d"],
        "massive_dirac_3d": res_dirac["massive_dirac_3d"],
        "lifshitz_anisotropic_3d": res_lif,
        "negative_control_fermi_surface_3d": res_fs,
        "adversarial_controls": res_adv,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    validate_area_decay_receipt(receipt)
    return receipt


def augment_receipt_with_massive_dirac_r1_r2a_and_tiers(json_path: Path) -> dict[str, Any]:
    """Preserve all existing Run 1 / Run 2 entries & timestamps verbatim while computing
    the missing massive Wilson-Dirac Run 1 (1, 1/2, 1/3) & Run 2a (1/2, 1/3, 1/4)
    curves (both pole-mass-matched and unrenormalized) + fresh held-out grid confirmation
    and upgrading to the explicit three-tier epistemic summary ledger.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    d_grid = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    w_check_ds = [1.0, 4.0]
    m_phys = float(data["massive_dirac_3d"]["mass_phys"])

    # Normalize massless_dirac_3d keys (preserving existing Run 1 / Run 2a / Run 2b data & timestamps verbatim!)
    ml_d = data["massless_dirac_3d"]
    if "run2_intermediate_half_third_quarter" in ml_d:
        r2a_old = ml_d.pop("run2_intermediate_half_third_quarter")
        r2a_old["label"] = "Run 2a (amended spacings 1/2, 1/3, 1/4 — FAILS due to O(a) Wilson artifact at g=2)"
        ml_d["run2a_amended"] = r2a_old
    if "run2_refined" in ml_d:
        r2b_old = ml_d.pop("run2_refined")
        r2b_old["label"] = "Run 2b (post-hoc exploratory Wilson-refined spacings 1/3, 1/4, 1/5 — NOT pre-registered)"
        r2b_old["post_hoc_exploratory_not_preregistered"] = True
        ml_d["run2b_exploratory_posthoc"] = r2b_old

    # Compute ONLY the missing a = 1.0 and a = 0.5 pole-mass-matched massive Dirac curves
    # and combine verbatim with existing a = 1/3, 1/4, 1/5 curves!
    ms_d = data["massive_dirac_3d"]
    existing_ms_series = ms_d["spacing_series"]
    all_ms_series = dict(existing_ms_series)
    for label, a in (("a_1", 1.0), ("a_half", 0.5)):
        print(f"  [augment] Computing massive Wilson-Dirac (pole-matched) {label} (a={a})...", flush=True)
        entry, rows, cliff_c = _compute_massive_dirac_spacing_curve(
            a, m_phys, d_grid, w_check_ds, n_quad=18, gl_order_1d=24, pole_matched=True
        )
        all_ms_series[label] = entry
        ms_d["detailed_rows"][label] = rows
        ms_d["precision_cliff_cutoffs_d_phys"][label] = cliff_c
        ms_d["exponential_and_yukawa_fits"][label] = fit_exponential_and_yukawa(entry["distances"], entry["eta"])

    # Also compute unrenormalized m_lat = m_phys * a across (1, 1/2, 1/3, 1/4) for complete Run 1 / Run 2a audit!
    unrenorm_series: dict[str, dict[str, Any]] = {}
    for label, a in (("a_1", 1.0), ("a_half", 0.5), ("a_third", 1.0 / 3.0), ("a_quarter", 0.25)):
        print(f"  [augment] Computing massive Wilson-Dirac (unrenormalized m*a) {label} (a={a:.4f})...", flush=True)
        entry_u, _, _ = _compute_massive_dirac_spacing_curve(
            a, m_phys, d_grid, w_check_ds, n_quad=18, gl_order_1d=24, pole_matched=False
        )
        unrenorm_series[label] = entry_u

    ts_now = datetime.now(timezone.utc).isoformat()
    ms_run1_series = {k: all_ms_series[k] for k in ("a_1", "a_half", "a_third")}
    ms_run2a_series = {k: all_ms_series[k] for k in ("a_half", "a_third", "a_quarter")}
    ms_run1_un = {k: unrenorm_series[k] for k in ("a_1", "a_half", "a_third")}
    ms_run2a_un = {k: unrenorm_series[k] for k in ("a_half", "a_third", "a_quarter")}

    ms_d["run1_preregistered"] = {
        "label": "Run 1 (pre-registered spacings 1, 1/2, 1/3, pole-mass matched m_0 = exp(m*a) - 1)",
        "timestamp_utc": ts_now,
        "spacings": [1.0, 0.5, 1.0 / 3.0],
        "spacing_series": ms_run1_series,
        "a4_evaluation": r8.evaluate_a4_share_fades(ms_run1_series, decay_law="exponential"),
    }
    ms_d["run1_preregistered_unrenormalized"] = {
        "label": "Run 1 (pre-registered spacings 1, 1/2, 1/3, naive bare mass m_lat = m*a)",
        "timestamp_utc": ts_now,
        "spacings": [1.0, 0.5, 1.0 / 3.0],
        "spacing_series": ms_run1_un,
        "a4_evaluation": r8.evaluate_a4_share_fades(ms_run1_un, decay_law="exponential"),
    }
    ms_d["run2a_amended"] = {
        "label": "Run 2a (amended spacings 1/2, 1/3, 1/4, pole-mass matched — FAILS due to O(a) Wilson artifact at g=2)",
        "date": RUN2_REFINEMENT_DATE,
        "timestamp_utc": ts_now,
        "spacings": [0.5, 1.0 / 3.0, 0.25],
        "spacing_series": ms_run2a_series,
        "a4_evaluation": r8.evaluate_a4_share_fades(ms_run2a_series, decay_law="exponential"),
    }
    ms_d["run2a_amended_unrenormalized"] = {
        "label": "Run 2a (amended spacings 1/2, 1/3, 1/4, naive bare mass m_lat = m*a)",
        "date": RUN2_REFINEMENT_DATE,
        "timestamp_utc": ts_now,
        "spacings": [0.5, 1.0 / 3.0, 0.25],
        "spacing_series": ms_run2a_un,
        "a4_evaluation": r8.evaluate_a4_share_fades(ms_run2a_un, decay_law="exponential"),
    }
    ms_d["run2b_exploratory_posthoc"] = {
        "label": "Run 2b (post-hoc exploratory Wilson-refined spacings 1/3, 1/4, 1/5, pole-mass matched — NOT pre-registered)",
        "post_hoc_exploratory_not_preregistered": True,
        "date": RUN2_REFINEMENT_DATE,
        "timestamp_utc": data.get("generated_utc", ts_now),
        "spacings": [1.0 / 3.0, 0.25, 0.2],
        "spacing_series": existing_ms_series,
        "a4_evaluation": ms_d["a4_evaluation"],
    }

    ml_d["primary_amended_run2a_verdict"] = ml_d["run2a_amended"]["a4_evaluation"]["verdict"]
    ml_d["a4_evaluation_tier"] = "tier3_posthoc_exploratory_run2b"
    ms_d["primary_amended_run2a_verdict"] = ms_d["run2a_amended"]["a4_evaluation"]["verdict"]
    ms_d["a4_evaluation_tier"] = "tier3_posthoc_exploratory_run2b"

    print("  [augment] Running fresh held-out distance-grid confirmation for Wilson-Dirac (a=1/3, 1/4, 1/5)...", flush=True)
    fresh = _run_dirac_fresh_heldout_grid(m_phys=m_phys, n_quad=16)
    ml_d["fresh_heldout_grid_confirmation"] = fresh["massless_fresh_grid"]
    ms_d["fresh_heldout_grid_confirmation"] = fresh["massive_fresh_grid"]

    # Explicit post-hoc shifted-window labeling on Lifshitz
    lif = data["lifshitz_anisotropic_3d"]
    lif["post_hoc_exploratory_not_preregistered"] = True
    lif["window_shifted_from_preregistered_1_12"] = True
    lif["axis_x"]["window_phys"] = [2.0, 24.0]
    lif["axis_y"]["window_phys"] = [2.0, 20.0]

    data["run1_vs_run2_comparison"] = _build_three_tier_summary(
        data["massless_scalar_3d"],
        data["massive_scalar_3d"],
        ml_d,
        ms_d,
        lif,
        data["negative_control_fermi_surface_3d"],
    )
    data["augmented_utc"] = ts_now
    validate_area_decay_receipt(data)
    return data


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Round 8 AREA-4: 3D ShareFadesAcross Mutual-Information Decay Fit Across 3 Spacings"
    )
    parser.add_argument("--run-all", action="store_true", help="Run full deterministic AREA-4 campaign")
    parser.add_argument("--smoke", action="store_true", help="Run reduced-quadrature smoke pass")
    parser.add_argument(
        "--augment-massive-dirac-r1-r2a",
        action="store_true",
        help="Preserve existing receipt entries/timestamps and fill massive Dirac Run 1/2a + fresh grid + 3-tier summary",
    )
    parser.add_argument(
        "--json-out",
        default="campaigns/receipts/r8_area_decay_raw.json",
        help="Path for raw deterministic JSON receipt",
    )
    args = parser.parse_args(argv)

    if args.augment_massive_dirac_r1_r2a:
        out_path = Path(args.json_out)
        receipt = augment_receipt_with_massive_dirac_r1_r2a_and_tiers(out_path)
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload, context=str(out_path))
        out_path.write_text(payload, encoding="utf-8")
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        print(f"[AREA-4 AUGMENT COMPLETE] wrote {out_path} ({len(payload)} bytes, sha256={digest})", flush=True)
        return 0

    if not args.run_all and not args.smoke:
        parser.print_help()
        return 0

    receipt = run_all_area4_campaigns(smoke=bool(args.smoke and not args.run_all))
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(payload, context=str(out_path))
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(
        f"[AREA-4 COMPLETE] wrote {out_path} ({len(payload)} bytes, sha256={digest}, "
        f"total_elapsed={receipt['total_elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
