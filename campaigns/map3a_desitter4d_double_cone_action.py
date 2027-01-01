#!/usr/bin/env python3
"""MAP-3a: Mean 4D Benincasa-Dowker Action in a Finite-Curvature de Sitter Double Cone.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, `cloud_cu_spent == 0.0`, zero PII / zero local paths / zero hostnames).

Compares `M(H, tau, rho) = E_rho[S_BD^(4)(C)] / sqrt(rho)` for a Poisson sprinkling in a 4D
flat-slice de Sitter double cone `D(H, tau)` against the exact non-perturbative target
`T(H, tau) = (1/2) int_D R dV + A_waist(H, tau) = (4 pi / H^2) (4 ln cosh(H tau) - tanh^2(H tau))`
matching `PhysProof/Foundations/Pregeometry/FlatFourDimDiamondActionLimit.lean` (at `H = 0`)
and `DeSitterFourDimensionalCurvatureLimit.lean` (at `H > 0`) verbatim.

Three independent computation engines:
  1. Engine 1: Exact SO^+(4, 1)-invariant FP64 Gauss-Legendre quadrature with exact analytical
     cancellation of singular/flat terms (`N_D = 10^2 .. 10^12`, orders 48 / 64 / 96).
  2. Engine 2: Independent direct conformal-coordinate `(t_x, r_x) x (u, v)` quadrature
     (zero shared `g(s, sigma)` or analytical cancellation code) plus direct 3D `(t_y, r_y, cos th)`
     tilted-point check.
  3. Engine 3: Direct local NVIDIA GPU (`libcuda.so.1` PTX 8.0 bit-parallel `and.b64` + `popc.b64`,
     exact IEEE-754 FP64 causal checking, serialized via `fcntl.flock` on `--lock`) Poisson
     sprinklings in 4D `(t, x, y, z)`, evaluating both direct unsmeared (`eps = 1`) and exact
     unbiased `eps`-smeared Rao-Blackwellized action estimators.

Every numerical output is strictly labelled **"computed, not proved"** (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator, Sequence

from campaigns.desitter4d_sprinkling_variance import (
    LocalPtxGpuEngine,
    bitparallel_count_intervals_stdlib,
    desitter4_time_cdf_antideriv,
    exact_expected_bd4_const_one,
    f4_smear_weight,
    gauss_legendre_nodes_weights,
    invert_desitter4_sigma_for_volume,
    invert_desitter4_time_cdf,
    summarize_samples,
)
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

# ---------------------------------------------------------------------------
# Constants & Pre-Registered Fail-Closed Thresholds
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
SCHEMA_MAP3A_RECEIPT: str = "physproof-map3a-desitter4d-double-cone/v1"
MAP3A_EPISTEMIC_BANNER: str = "computed, not proved"
MAP3A_EPISTEMIC_CODE: str = "computed_not_proved"
MAP3A_PROTOCOL_PATH: str = "docs/research/2026-12-31_map3a_double_cone_plan.md"
MAP3A_PROTOCOL_COMMIT: str = "78ec01eb8e3e50898e100cc22dc7c67a353225e5"

BD4_ELEM_COEFF: float = 4.0 / math.sqrt(6.0)

PRIMARY_H_TAU_VALUES: tuple[tuple[str, float], ...] = (
    ("flat_H0.0", 0.0),
    ("ds_H0.3", 0.3),
    ("ds_H0.6", 0.6),
    ("ds_H1.0", 1.0),
    ("ds_H1.2", 1.2),
)

DENSITY_LADDER_ND: tuple[float, ...] = (
    1e2,
    1e3,
    1e4,
    1e5,
    1e6,
    1e7,
    1e8,
    1e9,
    1e10,
    1e11,
    1e12,
)

ENGINE2_CROSSCHECK_ND: tuple[float, ...] = (1e2, 1e3, 1e4, 1e5, 1e6)

# Pre-registered gate thresholds (matching 2026-12-31_map3a_double_cone_plan.md)
GATE_V1_MAX_FLAT_REL_ERR: float = 1e-10
GATE_V2_MAX_ORDER_REL_DIFF: float = 1e-8
GATE_V3_MAX_COORD_REL_DIFF_LE1E5: float = 1e-5
GATE_V3_MAX_COORD_REL_DIFF_1E6: float = 1e-4
GATE_V4_MAX_FP64_REL_DIFF: float = 1e-12
GATE_V5_MAX_MC_Z: float = 3.5
GATE_V5_MAX_HIGH_SNR_REL_ERR: float = 0.01
GATE_V6_MAX_SCALE_COV_DIFF: float = 1e-10
GATE_V6_MAX_CHAIN6_TIP_DIFF: float = 1e-4

AGREE_MAX_RAW_REL_ERR: float = 1e-3
AGREE_MAX_EXTRAP_REL_ERR: float = 1e-4
AGREE_TAIL_SHRINK_FACTOR: float = 0.25
DISAGREE_MIN_SHIFT_REL_ERR: float = 5e-3
DISAGREE_STABILIZE_REL_DIFF: float = 1e-3
DISAGREE_DIVERGE_GROWTH_FRAC: float = 0.10

VALID_VERDICTS: frozenset[str] = frozenset({"AGREE", "DISAGREE", "INCONCLUSIVE"})


class Map3aValidationError(ValueError):
    """Fail-closed validation error for MAP-3a protocol, parity, or receipt checks."""


# ---------------------------------------------------------------------------
# Exact 4D de Sitter Double Cone Geometry & Analytical Targets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DoubleConeGeometry:
    name: str
    H: float
    tau: float
    p0: float
    x0: float
    sigma_d: float
    volume: float
    bulk_eh: float
    waist_area: float
    target_total: float
    first_order_total: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "H": self.H,
            "tau": self.tau,
            "H_tau": self.H * self.tau,
            "p0": self.p0,
            "x0": self.x0,
            "sigma_d": self.sigma_d,
            "volume": self.volume,
            "bulk_eh": self.bulk_eh,
            "waist_area": self.waist_area,
            "target_total": self.target_total,
            "first_order_total": self.first_order_total,
            "bulk_to_waist_ratio": (self.bulk_eh / self.waist_area) if self.waist_area > 0.0 else 0.0,
        }


def _log_cosh(x: float) -> float:
    ax = abs(x)
    if ax < 1.0:
        sh = math.sinh(ax)
        return 0.5 * math.log1p(sh * sh)
    return ax + math.log1p(math.exp(-2.0 * ax)) - math.log(2.0)


def make_double_cone_geometry(
    name: str,
    H: float,
    tau: float,
    *,
    p0: float | None = None,
    x0: float | None = None,
) -> DoubleConeGeometry:
    """Build exact 4D de Sitter (or flat `H = 0`) double-cone geometry matching `PhysProof`."""
    if H < 0.0:
        raise ValueError(f"H must be >= 0, got {H}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if H == 0.0:
        p0_val = -tau if p0 is None else float(p0)
        x0_val = tau if x0 is None else float(x0)
        if abs((x0_val - p0_val) - 2.0 * tau) > 1e-12 * max(1.0, tau):
            raise ValueError("Flat diamond requires x0 - p0 == 2 * tau")
        vol = (2.0 * math.pi / 3.0) * (tau ** 4)
        waist = 4.0 * math.pi * (tau ** 2)
        return DoubleConeGeometry(
            name=name,
            H=0.0,
            tau=tau,
            p0=p0_val,
            x0=x0_val,
            sigma_d=0.0,
            volume=vol,
            bulk_eh=0.0,
            waist_area=waist,
            target_total=waist,
            first_order_total=waist,
        )

    ht = H * tau
    if p0 is None and x0 is None:
        p0_val = -math.exp(ht)
        x0_val = -math.exp(-ht)
    elif p0 is not None and x0 is not None:
        p0_val = float(p0)
        x0_val = float(x0)
        if not (p0_val < x0_val < 0.0):
            raise ValueError(f"Require p0 < x0 < 0, got p0={p0_val}, x0={x0_val}")
        tau_from_coords = math.log(p0_val / x0_val) / (2.0 * H)
        if abs(tau_from_coords - tau) > 1e-10 * max(1.0, tau):
            raise ValueError(
                f"Coordinate proper half-time {tau_from_coords} != tau {tau}"
            )
    else:
        raise ValueError("Provide both p0 and x0, or neither")

    sig = math.sinh(ht) ** 2
    th2 = math.tanh(ht) ** 2
    lnc = _log_cosh(ht)
    vol_unit = ds4_unit_volume(sig)
    vol = vol_unit / (H ** 4)
    bulk = 6.0 * (H ** 2) * vol
    waist = (4.0 * math.pi / (H ** 2)) * th2
    target = bulk + waist
    # Independent check against closed formula (4 pi / H^2) (4 ln cosh(Ht) - tanh^2(Ht))
    target_closed = (4.0 * math.pi / (H ** 2)) * (4.0 * lnc - th2)
    if abs(target - target_closed) > 1e-12 * max(1.0, abs(target_closed)):
        raise RuntimeError(f"Geometry target mismatch: {target} vs {target_closed}")
    first_ord = 4.0 * math.pi * (tau ** 2) + (4.0 * math.pi / 3.0) * (H ** 2) * (tau ** 4)
    return DoubleConeGeometry(
        name=name,
        H=H,
        tau=tau,
        p0=p0_val,
        x0=x0_val,
        sigma_d=sig,
        volume=vol,
        bulk_eh=bulk,
        waist_area=waist,
        target_total=target,
        first_order_total=first_ord,
    )


def default_geometry_suite() -> list[DoubleConeGeometry]:
    suite = [make_double_cone_geometry(name, ht, 1.0) for name, ht in PRIMARY_H_TAU_VALUES]
    suite.append(
        make_double_cone_geometry(
            "chain6_anchor",
            1.0,
            0.5 * math.log(2.0),
            p0=-2.0,
            x0=-1.0,
        )
    )
    return suite


# ---------------------------------------------------------------------------
# Engine 1: Exact SO^+(4, 1)-Invariant FP64 Quadrature (Pure Stdlib)
# ---------------------------------------------------------------------------
def layer_kernel(xi: float) -> float:
    """Exact 4D Benincasa-Dowker layer kernel `(1 - 9 xi + 8 xi^2 - 4/3 xi^3) exp(-xi)`."""
    if xi > 720.0:
        return 0.0
    return (1.0 - 9.0 * xi + 8.0 * xi * xi - (4.0 / 3.0) * xi * xi * xi) * math.exp(-xi)


def ds4_unit_volume(sigma: float) -> float:
    """Cancellation-free `v(sigma) = (4 pi / 3) (log(1 + sigma) - sigma / (1 + sigma))`."""
    if sigma <= 0.0:
        return 0.0
    if sigma < 1e-4:
        # Exact alternating series: sum_{k=2}^9 (-1)^k ((k-1)/k) sigma^k
        s2 = sigma * sigma
        series = s2 * (
            0.5
            - (2.0 / 3.0) * sigma
            + 0.75 * s2
            - 0.8 * s2 * sigma
            + (5.0 / 6.0) * s2 * s2
            - (6.0 / 7.0) * s2 * s2 * sigma
            + 0.875 * s2 * s2 * s2
        )
        return (4.0 * math.pi / 3.0) * series
    return (4.0 * math.pi / 3.0) * (math.log1p(sigma) - sigma / (1.0 + sigma))


def ds4_unit_volume_deriv(sigma: float) -> float:
    """Exact derivative `v'(sigma) = (4 pi / 3) * sigma / (1 + sigma)^2`."""
    if sigma <= 0.0:
        return 0.0
    d = 1.0 + sigma
    return (4.0 * math.pi / 3.0) * sigma / (d * d)


def ds4_volume_ratio_u(s: float) -> float:
    """Exact `u(s) = v(s) / ((2 pi / 3) s^2) = 1 - (4/3) s + (3/2) s^2 - ...`."""
    if s <= 0.0:
        return 1.0
    if s < 1e-4:
        return (
            1.0
            - (4.0 / 3.0) * s
            + 1.5 * s * s
            - 1.6 * (s ** 3)
            + (5.0 / 3.0) * (s ** 4)
            - (12.0 / 7.0) * (s ** 5)
            + 1.75 * (s ** 6)
        )
    return 2.0 * (math.log1p(s) - s / (1.0 + s)) / (s * s)


def _compute_ra_taylor_coeffs() -> tuple[float, ...]:
    """Exact rational coefficients of `R_A(s) = (1 + s)^{-2} u(s)^{-1/2} - (1 - 4/3 s)` for s^2..s^8."""
    from fractions import Fraction

    deg = 9
    # u(s) = sum_{m=0}^{deg} (-1)^m * 2(m+1)/(m+2) * s^m
    u = [Fraction((-1) ** m * 2 * (m + 1), m + 2) for m in range(deg + 1)]
    # Compute w(s) = u(s)^{-1/2} via binomial expansion of (1 + delta)^{-1/2}
    # delta = u(s) - 1
    delta = [Fraction(0)] + u[1:]
    w = [Fraction(0)] * (deg + 1)
    w[0] = Fraction(1)
    # Binomial coeff C(-1/2, k)
    binom = Fraction(1)
    d_pow = [Fraction(0)] * (deg + 1)
    d_pow[0] = Fraction(1)
    for k in range(1, deg + 1):
        binom = binom * (Fraction(-1, 2) - (k - 1)) / k
        nxt = [Fraction(0)] * (deg + 1)
        for i in range(deg + 1):
            if d_pow[i] == 0:
                continue
            for j in range(1, deg + 1 - i):
                nxt[i + j] += d_pow[i] * delta[j]
        d_pow = nxt
        for i in range(deg + 1):
            w[i] += binom * d_pow[i]
    # Multiply by (1 + s)^{-2} = sum_{j>=0} (-1)^j (j+1) s^j
    inv_sq = [Fraction((-1) ** j * (j + 1)) for j in range(deg + 1)]
    pa = [Fraction(0)] * (deg + 1)
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            pa[i + j] += w[i] * inv_sq[j]
    assert pa[0] == Fraction(1)
    assert pa[1] == Fraction(-4, 3)
    return tuple(float(pa[k]) for k in range(2, deg + 1))


_RA_COEFFS: tuple[float, ...] = _compute_ra_taylor_coeffs()


def ds4_g_density(s: float, sigma_p: float) -> float:
    """Exact SO^+(4, 1) invariant density `g(s, sigma_p)` for `0 <= s <= sigma_p`."""
    if s <= 0.0:
        return 4.0 * math.pi * sigma_p / (1.0 + sigma_p)
    if s >= sigma_p:
        return 0.0
    x = s / sigma_p
    rat = (sigma_p - s) * (sigma_p + s + 2.0 * s * sigma_p) / (sigma_p * (1.0 + sigma_p))
    if 1.0 - x < 1e-2:
        log_ratio = math.log1p((1.0 - x) / (x * (1.0 + sigma_p)))
    else:
        log_ratio = math.log((sigma_p * (1.0 + s)) / (s * (1.0 + sigma_p)))
    return 4.0 * math.pi * (rat - 2.0 * s * (1.0 + s) * log_ratio)


def ds4_delta_g_regularized(s: float, sigma_p: float, v0: float) -> float:
    """Cancellation-free `Delta g_reg(s, sigma_p) = O(s^2 ln(1/s))` for exact `L_1` evaluation."""
    if s <= 0.0:
        return 0.0
    sp1 = 1.0 + sigma_p
    g0 = 4.0 * math.pi * sigma_p / sp1
    s1 = 1.0 + s
    s1_sq = s1 * s1
    s2 = s * s
    log_sp = math.log(sigma_p / sp1)

    u = ds4_volume_ratio_u(s)
    if s < 1e-3:
        # Horner evaluation of R_A(s) = s^2 (c2 + c3 s + ... + c9 s^7)
        acc = 0.0
        for c in reversed(_RA_COEFFS):
            acc = acc * s + c
        ra = s2 * acc
    else:
        ra = 1.0 / (s1_sq * math.sqrt(u)) - 1.0 + (4.0 / 3.0) * s

    # Exact cancellation-free assembly of all O(s^2) and O(s^2 ln s) pieces:
    # 1. Rational quadratic piece from g(s, sigma_p)
    t_quad = -4.0 * math.pi * ((1.0 + 2.0 * sigma_p) / (sigma_p * sp1)) * s2
    # 2. Exact difference of s^1 matched coefficient times (s - s/(1+s)^2)
    c1_match = 4.0 * math.pi * ((10.0 / 3.0) * (sigma_p / sp1) - 2.0 * log_sp)
    t_s1_rem = c1_match * (s2 * (2.0 + s) / s1_sq)
    # 3. Remaining -8 pi s^2 ln(sigma'/(1+sigma')) and -8 pi s(1+s) ln(1+s) from g(s, sigma')
    t_g_log = -8.0 * math.pi * s2 * log_sp - 8.0 * math.pi * s * s1 * math.log1p(s)
    # 4. Exact cancellation of +8 pi s (1+s) ln s - 8 pi s (1+s)^{-2} ln s
    t_lns = 8.0 * math.pi * s2 * ((3.0 + 3.0 * s + s2) / s1_sq) * math.log(s)
    # 5. -g(0, sigma') * R_A(s)
    t_ra = -g0 * ra
    # 6. +(3 / sqrt(v0)) * sqrt(v(s)) * v'(s)
    vs = (2.0 * math.pi / 3.0) * s2 * u
    vp = (4.0 * math.pi / 3.0) * s / s1_sq
    t_sqrtv = (3.0 / math.sqrt(v0)) * math.sqrt(vs) * vp
    # 7. -4 pi s (1+s)^{-2} ln(u(s))
    t_lnu = -4.0 * math.pi * (s / s1_sq) * math.log(u)

    return t_quad + t_s1_rem + t_g_log + t_lns + t_ra + t_sqrtv + t_lnu


def _psi_neg_half(xi: float) -> float:
    """Exact `int_0^xi t^{-1/2} layerKernel(t) dt`."""
    if xi <= 0.0 or xi > 720.0:
        return 0.0
    return math.sqrt(xi) * (2.0 - (14.0 / 3.0) * xi + (4.0 / 3.0) * xi * xi) * math.exp(-xi)


def _phi_zero(xi: float) -> float:
    """Exact `int_0^xi layerKernel(t) dt`."""
    if xi <= 0.0 or xi > 720.0:
        return 0.0
    return xi * (1.0 - 4.0 * xi + (4.0 / 3.0) * xi * xi) * math.exp(-xi)


def ds4_inner_L1(sigma_p: float, rho1: float, *, order: int = 64) -> float:
    """Exact `-E[B_{rho1}^{(4)}(1)(x)]` at H = 1 for a point at invariant `sigma_p = sigma(p, x)`."""
    if sigma_p <= 0.0:
        return BD4_ELEM_COEFF * math.sqrt(rho1)
    v0 = ds4_unit_volume(sigma_p)
    xi0 = rho1 * v0
    gl_x, gl_w = gauss_legendre_nodes_weights(order)

    # Analytical cancellation terms (exact identity for all sigma_p > 0, rho1 > 0)
    sp1 = 1.0 + sigma_p
    a_neg_half = math.sqrt(6.0 * math.pi) * (sigma_p / sp1) - 3.0 * math.sqrt(v0)
    a_zero = 3.0 * (
        (10.0 / 3.0) * (sigma_p / sp1)
        + math.log((3.0 * v0 / (2.0 * math.pi)) * ((sp1 / sigma_p) ** 2))
    )
    if xi0 > 720.0:
        analytic_part = 0.0
    else:
        analytic_part = (
            math.exp(-xi0)
            - a_neg_half * math.sqrt(rho1) * _psi_neg_half(xi0)
            - a_zero * _phi_zero(xi0)
        )

    # Upper support cutoff where exp(-rho1 * v(s)) < 1e-304
    if xi0 > 710.0:
        s_cut = min(sigma_p, invert_desitter4_sigma_for_volume(710.0 / rho1, H=1.0))
    else:
        s_cut = sigma_p

    s_bl = 1.0 / math.sqrt(rho1)
    raw_edges = [0.0, s_cut]
    for mult in (1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.6, 1.5, 3.5, 8.0, 20.0, 50.0):
        pt = s_bl * mult
        if 0.0 < pt < s_cut:
            raw_edges.append(pt)
    if s_cut > 1e-3 and 1e-3 < s_cut:
        raw_edges.append(1e-3)
    edges = sorted(set(raw_edges))

    reg_int = 0.0
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        sub = 0.0
        for gx, gw in zip(gl_x, gl_w):
            s = mid + half * gx
            xi = rho1 * ds4_unit_volume(s)
            if xi > 720.0:
                continue
            sub += gw * ds4_delta_g_regularized(s, sigma_p, v0) * layer_kernel(xi)
        reg_int += half * sub

    return BD4_ELEM_COEFF * math.sqrt(rho1) * (analytic_part - rho1 * reg_int)


def flat_action_bracket_lean(n_d: float, tau: float, *, order: int = 96) -> float:
    """Exact `FlatFourDimDiamondActionLimit.lean` scaled mean action `M(0, tau, rho)`."""
    if n_d <= 0.0:
        return 0.0
    vol = (2.0 * math.pi / 3.0) * (tau ** 4)
    root_n = math.sqrt(n_d)
    gl_x, gl_w = gauss_legendre_nodes_weights(order)
    raw_edges = [0.0, root_n]
    for pt in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0, 100.0, 500.0, 5000.0, 5e4, 5e5):
        if pt < root_n:
            raw_edges.append(pt)
    edges = sorted(set(raw_edges))

    integ = 0.0
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        sub = 0.0
        for gx, gw in zip(gl_x, gl_w):
            u = mid + half * gx
            u2 = u * u
            if u < 1e-6:
                kern = 1.0 - 0.5 * u2 + (u2 * u2) / 6.0
            else:
                kern = -math.expm1(-u2) / u2
            fac = 1.0 - u / root_n
            sub += gw * kern * fac * fac
        integ += half * sub

    return BD4_ELEM_COEFF * math.sqrt(vol) * (3.0 * integ)


def exact_double_cone_action_engine1(
    geom: DoubleConeGeometry,
    n_d: float,
    *,
    order: int = 64,
) -> float:
    """Engine 1: Primary exact SO^+(4, 1)-invariant FP64 quadrature for `M(H, tau, rho)`."""
    if n_d <= 0.0:
        return 0.0
    if geom.H == 0.0:
        # Flat limit of the exact SO^+(4, 1) formula:
        # L_flat(s') = (4/sqrt(6)) sqrt(rho_s) exp(-(2pi/3) rho_s s'^2) integrated against g_flat(s', 1)
        # where rho_s = (3 / (2 pi)) * n_d and g_flat(x, 1) = 4 pi (1 - x^2 - 2 x ln(1/x)) * tau^2
        rho_s = (3.0 / (2.0 * math.pi)) * n_d
        x_bl = 1.0 / math.sqrt(rho_s)
        gl_x, gl_w = gauss_legendre_nodes_weights(order)
        raw_edges = [0.0, 1.0]
        for mult in (1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0, 50.0):
            pt = x_bl * mult
            if 0.0 < pt < 1.0:
                raw_edges.append(pt)
        edges = sorted(set(raw_edges))
        integ = 0.0
        for i in range(len(edges) - 1):
            a, b = edges[i], edges[i + 1]
            half = 0.5 * (b - a)
            mid = 0.5 * (a + b)
            sub = 0.0
            for gx, gw in zip(gl_x, gl_w):
                x = mid + half * gx
                xi = n_d * x * x
                if xi > 720.0:
                    continue
                g_flat = 4.0 * math.pi * (1.0 - x * x + 2.0 * x * math.log(x))
                sub += gw * g_flat * math.exp(-xi)
            integ += half * sub
        return (BD4_ELEM_COEFF * math.sqrt(rho_s) * (geom.tau ** 2)) * integ

    sig_d = geom.sigma_d
    v1_d = ds4_unit_volume(sig_d)
    rho1 = n_d / v1_d
    sig_bl = 1.0 / math.sqrt(rho1)
    gl_x, gl_w = gauss_legendre_nodes_weights(order)

    raw_edges = [0.0, sig_d]
    for mult in (
        1e-4,
        1e-3,
        1e-2,
        0.05,
        0.2,
        0.6,
        1.5,
        3.5,
        8.0,
        20.0,
        60.0,
        200.0,
        1000.0,
        5000.0,
        2.5e4,
        1e5,
        1e6,
        1e7,
    ):
        pt = sig_bl * mult
        if 0.0 < pt < sig_d:
            raw_edges.append(pt)
    # Also add macro geometry subdivisions so bulk g(sigma', sigma_d) is resolved cleanly
    for frac in (0.1, 0.25, 0.5, 0.75):
        raw_edges.append(sig_d * frac)
    edges = sorted(set(raw_edges))

    outer_int = 0.0
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        sub = 0.0
        for gx, gw in zip(gl_x, gl_w):
            sp = mid + half * gx
            sub += gw * ds4_g_density(sp, sig_d) * ds4_inner_L1(sp, rho1, order=order)
        outer_int += half * sub

    return outer_int / (geom.H * geom.H)


# ---------------------------------------------------------------------------
# Engine 2: Independent Direct Conformal-Coordinate Quadrature (Zero Shared Reduction)
# ---------------------------------------------------------------------------
def _direct_uv_inner_L(rho: float, H: float, p0_eq: float, x0_eq: float, *, order: int = 32) -> float:
    """Direct 2D `(u, v)` null-coordinate evaluation of `-E[B_rho^(4)(1)(x)]` (no `g(s, sigma)`)."""
    L = x0_eq - p0_eq
    gl_x, gl_w = gauss_legendre_nodes_weights(order)
    v_edges = sorted(
        set(
            [0.0, L]
            + [L * f for f in (1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5) if 0.0 < L * f < L]
        )
    )
    vol_pref = 4.0 * math.pi / (3.0 * (H ** 4))
    h4 = H ** 4
    kern_int = 0.0
    for iv in range(len(v_edges) - 1):
        va, vb = v_edges[iv], v_edges[iv + 1]
        vhalf = 0.5 * (vb - va)
        vmid = 0.5 * (vb + va)
        for gx, gw in zip(gl_x, gl_w):
            v = vmid + vhalf * gx
            wv = vhalf * gw
            u_char = min(v, 5.0 * (H * H * x0_eq * x0_eq) / (math.sqrt(rho) * max(v, 1e-14)))
            u_edges = sorted(
                set(
                    [
                        0.0,
                        min(v, u_char * 0.05),
                        min(v, u_char * 0.25),
                        min(v, u_char),
                        min(v, u_char * 4.0),
                        min(v, u_char * 16.0),
                        min(v, u_char * 64.0),
                        v,
                    ]
                )
            )
            for iu in range(len(u_edges) - 1):
                ua, ub = u_edges[iu], u_edges[iu + 1]
                if ub <= ua:
                    continue
                uhalf = 0.5 * (ub - ua)
                umid = 0.5 * (ub + ua)
                acc = 0.0
                for ux, uw in zip(gl_x, gl_w):
                    u = umid + uhalf * ux
                    t = x0_eq - 0.5 * (u + v)
                    sig = (u * v) / (4.0 * t * x0_eq)
                    if sig < 1e-4:
                        vol = (H ** -4) * ds4_unit_volume(sig)
                    else:
                        vol = vol_pref * (math.log1p(sig) - sig / (1.0 + sig))
                    xi = rho * vol
                    if xi > 720.0:
                        continue
                    dv_du = (0.5 * math.pi) * ((v - u) ** 2) / (h4 * (t ** 4))
                    acc += uw * dv_du * layer_kernel(xi)
                kern_int += wv * uhalf * acc
    return BD4_ELEM_COEFF * math.sqrt(rho) * (1.0 - rho * kern_int)


def _direct_uv_inner_L_batch_np(
    rho: float,
    H: float,
    sig_arr: Any,
    *,
    order: int = 20,
) -> Any:
    """Vectorized FP64 direct 2D `(u, v)` null-coordinate evaluation of `-E[B_rho^(4)(1)(x)]`.

    Shares ZERO `g(s, sigma)` or `Delta g_reg` code with Engine 1.
    """
    import numpy as np

    sig_arr = np.asarray(sig_arr, dtype=np.float64)
    out = np.empty_like(sig_arr)
    pos = sig_arr > 0.0
    out[~pos] = BD4_ELEM_COEFF * math.sqrt(rho)
    if not np.any(pos):
        return out

    sigs = sig_arr[pos]
    # Upright equivalent diamond (-a_eq, 0) -> (-1, 0) has L = a_eq - 1
    a_eq = 1.0 + 2.0 * sigs + 2.0 * np.sqrt(sigs * (1.0 + sigs))
    L_arr = a_eq - 1.0
    gl_x_t, gl_w_t = gauss_legendre_nodes_weights(order)
    gl_x = np.asarray(gl_x_t, dtype=np.float64)
    gl_w = np.asarray(gl_w_t, dtype=np.float64)

    v_fracs = np.asarray([0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0], dtype=np.float64)
    u_mults = np.asarray([0.0, 0.05, 0.25, 1.0, 4.0, 16.0, 64.0], dtype=np.float64)
    vol_pref = 4.0 * math.pi / (3.0 * (H ** 4))
    h4 = H ** 4
    n_pts = len(sigs)
    res_pos = np.empty(n_pts, dtype=np.float64)

    # Process in chunks to keep memory footprint tiny and cache-hot
    chunk = 64
    for c0 in range(0, n_pts, chunk):
        c1 = min(n_pts, c0 + chunk)
        L_c = L_arr[c0:c1]  # (B,)
        B = c1 - c0
        kern_int = np.zeros(B, dtype=np.float64)

        for iv in range(len(v_fracs) - 1):
            va = L_c * v_fracs[iv]
            vb = L_c * v_fracs[iv + 1]
            vhalf = 0.5 * (vb - va)  # (B,)
            vmid = 0.5 * (vb + va)   # (B,)
            # v: (B, K)
            v = vmid[:, None] + vhalf[:, None] * gl_x[None, :]
            wv = vhalf[:, None] * gl_w[None, :]
            u_char = np.minimum(v, 5.0 * (H * H) / (math.sqrt(rho) * np.maximum(v, 1e-14)))
            # Build monotone u_edges (B, K, M)
            # Edges: u_mults * u_char clamped to v, plus v itself
            u_e = np.empty((B, order, len(u_mults) + 1), dtype=np.float64)
            for im, mval in enumerate(u_mults):
                u_e[:, :, im] = np.minimum(v, u_char * mval)
            u_e[:, :, -1] = v

            for iu in range(len(u_mults)):
                ua = u_e[:, :, iu]
                ub = u_e[:, :, iu + 1]
                uhalf = 0.5 * (ub - ua)  # (B, K)
                if not np.any(uhalf > 0.0):
                    continue
                umid = 0.5 * (ub + ua)
                # u: (B, K, K)
                u = umid[:, :, None] + uhalf[:, :, None] * gl_x[None, None, :]
                v3 = v[:, :, None]
                t = -1.0 - 0.5 * (u + v3)
                sig_yx = (u * v3) / (-4.0 * t)
                # Cancellation-free volume for small sig_yx
                small = sig_yx < 1e-4
                vol = np.empty_like(sig_yx)
                if np.any(small):
                    sm = sig_yx[small]
                    sm2 = sm * sm
                    vol[small] = vol_pref * sm2 * (
                        0.5 - (2.0 / 3.0) * sm + 0.75 * sm2 - 0.8 * sm2 * sm
                    )
                if np.any(~small):
                    lg = sig_yx[~small]
                    vol[~small] = vol_pref * (np.log1p(lg) - lg / (1.0 + lg))
                xi = rho * vol
                alive = xi <= 720.0
                lk = np.zeros_like(xi)
                if np.any(alive):
                    xa = xi[alive]
                    lk[alive] = (1.0 - 9.0 * xa + 8.0 * xa * xa - (4.0 / 3.0) * xa * xa * xa) * np.exp(-xa)
                dv_du = (0.5 * math.pi) * ((v3 - u) ** 2) / (h4 * (t ** 4))
                acc_u = np.sum(gl_w[None, None, :] * dv_du * lk, axis=2)  # (B, K)
                kern_int += np.sum(wv * uhalf * acc_u, axis=1)

        res_pos[c0:c1] = BD4_ELEM_COEFF * math.sqrt(rho) * (1.0 - rho * kern_int)

    out[pos] = res_pos
    return out


def exact_double_cone_action_engine2(
    geom: DoubleConeGeometry,
    n_d: float,
    *,
    outer_order: int = 16,
    inner_order: int = 20,
) -> float:
    """Engine 2: Direct conformal `(t_x, r_x)` outer x direct `(u, v)` inner quadrature.

    Shares ZERO `g(s, sigma)` or `Delta g_reg` code with Engine 1.
    """
    if geom.H <= 0.0:
        return flat_action_bracket_lean(n_d, geom.tau, order=96)
    import numpy as np

    rho = n_d / geom.volume
    H = geom.H
    p0, x0 = geom.p0, geom.x0
    tw = 0.5 * (p0 + x0)
    h4 = H ** 4
    gl_x, gl_w = gauss_legendre_nodes_weights(outer_order)

    t_edges_lo = sorted(
        set(
            [p0, tw]
            + [
                p0 + (tw - p0) * f
                for f in (1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5)
                if 0.0 < f < 1.0
            ]
        )
    )
    t_edges_hi = sorted(
        set(
            [tw, x0]
            + [
                tw + (x0 - tw) * f
                for f in (1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 0.85)
                if 0.0 < f < 1.0
            ]
        )
    )

    delta_char_scale = (H * H * abs(p0 * tw)) / math.sqrt(rho)
    all_sigs: list[float] = []
    all_weights: list[float] = []

    # Lower half: t_x in (p0, tw), r_x = (t_x - p0) - delta, delta in (0, t_x - p0)
    for it in range(len(t_edges_lo) - 1):
        ta, tb = t_edges_lo[it], t_edges_lo[it + 1]
        thalf = 0.5 * (tb - ta)
        tmid = 0.5 * (ta + tb)
        for gx_t, gw_t in zip(gl_x, gl_w):
            tx = tmid + thalf * gx_t
            wt_t = (thalf * gw_t) / (h4 * (tx ** 4))
            rmax = tx - p0
            d_bl = min(rmax, delta_char_scale / max(rmax, 1e-12))
            d_edges = sorted(
                set(
                    [0.0, rmax]
                    + [
                        d_bl * m
                        for m in (0.05, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)
                        if 0.0 < d_bl * m < rmax
                    ]
                )
            )
            for id_i in range(len(d_edges) - 1):
                da, db = d_edges[id_i], d_edges[id_i + 1]
                dhalf = 0.5 * (db - da)
                dmid = 0.5 * (da + db)
                for gx_r, gw_r in zip(gl_x, gl_w):
                    delta = dmid + dhalf * gx_r
                    rx = rmax - delta
                    s2 = (tx - p0) ** 2 - rx * rx
                    all_sigs.append(s2 / (4.0 * p0 * tx))
                    all_weights.append(wt_t * (dhalf * gw_r) * (4.0 * math.pi * rx * rx))

    # Upper half: t_x in (tw, x0), r_x in (0, x0 - t_x)
    for it in range(len(t_edges_hi) - 1):
        ta, tb = t_edges_hi[it], t_edges_hi[it + 1]
        thalf = 0.5 * (tb - ta)
        tmid = 0.5 * (ta + tb)
        for gx_t, gw_t in zip(gl_x, gl_w):
            tx = tmid + thalf * gx_t
            wt_t = (thalf * gw_t) / (h4 * (tx ** 4))
            rmax = x0 - tx
            # Distance from past light cone at r_x = rmax is 2(tx - tw); cluster near rmax too
            d_edge_past = 2.0 * (tx - tw)
            d_bl_hi = min(rmax, max(d_edge_past, delta_char_scale / max(tx - p0, 1e-12)))
            gap_edges = sorted(
                set(
                    [0.0, rmax]
                    + [
                        rmax - d_bl_hi * m
                        for m in (0.05, 0.25, 1.0, 4.0, 16.0)
                        if 0.0 < rmax - d_bl_hi * m < rmax
                    ]
                    + [
                        rmax * f
                        for f in (0.2, 0.5, 0.8, 0.95, 0.99)
                        if 0.0 < f < 1.0
                    ]
                )
            )
            for ir in range(len(gap_edges) - 1):
                ra, rb = gap_edges[ir], gap_edges[ir + 1]
                rhalf = 0.5 * (rb - ra)
                rmid = 0.5 * (ra + rb)
                for gx_r, gw_r in zip(gl_x, gl_w):
                    rx = rmid + rhalf * gx_r
                    s2 = (tx - p0) ** 2 - rx * rx
                    all_sigs.append(s2 / (4.0 * p0 * tx))
                    all_weights.append(wt_t * (rhalf * gw_r) * (4.0 * math.pi * rx * rx))

    sig_np = np.asarray(all_sigs, dtype=np.float64)
    w_np = np.asarray(all_weights, dtype=np.float64)
    L_np = _direct_uv_inner_L_batch_np(rho, H, sig_np, order=inner_order)
    return float(np.sum(w_np * L_np))


def direct_3d_tilted_point_check(
    H: float,
    p0: float,
    tx: float,
    rx: float,
    rho: float,
    *,
    n_t: int = 32,
    n_r: int = 32,
    n_mu: int = 16,
) -> dict[str, float]:
    """Direct 3D `(s, r, cos theta)` integral over a TILTED past diamond (ZERO boost used)."""
    L_x = tx - p0
    if not (0.0 < rx < L_x):
        raise ValueError("Require 0 < rx < tx - p0")
    gl_mu_x, gl_mu_w = gauss_legendre_nodes_weights(n_mu)
    gl_s_x, gl_s_w = gauss_legendre_nodes_weights(n_t)
    gl_r_x, gl_r_w = gauss_legendre_nodes_weights(n_r)

    h4 = H ** 4
    s1 = 0.5 * (L_x - rx)
    s2_c = 0.5 * (L_x + rx)
    s_rem_eq_rx = L_x - rx
    s_edges = sorted(
        set(
            [0.0, s1, s2_c, s_rem_eq_rx, L_x]
            + [s1 * f for f in (0.005, 0.02, 0.1, 0.35, 0.7)]
            + [s1 + (s2_c - s1) * f for f in (0.25, 0.5, 0.75)]
            + [s2_c + (L_x - s2_c) * f for f in (0.25, 0.5, 0.75)]
        )
    )

    vol_int = 0.0
    kern_int = 0.0
    for is_i in range(len(s_edges) - 1):
        sa, sb = s_edges[is_i], s_edges[is_i + 1]
        if sb <= sa:
            continue
        shalf = 0.5 * (sb - sa)
        smid = 0.5 * (sa + sb)
        for gs_x, gs_w in zip(gl_s_x, gl_s_w):
            s = smid + shalf * gs_x
            ty = tx - s
            if ty <= p0 or ty >= tx:
                continue
            rem = L_x - s
            inv_t4 = 1.0 / (h4 * (ty ** 4))

            # Piecewise-smooth radial intervals where mu_max(r) is smooth:
            # 1) Full sphere (mu in [-1, 1]): r in (0, min(s, rem - rx)) when rem > rx
            # 2) Spherical cap (mu in [-1, (rem^2 - r^2 - rx^2)/(2 r rx)]):
            #    r in (max(0, abs(rem - rx)), min(s, rem + rx))
            r_segs: list[tuple[float, float, bool]] = []
            if rem > rx:
                r_full_hi = min(s, rem - rx)
                if r_full_hi > 0.0:
                    r_segs.append((0.0, r_full_hi, True))
                r_cap_lo = r_full_hi
            else:
                r_cap_lo = rx - rem
            r_cap_hi = min(s, rem + rx)
            if r_cap_hi > r_cap_lo:
                r_segs.append((r_cap_lo, r_cap_hi, False))

            sub_r_v = 0.0
            sub_r_k = 0.0
            for ra, rb, full_sph in r_segs:
                rhalf = 0.5 * (rb - ra)
                rmid = 0.5 * (rb + ra)
                acc_v = 0.0
                acc_k = 0.0
                for gr_x, gr_w in zip(gl_r_x, gl_r_w):
                    r = rmid + rhalf * gr_x
                    s2_val = s * s - r * r
                    if s2_val <= 0.0:
                        continue
                    mu_hi = 1.0 if full_sph else max(-1.0, min(1.0, (rem * rem - r * r - rx * rx) / (2.0 * r * rx)))
                    if mu_hi <= -1.0:
                        continue
                    mhalf = 0.5 * (mu_hi + 1.0)
                    mmid = 0.5 * (mu_hi - 1.0)
                    # Explicit 3D mu quadrature over [-1, mu_hi]
                    mu_sum = 0.0
                    for gm_x, gm_w in zip(gl_mu_x, gl_mu_w):
                        _mu = mmid + mhalf * gm_x
                        if r * r + rx * rx + 2.0 * r * rx * _mu <= rem * rem + 1e-12:
                            mu_sum += gm_w
                    solid_ang = 2.0 * math.pi * mhalf * mu_sum
                    sig_yx = s2_val / (4.0 * ty * tx)
                    vol_yx = ds4_unit_volume(sig_yx) / h4
                    jac = solid_ang * r * r
                    acc_v += gr_w * jac
                    xi = rho * vol_yx
                    if xi <= 720.0:
                        acc_k += gr_w * jac * layer_kernel(xi)
                sub_r_v += rhalf * acc_v
                sub_r_k += rhalf * acc_k

            vol_int += shalf * gs_w * inv_t4 * sub_r_v
            kern_int += shalf * gs_w * inv_t4 * sub_r_k

    sig_px = ((tx - p0) ** 2 - rx * rx) / (4.0 * p0 * tx)
    vol_exact = ds4_unit_volume(sig_px) / h4
    L_direct = BD4_ELEM_COEFF * math.sqrt(rho) * (1.0 - rho * kern_int)
    L_engine1 = (H * H) * ds4_inner_L1(sig_px, rho / h4, order=64)
    return {
        "sigma_px": sig_px,
        "vol_direct_3d": vol_int,
        "vol_exact": vol_exact,
        "vol_rel_diff": abs(vol_int - vol_exact) / max(1e-30, abs(vol_exact)),
        "L_direct_3d": L_direct,
        "L_engine1": L_engine1,
        "L_rel_diff": abs(L_direct - L_engine1) / max(1e-30, abs(L_engine1)),
    }


# ---------------------------------------------------------------------------
# Engine 3: Local RTX 5090 Bit-Parallel IEEE-754 FP64 Poisson Monte Carlo
# ---------------------------------------------------------------------------
@contextmanager
def _gpu_lock(lock_path: Path | None) -> Iterator[None]:
    fd = None
    if lock_path is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = lock_path.open("a+")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        if fd is not None:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            fd.close()


def sample_double_cone_stdlib(
    geom: DoubleConeGeometry,
    rho: float,
    rng: random.Random,
    *,
    fixed_n: int | None = None,
) -> list[tuple[float, float, float, float]]:
    """Pure-stdlib exact Poisson sprinkling in `D(H, tau)` (both `H = 0` and `H > 0`)."""
    from campaigns.desitter4d_sprinkling_variance import _sample_poisson

    n_pts = int(fixed_n) if fixed_n is not None else _sample_poisson(rho * geom.volume, rng)
    pts: list[tuple[float, float, float, float]] = []
    if geom.H == 0.0:
        tau = geom.tau
        for _ in range(n_pts):
            # Marginal density in flat diamond: proportional to (tau - |t|)^3 on (-tau, tau)
            u = rng.random()
            if u < 0.5:
                t = -tau + tau * ((2.0 * u) ** 0.25)
            else:
                t = tau - tau * ((2.0 * (1.0 - u)) ** 0.25)
            r_max = tau - abs(t)
            r = r_max * (rng.random() ** (1.0 / 3.0))
            cos_th = 2.0 * rng.random() - 1.0
            sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
            phi = 2.0 * math.pi * rng.random()
            pts.append((t, r * sin_th * math.cos(phi), r * sin_th * math.sin(phi), r * cos_th))
    else:
        p0, x0 = geom.p0, geom.x0
        for _ in range(n_pts):
            t = invert_desitter4_time_cdf(rng.random(), p0=p0, x0=x0)
            r_max = min(t - p0, x0 - t)
            r = r_max * (rng.random() ** (1.0 / 3.0))
            cos_th = 2.0 * rng.random() - 1.0
            sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
            phi = 2.0 * math.pi * rng.random()
            pts.append((t, r * sin_th * math.cos(phi), r * sin_th * math.sin(phi), r * cos_th))
    pts.sort(key=lambda pt: pt[0])
    return pts


def _sample_double_cone_np(
    geom: DoubleConeGeometry,
    rho: float,
    rng: Any,
    *,
    fixed_n: int | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Fast vectorized exact IEEE-754 FP64 Poisson sampler for `D(H, tau)` (lazy numpy)."""
    import numpy as np

    n = int(fixed_n) if fixed_n is not None else int(rng.poisson(rho * geom.volume))
    if n <= 0:
        z = np.empty(0, dtype=np.float64)
        return z, z, z, z

    if geom.H == 0.0:
        tau = geom.tau
        u = rng.random(n, dtype=np.float64)
        t = np.where(
            u < 0.5,
            -tau + tau * np.power(2.0 * u, 0.25),
            tau - tau * np.power(2.0 * (1.0 - u), 0.25),
        )
        r_max = tau - np.abs(t)
    else:
        p0, x0 = geom.p0, geom.x0
        tm = 0.5 * (p0 + x0)
        f_lo_p0 = desitter4_time_cdf_antideriv(p0, p0)
        f_lo_tm = desitter4_time_cdf_antideriv(tm, p0)
        f_hi_x0 = desitter4_time_cdf_antideriv(x0, x0)
        f_hi_tm = desitter4_time_cdf_antideriv(tm, x0)
        w_lo = f_lo_tm - f_lo_p0
        w_hi = f_hi_tm - f_hi_x0
        w_tot = w_lo + w_hi

        u = rng.random(n, dtype=np.float64)
        target = u * w_tot
        t = np.empty(n, dtype=np.float64)

        def cdf_vec(tv: Any, a: float) -> Any:
            return np.log(-tv) + 3.0 * a / tv - 1.5 * (a * a) / (tv * tv) + (a ** 3) / (3.0 * tv ** 3)

        mask_lo = target <= w_lo
        if np.any(mask_lo):
            tgt = target[mask_lo]
            lo = np.full_like(tgt, p0)
            hi = np.full_like(tgt, tm)
            guess = np.clip(
                p0 + (tm - p0) * np.power(np.clip(tgt / w_lo, 0.0, 1.0), 0.25),
                p0 + 1e-13,
                tm - 1e-13,
            )
            for _ in range(20):
                val = (cdf_vec(guess, p0) - f_lo_p0) - tgt
                lo = np.where(val < 0.0, guess, lo)
                hi = np.where(val >= 0.0, guess, hi)
                deriv = ((guess - p0) ** 3) / (guess ** 4)
                step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
                guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
            t[mask_lo] = guess

        mask_hi = ~mask_lo
        if np.any(mask_hi):
            rem = target[mask_hi] - w_lo
            lo = np.full_like(rem, tm)
            hi = np.full_like(rem, x0)
            guess = np.clip(
                x0 - (x0 - tm) * np.power(np.clip((w_hi - rem) / w_hi, 0.0, 1.0), 0.25),
                tm + 1e-13,
                x0 - 1e-13,
            )
            for _ in range(20):
                val = (f_hi_tm - cdf_vec(guess, x0)) - rem
                lo = np.where(val < 0.0, guess, lo)
                hi = np.where(val >= 0.0, guess, hi)
                deriv = ((x0 - guess) ** 3) / (guess ** 4)
                step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
                guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
            t[mask_hi] = guess

        r_max = np.minimum(t - p0, x0 - t)

    r = r_max * np.cbrt(rng.random(n, dtype=np.float64))
    cos_th = 2.0 * rng.random(n, dtype=np.float64) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * math.pi * rng.random(n, dtype=np.float64)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th

    order = np.argsort(t, kind="mergesort")
    return (
        np.ascontiguousarray(t[order], dtype=np.float64),
        np.ascontiguousarray(x[order], dtype=np.float64),
        np.ascontiguousarray(y[order], dtype=np.float64),
        np.ascontiguousarray(z[order], dtype=np.float64),
    )


def eval_scaled_bd4_action_from_hist(
    n_elements: int,
    hist: Sequence[int] | dict[int, int],
    rho: float,
    eps: float = 1.0,
) -> float:
    """Return `S_{BD, eps}^{(4)}(C) / sqrt(rho)` matching `FlatFourDimDiamondActionLimit.lean`!

    Exact Poisson-thinning identity:
        `E_rho[S_{BD, eps}^{(4)}(C) / sqrt(rho)] == E_{eps * rho}[S_{BD, 1}^{(4)}(C) / sqrt(eps * rho)]`.
    Note: Does NOT include the extra factor of 2 from `ehActionOn = int R dV`; this is directly
    `S_BD^(4) / sqrt(rho) -> (1/2) int_D R dV + A_waist`.
    """
    if rho <= 0.0:
        raise ValueError(f"rho must be > 0, got {rho}")
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must lie in (0, 1], got {eps}")
    total = 0.0
    comp = 0.0
    items = hist.items() if isinstance(hist, dict) else enumerate(hist)
    for n, cnt in items:
        if cnt == 0:
            continue
        w = f4_smear_weight(n, eps)
        if w == 0.0:
            continue
        term = float(cnt) * w
        t = total + term
        comp += (total - t) + term if abs(total) >= abs(term) else (term - t) + total
        total = t
    weighted = total + comp
    s_bd_eps = (BD4_ELEM_COEFF * math.sqrt(eps)) * (float(n_elements) - eps * weighted)
    return s_bd_eps / math.sqrt(rho)


def _eval_scaled_bd4_action_np(n_elements: int, hist: Any, rho: float, eps: float) -> float:
    import numpy as np

    nz = np.nonzero(hist)[0]
    if len(nz) == 0:
        return (BD4_ELEM_COEFF * math.sqrt(eps) * float(n_elements)) / math.sqrt(rho)
    cnts = hist[nz].astype(np.float64)
    ws = np.array([f4_smear_weight(int(k), eps) for k in nz], dtype=np.float64)
    weighted = float(np.sum(cnts * ws))
    return ((BD4_ELEM_COEFF * math.sqrt(eps)) * (float(n_elements) - eps * weighted)) / math.sqrt(rho)


# ---------------------------------------------------------------------------
# Pure-Stdlib Asymptotic Extrapolation & Pre-Registered Verdict Rule
# ---------------------------------------------------------------------------
def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Exact pure-stdlib Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-24:
            raise ValueError("Singular normal equations in asymptotic fit")
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            fac = mat[r][col]
            for j in range(col, n + 1):
                mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def fit_asymptotic_model(
    points: Sequence[tuple[float, float]],
    *,
    basis: str = "log_sqrt_3param",
) -> dict[str, Any]:
    """Fit continuum limit `L` on `(N_D, M(N_D))` pairs using pure-stdlib OLS.

    Supported bases:
      - `log_sqrt_3param`: `M(N) = L + c1 * ln(N)/sqrt(N) + c2 / sqrt(N)` (pre-registered primary)
      - `log_sqrt_2param`: `M(N) = L + c1 * ln(N)/sqrt(N)`
      - `quartic_4param`:  `M(N) = L + c0 * N^{-1/4} + c1 * ln(N)/sqrt(N) + c2 / sqrt(N)`
    """
    rows: list[tuple[list[float], float]] = []
    for n_d, m_val in points:
        if n_d <= 0.0 or not math.isfinite(m_val):
            raise ValueError(f"Invalid point ({n_d}, {m_val})")
        sn = math.sqrt(n_d)
        ln_n = math.log(n_d)
        if basis == "log_sqrt_3param":
            feats = [1.0, ln_n / sn, 1.0 / sn]
        elif basis == "log_sqrt_2param":
            feats = [1.0, ln_n / sn]
        elif basis == "quartic_4param":
            feats = [1.0, n_d ** -0.25, ln_n / sn, 1.0 / sn]
        else:
            raise ValueError(f"Unknown asymptotic basis: {basis!r}")
        rows.append((feats, float(m_val)))
    p = len(rows[0][0])
    if len(rows) < p:
        raise ValueError(f"Need >= {p} points for {basis}, got {len(rows)}")

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for fv, y in rows:
        for i in range(p):
            xty[i] += fv[i] * y
            for j in range(p):
                xtx[i][j] += fv[i] * fv[j]
    coef = _solve_linear_system(xtx, xty)
    preds = [sum(c * x for c, x in zip(coef, fv)) for fv, _ in rows]
    res = [y - pr for (_, y), pr in zip(rows, preds)]
    max_abs_res = max(abs(r) for r in res)
    rms_res = math.sqrt(sum(r * r for r in res) / len(res))
    return {
        "basis": basis,
        "n_points": len(rows),
        "limit_L": coef[0],
        "coefficients": coef,
        "max_abs_residual": max_abs_res,
        "rms_residual": rms_res,
    }


def compute_preregistered_verdict(
    geometry_summaries: dict[str, dict[str, Any]],
    gates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic implementation of the pre-registered AGREE / DISAGREE / INCONCLUSIVE rule."""
    gate_ids = ("V1_flat_exact", "V2_order_convergence", "V3_engine2_coord", "V4_gpu_oracle", "V5_gpu_mc", "V6_scale_chain6")
    failed_gates = [g for g in gate_ids if not (isinstance(gates.get(g), dict) and gates[g].get("passed") is True)]
    if failed_gates:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"verification_gates_failed:{','.join(failed_gates)}",
            "failed_gates": failed_gates,
            "per_geometry": {},
        }

    required_names = [name for name, _ in PRIMARY_H_TAU_VALUES] + ["chain6_anchor"]
    missing = [n for n in required_names if n not in geometry_summaries]
    if missing:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"missing_geometries:{','.join(missing)}",
            "failed_gates": [],
            "per_geometry": {},
        }

    all_agree = True
    any_disagree = False
    disagree_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    per_geom: dict[str, dict[str, Any]] = {}

    for gname in required_names:
        gs = geometry_summaries[gname]
        target = float(gs["geometry"]["target_total"])
        by_nd = {float(row["N_D"]): float(row["engine1_order64"]) for row in gs["density_ladder"]}
        m1e8 = by_nd[1e8]
        m1e10 = by_nd[1e10]
        m1e12 = by_nd[1e12]
        d1e8 = abs(m1e8 - target) / target
        d1e10 = abs(m1e10 - target) / target
        d1e12 = abs(m1e12 - target) / target
        extrap_L = float(gs["extrapolation_primary"]["limit_L"])
        d_extrap = abs(extrap_L - target) / target

        tail_monotone = (
            d1e12 < 1e-6
            or (d1e12 < AGREE_TAIL_SHRINK_FACTOR * d1e10 and d1e10 < AGREE_TAIL_SHRINK_FACTOR * d1e8)
        )
        g_agree = (
            d1e12 < AGREE_MAX_RAW_REL_ERR
            and tail_monotone
            and d_extrap < AGREE_MAX_EXTRAP_REL_ERR
        )

        # Check DISAGREE criteria on curved geometries
        is_curved = float(gs["geometry"]["H"]) > 0.0
        stabilized = (
            abs(m1e12 - m1e10) / max(1e-30, abs(m1e12)) < DISAGREE_STABILIZE_REL_DIFF
            and abs(extrap_L - m1e12) / max(1e-30, abs(m1e12)) < DISAGREE_STABILIZE_REL_DIFF
        )
        shifted_disagree = is_curved and stabilized and (d_extrap > DISAGREE_MIN_SHIFT_REL_ERR)
        diverging_disagree = (
            is_curved
            and abs(m1e10) > abs(m1e8) * (1.0 + DISAGREE_DIVERGE_GROWTH_FRAC)
            and abs(m1e12) > abs(m1e10) * (1.0 + DISAGREE_DIVERGE_GROWTH_FRAC)
        )

        per_geom[gname] = {
            "delta_1e8": d1e8,
            "delta_1e10": d1e10,
            "delta_1e12": d1e12,
            "delta_extrap": d_extrap,
            "tail_monotone": tail_monotone,
            "agree_criteria_met": g_agree,
            "disagree_shifted": shifted_disagree,
            "disagree_diverging": diverging_disagree,
        }
        if shifted_disagree or diverging_disagree:
            any_disagree = True
            disagree_reasons.append(
                f"{gname}:{'shifted' if shifted_disagree else 'diverging'}(d1e12={d1e12:.4e},d_ext={d_extrap:.4e})"
            )
        if not g_agree:
            all_agree = False
            inconclusive_reasons.append(
                f"{gname}(d1e12={d1e12:.4e},d_ext={d_extrap:.4e},mono={tail_monotone})"
            )

    if any_disagree:
        return {
            "verdict": "DISAGREE",
            "reason": "; ".join(disagree_reasons),
            "failed_gates": [],
            "per_geometry": per_geom,
        }
    if all_agree:
        return {
            "verdict": "AGREE",
            "reason": "all_6_geometries_converge_to_exact_bulk_plus_waist_target",
            "failed_gates": [],
            "per_geometry": per_geom,
        }
    return {
        "verdict": "INCONCLUSIVE",
        "reason": "; ".join(inconclusive_reasons),
        "failed_gates": [],
        "per_geometry": per_geom,
    }


# ---------------------------------------------------------------------------
# Fail-Closed Receipt Validator (Guarded by guard_mutation.py)
# ---------------------------------------------------------------------------
def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def validate_map3a_receipt(doc: dict[str, Any]) -> list[str]:
    """Fail-closed validation of a MAP-3a double-cone campaign raw receipt JSON."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA_MAP3A_RECEIPT:
        errs.append(f"invalid_schema:{doc.get('schema')!r}")
    if doc.get("kernel_authority") != 0:
        errs.append(f"nonzero_kernel_authority:{doc.get('kernel_authority')!r}")
    if doc.get("epistemic_label") != MAP3A_EPISTEMIC_BANNER:
        errs.append(f"invalid_epistemic_label:{doc.get('epistemic_label')!r}")
    if doc.get("epistemic_code") != MAP3A_EPISTEMIC_CODE:
        errs.append(f"invalid_epistemic_code:{doc.get('epistemic_code')!r}")
    if float(doc.get("cloud_cu_spent", -1.0)) != 0.0:
        errs.append(f"nonzero_cloud_cu:{doc.get('cloud_cu_spent')!r}")
    proto_sha = str(doc.get("protocol_commit", "")).strip()
    if len(proto_sha) < 7 or proto_sha != MAP3A_PROTOCOL_COMMIT:
        errs.append(f"invalid_protocol_commit:{proto_sha!r}")

    if _count_nonfinite(doc) != 0 or int(doc.get("nonfinite_count", 1)) != 0:
        errs.append("nonfinite_values_detected")

    gates = doc.get("gates", {})
    if not isinstance(gates, dict):
        errs.append("gates_missing")
    else:
        g1 = gates.get("V1_flat_exact", {})
        if not isinstance(g1, dict) or g1.get("passed") is not True or float(g1.get("max_rel_err", 1.0)) >= GATE_V1_MAX_FLAT_REL_ERR:
            errs.append(f"gate_V1_failed:{g1.get('max_rel_err') if isinstance(g1, dict) else None!r}")
        g2 = gates.get("V2_order_convergence", {})
        if not isinstance(g2, dict) or g2.get("passed") is not True or float(g2.get("max_rel_diff", 1.0)) >= GATE_V2_MAX_ORDER_REL_DIFF:
            errs.append(f"gate_V2_failed:{g2.get('max_rel_diff') if isinstance(g2, dict) else None!r}")
        g3 = gates.get("V3_engine2_coord", {})
        if (
            not isinstance(g3, dict)
            or g3.get("passed") is not True
            or float(g3.get("max_rel_diff_le1e5", 1.0)) >= GATE_V3_MAX_COORD_REL_DIFF_LE1E5
            or float(g3.get("max_rel_diff_1e6", 1.0)) >= GATE_V3_MAX_COORD_REL_DIFF_1E6
        ):
            errs.append("gate_V3_failed")
        g4 = gates.get("V4_gpu_oracle", {})
        if (
            not isinstance(g4, dict)
            or g4.get("passed") is not True
            or int(g4.get("max_int_diff", -1)) != 0
            or float(g4.get("max_rel_fp64_diff", 1.0)) > GATE_V4_MAX_FP64_REL_DIFF
        ):
            errs.append("gate_V4_failed")
        g5 = gates.get("V5_gpu_mc", {})
        if (
            not isinstance(g5, dict)
            or g5.get("passed") is not True
            or float(g5.get("max_abs_z", 999.0)) > GATE_V5_MAX_MC_Z
            or float(g5.get("max_high_snr_rel_err", 999.0)) > GATE_V5_MAX_HIGH_SNR_REL_ERR
        ):
            errs.append("gate_V5_failed")
        g6 = gates.get("V6_scale_chain6", {})
        if (
            not isinstance(g6, dict)
            or g6.get("passed") is not True
            or float(g6.get("max_scale_cov_rel_diff", 1.0)) >= GATE_V6_MAX_SCALE_COV_DIFF
            or float(g6.get("max_chain6_tip_rel_diff", 1.0)) >= GATE_V6_MAX_CHAIN6_TIP_DIFF
        ):
            errs.append("gate_V6_failed")

    verdict_val = doc.get("verdict")
    if verdict_val not in VALID_VERDICTS:
        errs.append(f"invalid_verdict:{verdict_val!r}")
    elif isinstance(gates, dict) and isinstance(doc.get("geometries"), dict):
        recomputed = compute_preregistered_verdict(doc["geometries"], gates)
        if recomputed["verdict"] != verdict_val:
            errs.append(
                f"verdict_mismatch:claimed={verdict_val!r},recomputed={recomputed['verdict']!r}"
            )

    serialized = json.dumps(doc, sort_keys=True, ensure_ascii=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"receipt_pii_detected:{pii[0]}")
    return errs


def assert_valid_map3a_receipt(doc: dict[str, Any]) -> None:
    errs = validate_map3a_receipt(doc)
    if errs:
        raise Map3aValidationError(f"MAP-3a receipt validation failed: {'; '.join(errs)}")


# ---------------------------------------------------------------------------
# Full Campaign Runner (0.00 CU, Local RTX 5090 + Pure-Stdlib Quadrature)
# ---------------------------------------------------------------------------
def run_map3a_campaign(
    *,
    lock_path: Path | None = None,
    out_json: Path | None = None,
    seed: int = 20261231,
    n_mc_unsmeared: int = 600,
    n_mc_smeared_realizations: int = 200,
    n_mc_smeared_pts: int = 40000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full pre-registered MAP-3a campaign and validate all gates V1-V6."""
    import numpy as np

    t_start = time.monotonic()
    suite = default_geometry_suite()
    geoms_by_name = {g.name: g for g in suite}

    # -----------------------------------------------------------------------
    # Stage 1: Engine 1 (Orders 48, 64, 96) across all 6 geometries x 11 N_D
    # -----------------------------------------------------------------------
    t_e1 = time.monotonic()
    geom_results: dict[str, dict[str, Any]] = {}
    max_flat_rel_err = 0.0
    max_order_rel_diff = 0.0

    for g in suite:
        ladder_rows: list[dict[str, Any]] = []
        for n_d in DENSITY_LADDER_ND:
            rho = n_d / g.volume
            m48 = exact_double_cone_action_engine1(g, n_d, order=48)
            m64 = exact_double_cone_action_engine1(g, n_d, order=64)
            m96 = exact_double_cone_action_engine1(g, n_d, order=96)
            ord_diff = abs(m64 - m96) / max(1e-30, abs(m96))
            max_order_rel_diff = max(max_order_rel_diff, ord_diff)
            rel_to_target = (m64 - g.target_total) / g.target_total
            row: dict[str, Any] = {
                "N_D": n_d,
                "rho": rho,
                "engine1_order48": m48,
                "engine1_order64": m64,
                "engine1_order96": m96,
                "order64_vs_96_rel_diff": ord_diff,
                "rel_err_to_target": rel_to_target,
                "abs_rel_err_to_target": abs(rel_to_target),
            }
            if g.H == 0.0:
                m_lean = flat_action_bracket_lean(n_d, g.tau, order=96)
                f_err = abs(m64 - m_lean) / max(1e-30, abs(m_lean))
                max_flat_rel_err = max(max_flat_rel_err, f_err)
                row["flat_lean_exact"] = m_lean
                row["flat_vs_lean_rel_err"] = f_err
            ladder_rows.append(row)

        tail_8_12 = [(r["N_D"], r["engine1_order64"]) for r in ladder_rows if r["N_D"] >= 1e8]
        tail_7_12 = [(r["N_D"], r["engine1_order64"]) for r in ladder_rows if r["N_D"] >= 1e7]
        tail_9_12 = [(r["N_D"], r["engine1_order64"]) for r in ladder_rows if r["N_D"] >= 1e9]

        ext_primary = fit_asymptotic_model(tail_8_12, basis="log_sqrt_3param")
        ext_2param = fit_asymptotic_model(tail_8_12, basis="log_sqrt_2param")
        ext_4param = fit_asymptotic_model(tail_8_12, basis="quartic_4param")
        ext_7_12 = fit_asymptotic_model(tail_7_12, basis="log_sqrt_3param")
        ext_9_12 = fit_asymptotic_model(tail_9_12, basis="log_sqrt_3param")

        geom_results[g.name] = {
            "geometry": g.to_dict(),
            "density_ladder": ladder_rows,
            "extrapolation_primary": ext_primary,
            "extrapolation_sensitivity": {
                "log_sqrt_2param_1e8_1e12": ext_2param,
                "quartic_4param_1e8_1e12": ext_4param,
                "log_sqrt_3param_1e7_1e12": ext_7_12,
                "log_sqrt_3param_1e9_1e12": ext_9_12,
            },
        }
        if verbose:
            r12 = ladder_rows[-1]
            print(
                f"[MAP-3a E1] {g.name:<14} target={g.target_total:10.6f} "
                f"M(1e12)={r12['engine1_order64']:10.6f} (rel={r12['rel_err_to_target']:+.3e}) "
                f"L_ext={ext_primary['limit_L']:10.6f} (rel={(ext_primary['limit_L']-g.target_total)/g.target_total:+.3e}) "
                f"ord64/96={r12['order64_vs_96_rel_diff']:.2e}",
                flush=True,
            )
    e1_wall_s = time.monotonic() - t_e1

    # -----------------------------------------------------------------------
    # Stage 2: Gate V6 (Scale covariance + CHAIN-6 tip parity) & Engine 2
    # -----------------------------------------------------------------------
    t_e2 = time.monotonic()
    g_c6 = geoms_by_name["chain6_anchor"]
    g_c6_rescaled = make_double_cone_geometry("chain6_tau1", 0.5 * math.log(2.0), 1.0)
    max_scale_cov_diff = 0.0
    scale_cov_rows: list[dict[str, Any]] = []
    for n_d in (1e2, 1e4, 1e6, 1e8, 1e10, 1e12):
        m_a = exact_double_cone_action_engine1(g_c6, n_d, order=64) * (g_c6.H ** 2)
        m_b = exact_double_cone_action_engine1(g_c6_rescaled, n_d, order=64) * (g_c6_rescaled.H ** 2)
        rel = abs(m_a - m_b) / max(1e-30, abs(m_a))
        max_scale_cov_diff = max(max_scale_cov_diff, rel)
        scale_cov_rows.append({"N_D": n_d, "H2M_chain6": m_a, "H2M_tau1": m_b, "rel_diff": rel})

    # Coordinate shift check: p0 = -exp(2 H tau), x0 = -1 vs symmetric p0 = -exp(H tau), x0 = -exp(-H tau)
    g_h1_shift = make_double_cone_geometry("ds_H1.0_shifted", 1.0, 1.0, p0=-math.exp(2.0), x0=-1.0)
    shift_m_sym = exact_double_cone_action_engine2(geoms_by_name["ds_H1.0"], 1e4, outer_order=14, inner_order=18)
    shift_m_shf = exact_double_cone_action_engine2(g_h1_shift, 1e4, outer_order=14, inner_order=18)
    coord_shift_rel_diff = abs(shift_m_sym - shift_m_shf) / max(1e-30, abs(shift_m_sym))

    # CHAIN-6 exact tip expectation parity at sigma = 1/8, rho = 1e3..1e6
    max_chain6_tip_diff = 0.0
    chain6_tip_rows: list[dict[str, Any]] = []
    for rho_c6 in (1e3, 1e4, 1e5, 1e6):
        op_ref = exact_expected_bd4_const_one(rho_c6, H=1.0, p0=-2.0, x0=-1.0, order=64)
        op_e1 = -ds4_inner_L1(0.125, rho_c6, order=64)
        rel = abs(op_e1 - op_ref) / max(1e-30, abs(op_ref))
        max_chain6_tip_diff = max(max_chain6_tip_diff, rel)
        chain6_tip_rows.append({"rho": rho_c6, "chain6_ref": op_ref, "engine1_neg_L1": op_e1, "rel_diff": rel})

    # Engine 2: Direct conformal-coordinate quadrature cross-check
    engine2_rows: list[dict[str, Any]] = []
    max_e2_le1e5 = 0.0
    max_e2_1e6 = 0.0
    for gname in ("ds_H0.3", "ds_H0.6", "ds_H1.0", "ds_H1.2"):
        g = geoms_by_name[gname]
        by_nd = {r["N_D"]: r["engine1_order64"] for r in geom_results[gname]["density_ladder"]}
        for n_d in ENGINE2_CROSSCHECK_ND:
            m_e1 = by_nd[n_d]
            m_e2 = exact_double_cone_action_engine2(g, n_d, outer_order=14, inner_order=18)
            rel = abs(m_e2 - m_e1) / max(1e-30, abs(m_e1))
            if n_d <= 1e5:
                max_e2_le1e5 = max(max_e2_le1e5, rel)
            else:
                max_e2_1e6 = max(max_e2_1e6, rel)
            engine2_rows.append(
                {"geometry": gname, "N_D": n_d, "engine1": m_e1, "engine2_coord": m_e2, "rel_diff": rel}
            )
            if verbose:
                print(
                    f"[MAP-3a E2] {gname:<10} N_D={n_d:7.0e} E1={m_e1:10.6f} E2={m_e2:10.6f} rel={rel:.2e}",
                    flush=True,
                )

    # Engine 2B: Direct 3D tilted-point check (zero boost, zero SO^+(4,1) assumption!)
    g_h1 = geoms_by_name["ds_H1.0"]
    tw_h1 = 0.5 * (g_h1.p0 + g_h1.x0)
    rw_h1 = 0.5 * (g_h1.x0 - g_h1.p0)
    tilted_3d_check = direct_3d_tilted_point_check(
        H=1.0, p0=g_h1.p0, tx=tw_h1, rx=0.5 * rw_h1, rho=100.0, n_t=36, n_r=36, n_mu=36
    )
    if verbose:
        print(f"[MAP-3a E2B 3D tilted] {tilted_3d_check}", flush=True)
    e2_wall_s = time.monotonic() - t_e2

    # -----------------------------------------------------------------------
    # Stage 3: Engine 3 (Local RTX 5090 Bit-Parallel FP64 Poisson Monte Carlo)
    # -----------------------------------------------------------------------
    t_e3 = time.monotonic()
    mc_results: dict[str, Any] = {
        "unsmeared_N200": {},
        "smeared_N40000": {},
        "smearing_unbiasedness_check": {},
    }
    oracle_cases: list[dict[str, Any]] = []
    max_oracle_int_diff = 0
    max_oracle_fp64_diff = 0.0
    max_mc_abs_z = 0.0
    max_high_snr_rel_err = 0.0
    device_info: dict[str, Any] = {}

    with _gpu_lock(lock_path):
        with LocalPtxGpuEngine() as eng:
            device_info = dict(eng.device_info)
            if verbose:
                print(f"[MAP-3a GPU] PTX ready on {device_info}", flush=True)

            # Gate V4: Bit-exact oracle & pure-FP64 parity across curved & flat geometries
            rng_orc = np.random.default_rng(seed + 101)
            for gname, n_test in (("flat_H0.0", 300), ("ds_H0.6", 300), ("ds_H1.0", 1000), ("ds_H1.2", 300)):
                g = geoms_by_name[gname]
                rho_t = float(n_test) / g.volume
                t, x, y, z = _sample_double_cone_np(g, rho_t, rng_orc, fixed_n=n_test)
                pts = list(zip(t.tolist(), x.tolist(), y.tolist(), z.tolist()))
                ref = bitparallel_count_intervals_stdlib(pts, [False] * len(pts))
                deg_fast = eng.count_tip_outdeg(t, x, y, z, pure_fp64=False)
                deg_pure = eng.count_tip_outdeg(t, x, y, z, pure_fp64=True)
                all_idx = np.arange(len(t), dtype=np.int32)
                cu_hist, _ = eng.count_bitparallel_hist(
                    t, x, y, z,
                    tgt_idx=all_idx,
                    in_k_arr=None,
                    slab_rows=512,
                    max_n_cut=2147483647,
                    four_sigma_safe=-1.0,
                    hist_len=len(t) + 1,
                    want_all=True,
                    want_k=False,
                )
                ref_hist = np.zeros(len(t) + 1, dtype=np.uint64)
                for k_c, v_c in ref["hist_all"].items():
                    ref_hist[k_c] = v_c
                d_deg = int(np.max(np.abs(np.asarray(ref["out_degrees"], dtype=np.int64) - deg_fast.astype(np.int64))))
                d_pure = int(np.max(np.abs(deg_fast.astype(np.int64) - deg_pure.astype(np.int64))))
                d_hist = int(np.max(np.abs(ref_hist.astype(np.int64) - cu_hist.astype(np.int64))))
                max_oracle_int_diff = max(max_oracle_int_diff, d_deg, d_pure, d_hist)
                for eps_t in (1.0, 0.25, 0.025):
                    ref_a = eval_scaled_bd4_action_from_hist(n_test, ref["hist_all"], rho_t, eps=eps_t)
                    gpu_a = _eval_scaled_bd4_action_np(n_test, cu_hist, rho_t, eps=eps_t)
                    rel_a = abs(ref_a - gpu_a) / max(1.0, abs(ref_a))
                    max_oracle_fp64_diff = max(max_oracle_fp64_diff, rel_a)
                oracle_cases.append(
                    {"geometry": gname, "n": n_test, "d_deg": d_deg, "d_pure": d_pure, "d_hist": d_hist}
                )
            # Also verify filtered vs unfiltered bit-exactness at N = n_mc_smeared_pts on ds_H0.3
            g_fp = geoms_by_name["ds_H0.3"]
            rho_fp = float(n_mc_smeared_pts) / g_fp.volume
            cut_fp = int(math.ceil(85.0 / 0.025)) + 100
            lam_fp = float(cut_fp) + 11.0 * math.sqrt(float(cut_fp)) + 65.0
            fsig_fp = 4.0 * invert_desitter4_sigma_for_volume(lam_fp / rho_fp, H=g_fp.H)
            tfp, xfp, yfp, zfp = _sample_double_cone_np(g_fp, rho_fp, rng_orc, fixed_n=n_mc_smeared_pts)
            idx_fp = np.arange(len(tfp), dtype=np.int32)
            h_filt, _ = eng.count_bitparallel_hist(
                tfp, xfp, yfp, zfp, tgt_idx=idx_fp, max_n_cut=cut_fp,
                four_sigma_safe=fsig_fp, hist_len=cut_fp + 2, want_all=True, want_k=False,
            )
            h_unfilt, _ = eng.count_bitparallel_hist(
                tfp, xfp, yfp, zfp, tgt_idx=idx_fp, max_n_cut=cut_fp,
                four_sigma_safe=-1.0, hist_len=cut_fp + 2, want_all=True, want_k=False,
            )
            d_filter = int(np.max(np.abs(h_filt.astype(np.int64) - h_unfilt.astype(np.int64))))
            max_oracle_int_diff = max(max_oracle_int_diff, d_filter)
            oracle_cases.append(
                {"geometry": "ds_H0.3_prefilter_parity", "n": n_mc_smeared_pts, "d_filter_vs_unfiltered": d_filter}
            )
            if verbose:
                print(
                    f"[MAP-3a V4] oracle max_int_diff={max_oracle_int_diff} (filter_diff={d_filter}) "
                    f"max_rel_fp64={max_oracle_fp64_diff:.2e}",
                    flush=True,
                )

            # Part 3A: Direct unsmeared (eps = 1) Poisson sprinklings at N_D = 200 across all 5 geometries
            n_d_unsm = 200.0
            for idx_g, (gname, _) in enumerate(PRIMARY_H_TAU_VALUES):
                g = geoms_by_name[gname]
                rho_u = n_d_unsm / g.volume
                exact_u = exact_double_cone_action_engine1(g, n_d_unsm, order=64)
                rng_u = np.random.default_rng(seed + 1000 + idx_g * 37)
                samples_u: list[float] = []
                for _ in range(n_mc_unsmeared):
                    t, x, y, z = _sample_double_cone_np(g, rho_u, rng_u)
                    n_pts = len(t)
                    if n_pts <= 1:
                        samples_u.append(eval_scaled_bd4_action_from_hist(n_pts, {}, rho_u, eps=1.0))
                        continue
                    all_idx = np.arange(n_pts, dtype=np.int32)
                    cu_hist, _ = eng.count_bitparallel_hist(
                        t, x, y, z,
                        tgt_idx=all_idx,
                        in_k_arr=None,
                        slab_rows=1024,
                        max_n_cut=3,
                        four_sigma_safe=-1.0,
                        hist_len=8,
                        want_all=True,
                        want_k=False,
                    )
                    samples_u.append(_eval_scaled_bd4_action_np(n_pts, cu_hist, rho_u, eps=1.0))
                summ = summarize_samples(samples_u, exact_mean=exact_u)
                summ["N_D"] = n_d_unsm
                summ["eps"] = 1.0
                mc_results["unsmeared_N200"][gname] = summ
                max_mc_abs_z = max(max_mc_abs_z, abs(summ["z_score"]))
                if verbose:
                    print(
                        f"[MAP-3a MC unsm] {gname:<10} N_D=200 M={n_mc_unsmeared} "
                        f"mean={summ['sample_mean']:.4f}±{summ['mean_se']:.4f} exact={exact_u:.4f} z={summ['z_score']:+.2f}",
                        flush=True,
                    )

            # Part 3B: Exact unbiased eps-smeared Rao-Blackwellized GPU MC at N_D = n_mc_smeared_pts
            # Evaluate at eps in {0.025, 0.10, 0.25} -> N_eff in {1e3, 4e3, 1e4} (for N_D = 40000)
            eps_list = (0.025, 0.10, 0.25)
            # For eps = 0.025, f_4(n, 0.025) vanishes to < 1e-30 beyond n = 3200; use max_n_cut = 3500
            max_cut_sm = int(math.ceil(85.0 / min(eps_list))) + 100
            for idx_g, (gname, _) in enumerate(PRIMARY_H_TAU_VALUES):
                g = geoms_by_name[gname]
                rho_sm = float(n_mc_smeared_pts) / g.volume
                rng_sm = np.random.default_rng(seed + 2000 + idx_g * 53)
                # Chernoff-safe monotone-sigma cutoff for curved geometries (disabled for flat H=0)
                if g.H > 0.0:
                    lam_safe = float(max_cut_sm) + 11.0 * math.sqrt(float(max_cut_sm)) + 65.0
                    four_sig = 4.0 * invert_desitter4_sigma_for_volume(lam_safe / rho_sm, H=g.H)
                else:
                    four_sig = -1.0
                per_eps_vals: dict[float, list[float]] = {ep: [] for ep in eps_list}
                t_g0 = time.monotonic()
                for r_i in range(n_mc_smeared_realizations):
                    t, x, y, z = _sample_double_cone_np(g, rho_sm, rng_sm)
                    n_pts = len(t)
                    all_idx = np.arange(n_pts, dtype=np.int32)
                    cu_hist, _ = eng.count_bitparallel_hist(
                        t, x, y, z,
                        tgt_idx=all_idx,
                        in_k_arr=None,
                        slab_rows=0,
                        max_n_cut=max_cut_sm,
                        four_sigma_safe=four_sig,
                        hist_len=max_cut_sm + 2,
                        want_all=True,
                        want_k=False,
                    )
                    for ep in eps_list:
                        per_eps_vals[ep].append(_eval_scaled_bd4_action_np(n_pts, cu_hist, rho_sm, eps=ep))
                g_wall = time.monotonic() - t_g0
                mc_results["smeared_N40000"][gname] = {"wall_s": round(g_wall, 2), "cells": {}}
                for ep in eps_list:
                    n_eff = float(n_mc_smeared_pts) * ep
                    exact_eff = exact_double_cone_action_engine1(g, n_eff, order=64)
                    summ = summarize_samples(per_eps_vals[ep], exact_mean=exact_eff)
                    summ["N_sprinkled"] = n_mc_smeared_pts
                    summ["eps"] = ep
                    summ["N_eff"] = n_eff
                    rel_err = abs(summ["sample_mean"] - exact_eff) / max(1e-30, abs(exact_eff))
                    summ["rel_err_to_exact"] = rel_err
                    mc_results["smeared_N40000"][gname]["cells"][f"eps_{ep:g}"] = summ
                    max_mc_abs_z = max(max_mc_abs_z, abs(summ["z_score"]))
                    if abs(ep - min(eps_list)) < 1e-12:
                        max_high_snr_rel_err = max(max_high_snr_rel_err, rel_err)
                    if verbose:
                        print(
                            f"[MAP-3a MC sm] {gname:<10} N={n_mc_smeared_pts} eps={ep:5.3f} N_eff={n_eff:7.0f} "
                            f"mean={summ['sample_mean']:.5f}±{summ['mean_se']:.5f} exact={exact_eff:.5f} "
                            f"z={summ['z_score']:+.2f} rel={rel_err*100:.3f}%",
                            flush=True,
                        )

            # Part 3C: Free-choice smearing unbiasedness sensitivity check at fixed N_eff = 1000
            # Compare (N=10000, eps=0.10) vs (N=40000, eps=0.025) on ds_H1.0!
            g_sens = geoms_by_name["ds_H1.0"]
            rho_sens = 10000.0 / g_sens.volume
            exact_1e3 = exact_double_cone_action_engine1(g_sens, 1000.0, order=64)
            rng_sens = np.random.default_rng(seed + 9091)
            cut_sens = 950
            lam_sens = float(cut_sens) + 11.0 * math.sqrt(float(cut_sens)) + 65.0
            four_sig_sens = 4.0 * invert_desitter4_sigma_for_volume(lam_sens / rho_sens, H=g_sens.H)
            sens_vals: list[float] = []
            for _ in range(48):
                t, x, y, z = _sample_double_cone_np(g_sens, rho_sens, rng_sens)
                all_idx = np.arange(len(t), dtype=np.int32)
                cu_hist, _ = eng.count_bitparallel_hist(
                    t, x, y, z,
                    tgt_idx=all_idx,
                    in_k_arr=None,
                    slab_rows=0,
                    max_n_cut=cut_sens,
                    four_sigma_safe=four_sig_sens,
                    hist_len=cut_sens + 2,
                    want_all=True,
                    want_k=False,
                )
                sens_vals.append(_eval_scaled_bd4_action_np(len(t), cu_hist, rho_sens, eps=0.10))
            sens_summ = summarize_samples(sens_vals, exact_mean=exact_1e3)
            sens_summ["geometry"] = "ds_H1.0"
            sens_summ["N_sprinkled"] = 10000
            sens_summ["eps"] = 0.10
            sens_summ["N_eff"] = 1000.0
            mc_results["smearing_unbiasedness_check"] = sens_summ
            if verbose:
                print(
                    f"[MAP-3a Sens eps=0.10 N=1e4] mean={sens_summ['sample_mean']:.5f}±{sens_summ['mean_se']:.5f} "
                    f"exact={exact_1e3:.5f} z={sens_summ['z_score']:+.2f}",
                    flush=True,
                )
    e3_wall_s = time.monotonic() - t_e3

    # -----------------------------------------------------------------------
    # Assemble Gates V1-V6, Deterministic Verdict & Fail-Closed Validation
    # -----------------------------------------------------------------------
    gates: dict[str, dict[str, Any]] = {
        "V1_flat_exact": {
            "passed": bool(max_flat_rel_err < GATE_V1_MAX_FLAT_REL_ERR),
            "max_rel_err": max_flat_rel_err,
            "threshold": GATE_V1_MAX_FLAT_REL_ERR,
        },
        "V2_order_convergence": {
            "passed": bool(max_order_rel_diff < GATE_V2_MAX_ORDER_REL_DIFF),
            "max_rel_diff": max_order_rel_diff,
            "threshold": GATE_V2_MAX_ORDER_REL_DIFF,
        },
        "V3_engine2_coord": {
            "passed": bool(
                max_e2_le1e5 < GATE_V3_MAX_COORD_REL_DIFF_LE1E5
                and max_e2_1e6 < GATE_V3_MAX_COORD_REL_DIFF_1E6
            ),
            "max_rel_diff_le1e5": max_e2_le1e5,
            "max_rel_diff_1e6": max_e2_1e6,
            "threshold_le1e5": GATE_V3_MAX_COORD_REL_DIFF_LE1E5,
            "threshold_1e6": GATE_V3_MAX_COORD_REL_DIFF_1E6,
            "tilted_3d_check": tilted_3d_check,
        },
        "V4_gpu_oracle": {
            "passed": bool(max_oracle_int_diff == 0 and max_oracle_fp64_diff <= GATE_V4_MAX_FP64_REL_DIFF),
            "max_int_diff": max_oracle_int_diff,
            "max_rel_fp64_diff": max_oracle_fp64_diff,
            "cases": oracle_cases,
        },
        "V5_gpu_mc": {
            "passed": bool(
                max_mc_abs_z <= GATE_V5_MAX_MC_Z
                and max_high_snr_rel_err <= GATE_V5_MAX_HIGH_SNR_REL_ERR
            ),
            "max_abs_z": max_mc_abs_z,
            "max_high_snr_rel_err": max_high_snr_rel_err,
            "z_threshold": GATE_V5_MAX_MC_Z,
            "high_snr_rel_err_threshold": GATE_V5_MAX_HIGH_SNR_REL_ERR,
        },
        "V6_scale_chain6": {
            "passed": bool(
                max_scale_cov_diff < GATE_V6_MAX_SCALE_COV_DIFF
                and max_chain6_tip_diff < GATE_V6_MAX_CHAIN6_TIP_DIFF
            ),
            "max_scale_cov_rel_diff": max_scale_cov_diff,
            "max_chain6_tip_rel_diff": max_chain6_tip_diff,
            "coord_shift_rel_diff": coord_shift_rel_diff,
            "scale_cov_rows": scale_cov_rows,
            "chain6_tip_rows": chain6_tip_rows,
        },
    }

    verdict_info = compute_preregistered_verdict(geom_results, gates)
    total_wall_s = time.monotonic() - t_start

    receipt: dict[str, Any] = {
        "schema": SCHEMA_MAP3A_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": MAP3A_EPISTEMIC_BANNER,
        "epistemic_code": MAP3A_EPISTEMIC_CODE,
        "cloud_cu_spent": 0.0,
        "protocol_doc": MAP3A_PROTOCOL_PATH,
        "protocol_commit": MAP3A_PROTOCOL_COMMIT,
        "seed": int(seed),
        "python_version": sys.version.split()[0],
        "device_info": device_info,
        "wall_seconds": {
            "engine1_quadrature": round(e1_wall_s, 3),
            "engine2_crosscheck": round(e2_wall_s, 3),
            "engine3_gpu_mc": round(e3_wall_s, 3),
            "total": round(total_wall_s, 3),
        },
        "gates": gates,
        "verdict": verdict_info["verdict"],
        "verdict_detail": verdict_info,
        "geometries": geom_results,
        "engine2_crosscheck_rows": engine2_rows,
        "engine3_gpu_mc": mc_results,
        "nonfinite_count": 0,
    }
    receipt["nonfinite_count"] = _count_nonfinite(receipt)
    assert_valid_map3a_receipt(receipt)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload)
        out_json.write_text(payload, encoding="utf-8")
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if verbose:
            print(
                f"[MAP-3a DONE] verdict={receipt['verdict']} wall={total_wall_s:.2f}s "
                f"out_bytes={len(payload)} sha256={sha}",
                flush=True,
            )
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MAP-3a: Mean 4D Benincasa-Dowker action in 4D de Sitter double cones (0.00 CU)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run full MAP-3a campaign (Engines 1, 2, 3) and write JSON")
    p_run.add_argument(
        "--out",
        default="docs/research/2026-12-31_map3a_double_cone_raw_output.json",
        help="Output JSON receipt path",
    )
    p_run.add_argument("--lock", default="/tmp/physproof-r7-gpu.lock", help="Cooperative GPU lock path")
    p_run.add_argument("--seed", type=int, default=20261231)
    p_run.add_argument("--n-mc-unsmeared", type=int, default=600)
    p_run.add_argument("--n-mc-smeared-realizations", type=int, default=200)
    p_run.add_argument("--n-mc-smeared-pts", type=int, default=40000)

    p_val = sub.add_parser("validate", help="Fail-closed validation of an existing MAP-3a JSON receipt")
    p_val.add_argument("receipt_json", help="Path to raw receipt JSON")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        lock_p = Path(args.lock) if args.lock else None
        run_map3a_campaign(
            lock_path=lock_p,
            out_json=Path(args.out),
            seed=args.seed,
            n_mc_unsmeared=args.n_mc_unsmeared,
            n_mc_smeared_realizations=args.n_mc_smeared_realizations,
            n_mc_smeared_pts=args.n_mc_smeared_pts,
            verbose=True,
        )
        return 0
    if args.cmd == "validate":
        doc = json.loads(Path(args.receipt_json).read_text(encoding="utf-8"))
        assert_valid_map3a_receipt(doc)
        print(f"MAP-3a receipt VALID: verdict={doc['verdict']} schema={doc['schema']}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
