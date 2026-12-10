"""Stage 1 Grammar, Gauge-Anomaly & Positivity Firewall (bit-exact mirror of Contract.lean).

Uses `BasisGen v1.0.4` (MIT, zero deps) for dim-6 SMEFT operator enumeration and
exact integer arithmetic mirroring `PhysProof/Targets/TheoryCerts/Contract.lean`:
  - Signed SU(3)_C representation `su3_rep in {1, 3, -3}` (distinguishing 3 from 3bar)
    and SU(2)_L dimension `su2_dim in {1, 2}` (closing higher-irrep silent-zero gaps);
  - All 6 SM gauge/gravitational/Witten anomalies (including cubic `[SU(3)_C]^3 == 0`);
  - All 6 extra `U(1)'` gauge, mixed, and gravitational anomalies over exact `6 * Q'`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WeylFermionSpec:
    su3_rep: int      # 1 = singlet, +3 = fundamental 3, -3 = antifundamental 3bar
    su2_dim: int      # 1 = singlet, 2 = doublet
    y6: int           # 6 * Y exact integer
    q_prime_6: int = 0  # 6 * Q' exact integer (0 for SM-only / leptoquarks)

    @property
    def su3_dim(self) -> int:
        return -self.su3_rep if self.su3_rep < 0 else self.su3_rep


@dataclass(frozen=True)
class PositivitySpec:
    c_hh: int
    c_wwww: int
    c_ll: int
    c_hq: int


@dataclass(frozen=True)
class ScaledMeasurement:
    center: int
    half_width: int


@dataclass(frozen=True)
class VectorZPrimeUvParams:
    g_1e4: int      # 10^4 * g_eff exact integer
    m_gev: int      # M_Z' in GeV (>= 1000 for multi-TeV regime)
    scale_1e4: int  # round((g_eff / M_TeV)^2 * 10^4)


@dataclass(frozen=True)
class TheoryCertSpec:
    theory_id: str
    fermions: tuple[WeylFermionSpec, ...]
    positivity: PositivitySpec
    muon_delta_amu_1e12: int
    n_nu_1e4: int


# Exact active baselines matching PhysProof/Targets/TheoryCerts/Contract.lean
WP25_MUON_RESIDUAL_1E12 = ScaledMeasurement(center=385, half_width=637)
PDG2026_NNU_1E4 = ScaledMeasurement(center=29963, half_width=74)

SM_ONE_GEN_FERMIONS: tuple[WeylFermionSpec, ...] = (
    WeylFermionSpec(su3_rep=3, su2_dim=2, y6=1),    # Q_L   (3,    2, Y = +1/6)
    WeylFermionSpec(su3_rep=-3, su2_dim=1, y6=-4),  # u_R^c (3bar, 1, Y = -2/3)
    WeylFermionSpec(su3_rep=-3, su2_dim=1, y6=2),   # d_R^c (3bar, 1, Y = +1/3)
    WeylFermionSpec(su3_rep=1, su2_dim=2, y6=-3),   # L_L   (1,    2, Y = -1/2)
    WeylFermionSpec(su3_rep=1, su2_dim=1, y6=6),    # e_R^c (1,    1, Y = +1)
)


def su3_dim_of(su3_rep: int) -> int:
    return -su3_rep if su3_rep < 0 else su3_rep


def su3_cubic_coeff(su3_rep: int) -> int:
    if su3_rep == 3:
        return 1
    if su3_rep == -3:
        return -1
    return 0


def valid_fermion_irrep(f: WeylFermionSpec) -> bool:
    return f.su3_rep in (1, 3, -3) and f.su2_dim in (1, 2)


def su3_cubic_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_cubic_coeff(f.su3_rep) * f.su2_dim for f in fs)


def grav_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * f.y6 for f in fs)


def cubic_hypercharge_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * (f.y6 ** 3) for f in fs)


def su2_sq_u1_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.y6 for f in fs if f.su2_dim == 2)


def su3_sq_u1_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su2_dim * f.y6 for f in fs if su3_dim_of(f.su3_rep) == 3)


def su2_doublet_count(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) for f in fs if f.su2_dim == 2)


def su3_sq_u1_prime_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su2_dim * f.q_prime_6 for f in fs if su3_dim_of(f.su3_rep) == 3)


def su2_sq_u1_prime_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.q_prime_6 for f in fs if f.su2_dim == 2)


def u1y_sq_u1_prime_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * (f.y6 ** 2) * f.q_prime_6 for f in fs)


def u1y_u1_prime_sq_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * f.y6 * (f.q_prime_6 ** 2) for f in fs)


def cubic_u1_prime_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * (f.q_prime_6 ** 3) for f in fs)


def grav_u1_prime_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(su3_dim_of(f.su3_rep) * f.su2_dim * f.q_prime_6 for f in fs)


def has_nonzero_u1_prime_charge(fs: tuple[WeylFermionSpec, ...]) -> bool:
    return any(f.q_prime_6 != 0 for f in fs)


def check_anomalies(fs: tuple[WeylFermionSpec, ...]) -> bool:
    if not fs:
        return False
    if not all(valid_fermion_irrep(f) for f in fs):
        return False
    return (
        su3_cubic_anomaly_sum(fs) == 0
        and grav_anomaly_sum(fs) == 0
        and cubic_hypercharge_sum(fs) == 0
        and su2_sq_u1_anomaly_sum(fs) == 0
        and su3_sq_u1_anomaly_sum(fs) == 0
        and (su2_doublet_count(fs) % 2) == 0
        and su3_sq_u1_prime_sum(fs) == 0
        and su2_sq_u1_prime_sum(fs) == 0
        and u1y_sq_u1_prime_sum(fs) == 0
        and u1y_u1_prime_sq_sum(fs) == 0
        and cubic_u1_prime_sum(fs) == 0
        and grav_u1_prime_sum(fs) == 0
    )


def check_positivity(p: PositivitySpec) -> bool:
    return p.c_hh >= 0 and p.c_wwww >= 0 and p.c_ll >= 0 and (p.c_hq * p.c_hq <= p.c_hh * p.c_ll)


def within_1sigma(pred: int, m: ScaledMeasurement) -> bool:
    return m.half_width >= 0 and (m.center - m.half_width) <= pred <= (m.center + m.half_width)


def refuted_outside_nsigma(pred: int, m: ScaledMeasurement, n_sigma: int) -> bool:
    return m.half_width > 0 and n_sigma > 0 and (
        pred < m.center - n_sigma * m.half_width or pred > m.center + n_sigma * m.half_width
    )


def check_contract(spec: TheoryCertSpec) -> bool:
    return (
        check_anomalies(spec.fermions)
        and check_positivity(spec.positivity)
        and within_1sigma(spec.muon_delta_amu_1e12, WP25_MUON_RESIDUAL_1E12)
        and within_1sigma(spec.n_nu_1e4, PDG2026_NNU_1E4)
    )


def check_vector_zprime_uv_matching(uv: VectorZPrimeUvParams, spec: TheoryCertSpec) -> bool:
    """Bit-exact mirror of `Contract.checkVectorZPrimeUvMatching`."""
    lhs = uv.scale_1e4 * uv.m_gev * uv.m_gev * 100
    rhs = uv.g_1e4 * uv.g_1e4 * 10000
    half_ulps = 50 * uv.m_gev * uv.m_gev
    amu_scaled = 10000 * spec.muon_delta_amu_1e12
    amu_asym_lo = 94 * uv.scale_1e4 - 5000
    amu_asym_hi = 95 * uv.scale_1e4 + 5000
    p = spec.positivity
    return (
        uv.m_gev >= 1000
        and uv.g_1e4 != 0
        and uv.scale_1e4 > 0
        and has_nonzero_u1_prime_charge(spec.fermions)
        and (rhs - half_ulps) <= lhs <= (rhs + half_ulps)
        and p.c_hh == 2 * uv.scale_1e4
        and p.c_wwww == uv.scale_1e4
        and p.c_ll == 4 * uv.scale_1e4
        and p.c_hq == 2 * uv.scale_1e4
        and spec.muon_delta_amu_1e12 >= 0
        and amu_asym_lo <= amu_scaled <= amu_asym_hi
        and 29900 <= spec.n_nu_1e4 < 30000
    )


def enumerate_smeft_dim6_basisgen() -> dict[str, Any]:
    """Enumerate SMEFT dim<=6 gauge/Lorentz-invariant operators via MIT BasisGen v1.0.4."""
    from basisgen import smeft  # type: ignore

    t0 = time.perf_counter()
    eft = smeft.smeft()
    invs = eft.invariants(max_dimension=6)
    lines = [ln.strip() for ln in str(invs).splitlines() if ln.strip()]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "engine": "basisgen==1.0.4 (MIT)",
        "max_dimension": 6,
        "operator_class_count": len(lines),
        "elapsed_ms": round(elapsed_ms, 2),
        "sample_operators": lines[:5],
    }
