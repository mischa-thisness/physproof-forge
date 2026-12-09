"""Stage 1 Grammar, Gauge-Anomaly & Positivity Firewall (bit-exact mirror of Contract.lean).

Uses `BasisGen v1.0.4` (MIT, zero deps) for dim-6 SMEFT operator enumeration and
exact integer arithmetic mirroring `PhysProof/Targets/TheoryCerts/Contract.lean`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WeylFermionSpec:
    su3_dim: int
    su2_dim: int
    y6: int  # 6 * Y exact integer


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
    WeylFermionSpec(su3_dim=3, su2_dim=2, y6=1),   # Q_L   (Y = +1/6)
    WeylFermionSpec(su3_dim=3, su2_dim=1, y6=-4),  # u_R^c (Y = -2/3)
    WeylFermionSpec(su3_dim=3, su2_dim=1, y6=2),   # d_R^c (Y = +1/3)
    WeylFermionSpec(su3_dim=1, su2_dim=2, y6=-3),  # L_L   (Y = -1/2)
    WeylFermionSpec(su3_dim=1, su2_dim=1, y6=6),   # e_R^c (Y = +1)
)


def grav_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su3_dim * f.su2_dim * f.y6 for f in fs)


def cubic_hypercharge_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su3_dim * f.su2_dim * (f.y6 ** 3) for f in fs)


def su2_sq_u1_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su3_dim * f.y6 for f in fs if f.su2_dim == 2)


def su3_sq_u1_anomaly_sum(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su2_dim * f.y6 for f in fs if f.su3_dim == 3)


def su2_doublet_count(fs: tuple[WeylFermionSpec, ...]) -> int:
    return sum(f.su3_dim for f in fs if f.su2_dim == 2)


def check_anomalies(fs: tuple[WeylFermionSpec, ...]) -> bool:
    if not fs:
        return False
    if any(f.su3_dim <= 0 or f.su2_dim <= 0 for f in fs):
        return False
    return (
        grav_anomaly_sum(fs) == 0
        and cubic_hypercharge_sum(fs) == 0
        and su2_sq_u1_anomaly_sum(fs) == 0
        and su3_sq_u1_anomaly_sum(fs) == 0
        and (su2_doublet_count(fs) % 2) == 0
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
