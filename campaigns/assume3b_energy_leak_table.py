"""ASSUME-3b: Energy Non-Conservation Leaking into Lambda — Four-Sector Budget & Published-Limit Table.

Pure Python >=3.10 standard library (`pyproject.toml` `dependencies = []`), `kernel_authority == 0`
(`computed_not_proved`). Complements the formal Lean 4 theorem `variable_lambda_iff_clausius_and_flux`
in `PhysProof/Physics/Gravity/ChainObservationalEquivalence.lean` by computing, across four
cosmological sectors — (1) ordinary baryonic matter, (2) photons / light, (3) neutrinos, and
(4) dark matter — from opened primary publications:

1. The constant fractional energy-loss rate `xi_needed` (in s^-1) that, integrated via
   `Delta_rho_Lambda = integral_0^{z_max} xi * rho_i(z) * |dt/dz| dz` (equivalently
   `Delta_Lambda = (8 * pi * G / c^4) * integral xi * rho_i dt`), produces 100% of the observed
   cosmological constant `Lambda_obs` across four pre-registered cutoff redshifts
   (`z_rec = 1100`, `z_bbn = 1e9`, `z_hadron = 7e11`, `z_ew = 4e14`), plus background sensitivity
   checks (Planck 2018 vs Planck 2018+BAO vs Planck 2015 `1604.04183` replication, Standard-Model
   `g_*(T)` steps, Planck-2018 0.06 eV massive neutrino transition, and quadrature grid refinement).
2. Mechanism-specific published experimental/observational upper bounds from opened arXiv papers
   with strict sign preservation (`energy_flow == "loss"` -> positive `Delta_Lambda`,
   `energy_flow == "gain"` -> negative `Delta_Lambda`) and strict anti-conflation
   (`model_independent = False` on every mechanism-specific limit).
3. Dual independent numerical quadrature (Composite Simpson's rule vs Composite 4-point
   Gauss-Legendre quadrature in `u = ln(1 + z)` sharing zero quadrature code) cross-checked
   against exact closed-form matter-only, radiation-only, and de Sitter analytic benchmarks
   and planted-signal / zero-leak controls.
4. Candidate B Five-Question Verdict for Round 7 (`ASSUME-6` feed).

Opened primary sources cited:
- arXiv:1604.04183 (Josset, Perez, Sudarsky 2016/2017, PRL 118, 021102)
- arXiv:1711.05183 (Perez, Sudarsky 2017/2019, PRL 122, 221302)
- arXiv:1807.06209 (Planck Collaboration 2018 VI, A&A 641, A6)
- arXiv:0911.1955  (Fixsen 2009, ApJ 707, 916)
- arXiv:2202.01343 (Arnquist et al. / Majorana Collaboration 2022, PRL 129, 080401)
- arXiv:quant-ph/0605072 (Adler 2007, J. Phys. A 40, 2935)
- arXiv:1204.4325  (Bassi et al. 2013, Rev. Mod. Phys. 85, 471)
- arXiv:1601.03672 (Toros, Bassi 2016/2018)
- arXiv:1812.05552 (Anderson et al. / SNO+ Collaboration 2019, PRD 99, 032008)
- arXiv:0810.5591  (Dowker, Philpott, Sorkin 2009, PRD 79, 124047)
- arXiv:astro-ph/9605054 (Fixsen et al. 1996, ApJ 473, 576)
- arXiv:1304.6120  (Chluba 2013, MNRAS 434, 352)
- arXiv:2011.01502 (Barenboim et al. 2021, JCAP 03, 087)
- arXiv:2112.13862 (Franco Abellan et al. 2022, PRD 105, 063512)
- arXiv:2203.09075 (Chen, Oldengott, Pierobon, Wong 2022, EPJC 82, 940)
- arXiv:2211.07424 (Landau, Benetti, Perez, Sudarsky 2023, PRD 108, 043524)
- arXiv:2104.04505 (Yang, Pan, Areste Salo, de Haro 2021, PRD 103, 083520)
- arXiv:2203.07440 (Simon, Franco Abellan, Du, Poulin, Tsai 2022, PRD 106, 023516)
- arXiv:1908.04281 (Di Valentino, Melchiorri, Mena, Vagnozzi 2020, PDU 30, 100666)
- arXiv:2404.02110 (Giare et al. 2024, JCAP 09, 012)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Exact SI / CODATA 2018 Physical Constants
# ---------------------------------------------------------------------------
C_LIGHT_M_S: float = 299_792_458.0
HBAR_J_S: float = 1.054_571_817e-34
K_BOLTZMANN_J_K: float = 1.380_649e-23
G_NEWTON_SI: float = 6.674_30e-11
M_NUCLEON_KG: float = 1.672_621_923_69e-27  # proton rest mass (reference nucleon mass)
M_AMU_KG: float = 1.660_539_066_60e-27      # unified atomic mass unit (sensitivity check)
EV_TO_J: float = 1.602_176_634e-19
MPC_M: float = 3.085_677_581_491_367_3e22
JULIAN_YEAR_S: float = 31_557_600.0
GYR_S: float = 1.0e9 * JULIAN_YEAR_S
ZETA_3: float = 1.202_056_903_159_594_2

# Default quadrature settings (pre-registered in 2026-12-31_assume3b_energy_leak_plan.md)
DEFAULT_SIMPSON_STEPS: int = 8000
DEFAULT_GL4_PANELS: int = 2000
MAX_INTEGRATOR_REL_DIFF: float = 1.0e-5
PLAN_REL_DIFF_TARGET: float = 1.0e-6

# Pre-registered cutoff redshifts
CUTOFF_REDSHIFTS: tuple[tuple[str, float, str], ...] = (
    ("z_rec", 1100.0, "Photon decoupling / CMB last scattering (arXiv:1604.04183 Eq. 13)"),
    ("z_bbn", 1.0e9, "Big Bang nucleosynthesis epoch (post neutrino decoupling, T ~ 0.2 MeV)"),
    ("z_hadron", 7.0e11, "QCD hadronization transition T_QCD ~ 2e12 K (arXiv:1604.04183 Eq. 10)"),
    ("z_ew", 4.0e14, "Electroweak transition scale T_EW ~ 100 GeV (arXiv:1711.05183)"),
)

ARXIV_ID_RE = re.compile(
    r"^arXiv:(?:\d{4}\.\d{4,5}|(?:astro-ph|quant-ph|hep-ph|hep-th|hep-ex|gr-qc|cond-mat)/\d{7})$"
)

ALLOWED_SECTORS: tuple[str, ...] = ("baryons", "photons", "neutrinos", "dark_matter")
ALLOWED_ENERGY_FLOWS: tuple[str, ...] = ("loss", "gain")
ALLOWED_SCALINGS: tuple[str, ...] = (
    "energy_density",
    "photon_number_density_cs",
    "late_time_direct_share",
    "hubble_coupled_vacuum",
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CosmologyParams:
    name: str
    h0_km_s_mpc: float
    omega_b_h2: float
    omega_c_h2: float
    omega_m: float
    omega_lambda: float
    n_eff: float
    t_cmb_k: float
    sum_m_nu_ev: float
    z_star: float
    citations: tuple[str, ...]
    override_omega_gamma_0: float | None = None
    override_omega_r_0: float | None = None
    override_omega_b_0: float | None = None
    override_omega_c_0: float | None = None

    @property
    def h(self) -> float:
        return self.h0_km_s_mpc / 100.0

    @property
    def h0_s_inv(self) -> float:
        return (self.h0_km_s_mpc * 1000.0) / MPC_M

    @property
    def rho_crit_kg_m3(self) -> float:
        return (3.0 * self.h0_s_inv * self.h0_s_inv) / (8.0 * math.pi * G_NEWTON_SI)

    @property
    def rho_crit_j_m3(self) -> float:
        return self.rho_crit_kg_m3 * (C_LIGHT_M_S ** 2)

    @property
    def rho_gamma_0_j_m3(self) -> float:
        return (
            (math.pi ** 2 / 15.0)
            * ((K_BOLTZMANN_J_K * self.t_cmb_k) ** 4)
            / ((HBAR_J_S * C_LIGHT_M_S) ** 3)
        )

    @property
    def omega_gamma_0(self) -> float:
        if self.override_omega_gamma_0 is not None:
            return self.override_omega_gamma_0
        return self.rho_gamma_0_j_m3 / self.rho_crit_j_m3

    @property
    def omega_nu_rel_0(self) -> float:
        if self.override_omega_r_0 is not None and self.override_omega_gamma_0 is not None:
            return self.override_omega_r_0 - self.override_omega_gamma_0
        return self.n_eff * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)) * self.omega_gamma_0

    @property
    def omega_r_0(self) -> float:
        if self.override_omega_r_0 is not None:
            return self.override_omega_r_0
        return self.omega_gamma_0 + self.omega_nu_rel_0

    @property
    def omega_b_0(self) -> float:
        if self.override_omega_b_0 is not None:
            return self.override_omega_b_0
        return self.omega_b_h2 / (self.h * self.h)

    @property
    def omega_c_0(self) -> float:
        if self.override_omega_c_0 is not None:
            return self.override_omega_c_0
        return self.omega_c_h2 / (self.h * self.h)

    @property
    def omega_nu_nr_0(self) -> float:
        return self.sum_m_nu_ev / (93.14 * self.h * self.h)

    @property
    def lambda_obs_m_inv2(self) -> float:
        return 3.0 * self.omega_lambda * ((self.h0_s_inv / C_LIGHT_M_S) ** 2)

    @property
    def mean_cmb_photon_energy_j(self) -> float:
        return ((math.pi ** 4) / (30.0 * ZETA_3)) * K_BOLTZMANN_J_K * self.t_cmb_k


@dataclass(frozen=True)
class PublishedBound:
    bound_id: str
    sector: str
    mechanism: str
    scaling: str
    energy_flow: str
    reference_cutoff_key: str
    xi_limit_magnitude_s_inv: float | None
    direct_delta_lambda_share_limit: float | None
    confidence_level: str
    model_independent: bool
    citations: tuple[str, ...]
    raw_observable_note: str
    caveats: str


@dataclass(frozen=True)
class CandidateBVerdict:
    candidate: str
    status: str
    failed_question: int | None
    one_line_verdict: str
    questions: dict[str, dict[str, Any]]


# ---------------------------------------------------------------------------
# Opened-Source Cosmology Presets
# ---------------------------------------------------------------------------
PLANCK_2018_BASELINE = CosmologyParams(
    name="planck2018_ttteee_lowe_lensing",
    h0_km_s_mpc=67.36,
    omega_b_h2=0.02237,
    omega_c_h2=0.1200,
    omega_m=0.3153,
    omega_lambda=0.6847,
    n_eff=3.046,
    t_cmb_k=2.72548,
    sum_m_nu_ev=0.06,
    z_star=1089.92,
    citations=("arXiv:1807.06209", "arXiv:0911.1955"),
)

PLANCK_2018_BAO = CosmologyParams(
    name="planck2018_ttteee_lowe_lensing_bao",
    h0_km_s_mpc=67.66,
    omega_b_h2=0.02242,
    omega_c_h2=0.11933,
    omega_m=0.3111,
    omega_lambda=0.6889,
    n_eff=3.046,
    t_cmb_k=2.72548,
    sum_m_nu_ev=0.06,
    z_star=1089.80,
    citations=("arXiv:1807.06209", "arXiv:0911.1955"),
)

JPS_2016_PLANCK2015 = CosmologyParams(
    name="jps2016_planck2015_replication",
    h0_km_s_mpc=67.8,
    omega_b_h2=0.048 * (0.678 ** 2),
    omega_c_h2=0.262 * (0.678 ** 2),
    omega_m=0.31,
    omega_lambda=0.69,
    n_eff=3.046,
    t_cmb_k=2.72548,
    sum_m_nu_ev=0.0,
    z_star=1100.0,
    citations=("arXiv:1604.04183",),
    override_omega_gamma_0=5.4e-5,
    override_omega_r_0=9.2e-5,
    override_omega_b_0=0.048,
    override_omega_c_0=0.262,
)


# ---------------------------------------------------------------------------
# Fail-Closed Guards (each has positive + negative tests & GuardMutant)
# ---------------------------------------------------------------------------
def validate_cosmology_params(cosmo: CosmologyParams) -> None:
    """Reject non-physical or non-finite cosmological parameters."""
    if not (math.isfinite(cosmo.h0_km_s_mpc) and cosmo.h0_km_s_mpc > 0.0):
        raise ValueError(f"H0 must be finite and positive, got {cosmo.h0_km_s_mpc!r}")
    if not (math.isfinite(cosmo.omega_lambda) and 0.0 < cosmo.omega_lambda < 1.0):
        raise ValueError(f"Omega_Lambda must lie in (0, 1), got {cosmo.omega_lambda!r}")
    if not (math.isfinite(cosmo.omega_m) and 0.0 < cosmo.omega_m < 1.0):
        raise ValueError(f"Omega_m must lie in (0, 1), got {cosmo.omega_m!r}")
    if not (math.isfinite(cosmo.omega_b_0) and cosmo.omega_b_0 > 0.0):
        raise ValueError(f"Omega_b must be positive, got {cosmo.omega_b_0!r}")
    if not (math.isfinite(cosmo.omega_c_0) and cosmo.omega_c_0 > 0.0):
        raise ValueError(f"Omega_c must be positive, got {cosmo.omega_c_0!r}")
    if not (math.isfinite(cosmo.t_cmb_k) and cosmo.t_cmb_k > 0.0):
        raise ValueError(f"T_CMB must be positive, got {cosmo.t_cmb_k!r}")
    if not any(ARXIV_ID_RE.match(c) for c in cosmo.citations):
        raise ValueError(f"Cosmology preset {cosmo.name!r} lacks a valid arXiv citation")


def validate_cutoff_redshift(z_max: float) -> None:
    """Reject non-positive or non-finite cutoff redshifts."""
    if not (math.isfinite(z_max) and z_max > 0.0):
        raise ValueError(f"Cutoff redshift z_max must be finite and > 0, got {z_max!r}")


def validate_integrator_parity(
    val_a: float,
    val_b: float,
    *,
    max_rel_diff: float = MAX_INTEGRATOR_REL_DIFF,
    label: str = "",
) -> float:
    """Fail closed if independent Integrator A and Integrator B disagree beyond max_rel_diff."""
    if not (math.isfinite(val_a) and math.isfinite(val_b)):
        raise ValueError(f"Non-finite integral result for {label!r}: A={val_a!r}, B={val_b!r}")
    denom = max(abs(val_a), abs(val_b), 1e-300)
    rel_diff = abs(val_a - val_b) / denom
    if rel_diff > max_rel_diff:
        raise ValueError(
            f"Independent integrator parity failed for {label!r}: "
            f"A={val_a:.12e}, B={val_b:.12e}, rel_diff={rel_diff:.3e} > {max_rel_diff:.3e}"
        )
    return rel_diff


def validate_bound_provenance(bound: PublishedBound) -> None:
    """Fail closed if any published bound lacks a valid opened arXiv ID or mechanism text."""
    if bound.sector not in ALLOWED_SECTORS:
        raise ValueError(f"Unknown sector {bound.sector!r} in bound {bound.bound_id!r}")
    if bound.energy_flow not in ALLOWED_ENERGY_FLOWS:
        raise ValueError(f"Unknown energy_flow {bound.energy_flow!r} in bound {bound.bound_id!r}")
    if bound.scaling not in ALLOWED_SCALINGS:
        raise ValueError(f"Unknown scaling {bound.scaling!r} in bound {bound.bound_id!r}")
    if not bound.mechanism.strip():
        raise ValueError(f"Bound {bound.bound_id!r} must state an explicit physical mechanism")
    if not bound.citations or not all(ARXIV_ID_RE.match(c) for c in bound.citations):
        raise ValueError(
            f"Bound {bound.bound_id!r} must cite valid opened arXiv IDs, got {bound.citations!r}"
        )


def validate_model_independence_flag(bound: PublishedBound) -> None:
    """Fail closed if a mechanism-specific bound is falsely marked model_independent=True."""
    if bound.model_independent:
        raise ValueError(
            f"Anti-conflation guard: bound {bound.bound_id!r} ({bound.mechanism!r}) is "
            "mechanism-specific and MUST NOT be labeled model_independent=True"
        )


def validate_sign_convention(bound: PublishedBound, signed_share: float) -> None:
    """Fail closed if an energy-gain/heating mechanism is counted as positive Lambda growth."""
    if not math.isfinite(signed_share):
        raise ValueError(f"Non-finite signed_share for {bound.bound_id!r}: {signed_share!r}")
    if bound.energy_flow == "gain" and signed_share > 0.0:
        raise ValueError(
            f"Sign-conflation guard: energy-gain mechanism {bound.bound_id!r} drives "
            f"Delta_Lambda < 0 and MUST NOT report positive share {signed_share!r}"
        )
    if bound.energy_flow == "loss" and signed_share < 0.0:
        raise ValueError(
            f"Sign-conflation guard: energy-loss mechanism {bound.bound_id!r} drives "
            f"Delta_Lambda >= 0 and MUST NOT report negative share {signed_share!r}"
        )


def validate_five_question_verdict(
    verdict: CandidateBVerdict,
    max_cutoff_span_ratio: float,
) -> None:
    """Fail closed if Candidate B is marked 'passes' despite multi-order free-cutoff sensitivity."""
    if not (math.isfinite(max_cutoff_span_ratio) and max_cutoff_span_ratio >= 1.0):
        raise ValueError(f"Invalid max_cutoff_span_ratio={max_cutoff_span_ratio!r}")
    if max_cutoff_span_ratio > 10.0 and verdict.status == "passes":
        raise ValueError(
            "Free-constant verdict guard: Candidate B cannot be marked 'passes' when "
            f"xi_needed spans {max_cutoff_span_ratio:.3e}x (> 10x) across cutoffs (fails Q3)"
        )


# ---------------------------------------------------------------------------
# Cosmological Background & Relativistic Degrees of Freedom
# ---------------------------------------------------------------------------
# Exact breakpoints where piecewise Standard-Model g_*(T) or neutrino decoupling steps occur
SM_GSTAR_BREAKPOINTS: tuple[float, ...] = (2.0e9, 4.0e9, 4.0e11, 1.0e14)


def sm_gstar_factors(z: float, n_eff: float = 3.046) -> tuple[float, float, float]:
    """Return (rad_density_scale, photon_T4_scale, nu_T4_scale) for Standard-Model g_*(T) steps.

    Entropy conservation g_{*S}(T) T^3 a^3 = const implies:
      T(z) = T_0 (1+z) (g_{*S,0} / g_{*S}(z))^(1/3),
      rho_r(z) / (rho_{r,0} (1+z)^4) = (g_*(z) / g_{*,0}) * (g_{*S,0} / g_{*S}(z))^(4/3),
      rho_gamma(z) / (rho_{gamma,0} (1+z)^4) = (g_{*S,0} / g_{*S}(z))^(4/3).
    Above neutrino decoupling (z > 4e9), neutrinos share the thermal bath; below, they free-stream.
    """
    g_star_0 = 2.0 + (7.0 / 8.0) * 2.0 * n_eff * ((4.0 / 11.0) ** (4.0 / 3.0))
    g_star_s0 = 2.0 + (7.0 / 8.0) * 2.0 * n_eff * (4.0 / 11.0)
    if z <= 2.0e9:
        return 1.0, 1.0, 1.0
    if z <= 4.0e11:
        g_star = 10.75
        g_star_s = 10.75
    elif z <= 1.0e14:
        g_star = 50.0
        g_star_s = 50.0
    else:
        g_star = 106.75
        g_star_s = 106.75
    t4_scale = (g_star_s0 / g_star_s) ** (4.0 / 3.0)
    rad_scale = (g_star / g_star_0) * t4_scale
    nu_t4_scale = t4_scale if z > 4.0e9 else 1.0
    return rad_scale, t4_scale, nu_t4_scale


def neutrino_omega_of_z(
    z: float,
    cosmo: CosmologyParams,
    *,
    massive_nu: bool = False,
    sm_gstar_steps: bool = False,
    scale_override: tuple[float, float, float] | None = None,
) -> float:
    """Neutrino density Omega_nu(z) in units of rho_crit,0."""
    zp1 = 1.0 + z
    if scale_override is not None:
        _, _, nu_t4_scale = scale_override
    elif sm_gstar_steps:
        _, _, nu_t4_scale = sm_gstar_factors(z, cosmo.n_eff)
    else:
        nu_t4_scale = 1.0
    if not massive_nu or cosmo.sum_m_nu_ev <= 0.0:
        return cosmo.omega_nu_rel_0 * nu_t4_scale * (zp1 ** 4)
    # Planck 2018 base-LCDM: 2 massless eigenstates + 1 massive eigenstate of mass sum_m_nu_ev.
    frac_massless = 2.0 / cosmo.n_eff
    frac_massive = (cosmo.n_eff - 2.0) / cosmo.n_eff
    omega_rel_massless = frac_massless * cosmo.omega_nu_rel_0 * nu_t4_scale * (zp1 ** 4)
    t_nu_0_k = ((4.0 / 11.0) ** (1.0 / 3.0)) * cosmo.t_cmb_k
    p_mean_ev = 3.151374 * K_BOLTZMANN_J_K * t_nu_0_k * zp1 / EV_TO_J
    rel_factor = math.sqrt(1.0 + (cosmo.sum_m_nu_ev / p_mean_ev) ** 2)
    omega_massive = frac_massive * cosmo.omega_nu_rel_0 * nu_t4_scale * (zp1 ** 4) * rel_factor
    return omega_rel_massless + omega_massive


def hubble_e_of_z(
    z: float,
    cosmo: CosmologyParams,
    *,
    massive_nu: bool = False,
    sm_gstar_steps: bool = False,
    scale_override: tuple[float, float, float] | None = None,
) -> float:
    """Dimensionless Hubble rate E(z) = H(z) / H_0."""
    zp1 = 1.0 + z
    if scale_override is not None:
        rad_scale, t4_scale, _ = scale_override
    elif sm_gstar_steps:
        rad_scale, t4_scale, _ = sm_gstar_factors(z, cosmo.n_eff)
    else:
        rad_scale, t4_scale = 1.0, 1.0
    if massive_nu and cosmo.sum_m_nu_ev > 0.0:
        omega_photons_z = cosmo.omega_gamma_0 * t4_scale * (zp1 ** 4)
        omega_nu_z = neutrino_omega_of_z(
            z, cosmo, massive_nu=True, sm_gstar_steps=sm_gstar_steps, scale_override=scale_override
        )
        # If sm_gstar_steps is active above e+e- threshold, add extra relativistic species beyond gamma+nu.
        extra_rad = 0.0
        if sm_gstar_steps and rad_scale != 1.0:
            extra_rad = max(0.0, cosmo.omega_r_0 * rad_scale * (zp1 ** 4) - (omega_photons_z + omega_nu_z))
        omega_matter_z = (cosmo.omega_b_0 + cosmo.omega_c_0) * (zp1 ** 3)
        val = omega_photons_z + omega_nu_z + extra_rad + omega_matter_z + cosmo.omega_lambda
    else:
        omega_rad_z = cosmo.omega_r_0 * rad_scale * (zp1 ** 4)
        omega_matter_z = cosmo.omega_m * (zp1 ** 3)
        val = omega_rad_z + omega_matter_z + cosmo.omega_lambda
    return math.sqrt(val)


def sector_omega_of_z(
    sector: str,
    z: float,
    cosmo: CosmologyParams,
    *,
    scaling: str = "energy_density",
    massive_nu: bool = False,
    sm_gstar_steps: bool = False,
    scale_override: tuple[float, float, float] | None = None,
) -> float:
    """Sector density function Omega_i(z) entering I_i(z_max)."""
    zp1 = 1.0 + z
    if sector == "baryons":
        return cosmo.omega_b_0 * (zp1 ** 3)
    if sector == "dark_matter":
        return cosmo.omega_c_0 * (zp1 ** 3)
    if sector == "photons":
        if scaling == "photon_number_density_cs":
            return cosmo.omega_gamma_0 * (zp1 ** 3)
        if scale_override is not None:
            _, t4_scale, _ = scale_override
        elif sm_gstar_steps:
            _, t4_scale, _ = sm_gstar_factors(z, cosmo.n_eff)
        else:
            t4_scale = 1.0
        return cosmo.omega_gamma_0 * t4_scale * (zp1 ** 4)
    if sector == "neutrinos":
        return neutrino_omega_of_z(
            z, cosmo, massive_nu=massive_nu, sm_gstar_steps=sm_gstar_steps, scale_override=scale_override
        )
    raise ValueError(f"Unknown sector {sector!r}")


# ---------------------------------------------------------------------------
# Two Independent Numerical Integrators in u = ln(1 + z)
# ---------------------------------------------------------------------------
def integrate_simpson_log1pz(
    fn_of_z: Callable[[float], float],
    z_low: float,
    z_high: float,
    n_steps: int = DEFAULT_SIMPSON_STEPS,
) -> float:
    """Integrator A: Composite Simpson's rule over u = ln(1 + z) with n_steps even intervals."""
    if n_steps < 2 or n_steps % 2 != 0:
        raise ValueError(f"Simpson n_steps must be an even integer >= 2, got {n_steps!r}")
    if z_high <= z_low or z_low < 0.0:
        raise ValueError(f"Require 0 <= z_low < z_high, got ({z_low!r}, {z_high!r})")
    u_a = math.log1p(z_low)
    u_b = math.log1p(z_high)
    du = (u_b - u_a) / float(n_steps)

    def g(u: float) -> float:
        return fn_of_z(math.expm1(u))

    acc = g(u_a) + g(u_b)
    sum_odd = 0.0
    sum_even = 0.0
    for k in range(1, n_steps):
        u_k = u_a + k * du
        if k & 1:
            sum_odd += g(u_k)
        else:
            sum_even += g(u_k)
    return (du / 3.0) * (acc + 4.0 * sum_odd + 2.0 * sum_even)


# Exact 4-point Gauss-Legendre nodes and weights on [-1, 1]
_GL4_ROOT_MINUS = math.sqrt((3.0 - 2.0 * math.sqrt(6.0 / 5.0)) / 7.0)
_GL4_ROOT_PLUS = math.sqrt((3.0 + 2.0 * math.sqrt(6.0 / 5.0)) / 7.0)
_GL4_W_INNER = (18.0 + math.sqrt(30.0)) / 36.0
_GL4_W_OUTER = (18.0 - math.sqrt(30.0)) / 36.0
_GL4_NODES_WEIGHTS: tuple[tuple[float, float], ...] = (
    (-_GL4_ROOT_PLUS, _GL4_W_OUTER),
    (-_GL4_ROOT_MINUS, _GL4_W_INNER),
    (_GL4_ROOT_MINUS, _GL4_W_INNER),
    (_GL4_ROOT_PLUS, _GL4_W_OUTER),
)


def integrate_gauss_legendre_4pt_log1pz(
    fn_of_z: Callable[[float], float],
    z_low: float,
    z_high: float,
    n_panels: int = DEFAULT_GL4_PANELS,
) -> float:
    """Integrator B (independent of A): Composite 4-point Gauss-Legendre rule over u = ln(1 + z)."""
    if n_panels < 1:
        raise ValueError(f"Gauss-Legendre n_panels must be >= 1, got {n_panels!r}")
    if z_high <= z_low or z_low < 0.0:
        raise ValueError(f"Require 0 <= z_low < z_high, got ({z_low!r}, {z_high!r})")
    u_a = math.log1p(z_low)
    u_b = math.log1p(z_high)
    panel_h = (u_b - u_a) / float(n_panels)
    half_h = 0.5 * panel_h
    total = 0.0
    for p in range(n_panels):
        mid = u_a + (p + 0.5) * panel_h
        panel_sum = 0.0
        for node, weight in _GL4_NODES_WEIGHTS:
            u = mid + half_h * node
            panel_sum += weight * fn_of_z(math.expm1(u))
        total += half_h * panel_sum
    return total


def _smooth_segments(z_low: float, z_high: float, sm_gstar_steps: bool) -> list[tuple[float, float]]:
    """Split [z_low, z_high] at piecewise g_*(T) step boundaries so each sub-integral is C^infty."""
    if not sm_gstar_steps:
        return [(z_low, z_high)]
    pts = [z_low] + [bp for bp in SM_GSTAR_BREAKPOINTS if z_low < bp < z_high] + [z_high]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def dual_integrate_sector(
    sector: str,
    z_max: float,
    cosmo: CosmologyParams,
    *,
    scaling: str = "energy_density",
    massive_nu: bool = False,
    sm_gstar_steps: bool = False,
    simpson_steps: int = DEFAULT_SIMPSON_STEPS,
    gl4_panels: int = DEFAULT_GL4_PANELS,
    max_rel_diff: float = MAX_INTEGRATOR_REL_DIFF,
) -> dict[str, float]:
    """Compute dimensionless integral I_i(z_max) with BOTH integrators and enforce parity."""
    validate_cosmology_params(cosmo)
    validate_cutoff_redshift(z_max)

    segments = _smooth_segments(0.0, z_max, sm_gstar_steps)
    val_a = 0.0
    val_b = 0.0
    for seg_lo, seg_hi in segments:
        mid_z = 0.5 * (seg_lo + seg_hi)
        seg_scale = sm_gstar_factors(mid_z, cosmo.n_eff) if sm_gstar_steps else None

        def integrand_u(z: float, _scale: tuple[float, float, float] | None = seg_scale) -> float:
            return sector_omega_of_z(
                sector,
                z,
                cosmo,
                scaling=scaling,
                massive_nu=massive_nu,
                sm_gstar_steps=sm_gstar_steps,
                scale_override=_scale,
            ) / hubble_e_of_z(
                z, cosmo, massive_nu=massive_nu, sm_gstar_steps=sm_gstar_steps, scale_override=_scale
            )

        val_a += integrate_simpson_log1pz(integrand_u, seg_lo, seg_hi, n_steps=simpson_steps)
        val_b += integrate_gauss_legendre_4pt_log1pz(integrand_u, seg_lo, seg_hi, n_panels=gl4_panels)

    rel_diff = validate_integrator_parity(
        val_a,
        val_b,
        max_rel_diff=max_rel_diff,
        label=f"{sector}:{scaling}:z={z_max:.3e}",
    )
    integral_mean = 0.5 * (val_a + val_b)
    xi_needed_s_inv = (cosmo.omega_lambda * cosmo.h0_s_inv) / integral_mean
    return {
        "integral_simpson": val_a,
        "integral_gauss_legendre": val_b,
        "integral_mean": integral_mean,
        "integrator_rel_diff": rel_diff,
        "xi_needed_s_inv": xi_needed_s_inv,
        "xi_needed_over_h0": xi_needed_s_inv / cosmo.h0_s_inv,
    }


def dual_cosmic_time_interval_s(
    z_low: float,
    z_high: float,
    cosmo: CosmologyParams,
    *,
    massive_nu: bool = False,
    sm_gstar_steps: bool = False,
    simpson_steps: int = DEFAULT_SIMPSON_STEPS,
    gl4_panels: int = DEFAULT_GL4_PANELS,
    max_rel_diff: float = MAX_INTEGRATOR_REL_DIFF,
) -> dict[str, float]:
    """Compute cosmic time elapsed Delta_t(z_low, z_high) in seconds with dual integrators."""
    validate_cosmology_params(cosmo)

    segments = _smooth_segments(z_low, z_high, sm_gstar_steps)
    dimless_a = 0.0
    dimless_b = 0.0
    for seg_lo, seg_hi in segments:
        mid_z = 0.5 * (seg_lo + seg_hi)
        seg_scale = sm_gstar_factors(mid_z, cosmo.n_eff) if sm_gstar_steps else None

        def integrand_u(z: float, _scale: tuple[float, float, float] | None = seg_scale) -> float:
            return 1.0 / hubble_e_of_z(
                z, cosmo, massive_nu=massive_nu, sm_gstar_steps=sm_gstar_steps, scale_override=_scale
            )

        dimless_a += integrate_simpson_log1pz(integrand_u, seg_lo, seg_hi, n_steps=simpson_steps)
        dimless_b += integrate_gauss_legendre_4pt_log1pz(integrand_u, seg_lo, seg_hi, n_panels=gl4_panels)

    rel_diff = validate_integrator_parity(
        dimless_a,
        dimless_b,
        max_rel_diff=max_rel_diff,
        label=f"cosmic_time:[{z_low:.3e},{z_high:.3e}]",
    )
    dt_s = 0.5 * (dimless_a + dimless_b) / cosmo.h0_s_inv
    return {
        "delta_t_s": dt_s,
        "delta_t_gyr": dt_s / GYR_S,
        "integrator_rel_diff": rel_diff,
    }


# ---------------------------------------------------------------------------
# Closed-Form Analytic Benchmarks & Planted-Signal Controls
# ---------------------------------------------------------------------------
def verify_analytic_benchmarks() -> dict[str, Any]:
    """Verify Integrator A and Integrator B against exact closed-form toy cosmologies."""
    benchmarks: list[dict[str, Any]] = []

    # 1. Pure matter-only universe: E(z) = (1+z)^(3/2)
    z_m = 1100.0
    exact_md_matter = (2.0 / 3.0) * (((1.0 + z_m) ** 1.5) - 1.0)
    a_md_m = integrate_simpson_log1pz(lambda z: ((1.0 + z) ** 3) / ((1.0 + z) ** 1.5), 0.0, z_m, 4000)
    b_md_m = integrate_gauss_legendre_4pt_log1pz(lambda z: ((1.0 + z) ** 3) / ((1.0 + z) ** 1.5), 0.0, z_m, 1000)
    benchmarks.append({
        "name": "pure_matter_universe_matter_sector",
        "z_max": z_m,
        "exact": exact_md_matter,
        "simpson": a_md_m,
        "gauss_legendre": b_md_m,
        "rel_err_simpson": abs(a_md_m - exact_md_matter) / exact_md_matter,
        "rel_err_gl4": abs(b_md_m - exact_md_matter) / exact_md_matter,
    })

    exact_md_rad = (2.0 / 5.0) * (((1.0 + z_m) ** 2.5) - 1.0)
    a_md_r = integrate_simpson_log1pz(lambda z: ((1.0 + z) ** 4) / ((1.0 + z) ** 1.5), 0.0, z_m, 4000)
    b_md_r = integrate_gauss_legendre_4pt_log1pz(lambda z: ((1.0 + z) ** 4) / ((1.0 + z) ** 1.5), 0.0, z_m, 1000)
    benchmarks.append({
        "name": "pure_matter_universe_radiation_sector",
        "z_max": z_m,
        "exact": exact_md_rad,
        "simpson": a_md_r,
        "gauss_legendre": b_md_r,
        "rel_err_simpson": abs(a_md_r - exact_md_rad) / exact_md_rad,
        "rel_err_gl4": abs(b_md_r - exact_md_rad) / exact_md_rad,
    })

    # 2. Pure radiation-only universe: E(z) = (1+z)^2
    z_r = 7.0e11
    exact_rd_matter = z_r
    a_rd_m = integrate_simpson_log1pz(lambda z: ((1.0 + z) ** 3) / ((1.0 + z) ** 2), 0.0, z_r, 8000)
    b_rd_m = integrate_gauss_legendre_4pt_log1pz(lambda z: ((1.0 + z) ** 3) / ((1.0 + z) ** 2), 0.0, z_r, 2000)
    benchmarks.append({
        "name": "pure_radiation_universe_matter_sector",
        "z_max": z_r,
        "exact": exact_rd_matter,
        "simpson": a_rd_m,
        "gauss_legendre": b_rd_m,
        "rel_err_simpson": abs(a_rd_m - exact_rd_matter) / exact_rd_matter,
        "rel_err_gl4": abs(b_rd_m - exact_rd_matter) / exact_rd_matter,
    })

    exact_rd_rad = 0.5 * (((1.0 + z_r) ** 2) - 1.0)
    a_rd_r = integrate_simpson_log1pz(lambda z: ((1.0 + z) ** 4) / ((1.0 + z) ** 2), 0.0, z_r, 8000)
    b_rd_r = integrate_gauss_legendre_4pt_log1pz(lambda z: ((1.0 + z) ** 4) / ((1.0 + z) ** 2), 0.0, z_r, 2000)
    benchmarks.append({
        "name": "pure_radiation_universe_radiation_sector",
        "z_max": z_r,
        "exact": exact_rd_rad,
        "simpson": a_rd_r,
        "gauss_legendre": b_rd_r,
        "rel_err_simpson": abs(a_rd_r - exact_rd_rad) / exact_rd_rad,
        "rel_err_gl4": abs(b_rd_r - exact_rd_rad) / exact_rd_rad,
    })

    # 3. Pure de Sitter universe: E(z) = 1
    z_ds = 100.0
    exact_ds = math.log1p(z_ds)
    a_ds = integrate_simpson_log1pz(lambda _z: 1.0, 0.0, z_ds, 1000)
    b_ds = integrate_gauss_legendre_4pt_log1pz(lambda _z: 1.0, 0.0, z_ds, 250)
    benchmarks.append({
        "name": "pure_desitter_time_integral",
        "z_max": z_ds,
        "exact": exact_ds,
        "simpson": a_ds,
        "gauss_legendre": b_ds,
        "rel_err_simpson": abs(a_ds - exact_ds) / exact_ds,
        "rel_err_gl4": abs(b_ds - exact_ds) / exact_ds,
    })

    max_err = max(max(b["rel_err_simpson"], b["rel_err_gl4"]) for b in benchmarks)
    if max_err > 1.0e-10:
        raise ValueError(f"Analytic benchmark failed: max_err={max_err:.3e} > 1e-10")
    return {"all_passed": True, "max_rel_err": max_err, "cases": benchmarks}


def verify_planted_signal_controls(cosmo: CosmologyParams) -> dict[str, Any]:
    """Verify zero-leak, exact positive-leak, and exact energy-gain sign-flip controls."""
    res = dual_integrate_sector("baryons", 7.0e11, cosmo)
    xi_star = res["xi_needed_s_inv"]
    i_val = res["integral_mean"]

    def share_from_signed_xi(xi_signed: float) -> float:
        return (xi_signed / cosmo.h0_s_inv) * i_val / cosmo.omega_lambda

    zero_share = share_from_signed_xi(0.0)
    pos_share = share_from_signed_xi(xi_star)
    neg_share = share_from_signed_xi(-xi_star)
    if abs(zero_share) > 1e-15 or abs(pos_share - 1.0) > 1e-12 or abs(neg_share + 1.0) > 1e-12:
        raise ValueError(
            f"Planted-signal control failure: zero={zero_share}, pos={pos_share}, neg={neg_share}"
        )
    return {
        "all_passed": True,
        "zero_leak_share": zero_share,
        "planted_loss_share": pos_share,
        "planted_gain_share": neg_share,
    }


# ---------------------------------------------------------------------------
# Unit Conversions for Opened Published Bounds
# ---------------------------------------------------------------------------
def csl_heating_rate_s_inv(lambda_over_rc2_s_inv_m_inv2: float, m_nucleon_kg: float = M_NUCLEON_KG) -> float:
    """Convert mass-proportional white-noise CSL bound (lambda / r_C^2) to fractional heating rate.

    From Adler (arXiv:quant-ph/0605072, Eq. 12) and Bassi et al. (arXiv:1204.4325):
      dE/dt = (3/4) * lambda * hbar^2 / (r_C^2 * m_N)  per nucleon of mass m_N,
      xi_CSL_mag = (1 / (m_N * c^2)) * (dE/dt) = (3 * hbar^2) / (4 * m_N^2 * c^2) * (lambda / r_C^2).
    Returns positive magnitude (in s^-1); energy_flow is strictly "gain" (Delta_Lambda < 0).
    """
    if lambda_over_rc2_s_inv_m_inv2 < 0.0:
        raise ValueError("lambda / r_C^2 must be non-negative")
    prefactor_m2 = (3.0 * (HBAR_J_S ** 2)) / (4.0 * (m_nucleon_kg ** 2) * (C_LIGHT_M_S ** 2))
    return prefactor_m2 * lambda_over_rc2_s_inv_m_inv2


def build_opened_published_bounds(cosmo: CosmologyParams) -> tuple[PublishedBound, ...]:
    """Build the pre-registered table of mechanism-specific bounds from opened arXiv sources."""
    # Exact cosmic time intervals needed to map integral CMB/Neff observables to constant xi
    dt_post_rec = dual_cosmic_time_interval_s(0.0, cosmo.z_star, cosmo)["delta_t_s"]
    dt_y_era = dual_cosmic_time_interval_s(cosmo.z_star, 5.3e4, cosmo)["delta_t_s"]
    dt_mu_era = dual_cosmic_time_interval_s(5.3e4, 2.0e6, cosmo)["delta_t_s"]
    dt_bbn_to_rec = dual_cosmic_time_interval_s(cosmo.z_star, 1.0e9, cosmo)["delta_t_s"]

    # 1. Ordinary Baryonic Matter
    xi_csl_coherent_central = csl_heating_rate_s_inv(0.494)
    xi_csl_coherent_sys_hi = csl_heating_rate_s_inv(0.509)
    xi_csl_electrons_central = csl_heating_rate_s_inv(17.4)
    xi_snoplus_neutron = 1.0 / (2.5e29 * JULIAN_YEAR_S)
    # arXiv:2211.07424 Table 1: Delta_rho_Lambda = Delta_rho * h^2 / rho_crit = 0.0010 +/- 0.0040 (68% CL)
    # 95% CL upper envelope: (0.0010 + 2 * 0.0040) / (Omega_Lambda * h^2)
    late_unimodular_share_95 = (0.0010 + 2.0 * 0.0040) / (cosmo.omega_lambda * (cosmo.h ** 2))

    # 2. Photons / Light
    # arXiv:0810.5591: k_1 < 3e-44 W, -1e-43 W < k_2 < 1e-43 W; arXiv:1604.04183 Eq. (12)-(13)
    mean_e_gamma_j = cosmo.mean_cmb_photon_energy_j
    xi_cs_endothermic = 1.0e-43 / mean_e_gamma_j
    xi_cs_exothermic_mag = (3.0 * 3.0e-44 + 1.0e-43) / mean_e_gamma_j
    # arXiv:astro-ph/9605054 (|y| < 1.5e-5, |mu| < 9e-5, RMS < 50 ppm) + arXiv:1304.6120
    xi_firas_y = (4.0 * 1.5e-5) / dt_y_era
    xi_firas_mu = (9.0e-5 / 1.401) / dt_mu_era
    xi_firas_post_rec_rms = 5.0e-5 / dt_post_rec

    # 3. Neutrinos
    # arXiv:1807.06209 Table 4 (TT,TE,EE+lowE+lensing+BAO): N_eff = 2.99 +0.34/-0.33 (95% CL) vs SM 3.046
    neff_lower_95 = 2.99 - 0.33
    f_loss_neff_95 = (cosmo.n_eff - neff_lower_95) / cosmo.n_eff
    xi_nu_neff_disapp = f_loss_neff_95 / dt_bbn_to_rec
    # arXiv:2011.01502: rest-frame tau_0 > 4e5 s (m/50 meV)^5 -> Gamma_0 < 2.5e-6 s^-1
    xi_nu_invisible_decay_rest = 1.0 / 4.0e5

    # 4. Dark Matter (Open Entry)
    # arXiv:2203.07440: tau / f_dcdm > 249.6 Gyr (95% CL, f_dcdm -> 1)
    xi_dm_dcdm_95 = 1.0 / (249.6 * GYR_S)
    # arXiv:2104.04505 Table 2 IVS0 (Q = Gamma * rho_c, Planck 2018 + BAO, Gamma < 0 prior):
    # Gamma / H0 = -0.034 +0.034/-0.052 (95% CL) -> |Gamma| / H0 < 0.086
    xi_dm_ivs0_mag_95 = 0.086 * cosmo.h0_s_inv
    # arXiv:2404.02110 Table 2 (P18+BAO+SN quintessence w0 > -1, Q = xi * H * rho_x):
    # xi = -0.063 +0.048/-0.026, 95% CL xi > -0.123 (DM -> DE). Present-day effective rate:
    xi_dm_ide_2404_present_95 = 0.123 * cosmo.h0_s_inv * (cosmo.omega_lambda / cosmo.omega_c_0)

    bounds = (
        PublishedBound(
            bound_id="baryons_csl_white_coherent",
            sector="baryons",
            mechanism="White-noise mass-proportional CSL spontaneous collapse (coherent nuclear X-rays in 76Ge)",
            scaling="energy_density",
            energy_flow="gain",
            reference_cutoff_key="z_hadron",
            xi_limit_magnitude_s_inv=xi_csl_coherent_central,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:2202.01343", "arXiv:quant-ph/0605072", "arXiv:1604.04183"),
            raw_observable_note=(
                f"lambda/r_C^2 < (4.94 +/- 0.15)e-1 s^-1 m^-2 (Majorana Demonstrator 19-100 keV, "
                f"37.5 kg-y); xi_mag = {xi_csl_coherent_central:.3e} s^-1 central "
                f"({xi_csl_coherent_sys_hi:.3e} s^-1 at +1sigma_sys)"
            ),
            caveats=(
                "WRONG SIGN: white-noise CSL creates kinetic energy in baryons (dE/dt > 0 -> Delta_Lambda < 0). "
                "Does NOT constrain colored-noise CSL (cutoff Omega << 10^19 Hz), dissipative CSL cooling, "
                "or non-radiative endothermic baryon energy loss."
            ),
        ),
        PublishedBound(
            bound_id="baryons_csl_white_electrons",
            sector="baryons",
            mechanism="White-noise mass-proportional CSL (quasi-free Ge electrons only, N_e = 30)",
            scaling="energy_density",
            energy_flow="gain",
            reference_cutoff_key="z_hadron",
            xi_limit_magnitude_s_inv=xi_csl_electrons_central,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:2202.01343", "arXiv:quant-ph/0605072", "arXiv:1604.04183"),
            raw_observable_note="lambda/r_C^2 < (17.4 +/- 0.5) s^-1 m^-2 (Majorana Demonstrator, 30 quasi-free electrons)",
            caveats=(
                "WRONG SIGN (heating -> Delta_Lambda < 0). Without nuclear coherence, magnitude alone "
                "exceeds 100% at z_hadron; nuclear coherence is what tightens white-CSL magnitude to ~3.9%."
            ),
        ),
        PublishedBound(
            bound_id="baryons_snoplus_invisible_nucleon",
            sector="baryons",
            mechanism="Discrete Delta_B = -1 invisible nucleon disappearance in 16O (nuclear de-excitation gamma search)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_hadron",
            xi_limit_magnitude_s_inv=xi_snoplus_neutron,
            direct_delta_lambda_share_limit=None,
            confidence_level="90% credibility",
            model_independent=False,
            citations=("arXiv:1812.05552",),
            raw_observable_note="tau(n -> inv) > 2.5e29 y, tau(p -> inv) > 3.6e29 y (SNO+ water phase); conservative n bound used",
            caveats=(
                "Applies strictly to discrete baryon-number-violating nucleon disappearance leaving a nuclear hole; "
                "does NOT constrain smooth continuous energy non-conservation without Delta_B = -1."
            ),
        ),
        PublishedBound(
            bound_id="baryons_unimodular_late_step",
            sector="baryons",
            mechanism="Late-time unimodular matter-to-Lambda step transition (a* > 0.4, Planck+BAO+SN+CC)",
            scaling="late_time_direct_share",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=None,
            direct_delta_lambda_share_limit=late_unimodular_share_95,
            confidence_level="95% CL (from 68% +/-0.0040)",
            model_independent=False,
            citations=("arXiv:2211.07424", "arXiv:1807.06209"),
            raw_observable_note="Delta_rho_Lambda * h^2 / rho_crit = 0.0010 +/- 0.0040 (68% CL, a* > 0.4, delta < 0.65)",
            caveats=(
                "Constrains only late-time (z <~ 1.5) step growth of Lambda (assuming proportional baryon+DM loss); "
                "does NOT constrain early-epoch (z >> 1100) accumulation that freezes before recombination."
            ),
        ),
        PublishedBound(
            bound_id="photons_causal_set_endothermic",
            sector="photons",
            mechanism="Causal-set massless photon phase-space drift/diffusion (endothermic k_2 < 0, J propto n_gamma propto (1+z)^3)",
            scaling="photon_number_density_cs",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_cs_endothermic,
            direct_delta_lambda_share_limit=None,
            confidence_level="50 ppm RMS CMB blackbody",
            model_independent=False,
            citations=("arXiv:0810.5591", "arXiv:1604.04183", "arXiv:0911.1955"),
            raw_observable_note=(
                f"k_2 > -1e-43 W, k_1 < 3e-44 W (arXiv:0810.5591); <E_gamma>_0 = {mean_e_gamma_j:.4e} J -> "
                f"endothermic xi_CS < {xi_cs_endothermic:.3e} s^-1 (exothermic mag < {xi_cs_exothermic_mag:.3e} s^-1)"
            ),
            caveats=(
                "Specific to Lorentz-invariant causal-set phase-space diffusion scaling as n_gamma propto (1+z)^3 "
                "and started conservatively at z_dec = 1100; extending the same law to z >> 1100 lowers xi_needed."
            ),
        ),
        PublishedBound(
            bound_id="photons_causal_set_exothermic_mag",
            sector="photons",
            mechanism="Causal-set massless photon phase-space diffusion (exothermic upper bound 3k_1 + k_2 > 0, J propto n_gamma)",
            scaling="photon_number_density_cs",
            energy_flow="gain",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_cs_exothermic_mag,
            direct_delta_lambda_share_limit=None,
            confidence_level="50 ppm RMS CMB blackbody",
            model_independent=False,
            citations=("arXiv:0810.5591", "arXiv:1604.04183", "arXiv:0911.1955"),
            raw_observable_note=f"3k_1 + k_2 < 1.9e-43 W -> exothermic xi_CS_mag < {xi_cs_exothermic_mag:.3e} s^-1",
            caveats=(
                "WRONG SIGN for positive Lambda (photon energy gain -> Delta_Lambda < 0). "
                "Included to match the 2e-21 s^-1 / ~0.3% magnitude bound quoted in arXiv:1604.04183."
            ),
        ),
        PublishedBound(
            bound_id="photons_firas_y_distortion",
            sector="photons",
            mechanism="Non-thermal constant-rate photon energy loss in Compton-y era (z in [1089.92, 5.3e4], COBE/FIRAS |y| < 1.5e-5)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_firas_y,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:astro-ph/9605054", "arXiv:1304.6120", "arXiv:1807.06209"),
            raw_observable_note=f"|y| < 1.5e-5 (95% CL), |Delta_rho/rho|_y = 4|y| < 6.0e-5 over dt_y = {dt_y_era:.3e} s",
            caveats=(
                "Applies to non-thermal photon energy extraction without matched photon-number removal during the y-era. "
                "Far weaker than xi_needed at z_rec, z_bbn, z_hadron because dt_y << t_0 and rho_gamma propto (1+z)^4."
            ),
        ),
        PublishedBound(
            bound_id="photons_firas_mu_distortion",
            sector="photons",
            mechanism="Non-thermal constant-rate photon energy loss in mu-era (z in [5.3e4, 2.0e6], COBE/FIRAS |mu| < 9e-5)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_bbn",
            xi_limit_magnitude_s_inv=xi_firas_mu,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:astro-ph/9605054", "arXiv:1304.6120"),
            raw_observable_note=f"|mu| < 9e-5 (95% CL), |Delta_rho/rho|_mu = |mu|/1.401 < 6.42e-5 over dt_mu = {dt_mu_era:.3e} s",
            caveats=(
                "Applies to non-thermal energy extraction in the mu-era; thermalization washes out distortions at z > 2e6, "
                "and constant fractional loss from z_bbn = 1e9 needs only xi ~ 5e-34 s^-1 (far below FIRAS sensitivity)."
            ),
        ),
        PublishedBound(
            bound_id="photons_firas_post_rec_rms",
            sector="photons",
            mechanism="Post-recombination non-blackbody constant-rate photon energy loss (z in [0, 1089.92], COBE/FIRAS 50 ppm RMS)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_firas_post_rec_rms,
            direct_delta_lambda_share_limit=None,
            confidence_level="50 ppm RMS",
            model_independent=False,
            citations=("arXiv:astro-ph/9605054", "arXiv:1807.06209"),
            raw_observable_note=f"RMS blackbody residual < 50 ppm over post-recombination dt = {dt_post_rec:.3e} s",
            caveats=(
                "Assumes energy extraction distorts the Planck spectrum rather than shifting T_CMB achromatically. "
                "Even then, starting the same constant rate at z_bbn = 1e9 or z_hadron = 7e11 leaves >100% of Lambda_obs allowed."
            ),
        ),
        PublishedBound(
            bound_id="neutrinos_planck_neff_disappearance",
            sector="neutrinos",
            mechanism="Comoving neutrino energy disappearance between BBN/decoupling (z ~ 1e9) and recombination (z_* = 1089.92) via Planck+BAO N_eff",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_nu_neff_disapp,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:1807.06209",),
            raw_observable_note=(
                f"N_eff = 2.99 +0.34/-0.33 (95% CL, Planck TT,TE,EE+lowE+lensing+BAO) vs SM 3.046 -> "
                f"f_loss < {f_loss_neff_95:.4f} over dt(z_*, 1e9) = {dt_bbn_to_rec:.3e} s"
            ),
            caveats=(
                "Measures total relativistic radiation deficit at recombination; does not distinguish neutrino energy "
                "loss into Lambda from extra dark radiation compensating N_eff. Still >> xi_needed at all cutoffs."
            ),
        ),
        PublishedBound(
            bound_id="neutrinos_invisible_decay_cmb",
            sector="neutrinos",
            mechanism="Cosmological invisible neutrino decay nu_H -> nu_l + phi (CMB anisotropic stress damping, m_nu = 50 meV benchmark)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_nu_invisible_decay_rest,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL (order-of-magnitude benchmark)",
            model_independent=False,
            citations=("arXiv:2011.01502", "arXiv:2112.13862", "arXiv:2203.09075"),
            raw_observable_note=(
                "Rest-frame tau_0 >= 4e5 s (m_nuH / 50 meV)^5 (arXiv:2011.01502; weakened 50x-10^5x for finite daughter "
                "mass in arXiv:2203.09075); non-relativistic decay allows sum m_nu < 0.42 eV (arXiv:2112.13862); "
                "astrophysical SN1987A tau_0 >= 1-10 s and IceCube tau_0/m_nu >= 2.4e3 s/eV cited in arXiv:2203.09075"
            ),
            caveats=(
                "Energy transfers into massless/light dark radiation (nu_l + phi), NOT into Lambda; "
                "included strictly as a mechanism-specific stability benchmark (still >> xi_needed at all cutoffs)."
            ),
        ),
        PublishedBound(
            bound_id="dm_dcdm_eftofboss_lifetime",
            sector="dark_matter",
            mechanism="Constant-rate cold dark matter decay (DCDM -> DR proxy, Planck+Pantheon+EFTofBOSS+Ext-BAO, f_dcdm -> 1)",
            scaling="energy_density",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_dm_dcdm_95,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:2203.07440",),
            raw_observable_note="tau / f_dcdm > 249.6 Gyr (95% CL, f_dcdm -> 1) -> Gamma < 1.270e-19 s^-1",
            caveats=(
                "Constrains dark matter decaying into dark radiation (DR), not directly into Lambda, though the "
                "background DM depletion rate Gamma is directly comparable; exceeds xi_needed by 10^3x to 10^12x."
            ),
        ),
        PublishedBound(
            bound_id="dm_ivs0_constant_rate",
            sector="dark_matter",
            mechanism="Direct constant-rate dark-matter / vacuum exchange Q = Gamma * rho_c (IVS0, Planck 2018 + BAO)",
            scaling="energy_density",
            energy_flow="gain",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_dm_ivs0_mag_95,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL (negative prior Gamma < 0)",
            model_independent=False,
            citations=("arXiv:2104.04505",),
            raw_observable_note=(
                f"Gamma / H_0 = -0.034 +0.034/-0.052 (95% CL, Planck 2018 + BAO under Gamma < 0 prior) -> "
                f"|Gamma| < 0.086 H_0 = {xi_dm_ivs0_mag_95:.3e} s^-1"
            ),
            caveats=(
                "In arXiv:2104.04505 IVS0, O(H_0) positive Gamma > 0 drives rho_Lambda < 0 in the past without an "
                "early cutoff, so the MCMC fit restricted Gamma < 0 (vacuum -> DM, wrong sign). A tiny positive "
                "Gamma = xi_needed << H_0 starting at rho_Lambda(z_max) = 0 stays strictly rho_Lambda >= 0 and "
                "is unconstrained by late-time data."
            ),
        ),
        PublishedBound(
            bound_id="dm_ide_hubble_vacuum",
            sector="dark_matter",
            mechanism="Hubble-proportional interacting dark energy Q = xi * H * rho_x (DM -> DE, quintessence w_0 > -1, P18+BAO+SN)",
            scaling="hubble_coupled_vacuum",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=xi_dm_ide_2404_present_95,
            direct_delta_lambda_share_limit=None,
            confidence_level="95% CL",
            model_independent=False,
            citations=("arXiv:2404.02110", "arXiv:1908.04281"),
            raw_observable_note=(
                f"xi = -0.063 +0.048/-0.026, 95% CL xi > -0.123 (arXiv:2404.02110 Table 2 P18+BAO+SN; "
                f"arXiv:1908.04281 Planck+BAO gives xi = -0.22 +0.21/-0.05 at 68% CL); "
                f"present-day effective DM->DE rate |xi| H_0 (Omega_Lambda/Omega_c) = {xi_dm_ide_2404_present_95:.3e} s^-1"
            ),
            caveats=(
                "Hubble-proportional late-time coupling Q = xi * H * rho_x (not constant fractional rate xi * rho_c); "
                "allows O(10%) late-time DM->DE exchange without being excluded, keeping the dark-matter sector open."
            ),
        ),
        PublishedBound(
            bound_id="dm_unimodular_late_step",
            sector="dark_matter",
            mechanism="Late-time unimodular matter-to-Lambda step transition (a* > 0.4, Planck+lensing+BAO+Pantheon+CC)",
            scaling="late_time_direct_share",
            energy_flow="loss",
            reference_cutoff_key="z_rec",
            xi_limit_magnitude_s_inv=None,
            direct_delta_lambda_share_limit=late_unimodular_share_95,
            confidence_level="95% CL (from 68% +/-0.0040)",
            model_independent=False,
            citations=("arXiv:2211.07424", "arXiv:1807.06209"),
            raw_observable_note="Delta_rho_Lambda * h^2 / rho_crit = 0.0010 +/- 0.0040 (68% CL, a* > 0.4, delta < 0.65)",
            caveats=(
                "Rules out generating 100% of Lambda_obs via a late-time (z <~ 1.5) step jump (< 2.9% at 95% CL), "
                "while leaving early-accumulated (z_max >= 1100) constant-rate dark-matter leaks completely open."
            ),
        ),
    )

    for b in bounds:
        validate_bound_provenance(b)
        validate_model_independence_flag(b)
    return bounds


def classify_bound_outcome(bound: PublishedBound, signed_share: float) -> str:
    """Apply pre-registered decision criteria to a single mechanism-specific bound."""
    validate_sign_convention(bound, signed_share)
    if bound.energy_flow == "gain":
        return "excluded_wrong_sign"
    if signed_share < 0.10:
        return "excluded_on_amplitude_for_stated_mechanism"
    if signed_share < 1.0:
        return "constrained_partial_share_for_stated_mechanism"
    return "open_permits_100pct_lambda"


def evaluate_bounds_against_budget(
    bounds: tuple[PublishedBound, ...],
    sector_cutoffs: dict[str, dict[str, dict[str, float]]],
    photon_cs_cutoffs: dict[str, dict[str, float]],
    cosmo: CosmologyParams,
    *,
    simpson_steps: int = DEFAULT_SIMPSON_STEPS,
    gl4_panels: int = DEFAULT_GL4_PANELS,
) -> list[dict[str, Any]]:
    """Compute signed and magnitude Delta_Lambda / Lambda_obs shares across cutoffs for every bound."""
    t0_s = dual_cosmic_time_interval_s(
        0.0, 1.0e15, cosmo, simpson_steps=simpson_steps, gl4_panels=gl4_panels
    )["delta_t_s"]
    evaluated: list[dict[str, Any]] = []
    for b in bounds:
        validate_bound_provenance(b)
        validate_model_independence_flag(b)

        sign_factor = 1.0 if b.energy_flow == "loss" else -1.0
        shares_by_cutoff: dict[str, dict[str, Any]] = {}

        if b.scaling == "late_time_direct_share":
            assert b.direct_delta_lambda_share_limit is not None
            signed_share = sign_factor * b.direct_delta_lambda_share_limit
            validate_sign_convention(b, signed_share)
            shares_by_cutoff["late_time_a_gt_0.4"] = {
                "xi_needed_s_inv": None,
                "signed_delta_lambda_share": signed_share,
                "abs_delta_lambda_share": abs(signed_share),
                "outcome": classify_bound_outcome(b, signed_share),
            }
            ref_signed = signed_share
            ref_outcome = classify_bound_outcome(b, signed_share)
            ref_xi_needed = None
        else:
            assert b.xi_limit_magnitude_s_inv is not None
            xi_signed = sign_factor * b.xi_limit_magnitude_s_inv
            table = photon_cs_cutoffs if b.scaling == "photon_number_density_cs" else sector_cutoffs[b.sector]
            for c_key, _, _ in CUTOFF_REDSHIFTS:
                xi_need = table[c_key]["xi_needed_s_inv"]
                signed_share = xi_signed / xi_need
                validate_sign_convention(b, signed_share)
                shares_by_cutoff[c_key] = {
                    "xi_needed_s_inv": xi_need,
                    "signed_delta_lambda_share": signed_share,
                    "abs_delta_lambda_share": abs(signed_share),
                    "outcome": classify_bound_outcome(b, signed_share),
                }
            ref_entry = shares_by_cutoff[b.reference_cutoff_key]
            ref_signed = ref_entry["signed_delta_lambda_share"]
            ref_outcome = ref_entry["outcome"]
            ref_xi_needed = ref_entry["xi_needed_s_inv"]

        # Backreaction check: fractional density loss over age of universe at xi_needed (if defined)
        backreaction_at_ref_xi_needed = (ref_xi_needed * t0_s) if ref_xi_needed is not None else None

        evaluated.append({
            "bound_id": b.bound_id,
            "sector": b.sector,
            "mechanism": b.mechanism,
            "scaling": b.scaling,
            "energy_flow": b.energy_flow,
            "sign_matches_positive_lambda": (b.energy_flow == "loss"),
            "model_independent": b.model_independent,
            "confidence_level": b.confidence_level,
            "citations": list(b.citations),
            "reference_cutoff_key": b.reference_cutoff_key,
            "xi_limit_signed_s_inv": (
                sign_factor * b.xi_limit_magnitude_s_inv
                if b.xi_limit_magnitude_s_inv is not None
                else None
            ),
            "xi_limit_magnitude_s_inv": b.xi_limit_magnitude_s_inv,
            "reference_xi_needed_s_inv": ref_xi_needed,
            "reference_signed_share": ref_signed,
            "reference_abs_share": abs(ref_signed),
            "reference_outcome": ref_outcome,
            "backreaction_xi_needed_times_t0": backreaction_at_ref_xi_needed,
            "shares_by_cutoff": shares_by_cutoff,
            "raw_observable_note": b.raw_observable_note,
            "caveats": b.caveats,
        })
    return evaluated


def build_candidate_b_verdict(
    sector_cutoffs: dict[str, dict[str, dict[str, float]]],
    evaluated_bounds: list[dict[str, Any]],
) -> CandidateBVerdict:
    """Assemble and guard-check the Five-Question Verdict for Candidate B."""
    cutoff_spans: dict[str, float] = {}
    for sec in ALLOWED_SECTORS:
        vals = [sector_cutoffs[sec][k]["xi_needed_s_inv"] for k, _, _ in CUTOFF_REDSHIFTS]
        cutoff_spans[sec] = max(vals) / min(vals)
    max_span = max(cutoff_spans.values())

    b_csl = next(e for e in evaluated_bounds if e["bound_id"] == "baryons_csl_white_coherent")
    p_cs = next(e for e in evaluated_bounds if e["bound_id"] == "photons_causal_set_endothermic")
    p_cs_exo = next(e for e in evaluated_bounds if e["bound_id"] == "photons_causal_set_exothermic_mag")
    dm_dcdm = next(e for e in evaluated_bounds if e["bound_id"] == "dm_dcdm_eftofboss_lifetime")
    dm_late = next(e for e in evaluated_bounds if e["bound_id"] == "dm_unimodular_late_step")

    questions: dict[str, dict[str, Any]] = {
        "Q1_follows": {
            "answer": "kinematically relaxes L19; predictive completion adds >1 non-information assumptions",
            "passes": False,
            "detail": (
                "Candidate B is unique in relaxing L19 (local nabla.T = 0 -> unimodular/trace-free gravity "
                "with integrable flux dJ = 0, formalized in variable_lambda_iff_clausius_and_flux). "
                "However, relaxing L19 alone leaves Lambda(t) completely undetermined; obtaining a prediction "
                "requires adding (1) integrability dJ = 0, (2) a specific dynamical non-conservation law "
                "(e.g. CSL collapse, causal-set diffusion, spin-curvature friction in arXiv:1711.05183, or dark-sector "
                "exchange Q), (3) a start epoch z_max, and (4) initial condition Lambda_{-infty} = 0."
            ),
        },
        "Q2_differs": {
            "answer": "yes formally (Lambda(t) varies); early-freezeout leaks mimic constant Lambda at late times",
            "passes": True,
            "detail": (
                "VariableLambdaSolutions != NonlinearGRSolutions (cosmologicalTraceDrift = 4*eps != 0) when J != 0. "
                "However, for constant-rate leaks starting at z_max >= 1e9 (or electroweak friction in arXiv:1711.05183), "
                ">99.9999% of Delta_Lambda accumulates before recombination, mimicking constant-Lambda GR at z < 1100."
            ),
        },
        "Q3_has_a_number": {
            "answer": "no (primary failure: free rate xi or coupling alpha, free cutoff z_max, free Lambda_{-infty})",
            "passes": False,
            "detail": (
                f"Neither information theory nor unimodular gravity fixes xi, z_max, or Lambda_{{-infty}}. "
                f"Across z_max in [1100, 4e14], xi_needed shifts by {cutoff_spans['baryons']:.2e}x (baryons/DM) "
                f"and {cutoff_spans['photons']:.2e}x (photons/neutrinos). Even electroweak spin-curvature friction "
                "(arXiv:1711.05183) yields Lambda ~ 4*alpha*Lambda_obs with a free dimensionless coupling alpha "
                "and assumes a protective symmetry Lambda_0 = 0."
            ),
        },
        "Q4_can_fail": {
            "answer": "mechanism-dependent (yes for lab/CMB/late-time channels; no for early-freezeout dark leaks)",
            "passes": True,
            "detail": (
                "Mechanisms with radiative, spectral-distortion, or late-time expansion signatures are directly tested "
                "(Majorana X-rays arXiv:2202.01343, COBE/FIRAS arXiv:astro-ph/9605054, Planck/BAO/SN IDE "
                "arXiv:2211.07424, arXiv:2104.04505, arXiv:2404.02110). Conversely, early-freezeout dark-matter or "
                "electroweak-curvature leaks (local R_lead/R_EW ~ 10^-24 in arXiv:1711.05183) lie many orders of "
                "magnitude below current or funded laboratory sensitivity."
            ),
        },
        "Q5_has_not_failed": {
            "answer": "split by mechanism: white-CSL & post-decoupling causal-set light fail; dark matter & early leaks open",
            "passes": True,
            "detail": (
                f"Mechanism-specific exclusions (NOT model-independent): white-noise m-p CSL on baryons fails on BOTH "
                f"sign (heating -> Delta_Lambda < 0) and magnitude ({b_csl['reference_abs_share']*100:.2f}% at z_hadron, "
                f"arXiv:2202.01343); post-decoupling causal-set photon diffusion allows <= {p_cs['reference_abs_share']*100:.2f}% "
                f"(endothermic, arXiv:0810.5591); late-time (a* > 0.4) unimodular jumps allow <= {dm_late['reference_abs_share']*100:.1f}% "
                f"(arXiv:2211.07424). Open entries: constant-rate dark-matter leak (DCDM bound permits "
                f"{dm_dcdm['reference_abs_share']:.1e}x Lambda_obs at z_rec, arXiv:2203.07440; IDE allows |xi| < 0.123 "
                "arXiv:2404.02110), neutrino leaks, colored-noise collapse, and electroweak friction (arXiv:1711.05183)."
            ),
        },
    }

    verdict = CandidateBVerdict(
        candidate="B (Energy non-conservation leaking into Lambda via unimodular gravity)",
        status="fails_at_Q3",
        failed_question=3,
        one_line_verdict=(
            "Fails at question 3 because neither information nor unimodular gravity fixes the leak rate xi "
            "(or coupling alpha), cutoff redshift z_max, or initial constant Lambda_{-infty}; it is the only "
            "candidate that relaxes L19 kinematically, while predictive completion adds a mechanism, white-noise "
            f"CSL fails on both sign and size (<={b_csl['reference_abs_share']*100:.2f}% at z_hadron), "
            f"post-decoupling causal-set light allows <={p_cs['reference_abs_share']*100:.2f}% endothermic "
            f"({p_cs_exo['reference_abs_share']*100:.2f}% exothermic mag), and dark-matter/neutrino/early-epoch "
            "leaks remain open."
        ),
        questions=questions,
    )
    validate_five_question_verdict(verdict, max_span)
    return verdict


# ---------------------------------------------------------------------------
# Full Campaign Runner
# ---------------------------------------------------------------------------
def run_campaign(
    *,
    simpson_steps: int = DEFAULT_SIMPSON_STEPS,
    gl4_panels: int = DEFAULT_GL4_PANELS,
    include_sensitivity: bool = True,
) -> dict[str, Any]:
    """Execute the complete pre-registered ASSUME-3b numerical budget and audit suite."""
    cosmo = PLANCK_2018_BASELINE
    validate_cosmology_params(cosmo)

    analytic_checks = verify_analytic_benchmarks()
    planted_controls = verify_planted_signal_controls(cosmo)

    # Cosmic age sanity check against Planck 2018 Table 1 (13.797 +/- 0.023 Gyr)
    age_info = dual_cosmic_time_interval_s(0.0, 1.0e15, cosmo, simpson_steps=simpson_steps, gl4_panels=gl4_panels)
    rec_time_info = dual_cosmic_time_interval_s(cosmo.z_star, 1.0e15, cosmo, simpson_steps=simpson_steps, gl4_panels=gl4_panels)

    # Baseline four-sector budget across all 4 cutoffs
    sector_cutoffs: dict[str, dict[str, dict[str, float]]] = {}
    for sector in ALLOWED_SECTORS:
        sector_cutoffs[sector] = {}
        for c_key, z_val, _ in CUTOFF_REDSHIFTS:
            sector_cutoffs[sector][c_key] = dual_integrate_sector(
                sector,
                z_val,
                cosmo,
                scaling="energy_density",
                simpson_steps=simpson_steps,
                gl4_panels=gl4_panels,
            )

    # Causal-set photon number-density scaling (n_gamma propto (1+z)^3) across all 4 cutoffs
    photon_cs_cutoffs: dict[str, dict[str, float]] = {}
    for c_key, z_val, _ in CUTOFF_REDSHIFTS:
        photon_cs_cutoffs[c_key] = dual_integrate_sector(
            "photons",
            z_val,
            cosmo,
            scaling="photon_number_density_cs",
            simpson_steps=simpson_steps,
            gl4_panels=gl4_panels,
        )

    # Late-time freezeout fraction: how much of Delta_Lambda forms AFTER z = 1100 vs BEFORE z = 1100
    freezeout_post_rec_fraction: dict[str, dict[str, float]] = {}
    for sector in ALLOWED_SECTORS:
        i_rec = sector_cutoffs[sector]["z_rec"]["integral_mean"]
        freezeout_post_rec_fraction[sector] = {
            c_key: i_rec / sector_cutoffs[sector][c_key]["integral_mean"]
            for c_key, _, _ in CUTOFF_REDSHIFTS
        }

    # Mechanism-specific published bounds
    bounds = build_opened_published_bounds(cosmo)
    evaluated_bounds = evaluate_bounds_against_budget(
        bounds,
        sector_cutoffs,
        photon_cs_cutoffs,
        cosmo,
        simpson_steps=simpson_steps,
        gl4_panels=gl4_panels,
    )

    # Replication cross-check against Josset-Perez-Sudarsky arXiv:1604.04183 Eq. (10) & Eq. (13)
    jps_baryon_zh = dual_integrate_sector(
        "baryons", 7.0e11, JPS_2016_PLANCK2015, simpson_steps=simpson_steps, gl4_panels=gl4_panels
    )
    jps_photon_cs_zdec = dual_integrate_sector(
        "photons",
        1100.0,
        JPS_2016_PLANCK2015,
        scaling="photon_number_density_cs",
        simpson_steps=simpson_steps,
        gl4_panels=gl4_panels,
    )
    jps_eq10_analytic = (
        JPS_2016_PLANCK2015.omega_lambda
        * math.sqrt(JPS_2016_PLANCK2015.omega_r_0)
        * JPS_2016_PLANCK2015.h0_s_inv
        / (JPS_2016_PLANCK2015.omega_b_0 * 7.0e11)
    )
    jps_eq13_analytic = (
        (3.0 / 2.0)
        * JPS_2016_PLANCK2015.omega_lambda
        * math.sqrt(JPS_2016_PLANCK2015.omega_m)
        * JPS_2016_PLANCK2015.h0_s_inv
        / (JPS_2016_PLANCK2015.omega_gamma_0 * (1100.0 ** 1.5))
    )

    sensitivity_payload: dict[str, Any] = {}
    if include_sensitivity:
        # Free-choice sensitivity checks (forge-campaign.md Rule 4)
        sens_bao = {
            sec: {
                "z_rec": dual_integrate_sector(sec, 1100.0, PLANCK_2018_BAO)["xi_needed_s_inv"],
                "z_hadron": dual_integrate_sector(sec, 7.0e11, PLANCK_2018_BAO)["xi_needed_s_inv"],
            }
            for sec in ALLOWED_SECTORS
        }
        sens_zstar = {
            sec: dual_integrate_sector(sec, cosmo.z_star, cosmo)["xi_needed_s_inv"]
            for sec in ALLOWED_SECTORS
        }
        sens_gstar = {
            sec: {
                c_key: dual_integrate_sector(sec, z_val, cosmo, sm_gstar_steps=True)["xi_needed_s_inv"]
                for c_key, z_val, _ in CUTOFF_REDSHIFTS
            }
            for sec in ALLOWED_SECTORS
        }
        sens_massive_nu = {
            c_key: dual_integrate_sector("neutrinos", z_val, cosmo, massive_nu=True)["xi_needed_s_inv"]
            for c_key, z_val, _ in CUTOFF_REDSHIFTS
        }
        sens_grid: dict[str, dict[str, float]] = {}
        for n_s, n_g in ((1000, 250), (4000, 1000), (8000, 2000), (16000, 4000)):
            r_b = dual_integrate_sector("baryons", 7.0e11, cosmo, simpson_steps=n_s, gl4_panels=n_g)
            r_p = dual_integrate_sector("photons", 7.0e11, cosmo, simpson_steps=n_s, gl4_panels=n_g)
            sens_grid[f"simpson_{n_s}_gl4_{n_g}"] = {
                "baryons_z_hadron_xi_needed": r_b["xi_needed_s_inv"],
                "baryons_rel_diff": r_b["integrator_rel_diff"],
                "photons_z_hadron_xi_needed": r_p["xi_needed_s_inv"],
                "photons_rel_diff": r_p["integrator_rel_diff"],
            }
        xi_csl_proton = csl_heating_rate_s_inv(0.494, M_NUCLEON_KG)
        xi_csl_amu = csl_heating_rate_s_inv(0.494, M_AMU_KG)
        xi_csl_sys_hi = csl_heating_rate_s_inv(0.509, M_NUCLEON_KG)
        xi_b_zh = sector_cutoffs["baryons"]["z_hadron"]["xi_needed_s_inv"]
        sens_csl_mass_sys = {
            "proton_central_share_abs": xi_csl_proton / xi_b_zh,
            "proton_plus_1sigma_sys_share_abs": xi_csl_sys_hi / xi_b_zh,
            "amu_central_share_abs": xi_csl_amu / xi_b_zh,
        }
        sensitivity_payload = {
            "planck2018_bao_xi_needed_s_inv": sens_bao,
            "exact_z_star_1089p92_xi_needed_s_inv": sens_zstar,
            "sm_gstar_steps_xi_needed_s_inv": sens_gstar,
            "massive_nu_0p06ev_xi_needed_s_inv": sens_massive_nu,
            "quadrature_grid_refinement": sens_grid,
            "csl_nucleon_mass_and_sys_edge": sens_csl_mass_sys,
        }

    verdict = build_candidate_b_verdict(sector_cutoffs, evaluated_bounds)

    max_rel_diff_all = max(
        [
            sector_cutoffs[s][k]["integrator_rel_diff"]
            for s in ALLOWED_SECTORS
            for k, _, _ in CUTOFF_REDSHIFTS
        ]
        + [photon_cs_cutoffs[k]["integrator_rel_diff"] for k, _, _ in CUTOFF_REDSHIFTS]
        + [age_info["integrator_rel_diff"], rec_time_info["integrator_rel_diff"]]
    )

    return {
        "schema": "physproof-assume3b-energy-leak/v1",
        "epistemic_status": "computed_not_proved",
        "kernel_authority": 0,
        "lean_bridge_theorem": "PhysProof.Physics.Gravity.ChainObservationalEquivalence.variable_lambda_iff_clausius_and_flux",
        "baseline_cosmology": {
            "name": cosmo.name,
            "citations": list(cosmo.citations),
            "h0_km_s_mpc": cosmo.h0_km_s_mpc,
            "h0_s_inv": cosmo.h0_s_inv,
            "omega_b_h2": cosmo.omega_b_h2,
            "omega_c_h2": cosmo.omega_c_h2,
            "omega_b_0": cosmo.omega_b_0,
            "omega_c_0": cosmo.omega_c_0,
            "omega_m": cosmo.omega_m,
            "omega_lambda": cosmo.omega_lambda,
            "omega_gamma_0": cosmo.omega_gamma_0,
            "omega_nu_rel_0": cosmo.omega_nu_rel_0,
            "omega_nu_nr_0": cosmo.omega_nu_nr_0,
            "omega_r_0": cosmo.omega_r_0,
            "n_eff": cosmo.n_eff,
            "t_cmb_k": cosmo.t_cmb_k,
            "z_star": cosmo.z_star,
            "rho_crit_kg_m3": cosmo.rho_crit_kg_m3,
            "rho_crit_j_m3": cosmo.rho_crit_j_m3,
            "lambda_obs_m_inv2": cosmo.lambda_obs_m_inv2,
            "computed_age_gyr": age_info["delta_t_gyr"],
            "computed_t_recombination_kyr": rec_time_info["delta_t_s"] / (1000.0 * JULIAN_YEAR_S),
        },
        "cutoffs": [
            {"key": k, "z_max": z, "description": desc}
            for k, z, desc in CUTOFF_REDSHIFTS
        ],
        "verification": {
            "analytic_benchmarks": analytic_checks,
            "planted_signal_controls": planted_controls,
            "max_integrator_rel_diff": max_rel_diff_all,
            "integrator_target_met_1e_6": max_rel_diff_all < PLAN_REL_DIFF_TARGET,
        },
        "jps_1604_04183_replication": {
            "eq10_baryons_zh_7e11_numerical_s_inv": jps_baryon_zh["xi_needed_s_inv"],
            "eq10_baryons_zh_7e11_rd_approx_s_inv": jps_eq10_analytic,
            "eq10_paper_quoted_s_inv": 4.3e-31,
            "eq13_photons_cs_zdec_1100_numerical_s_inv": jps_photon_cs_zdec["xi_needed_s_inv"],
            "eq13_photons_cs_zdec_1100_md_approx_s_inv": jps_eq13_analytic,
            "eq13_paper_quoted_s_inv": 6.0e-19,
        },
        "sector_xi_needed": sector_cutoffs,
        "photon_causal_set_n_gamma_xi_needed": photon_cs_cutoffs,
        "freezeout_post_recombination_fraction": freezeout_post_rec_fraction,
        "published_mechanism_bounds": evaluated_bounds,
        "sensitivity": sensitivity_payload,
        "candidate_b_verdict": asdict(verdict),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ASSUME-3b: Four-sector energy-leak-into-Lambda budget and published-limit table"
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for raw JSON results",
    )
    parser.add_argument(
        "--simpson-steps",
        type=int,
        default=DEFAULT_SIMPSON_STEPS,
        help="Even subinterval count for Integrator A (Composite Simpson)",
    )
    parser.add_argument(
        "--gl4-panels",
        type=int,
        default=DEFAULT_GL4_PANELS,
        help="Panel count for Integrator B (Composite 4-point Gauss-Legendre)",
    )
    args = parser.parse_args(argv)

    result = run_campaign(simpson_steps=args.simpson_steps, gl4_panels=args.gl4_panels)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    sha256 = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded, encoding="utf-8")

    print(f"ASSUME-3b complete: max_integrator_rel_diff={result['verification']['max_integrator_rel_diff']:.3e}")
    print(f"Computed Planck 2018 cosmic age: {result['baseline_cosmology']['computed_age_gyr']:.4f} Gyr")
    for sec in ALLOWED_SECTORS:
        s = result["sector_xi_needed"][sec]
        print(
            f"  {sec:12s}: z_rec={s['z_rec']['xi_needed_s_inv']:.3e}, "
            f"z_bbn={s['z_bbn']['xi_needed_s_inv']:.3e}, "
            f"z_hadron={s['z_hadron']['xi_needed_s_inv']:.3e}, "
            f"z_ew={s['z_ew']['xi_needed_s_inv']:.3e} s^-1"
        )
    print(f"Candidate B verdict: {result['candidate_b_verdict']['status']}")
    print(f"Raw JSON sha256: {sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
