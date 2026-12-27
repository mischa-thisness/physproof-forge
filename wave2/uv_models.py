"""Real Anomaly-Free Tree-Level UV/BSM Physics Templates for Wave 2 (Pure Stdlib Core).

Implements physically faithful, tree-level SMEFT/WET matching templates mapping
2D UV parameters `(g_eff, M_TeV)` onto:
  - 4D WET Wilson coefficients `(C9_bsmumu, C10_bsmumu, C9p_bsmumu, C10p_bsmumu)`
    at mu = 4.8 GeV (matching `wilson` / `flavio` conventions);
  - LHC high-pT dilepton contact-interaction channel (`pyhf` signal yield scaling
    `~ (g / M)^2` + subleading dim-6 squared `(g / M)^4`);
  - 1-loop analytic Muon g-2 contribution (`delta_amu` vs 2025 WP25 + Fermilab
    Run 1-6 residual `+38.5 +/- 63.7 x 10^-11`);
  - PDG 2026 `S007NE` effective neutrino count (`N_nu` vs `2.9963 +/- 0.0074`);
  - Exact integer chiral fermion anomaly spectra (SM gauge + gravitational +
    extra `U(1)'` mixed/cubic/gravitational cancellation);
  - Exact integer EFThedron / Bellazzini-Adams elastic positivity cones
    (`PositivitySpec`: `c_hh >= 0, c_wwww >= 0, c_ll >= 0, c_hq^2 <= c_hh * c_ll`).
    The four coefficients are typed-in weights times one common scale `(g / M)^2`, so the
    result is a property of the template and the same for every `(g_eff, M_TeV)`.

Four anomaly-free UV templates + explicit falsifiable negative-control mutants:
  1. `u1_lmu_ltau`   : Gauged U(1)_{L_mu - L_tau} Z' (vector muon C9, C10=0)
  2. `u1_b_minus_l`  : Gauged U(1)_{B - L} Z' + 3 nu_R (strong LHC dilepton reach)
  3. `scalar_lq_s3`  : Scalar Leptoquark S_3 = (3bar, 3, 1/3) (C9 = -C10)
  4. `vector_lq_u1`  : Vector Leptoquark U_1 = (3, 1, 2/3) (Pati-Salam, C9 = -C10)

Zero third-party dependencies in this module (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import hashlib
import math
import re
import struct
import zlib
from dataclasses import dataclass
from typing import Any

from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths
from wave2.grammar import (
    PDG2026_NNU_1E4,
    SM_ONE_GEN_FERMIONS,
    WP25_MUON_RESIDUAL_1E12,
    PositivitySpec,
    TheoryCertSpec,
    VectorZPrimeUvParams,
    WeylFermionSpec,
    check_anomalies,
    check_contract,
    check_positivity,
    check_vector_zprime_uv_matching,
    refuted_outside_nsigma,
    su3_dim_of,
)

# ---------------------------------------------------------------------------
# Physical constants & active 2025/2026 experimental baselines
# ---------------------------------------------------------------------------
GF_GEV_M2: float = 1.1663788e-5
VTB_VTS_ABS: float = 0.04106
ALPHA_EM_MB: float = 1.0 / 133.0
N_SM_GEV_M2: float = (4.0 * GF_GEV_M2 / math.sqrt(2.0)) * VTB_VTS_ABS * (
    ALPHA_EM_MB / (4.0 * math.pi)
)
# Canonical flavor scale Lambda_SM = N_SM^(-1/2) ~= 35.12 TeV
LAMBDA_SM_TEV: float = (1.0 / math.sqrt(N_SM_GEV_M2)) / 1000.0
LAMBDA_SM_SQ_TEV2: float = LAMBDA_SM_TEV * LAMBDA_SM_TEV

MUON_MASS_GEV: float = 0.1056583755
Z_MASS_GEV: float = 91.1876

WP25_MUON_RES_1E11: float = 38.5
WP25_MUON_ERR_1E11: float = math.hypot(14.5, 62.0)  # 63.6730...
PDG2026_NNU_VAL: float = 2.9963
PDG2026_NNU_ERR: float = 0.0074


@dataclass(frozen=True)
class ExtendedWeylFermion:
    """Left-handed Weyl multiplet with signed SU(3)_C rep (1, +3, -3) and scaled charges (6*Y, 6*Q')."""

    label: str
    su3_rep: int    # 1 = singlet, +3 = fundamental 3, -3 = antifundamental 3bar
    su2_dim: int    # 1 = singlet, 2 = doublet
    y6: int         # 6 * Y exact integer
    q_prime_6: int  # 6 * Q' exact integer (0 for SM-only / leptoquark bosons)

    @property
    def su3_dim(self) -> int:
        return su3_dim_of(self.su3_rep)

    def to_sm_spec(self) -> WeylFermionSpec:
        return WeylFermionSpec(
            su3_rep=self.su3_rep,
            su2_dim=self.su2_dim,
            y6=self.y6,
            q_prime_6=0,
        )

    def to_full_spec(self) -> WeylFermionSpec:
        return WeylFermionSpec(
            su3_rep=self.su3_rep,
            su2_dim=self.su2_dim,
            y6=self.y6,
            q_prime_6=self.q_prime_6,
        )


@dataclass(frozen=True)
class UvObservablesPrediction:
    """Tree-level + leading 1-loop prediction of a UV model at `(g_eff, M_TeV)`."""

    model_id: str
    g_eff: float
    m_tev: float
    wet_4d: tuple[float, float, float, float]  # (C9, C10, C9p, C10p) at mu = 4.8 GeV
    pyhf_mu_signal: float                      # non-negative LHC high-pT dim-6 yield strength
    delta_amu_1e11: float                      # Delta a_mu in units of 10^-11
    n_nu: float                                # Predicted LEP/PDG26 N_nu
    positivity: PositivitySpec                 # Scaled exact integer EFThedron cone
    trident_ratio: float                       # Ratio of (g/M) to 2-sigma neutrino trident limit

    @property
    def muon_delta_amu_1e12(self) -> int:
        return int(round(self.delta_amu_1e11 * 10.0))

    @property
    def n_nu_1e4(self) -> int:
        return int(round(self.n_nu * 10000.0))


@dataclass(frozen=True)
class UvModelTemplate:
    """Anomaly-free UV BSM completion template with tree-level SMEFT/WET matching."""

    model_id: str
    display_name: str
    spin: int
    sm_representation: str
    operator_grammar_depth: int
    n_free_params: int
    prior_g_max_1x: float
    prior_m_min_tev: float
    prior_m_max_tev: float
    fermion_spectrum: tuple[ExtendedWeylFermion, ...]
    eps_bs: float
    wet_c10_ratio: float        # C10 / C9 (0.0 for vector Z', -1.0 for S3/U1)
    lhc_eta_linear: float       # Leading ~ (g/M)^2 LHC contact-interaction coefficient
    lhc_eta_quadratic: float    # Subleading ~ (g/M)^4 dim-6 squared LHC coefficient
    amu_loop_prefactor: float   # Signed 1-loop g-2 coefficient (vector Z' uses Leveille integral)
    use_vector_zprime_amu: bool
    nnu_shift_coeff: float      # Effective Delta N_nu coefficient at (g/M)^2
    # Typed-in integer cone ratios (wHH, wWWWW, wLL, wHQ). They alone decide the positivity result.
    positivity_weights: tuple[int, int, int, int]
    trident_scale_tev: float    # 2-sigma neutrino trident M/g scale in TeV (0 if unconstrained)
    description: str

    def eval_point(self, g_eff: float, m_tev: float) -> UvObservablesPrediction:
        """Evaluate tree-level WET, LHC pyhf, 1-loop g-2, N_nu, and positivity at (g_eff, M_TeV)."""
        g = float(g_eff)
        m = float(m_tev)
        if m <= 0.0:
            raise ValueError(f"Mediator mass m_tev must be strictly positive, got {m}")

        ratio_sq = (g / m) ** 2  # TeV^-2
        # Tree-level WET matching onto (C9, C10, C9p, C10p) at mu = 4.8 GeV.
        # The sign of `g_eff` encodes the relative sign of the off-diagonal flavor-changing
        # mixing product (e.g. g_bs * g_mumu or y_bmu * y_smu^*), keeping priors symmetric
        # around SM null (g_eff = 0) with zero sign-selection bias: g_eff < 0 -> C9 < 0,
        # g_eff > 0 -> C9 > 0. Diagonal observables (LHC pyhf, 1-loop g-2, N_nu, positivity)
        # depend strictly on g_eff^2 >= 0.
        # For S3/U1 (wet_c10_ratio == -1), O9 - O10 = 2 (s_L gamma b_L)(mu_L gamma mu_L) -> factor 1/2.
        sign_g = -1.0 if g < 0.0 else (1.0 if g > 0.0 else 0.0)
        chirality_norm = 0.5 if self.wet_c10_ratio == -1.0 else 1.0
        c9 = sign_g * chirality_norm * abs(self.eps_bs) * LAMBDA_SM_SQ_TEV2 * ratio_sq
        c10 = self.wet_c10_ratio * c9
        wet_4d = (c9, c10, 0.0, 0.0)

        # LHC high-pT dilepton contact-interaction signal strength (~ (g/M)^2 + (g/M)^4)
        mu_lhc = max(
            0.0,
            self.lhc_eta_linear * ratio_sq + self.lhc_eta_quadratic * (ratio_sq * ratio_sq),
        )

        # 1-loop Muon g-2 contribution (in units of 10^-11)
        m_gev = m * 1000.0
        if self.use_vector_zprime_amu:
            delta_amu = vector_zprime_delta_amu(g, m_gev)
        else:
            delta_amu = self.amu_loop_prefactor * (g * g / (16.0 * math.pi * math.pi)) * (
                (MUON_MASS_GEV / m_gev) ** 2
            )
        delta_amu_1e11 = delta_amu * 1e11

        # PDG 2026 S007NE N_nu contribution (Z-Z' kinetic mixing or 1-loop Z -> nu nubar)
        log_factor = math.log(max(math.e, (m_gev / Z_MASS_GEV) ** 2))
        delta_nnu = self.nnu_shift_coeff * ratio_sq * log_factor
        n_nu = 3.0 + delta_nnu

        # Exact integer-scaled EFThedron / Bellazzini-Adams positivity cone. The common scale cancels
        # in every inequality, so this is no test of (g_eff, M_TeV).
        # Scale by 10^4 TeV^2 so multi-TeV (g/M)^2 ~ 0.01 maps to clean positive integers
        scale_int = max(1, int(round(ratio_sq * 10000.0))) if abs(g) > 0.0 else 0
        w_hh, w_wwww, w_ll, w_hq = self.positivity_weights
        positivity = PositivitySpec(
            c_hh=w_hh * scale_int,
            c_wwww=w_wwww * scale_int,
            c_ll=w_ll * scale_int,
            c_hq=w_hq * scale_int,
        )

        trident_ratio = (
            abs(g) / m * self.trident_scale_tev if self.trident_scale_tev > 0.0 else 0.0
        )
        return UvObservablesPrediction(
            model_id=self.model_id,
            g_eff=g,
            m_tev=m,
            wet_4d=wet_4d,
            pyhf_mu_signal=mu_lhc,
            delta_amu_1e11=delta_amu_1e11,
            n_nu=n_nu,
            positivity=positivity,
            trident_ratio=trident_ratio,
        )

    def to_theory_cert_spec(
        self,
        theory_id: str,
        g_eff: float,
        m_tev: float,
    ) -> TheoryCertSpec:
        """Convert an evaluated UV parameter point into an exact integer Lean TheoryCertSpec."""
        pred = self.eval_point(g_eff, m_tev)
        full_fermions = tuple(f.to_full_spec() for f in self.fermion_spectrum)
        return TheoryCertSpec(
            theory_id=theory_id,
            fermions=full_fermions,
            positivity=pred.positivity,
            muon_delta_amu_1e12=pred.muon_delta_amu_1e12,
            n_nu_1e4=pred.n_nu_1e4,
        )


# ---------------------------------------------------------------------------
# Exact 1-loop Leveille Muon g-2 integral for massive neutral vector Z'
# ---------------------------------------------------------------------------
def vector_zprime_amu_loop_function(mass_ratio_r: float, n_steps: int = 400) -> float:
    """Evaluate F(r) = int_0^1 [2 x^2 (1 - x) / (x^2 + r^2 (1 - x))] dx where r = M_Z' / m_mu.

    Uses the smooth boundary-layer substitution 1 - x = u^4 (dx = -4 u^3 du) so
    the corner near x -> 1 (width ~ 1/r^2) is resolved accurately across all r.
    """
    r = float(mass_ratio_r)
    if r <= 0.0:
        raise ValueError("mass_ratio_r must be strictly positive")
    if r > 500.0:
        # Asymptotic expansion accurate to < 2e-4 for M_Z' > 50 GeV: 2/(3 r^2)
        return 2.0 / (3.0 * r * r)

    r2 = r * r
    n = n_steps if n_steps % 2 == 0 else n_steps + 1
    h = 1.0 / n

    def integrand_u(u: float) -> float:
        t = u * u * u * u
        om = 1.0 - t
        denom = om * om + r2 * t
        return (2.0 * om * om * t / denom) * (4.0 * u * u * u)

    acc = integrand_u(0.0) + integrand_u(1.0)
    for k in range(1, n):
        u = k * h
        acc += (4.0 if k % 2 == 1 else 2.0) * integrand_u(u)
    return acc * h / 3.0


def vector_zprime_delta_amu(g_mu: float, m_zprime_gev: float) -> float:
    """Exact 1-loop vector Z' contribution to muon anomalous magnetic moment Delta a_mu."""
    r = float(m_zprime_gev) / MUON_MASS_GEV
    return (g_mu * g_mu / (8.0 * math.pi * math.pi)) * vector_zprime_amu_loop_function(r)


# ---------------------------------------------------------------------------
# Exact chiral fermion spectra & U(1)' gauge/gravitational anomaly checks
# ---------------------------------------------------------------------------
def _sm_gen_extended(gen: int, q_q6: int, q_l6: int, include_nur: bool = True) -> tuple[ExtendedWeylFermion, ...]:
    """Build one generation of left-handed Weyl fermions with signed SU(3)_C rep and exact 6*Y, 6*Q'."""
    base: list[ExtendedWeylFermion] = [
        ExtendedWeylFermion(f"Q_L{gen}", 3, 2, 1, q_q6),
        ExtendedWeylFermion(f"u_Rc{gen}", -3, 1, -4, -q_q6),
        ExtendedWeylFermion(f"d_Rc{gen}", -3, 1, 2, -q_q6),
        ExtendedWeylFermion(f"L_L{gen}", 1, 2, -3, q_l6),
        ExtendedWeylFermion(f"e_Rc{gen}", 1, 1, 6, -q_l6),
    ]
    if include_nur:
        base.append(ExtendedWeylFermion(f"nu_Rc{gen}", 1, 1, 0, -q_l6))
    return tuple(base)


SM_ONE_GEN_PLUS_NUR: tuple[WeylFermionSpec, ...] = SM_ONE_GEN_FERMIONS + (
    WeylFermionSpec(su3_rep=1, su2_dim=1, y6=0),  # nu_R^c (1, 1, Y=0)
)

U1_LMU_LTAU_SPECTRUM: tuple[ExtendedWeylFermion, ...] = (
    _sm_gen_extended(1, q_q6=0, q_l6=0, include_nur=True)
    + _sm_gen_extended(2, q_q6=0, q_l6=6, include_nur=True)   # L_mu: Q' = +1
    + _sm_gen_extended(3, q_q6=0, q_l6=-6, include_nur=True)  # L_tau: Q' = -1
)

U1_B_MINUS_L_SPECTRUM: tuple[ExtendedWeylFermion, ...] = (
    _sm_gen_extended(1, q_q6=2, q_l6=-6, include_nur=True)    # B-L: Q_q=+1/3, Q_l=-1, nu_Rc=+1
    + _sm_gen_extended(2, q_q6=2, q_l6=-6, include_nur=True)
    + _sm_gen_extended(3, q_q6=2, q_l6=-6, include_nur=True)
)

SCALAR_LQ_S3_SPECTRUM: tuple[ExtendedWeylFermion, ...] = (
    _sm_gen_extended(1, q_q6=0, q_l6=0, include_nur=False)
    + _sm_gen_extended(2, q_q6=0, q_l6=0, include_nur=False)
    + _sm_gen_extended(3, q_q6=0, q_l6=0, include_nur=False)
)

VECTOR_LQ_U1_SPECTRUM: tuple[ExtendedWeylFermion, ...] = (
    _sm_gen_extended(1, q_q6=0, q_l6=0, include_nur=True)
    + _sm_gen_extended(2, q_q6=0, q_l6=0, include_nur=True)
    + _sm_gen_extended(3, q_q6=0, q_l6=0, include_nur=True)
)

# Negative-control anomalous spectra
ANOMALOUS_U1_BL_NO_NUR_SPECTRUM: tuple[ExtendedWeylFermion, ...] = (
    _sm_gen_extended(1, q_q6=2, q_l6=-6, include_nur=False)
    + _sm_gen_extended(2, q_q6=2, q_l6=-6, include_nur=False)
    + _sm_gen_extended(3, q_q6=2, q_l6=-6, include_nur=False)
)


def check_extended_anomalies(fs: tuple[ExtendedWeylFermion, ...]) -> dict[str, Any]:
    """Exact integer verification of ALL SM + extra U(1)' gauge & gravitational anomalies."""
    sm_specs = tuple(f.to_sm_spec() for f in fs)
    sm_ok = check_anomalies(sm_specs)

    su3_sq_qp = sum(f.su2_dim * f.q_prime_6 for f in fs if f.su3_dim == 3)
    su2_sq_qp = sum(f.su3_dim * f.q_prime_6 for f in fs if f.su2_dim == 2)
    y_sq_qp = sum(f.su3_dim * f.su2_dim * (f.y6 ** 2) * f.q_prime_6 for f in fs)
    y_qp_sq = sum(f.su3_dim * f.su2_dim * f.y6 * (f.q_prime_6 ** 2) for f in fs)
    qp_cubic = sum(f.su3_dim * f.su2_dim * (f.q_prime_6 ** 3) for f in fs)
    grav_qp = sum(f.su3_dim * f.su2_dim * f.q_prime_6 for f in fs)

    u1_prime_ok = (
        su3_sq_qp == 0
        and su2_sq_qp == 0
        and y_sq_qp == 0
        and y_qp_sq == 0
        and qp_cubic == 0
        and grav_qp == 0
    )
    return {
        "all_ok": bool(sm_ok and u1_prime_ok),
        "sm_anomalies_ok": bool(sm_ok),
        "u1_prime_anomalies_ok": bool(u1_prime_ok),
        "su3_sq_u1p": su3_sq_qp,
        "su2_sq_u1p": su2_sq_qp,
        "u1y_sq_u1p": y_sq_qp,
        "u1y_u1p_sq": y_qp_sq,
        "u1p_cubic": qp_cubic,
        "grav_sq_u1p": grav_qp,
    }


# ---------------------------------------------------------------------------
# The 4 Canonical Anomaly-Free Tree-Level UV/BSM Templates
# ---------------------------------------------------------------------------
TEMPLATE_U1_LMU_LTAU = UvModelTemplate(
    model_id="u1_lmu_ltau",
    display_name="Gauged U(1)_{L_mu - L_tau} Z'",
    spin=1,
    sm_representation="(1, 1, 0)_V",
    operator_grammar_depth=2,
    n_free_params=2,
    prior_g_max_1x=0.35,
    prior_m_min_tev=1.5,
    prior_m_max_tev=15.0,
    fermion_spectrum=U1_LMU_LTAU_SPECTRUM,
    eps_bs=-VTB_VTS_ABS,        # VLQ CKM-like mixing -> C9 < 0, C10 = 0
    wet_c10_ratio=0.0,
    lhc_eta_linear=1.2,         # Sea-quark (b sbar) suppressed at LHC
    lhc_eta_quadratic=0.5,
    amu_loop_prefactor=1.0,
    use_vector_zprime_amu=True,
    nnu_shift_coeff=-0.0025,    # Loop-induced Z-Z' kinetic mixing shift in N_nu
    positivity_weights=(2, 1, 4, 2),  # c_HQ^2 = 4 <= 2*4 = 8 (unitary vector Z')
    trident_scale_tev=0.55,     # CCFR neutrino trident 2-sigma bound M/g >= 0.55 TeV
    description=(
        "Anomaly-free gauged U(1)_{L_mu-L_tau} vector boson with minimal VLQ b-s mixing: "
        "purely vector-muon C9_bsmumu (C10=0), positive 1-loop Delta a_mu, "
        "sea-quark-suppressed LHC dilepton contact yield, and neutrino trident / N_nu bounds."
    ),
)

TEMPLATE_U1_B_MINUS_L = UvModelTemplate(
    model_id="u1_b_minus_l",
    display_name="Gauged U(1)_{B-L} Z' (+ 3 nu_R)",
    spin=1,
    sm_representation="(1, 1, 0)_V",
    operator_grammar_depth=3,
    n_free_params=2,
    prior_g_max_1x=0.35,
    prior_m_min_tev=1.5,
    prior_m_max_tev=15.0,
    fermion_spectrum=U1_B_MINUS_L_SPECTRUM,
    eps_bs=-0.015,              # Family-universal B-L -> suppressed FV mixing
    wet_c10_ratio=0.0,
    lhc_eta_linear=140.0,       # Strong valence u,d quark -> ll LHC contact sensitivity
    lhc_eta_quadratic=60.0,
    amu_loop_prefactor=1.0,
    use_vector_zprime_amu=True,
    nnu_shift_coeff=-0.0040,    # Heavy seesaw nu_R decoupled + Z-Z' mixing shift
    positivity_weights=(3, 1, 6, 3),  # c_HQ^2 = 9 <= 3*6 = 18
    trident_scale_tev=0.0,
    description=(
        "Anomaly-free gauged U(1)_{B-L} Z' requiring 3 right-handed neutrinos nu_R: "
        "universal vector lepton coupling (C10=0), strong LHC high-pT valence-quark "
        "dilepton pyhf sensitivity, and heavy-nu_R decoupling for PDG 2026 N_nu."
    ),
)

TEMPLATE_SCALAR_LQ_S3 = UvModelTemplate(
    model_id="scalar_lq_s3",
    display_name="Scalar Leptoquark S_3 = (3bar, 3, 1/3)",
    spin=0,
    sm_representation="(3bar, 3, +1/3)_S",
    operator_grammar_depth=2,
    n_free_params=2,
    prior_g_max_1x=0.35,
    prior_m_min_tev=1.5,
    prior_m_max_tev=15.0,
    fermion_spectrum=SCALAR_LQ_S3_SPECTRUM,
    eps_bs=-VTB_VTS_ABS,        # Tree-level matching C9 = -C10 < 0
    wet_c10_ratio=-1.0,
    lhc_eta_linear=4.0,         # t-channel b bbar -> mu+ mu- scalar LQ contact yield
    lhc_eta_quadratic=2.0,
    amu_loop_prefactor=-1.5,    # Purely LH scalar LQ: negligible, slightly negative 1-loop g-2
    use_vector_zprime_amu=False,
    nnu_shift_coeff=-0.0030,    # 1-loop top/bottom Z -> nu nubar modification
    positivity_weights=(2, 1, 3, 1),  # c_HQ^2 = 1 <= 2*3 = 6
    trident_scale_tev=0.0,
    description=(
        "Spin-0 weak-triplet scalar leptoquark S_3 = (3bar, 3, 1/3) preserving SM anomalies "
        "identically: exact tree-level C9 = -C10 relation, strict EFThedron positivity, "
        "and negligible multi-TeV Delta a_mu / N_nu."
    ),
)

TEMPLATE_VECTOR_LQ_U1 = UvModelTemplate(
    model_id="vector_lq_u1",
    display_name="Vector Leptoquark U_1 = (3, 1, 2/3)",
    spin=1,
    sm_representation="(3, 1, +2/3)_V",
    operator_grammar_depth=3,
    n_free_params=2,
    prior_g_max_1x=0.35,
    prior_m_min_tev=1.5,
    prior_m_max_tev=15.0,
    fermion_spectrum=VECTOR_LQ_U1_SPECTRUM,
    eps_bs=-VTB_VTS_ABS,        # Tree-level Pati-Salam C9 = -C10 < 0 (zero tree b->s nu nu)
    wet_c10_ratio=-1.0,
    lhc_eta_linear=12.0,        # Spin-1 enhanced t-channel b bbar -> mu+ mu- contact yield
    lhc_eta_quadratic=8.0,
    amu_loop_prefactor=2.5,     # Positive tiny multi-TeV 1-loop g-2
    use_vector_zprime_amu=False,
    nnu_shift_coeff=-0.0012,    # Tree-level C_lq^(1) = C_lq^(3) suppresses Z -> nu nubar
    positivity_weights=(4, 3, 4, 2),  # c_HQ^2 = 4 <= 4*4 = 16 (distinct spin-1 c_WWWW > 0)
    trident_scale_tev=0.0,
    description=(
        "Pati-Salam style spin-1 vector leptoquark U_1 = (3, 1, 2/3) with 3 nu_R: "
        "exact tree-level C9 = -C10 with cancelled tree b->s nu nubar, spin-1 enhanced "
        "LHC high-pT dilepton reach, and distinct vector positivity cone."
    ),
)

ALL_UV_TEMPLATES: tuple[UvModelTemplate, ...] = (
    TEMPLATE_U1_LMU_LTAU,
    TEMPLATE_U1_B_MINUS_L,
    TEMPLATE_SCALAR_LQ_S3,
    TEMPLATE_VECTOR_LQ_U1,
)

UV_TEMPLATES_BY_ID: dict[str, UvModelTemplate] = {
    t.model_id: t for t in ALL_UV_TEMPLATES
}


def get_uv_template(model_id: str) -> UvModelTemplate:
    if model_id not in UV_TEMPLATES_BY_ID:
        raise KeyError(f"Unknown UV model template: {model_id!r}")
    return UV_TEMPLATES_BY_ID[model_id]


# ---------------------------------------------------------------------------
# Falsifiable Negative-Control UV Mutants (empirical + Class A kernel controls)
# ---------------------------------------------------------------------------
def build_wp20_light_lmu_ltau_mutant(
    m_zprime_gev: float = 0.10,
    target_delta_amu_1e11: float = 249.0,
) -> tuple[float, UvObservablesPrediction]:
    """Solve exact 1-loop coupling g_Z' for a light L_mu-L_tau Z' tuned to obsolete WP20 +249e-11."""
    r = m_zprime_gev / MUON_MASS_GEV
    loop_f = vector_zprime_amu_loop_function(r)
    target_amu = target_delta_amu_1e11 * 1e-11
    g_tuned = math.sqrt(target_amu * 8.0 * math.pi * math.pi / loop_f)
    pred = TEMPLATE_U1_LMU_LTAU.eval_point(g_eff=g_tuned, m_tev=m_zprime_gev / 1000.0)
    return g_tuned, pred


def build_uv_cert_controls(
    *,
    theory_id: str = "UvZPrimeLeptoquark",
    candidate_template: UvModelTemplate = TEMPLATE_U1_LMU_LTAU,
    candidate_g_eff: float = -0.25,
    candidate_m_tev: float = 3.5,
) -> tuple[TheoryCertSpec, list[tuple[str, TheoryCertSpec]], dict[str, Any]]:
    """Build Cert #2 passing multi-TeV UV candidate PLUS 4 falsifiable negative-control mutants.

    Negative controls test EVERY clause of `Contract.lean` + extended U(1)' anomalies:
      1. `mutantAnomalousU1Gauge`: three-generation U(1)_{B-L} without nu_R. Its SM hypercharges are
         the normal ones; only the B-L charge is anomalous.
      2. `mutantPositivityNegativeCoupling`: ghost/negative-coupling violation (`c_ll = -4 < 0`).
      3. `mutantLightLmuLtauWp20`: light 100 MeV U(1)_{L_mu-L_tau} Z' tuned to obsolete WP20 +249e-11
         (refuted at > 3.3 sigma by active 2025 WP25 + Fermilab Run 1-6).
      4. `mutantLightDiracNuRNnu`: light thermalized Dirac nu_R predicting N_nu = 3.2500
         (refuted at > 34 sigma by PDG 2026 S007NE 2.9963 +/- 0.0074).
    """
    candidate = candidate_template.to_theory_cert_spec(
        theory_id=theory_id,
        g_eff=candidate_g_eff,
        m_tev=candidate_m_tev,
    )
    if not check_contract(candidate):
        raise ValueError(f"Selected UV candidate ({candidate_template.model_id}) failed check_contract")

    # Control M1: 3-generation gauged U(1)_{B-L} WITHOUT right-handed neutrinos nu_R
    # (SM anomalies all vanish == 0, rejected in Lean kernel via [U(1)']^3 = -648 & [grav^2 U(1)'] = -18!)
    anomalous_fermions = tuple(f.to_full_spec() for f in ANOMALOUS_U1_BL_NO_NUR_SPECTRUM)
    m_anomalous = TheoryCertSpec(
        theory_id=f"{theory_id}_AnomalousU1Gauge",
        fermions=anomalous_fermions,
        positivity=PositivitySpec(c_hh=2, c_wwww=1, c_ll=4, c_hq=1),
        muon_delta_amu_1e12=1,
        n_nu_1e4=30000,
    )

    # Control M2: Positivity-violating negative-coupling mutant (c_ll = -4 < 0 violates dispersion bound)
    m_positivity = TheoryCertSpec(
        theory_id=f"{theory_id}_PositivityNegativeCoupling",
        fermions=candidate.fermions,
        positivity=PositivitySpec(c_hh=2, c_wwww=1, c_ll=-4, c_hq=0),
        muon_delta_amu_1e12=1,
        n_nu_1e4=30000,
    )

    # Control M3: Light 100 MeV U(1)_{L_mu-L_tau} Z' tuned to obsolete WP20 +249e-11 (refuted >3 sigma)
    g_wp20, pred_wp20 = build_wp20_light_lmu_ltau_mutant(m_zprime_gev=0.10, target_delta_amu_1e11=249.0)
    m_wp20 = TheoryCertSpec(
        theory_id=f"{theory_id}_LightLmuLtauWp20",
        fermions=SM_ONE_GEN_PLUS_NUR,
        positivity=PositivitySpec(c_hh=2, c_wwww=1, c_ll=4, c_hq=2),
        muon_delta_amu_1e12=pred_wp20.muon_delta_amu_1e12,  # exactly 2490
        n_nu_1e4=30000,
    )

    # Control M4: Light thermalized Dirac nu_R in U(1)_{B-L} (N_nu = 3.2500 -> refuted >34 sigma by PDG26)
    m_nnu = TheoryCertSpec(
        theory_id=f"{theory_id}_LightDiracNuRNnu",
        fermions=SM_ONE_GEN_PLUS_NUR,
        positivity=PositivitySpec(c_hh=3, c_wwww=1, c_ll=6, c_hq=3),
        muon_delta_amu_1e12=1,
        n_nu_1e4=32500,
    )

    mutants: list[tuple[str, TheoryCertSpec]] = [
        ("mutantAnomalousU1Gauge", m_anomalous),
        ("mutantPositivityNegativeCoupling", m_positivity),
        ("mutantLightLmuLtauWp20", m_wp20),
        ("mutantLightDiracNuRNnu", m_nnu),
    ]

    # Verify all negative controls fail closed & verify extended U(1)_{B-L} without nu_R fails
    bl_no_nur_audit = check_extended_anomalies(ANOMALOUS_U1_BL_NO_NUR_SPECTRUM)
    wp20_pull = (pred_wp20.delta_amu_1e11 - WP25_MUON_RES_1E11) / WP25_MUON_ERR_1E11
    nnu_pull = (3.2500 - PDG2026_NNU_VAL) / PDG2026_NNU_ERR

    diagnostics = {
        "candidate_model_id": candidate_template.model_id,
        "candidate_g_eff": round(candidate_g_eff, 6),
        "candidate_m_tev": round(candidate_m_tev, 6),
        "candidate_contract_pass": check_contract(candidate),
        "candidate_positivity_tests_the_point": False,  # fixed by the template's typed-in weights
        "candidate_extended_anomalies": check_extended_anomalies(candidate_template.fermion_spectrum),
        "u1_bl_without_nur_rejected": not bl_no_nur_audit["all_ok"],
        "u1_bl_without_nur_anomalies": bl_no_nur_audit,
        "mutant_anomalous_u1_gauge_rejected": (
            not check_anomalies(m_anomalous.fermions) and not check_contract(m_anomalous)
        ),
        "mutant_positivity_negative_coupling_rejected": (
            not check_positivity(m_positivity.positivity) and not check_contract(m_positivity)
        ),
        "mutant_light_lmu_ltau_wp20_g_eff": round(g_wp20, 8),
        "mutant_light_lmu_ltau_wp20_m_gev": 0.10,
        "mutant_light_lmu_ltau_wp20_delta_amu_1e12": m_wp20.muon_delta_amu_1e12,
        "mutant_light_lmu_ltau_wp20_pull_sigma": round(wp20_pull, 4),
        "mutant_light_lmu_ltau_wp20_refuted_gt_3sigma": refuted_outside_nsigma(
            m_wp20.muon_delta_amu_1e12, WP25_MUON_RESIDUAL_1E12, 3
        ),
        "mutant_light_dirac_nur_nnu_pull_sigma": round(nnu_pull, 4),
        "mutant_light_dirac_nur_refuted_gt_3sigma": refuted_outside_nsigma(
            m_nnu.n_nu_1e4, PDG2026_NNU_1E4, 3
        ),
    }
    return candidate, mutants, diagnostics


# ---------------------------------------------------------------------------
# Pure-Init Class A Lean 4.37 Emitter for UV/BSM Cert #2
# ---------------------------------------------------------------------------
_THEORY_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")


def _fmt_lean_int(v: int) -> str:
    return f"({v})" if v < 0 else str(v)


def _fmt_lean_fermion_item(f: WeylFermionSpec) -> str:
    base = (
        f"su3Rep := {_fmt_lean_int(f.su3_rep)}, "
        f"su2Dim := {_fmt_lean_int(f.su2_dim)}, "
        f"y6 := {_fmt_lean_int(f.y6)}"
    )
    if f.q_prime_6 != 0:
        base += f", qPrime6 := {_fmt_lean_int(f.q_prime_6)}"
    return "{ " + base + " }"


def _fmt_lean_fermions(fs: tuple[WeylFermionSpec, ...]) -> str:
    items = [_fmt_lean_fermion_item(f) for f in fs]
    return "[\n    " + ",\n    ".join(items) + " ]"


def _fmt_lean_contract_def(name: str, spec: TheoryCertSpec) -> str:
    p = spec.positivity
    return (
        f"def {name} : TheoryCertContract where\n"
        f"  fermions := {_fmt_lean_fermions(spec.fermions)}\n"
        f"  positivity := {{ cHH := {_fmt_lean_int(p.c_hh)}, cWWWW := {_fmt_lean_int(p.c_wwww)}, "
        f"cLL := {_fmt_lean_int(p.c_ll)}, cHQ := {_fmt_lean_int(p.c_hq)} }}\n"
        f"  muonDeltaAmu1e12 := {_fmt_lean_int(spec.muon_delta_amu_1e12)}\n"
        f"  nNu1e4 := {_fmt_lean_int(spec.n_nu_1e4)}\n"
    )


def vector_zprime_uv_params(template: UvModelTemplate, g_eff: float, m_tev: float) -> VectorZPrimeUvParams:
    """Round a U(1)_{L_mu-L_tau} point to the integers of `Contract.checkVectorZPrimeUvMatching`.

    Build the candidate at `g_1e4 / 1e4` and `m_gev / 1e3`, so that both describe the same point.
    """
    if template.model_id != TEMPLATE_U1_LMU_LTAU.model_id:
        raise ValueError(
            f"No UV matching check for {template.model_id}: a certificate for it would lack "
            "candidate_uv_matching_ok, which PhysProof/Validation/RootGates.lean needs"
        )
    g_1e4 = int(round(g_eff * 10000.0))
    m_gev = int(round(m_tev * 1000.0))
    pred = template.eval_point(g_1e4 / 10000.0, m_gev / 1000.0)
    return VectorZPrimeUvParams(g_1e4=g_1e4, m_gev=m_gev, scale_1e4=pred.positivity.c_wwww)


def render_uv_theory_cert_lean(
    theory_id: str,
    candidate: TheoryCertSpec,
    mutants: list[tuple[str, TheoryCertSpec]],
    *,
    header_summary: str | None = None,
    uv_params: VectorZPrimeUvParams | None = None,
) -> str:
    """Render pure-Init Class A Lean 4.37 certificate (0 Mathlib, 0 sorry, decide-only)."""
    if not _THEORY_ID_RE.match(theory_id):
        raise ValueError(f"Invalid theory_id: {theory_id!r}")
    if not check_contract(candidate):
        raise ValueError("Refusing to emit Lean certificate for candidate failing check_contract")
    if uv_params is not None and not check_vector_zprime_uv_matching(uv_params, candidate):
        raise ValueError("Refusing to emit Lean certificate failing check_vector_zprime_uv_matching")
    if len(mutants) < 2:
        raise ValueError("At least 2 failing negative-control mutants are required")
    for m_name, m_spec in mutants:
        if check_contract(m_spec):
            raise ValueError(f"Negative-control mutant '{m_name}' unexpectedly passed check_contract")

    if header_summary is None:
        header = (
            f"/-! Wave 2 Class A Cert ({theory_id}) — UV candidate pass + "
            f"{len(mutants)} mutant refutations. -/"
        )
    else:
        header = f"/-! {header_summary.strip()} -/"
    if "\n" in header or len(header) > 100:
        header = f"/-! Wave 2 Class A Cert ({theory_id}) — Pure-Init UV pass + mutant controls. -/"

    mutant_defs = "\n".join(_fmt_lean_contract_def(m_name, m_spec) for m_name, m_spec in mutants)
    mutant_names = ", ".join(m_name for m_name, _ in mutants)

    uv_def_block = ""
    mutant_theorems: list[str] = []
    extra_theorems: list[str] = []
    assert_lines: list[str] = ["assert_pure_kernel candidate_contract_ok"]

    if uv_params is not None:
        uv_def_block = (
            "def candidateUvParams : VectorZPrimeUvParams :=\n"
            f"  {{ g1e4 := {_fmt_lean_int(uv_params.g_1e4)}, "
            f"mGeV := {_fmt_lean_int(uv_params.m_gev)}, "
            f"scale1e4 := {_fmt_lean_int(uv_params.scale_1e4)} }}\n\n"
        )
        extra_theorems.append(
            "theorem candidate_uv_matching_ok :\n"
            "    checkVectorZPrimeUvMatching candidateUvParams candidateSpec = true := by\n"
            "  decide\n"
        )
        assert_lines.append("assert_pure_kernel candidate_uv_matching_ok")

    for m_name, m_spec in mutants:
        thm_name = f"{m_name}_rejected"
        mutant_theorems.append(
            f"theorem {thm_name} : checkContract {m_name} = false := by\n  decide\n"
        )
        assert_lines.append(f"assert_pure_kernel {thm_name}")

        if refuted_outside_nsigma(m_spec.muon_delta_amu_1e12, WP25_MUON_RESIDUAL_1E12, 3):
            ex_name = f"{m_name}_refuted_gt_3sigma_wp25"
            extra_theorems.append(
                f"theorem {ex_name} :\n"
                f"    refutedOutsideNSigma {m_name}.muonDeltaAmu1e12 wp25MuonResidual1e12 3 = true := by\n"
                f"  decide\n"
            )
            assert_lines.append(f"assert_pure_kernel {ex_name}")

        if refuted_outside_nsigma(m_spec.n_nu_1e4, PDG2026_NNU_1E4, 3):
            ex_name = f"{m_name}_refuted_gt_3sigma_pdg26"
            extra_theorems.append(
                f"theorem {ex_name} :\n"
                f"    refutedOutsideNSigma {m_name}.nNu1e4 pdg2026Nnu1e4 3 = true := by\n"
                f"  decide\n"
            )
            assert_lines.append(f"assert_pure_kernel {ex_name}")

    assert_lines.append("assert_pure_kernel cert_bundle_all_controls_pass")
    assert_lines += [ln.replace("assert_pure_kernel", "assert_zero_axioms") for ln in assert_lines]
    extra_block = ("\n".join(extra_theorems) + "\n") if extra_theorems else ""

    src = (
        "import PhysProof.Targets.TheoryCerts.Contract\n"
        "\n"
        f"{header}\n"
        "\n"
        f"namespace PhysProof.TheoryCerts.{theory_id}\n"
        "\n"
        f"{_fmt_lean_contract_def('candidateSpec', candidate)}\n"
        f"{uv_def_block}"
        f"{mutant_defs}\n"
        "theorem candidate_contract_ok : checkContract candidateSpec = true := by\n"
        "  decide\n\n"
        + "\n".join(mutant_theorems)
        + "\n"
        + extra_block
        + "def verifiedBundle : VerifiedTheoryBundle where\n"
        + "  candidate := candidateSpec\n"
        + f"  mutants := [{mutant_names}]\n"
        + "  candidateOk := candidate_contract_ok\n"
        + "  minMutants := by decide\n"
        + "  mutantsFail := by decide\n\n"
        + "theorem cert_bundle_all_controls_pass :\n"
        + "    checkContract verifiedBundle.candidate = true ∧\n"
        + "    verifiedBundle.mutants.length ≥ 2 ∧\n"
        + "    verifiedBundle.mutants.all (fun m => !checkContract m) = true :=\n"
        + "  ⟨verifiedBundle.candidateOk, verifiedBundle.minMutants, verifiedBundle.mutantsFail⟩\n\n"
        + "\n".join(assert_lines)
        + "\n\n"
        + f"end PhysProof.TheoryCerts.{theory_id}\n"
    )
    assert_zero_pii(src, context=f"TheoryCerts/{theory_id}/Cert.lean")
    return src


# ---------------------------------------------------------------------------
# Split PPLE v1 Lazy Epoch Node Shard (`engine-nodes-<epoch>.bin`, kind = 1)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PpleShardNode:
    """48-byte search-tree node record for split PPLE v1 epoch shards (kind = 1)."""

    episode_id: int
    node_id: int
    parent_node_id: int  # 0xFFFFFFFF for root
    summary: str
    status_flags: int    # bit0=pass/survived, bit1=nanoda_ok, bit2=neg_control_refuted
    score: float
    elapsed_ms: int
    digest_prefix: bytes  # 16 bytes


def encode_pple_v1_shard(
    epoch_id: int,
    nodes: list[PpleShardNode],
) -> tuple[bytes, str]:
    """Encode a spec-compliant split PPLE v1 epoch node shard (`engine-nodes-<epoch>.bin`, kind=1)."""
    if len(nodes) > 1_000_000:
        raise ValueError("node_count exceeds PPLE v1 shard ceiling (1_000_000)")

    pool = bytearray()

    def intern(s: str) -> tuple[int, int]:
        assert_zero_pii(s, context="pple_shard_string_pool")
        b = s.encode("utf-8")
        if len(b) > 0xFFFF:
            raise ValueError(f"PPLE shard summary exceeds u16 length: {len(b)}")
        off = len(pool)
        pool.extend(b)
        return off, len(b)

    node_strs = [intern(nd.summary) for nd in nodes]

    nodes_off = 64
    str_off = nodes_off + len(nodes) * 48
    str_len = len(pool)

    node_blob = bytearray()
    for nd, (s_off, s_len) in zip(nodes, node_strs):
        if len(nd.digest_prefix) != 16:
            raise ValueError("PpleShardNode.digest_prefix must be exactly 16 bytes")
        node_blob.extend(
            struct.pack(
                "<QIIIHHfI16s",
                int(nd.episode_id),
                int(nd.node_id),
                int(nd.parent_node_id),
                s_off,
                s_len,
                int(nd.status_flags),
                float(nd.score),
                int(nd.elapsed_ms),
                nd.digest_prefix,
            )
        )

    shard_digest = hashlib.sha256(bytes(node_blob) + bytes(pool)).digest()
    header = struct.pack(
        "<4sHHIIIIII32s",
        b"PPLE",
        1,  # version
        1,  # kind = epoch node shard
        len(nodes),
        int(epoch_id),
        nodes_off,
        str_off,
        str_len,
        0,  # reserved = 0
        shard_digest,
    )
    assert len(header) == 64

    body = bytes(header) + bytes(node_blob) + bytes(pool)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc), shard_digest.hex()


def validate_pple_v1_shard_bytes(raw: bytes) -> tuple[bool, list[str]]:
    """Pure-Python mirror of `edge.wasm::validate_pple` (kind=1) for zero-dep CI."""
    errs: list[str] = []
    if len(raw) < 68:
        return False, ["code=1: file too small (< 68 bytes)"]
    magic, ver, kind, node_n, _epoch, nodes_off, str_off, str_len, reserved, _digest = (
        struct.unpack_from("<4sHHIIIIII32s", raw, 0)
    )
    if magic != b"PPLE":
        errs.append("code=2: bad magic")
    if ver != 1 or kind != 1 or reserved != 0:
        errs.append(f"code=3: unsupported version={ver} kind={kind} reserved={reserved}")
    if node_n > 1_000_000:
        errs.append(f"code=4: node_count={node_n} exceeds PPLE v1 shard ceiling")
    if nodes_off < 64 or nodes_off % 8 != 0 or nodes_off + node_n * 48 > len(raw) - 4:
        errs.append("code=4: nodes table misaligned/OOB")
    if str_off < nodes_off + node_n * 48 or str_off + str_len + 4 != len(raw):
        errs.append("code=6: string pool / trailer length mismatch")
    if not errs:
        for gap_label, gap in (
            ("header_to_nodes", raw[64:nodes_off]),
            ("nodes_to_str_pool", raw[nodes_off + node_n * 48 : str_off]),
        ):
            if any(b != 0 for b in gap):
                errs.append(f"code=6: non-zero padding bytes in {gap_label}")
    for idx in range(min(node_n, 1_000_001)):
        base = nodes_off + idx * 48
        if base + 48 > len(raw) - 4:
            errs.append(f"code=4: node {idx} truncated")
            break
        _ep, _nid, _pid, s_off, s_len, _flags, _score, _ms, _dig = struct.unpack_from(
            "<QIIIHHfI16s", raw, base
        )
        if s_off + s_len > str_len:
            errs.append(f"code=7: node {idx} string slice OOB")
        if _score != _score:
            errs.append(f"code=11: node {idx} NaN score")
    if not errs:
        expected_digest = hashlib.sha256(
            raw[nodes_off : nodes_off + node_n * 48] + raw[str_off : str_off + str_len]
        ).digest()
        if _digest != expected_digest:
            errs.append("code=10: header shard_sha256 mismatch")
    expected_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    actual_crc = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    if expected_crc != actual_crc:
        errs.append(f"code=8: CRC32 mismatch (expected={expected_crc:#x}, actual={actual_crc:#x})")
    try:
        pool_text = raw[str_off : str_off + str_len].decode("utf-8")
        pii = find_pii_or_local_paths(pool_text)
        if pii:
            errs.append(f"pii_in_string_pool: {pii}")
    except UnicodeDecodeError:
        errs.append("code=9: invalid UTF-8 string pool")
    return len(errs) == 0, errs

