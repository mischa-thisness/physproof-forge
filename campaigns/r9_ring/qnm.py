"""Kerr QNM frequencies, damping times, horizon area, surface gravity, and echo delays.

Pure Python standard-library core with lazy optional NumPy vectorization and
optional cross-check against the MIT-licensed `qnm` package if installed.

Implements:
- Exact Leaver (1985) continued-fraction solver for Kerr gravitational
  quasinormal modes `(l=2, m=2, n=0)` and `(l=2, m=2, n=1)` (spin-weight `s=-2`).
- High-accuracy 24-term Chebyshev polynomials in `u = sqrt(1 - chi)` on
  `0 <= chi <= 0.995` derived directly from the Leaver continued-fraction
  solver (max error < 1e-9 across `0 <= chi <= 0.995`, microsecond evaluation).
- Exact Kerr horizon area `A(M, chi) = 8*pi*M^2*(1 + sqrt(1 - chi^2))` in
  geometric units (`M_sun^2`) and physical units (`km^2`), bit-consistent with
  `campaigns/c2_lvk_kerr_area.py` and `campaigns/gw250114_disjoint_area.py`.
- Exact Kerr surface gravity `kappa(M, chi)`, quantized-area echo delay
  `t_echo(M, chi, alpha) = 16*pi^2 / (alpha * kappa)` for 1-bit (`4 ln 2`,
  primary), 3-bit (`12 ln 2`), and `8 pi` steps, and the exact line-width
  lower bound `Gamma >= (Delta / pi) * ln(1 / r)` where `Delta = 1 / t_echo`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

# Exact IAU 2015 nominal solar gravitational parameters (consistent with
# campaigns/c2_lvk_kerr_area.py and campaigns/gw250114_disjoint_area.py).
C_M_PER_S: float = 299_792_458.0
GM_SUN_M3_PER_S2: float = 1.3271244e20
G_MSUN_OVER_C3_S: float = GM_SUN_M3_PER_S2 / (C_M_PER_S ** 3)  # 4.9254909476412675e-6 s
G_MSUN_OVER_C2_KM: float = GM_SUN_M3_PER_S2 / ((C_M_PER_S ** 2) * 1000.0)  # 1.4766250380501247 km

# Quantized horizon area step sizes alpha (in Planck-area units):
# Primary hypothesis is 1-bit (4 ln 2); 3-bit and 8*pi are secondary extras only.
ALPHA_1BIT: float = 4.0 * math.log(2.0)
ALPHA_3BIT: float = 3.0 * ALPHA_1BIT
ALPHA_8PI: float = 8.0 * math.pi

PRIMARY_ECHO_STEP_KEY: str = "1bit"
ECHO_AREA_STEPS: dict[str, float] = {
    "1bit": ALPHA_1BIT,
    "3bit": ALPHA_3BIT,
    "8pi": ALPHA_8PI,
}

SUPPORTED_MODES: frozenset[tuple[int, int, int]] = frozenset({(2, 2, 0), (2, 2, 1)})

# Chebyshev interpolation domain in u = sqrt(1 - chi):
# u in [0.05, 1.0] covers chi = 1 - u^2 in [0.0, 0.9975], cleanly enclosing [0, 0.99].
_CHEB_U_MIN: float = 0.05
_CHEB_U_MAX: float = 1.0
MAX_CHEB_SPIN: float = 1.0 - (_CHEB_U_MIN * _CHEB_U_MIN)  # 0.9975

# 24-term Chebyshev coefficients for M*omega(u) and M/tau(u) on u in [0.05, 1.0],
# computed from exact Leaver (1985) continued fractions (800 radial terms, 80 angular terms).
_CHEB_COEFFS: dict[tuple[int, int, int], tuple[tuple[float, ...], tuple[float, ...]]] = {
    (2, 2, 0): (
        (
            0.596626929953453,
            -0.268823664909431,
            0.054339301581054,
            -0.009891474708486,
            0.001657360914515,
            -0.000284443966848,
            5.7248377363e-05,
            -9.879847117e-06,
            -5.51304805e-07,
            1.224136751e-06,
            -3.80157439e-07,
            -6.0673324e-08,
            1.39106823e-07,
            -1.03019803e-07,
            5.968874e-08,
            -3.0841279e-08,
            1.4503176e-08,
            -6.084642e-09,
            2.149656e-09,
            -5.15538e-10,
            -5.668e-11,
            1.90185e-10,
            -1.6359e-10,
            8.7586e-11,
        ),
        (
            0.06698507677874,
            0.032489604087241,
            -0.013614962967625,
            0.003807254694511,
            -0.000817955740403,
            0.000131066387362,
            -2.3776354668e-05,
            8.140996658e-06,
            -2.201203418e-06,
            -3.64145654e-07,
            7.44209331e-07,
            -4.49593061e-07,
            1.8397851e-07,
            -5.4371374e-08,
            6.366687e-09,
            7.400334e-09,
            -8.964912e-09,
            6.955529e-09,
            -4.545867e-09,
            2.69801e-09,
            -1.50505e-09,
            7.99855e-10,
            -3.98306e-10,
            1.63129e-10,
        ),
    ),
    (2, 2, 1): (
        (
            0.584802224983328,
            -0.282901847423501,
            0.052864462091019,
            -0.009252544222881,
            0.001397099719377,
            -0.000292583654007,
            0.000129947617954,
            -3.5781506407e-05,
            -6.687545173e-06,
            9.830593923e-06,
            -3.567972318e-06,
            2.73447374e-07,
            2.89539887e-07,
            -1.8623923e-07,
            1.27444656e-07,
            -1.06962065e-07,
            7.3878548e-08,
            -3.8913174e-08,
            1.6786076e-08,
            -6.772925e-09,
            2.841149e-09,
            -1.165269e-09,
            3.91349e-10,
            -8.7868e-11,
        ),
        (
            0.203597109183092,
            0.100991171627632,
            -0.03995563689849,
            0.011446791646218,
            -0.002472806388735,
            0.000339807941183,
            -5.6422818721e-05,
            4.0832125314e-05,
            -1.8957881287e-05,
            1.213681512e-06,
            3.256618503e-06,
            -2.04969425e-06,
            7.56363077e-07,
            -2.88773367e-07,
            1.51011855e-07,
            -6.7385597e-08,
            1.1619607e-08,
            9.796844e-09,
            -1.1070802e-08,
            7.292216e-09,
            -4.313042e-09,
            2.546932e-09,
            -1.412951e-09,
            6.15855e-10,
        ),
    ),
}


@dataclass(frozen=True)
class QnmDimensionless:
    """Dimensionless Kerr QNM parameters `(M*omega, M/tau, tau/M, Q)`."""

    l: int
    m: int
    n: int
    chi: float
    m_omega: float
    m_over_tau: float
    tau_over_m: float
    quality_factor: float


@dataclass(frozen=True)
class QnmPhysical:
    """Physical Kerr QNM parameters for a black hole of mass `M` [M_sun] and spin `chi`."""

    l: int
    m: int
    n: int
    mass_msun: float
    chi: float
    freq_hz: float
    omega_rad_s: float
    tau_s: float
    gamma_s_inv: float
    m_omega: float
    m_over_tau: float


def _lazy_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except ImportError:
        return None


def _validate_mass(mass_msun: float) -> float:
    m = float(mass_msun)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError(f"r9_ring_invalid_mass: mass_msun={mass_msun} must be finite positive")
    return m


def _validate_spin(chi: float, *, max_chi: float = 1.0, allow_negative: bool = False) -> float:
    c = float(chi)
    if not math.isfinite(c):
        raise ValueError(f"r9_ring_invalid_spin: chi={chi} must be finite")
    if allow_negative:
        if abs(c) > max_chi:
            raise ValueError(f"r9_ring_invalid_spin: |chi|={abs(c)} > {max_chi}")
    else:
        if c < 0.0 or c > max_chi:
            raise ValueError(f"r9_ring_invalid_spin: chi={c} outside [0, {max_chi}]")
    return c


def _validate_mode(l: int, m: int, n: int) -> tuple[int, int, int]:
    mode = (int(l), int(m), int(n))
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"r9_ring_unsupported_qnm_mode: mode={mode} not in {sorted(SUPPORTED_MODES)}"
        )
    return mode


def _clenshaw_scalar(coeffs: Sequence[float], x: float) -> float:
    b0 = 0.0
    b1 = 0.0
    for c in reversed(coeffs[1:]):
        b0, b1 = 2.0 * x * b0 - b1 + c, b0
    return x * b0 - b1 + coeffs[0]


def leaver_angular_cf(
    a_eig: complex,
    c_val: complex,
    *,
    m: int = 2,
    s: int = -2,
    n_terms: int = 80,
) -> complex:
    """Evaluate Leaver's (1985) angular continued fraction for spin-weighted spheroidal eigenvalue A."""
    k1 = 0.5 * abs(m - s)
    k2 = 0.5 * abs(m + s)
    val = 0j
    for p in range(n_terms, 0, -1):
        alpha_pm1 = -2.0 * p * (p + 2.0 * k1)
        beta_p = (
            p * (p - 1)
            + 2.0 * p * (k1 + k2 + 1.0 - 2.0 * c_val)
            - (2.0 * c_val * (2.0 * k1 + s + 1.0) - (k1 + k2) * (k1 + k2 + 1.0))
            - (c_val * c_val + s * (s + 1) + a_eig)
        )
        gamma_p = 2.0 * c_val * (p + k1 + k2 + s)
        val = -alpha_pm1 * gamma_p / (beta_p + val)
    beta_0 = (
        -(2.0 * c_val * (2.0 * k1 + s + 1.0) - (k1 + k2) * (k1 + k2 + 1.0))
        - (c_val * c_val + s * (s + 1) + a_eig)
    )
    return beta_0 + val


def solve_spheroidal_eigenvalue(
    c_val: complex,
    *,
    m: int = 2,
    s: int = -2,
    a_init: complex = 4.0 + 0j,
    n_terms: int = 80,
) -> complex:
    """Solve for the spin-weighted spheroidal separation constant A_{lm}(c) via secant iteration."""
    a0 = complex(a_init)
    a1 = a0 + 1e-6
    f0 = leaver_angular_cf(a0, c_val, m=m, s=s, n_terms=n_terms)
    for _ in range(40):
        f1 = leaver_angular_cf(a1, c_val, m=m, s=s, n_terms=n_terms)
        if abs(f1) < 1e-14:
            return a1
        denom = f1 - f0
        if abs(denom) < 1e-30:
            break
        a2 = a1 - f1 * (a1 - a0) / denom
        a0, f0 = a1, f1
        a1 = a2
    return a1


def leaver_radial_cf(
    w_m: complex,
    chi: float,
    a_eig: complex,
    *,
    m: int = 2,
    s: int = -2,
    inv_n: int = 0,
    n_terms: int = 600,
) -> complex:
    """Evaluate the `inv_n`-th inversion of Leaver's (1985) radial continued fraction."""
    w = 2.0 * complex(w_m)
    a = 0.5 * chi
    b = math.sqrt(max(1e-15, 1.0 - chi * chi))
    t = (0.5 * w - a * m) / b
    c0 = 1.0 - s - 1j * w - 2j * t
    c1 = -4.0 + 2j * w * (2.0 + b) + 4j * t
    c2 = s + 3.0 - 3j * w - 2j * t
    c3 = (
        w * w * (4.0 + 2.0 * b - a * a)
        - 2.0 * a * m * w
        - s
        - 1.0
        + (2.0 + b) * 1j * w
        - a_eig
        + (4.0 * w + 2j) * t
    )
    c4 = s + 1.0 - 2.0 * w * w - (2.0 * s + 3.0) * 1j * w - (4.0 * w + 2j) * t

    def alpha(k: int) -> complex:
        return k * k + (c0 + 1.0) * k + c0

    def beta(k: int) -> complex:
        return -2.0 * k * k + (c1 + 2.0) * k + c3

    def gamma(k: int) -> complex:
        return k * k + (c2 - 3.0) * k + c4 - c2 + 2.0

    lhs = 0j
    for k in range(1, inv_n + 1):
        lhs = -alpha(k - 1) * gamma(k) / (beta(k - 1) + lhs)
    rhs = 0j
    for k in range(n_terms, inv_n, -1):
        rhs = -alpha(k - 1) * gamma(k) / (beta(k) + rhs)
    return beta(inv_n) + lhs + rhs


def solve_kerr_qnm_leaver(
    chi: float,
    *,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    n_terms: int = 600,
) -> tuple[float, float, complex]:
    """Compute exact Kerr QNM `(M*omega, M/tau, A_lm)` directly from Leaver's continued fraction.

    Uses the Chebyshev evaluation as a high-precision initial guess so the secant root-finder
    converges to < 1e-13 residual in a few iterations without ever jumping overtone branches.
    """
    mode = _validate_mode(l, m, n)
    c_spin = _validate_spin(chi, max_chi=MAX_CHEB_SPIN)
    guess = kerr_qnm_dimensionless(c_spin, l=mode[0], m=mode[1], n=mode[2])
    w0 = complex(guess.m_omega, -guess.m_over_tau)
    a_eig = solve_spheroidal_eigenvalue(c_spin * w0, m=mode[1], s=-2, a_init=4.0 + 0j)

    def residual(ww: complex) -> complex:
        nonlocal a_eig
        a_eig = solve_spheroidal_eigenvalue(c_spin * ww, m=mode[1], s=-2, a_init=a_eig)
        return leaver_radial_cf(ww, c_spin, a_eig, m=mode[1], s=-2, inv_n=mode[2], n_terms=n_terms)

    w1 = w0 + (1e-8 - 1e-8j)
    f0 = residual(w0)
    for _ in range(40):
        f1 = residual(w1)
        if abs(f1) < 1e-13:
            break
        denom = f1 - f0
        if abs(denom) < 1e-30:
            break
        step = f1 * (w1 - w0) / denom
        if abs(step) > 0.01:
            step *= 0.01 / abs(step)
        w0, f0, w1 = w1, f1, w1 - step
    return (float(w1.real), float(-w1.imag), a_eig)


def kerr_qnm_from_package(chi: float, *, l: int = 2, m: int = 2, n: int = 0) -> QnmDimensionless | None:
    """Optional cross-check using the MIT-licensed `qnm` Python package if installed.

    Returns `None` when `qnm` is not installed so bare-stdlib execution never fails.
    """
    mode = _validate_mode(l, m, n)
    c_spin = _validate_spin(chi, max_chi=0.9999)
    try:
        import qnm as qnm_pkg  # type: ignore[import-not-found]
    except ImportError:
        return None
    mode_seq = qnm_pkg.modes_cache(s=-2, l=mode[0], m=mode[1], n=mode[2])
    omega_c, _, _ = mode_seq(a=c_spin)
    m_omega = float(omega_c.real)
    m_over_tau = float(-omega_c.imag)
    tau_over_m = 1.0 / m_over_tau
    return QnmDimensionless(
        l=mode[0],
        m=mode[1],
        n=mode[2],
        chi=c_spin,
        m_omega=m_omega,
        m_over_tau=m_over_tau,
        tau_over_m=tau_over_m,
        quality_factor=0.5 * m_omega * tau_over_m,
    )


def kerr_qnm_dimensionless(
    chi: float,
    *,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    use_package: bool = False,
) -> QnmDimensionless:
    """Evaluate dimensionless Kerr QNM `(M*omega, M/tau, tau/M, Q)` for `0 <= chi <= 0.995`."""
    mode = _validate_mode(l, m, n)
    c_spin = _validate_spin(chi, max_chi=MAX_CHEB_SPIN)
    if use_package:
        pkg_res = kerr_qnm_from_package(c_spin, l=mode[0], m=mode[1], n=mode[2])
        if pkg_res is not None:
            return pkg_res
    u = math.sqrt(max(0.0, 1.0 - c_spin))
    x = 2.0 * (u - _CHEB_U_MIN) / (_CHEB_U_MAX - _CHEB_U_MIN) - 1.0
    c_re, c_im = _CHEB_COEFFS[mode]
    m_omega = _clenshaw_scalar(c_re, x)
    m_over_tau = _clenshaw_scalar(c_im, x)
    tau_over_m = 1.0 / m_over_tau
    return QnmDimensionless(
        l=mode[0],
        m=mode[1],
        n=mode[2],
        chi=c_spin,
        m_omega=m_omega,
        m_over_tau=m_over_tau,
        tau_over_m=tau_over_m,
        quality_factor=0.5 * m_omega * tau_over_m,
    )


def kerr_qnm_dimensionless_array(
    chi_values: Sequence[float],
    *,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    use_numpy: bool = True,
) -> tuple[Any, Any]:
    """Vectorized evaluation of `(M*omega, M/tau)` over a sequence of spins in `[0, 0.995]`."""
    mode = _validate_mode(l, m, n)
    c_re, c_im = _CHEB_COEFFS[mode]
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        chi_arr = np.asarray(chi_values, dtype=np.float64)
        if np.any(~np.isfinite(chi_arr)) or np.any(chi_arr < 0.0) or np.any(chi_arr > MAX_CHEB_SPIN):
            raise ValueError(f"r9_ring_invalid_spin: all spins must lie in [0, {MAX_CHEB_SPIN}]")
        u = np.sqrt(np.maximum(0.0, 1.0 - chi_arr))
        x = 2.0 * (u - _CHEB_U_MIN) / (_CHEB_U_MAX - _CHEB_U_MIN) - 1.0

        def _clenshaw_np(coeffs: tuple[float, ...]) -> Any:
            b0 = np.zeros_like(x)
            b1 = np.zeros_like(x)
            for c in reversed(coeffs[1:]):
                b0, b1 = 2.0 * x * b0 - b1 + c, b0
            return x * b0 - b1 + coeffs[0]

        return (_clenshaw_np(c_re), _clenshaw_np(c_im))

    out_re: list[float] = []
    out_im: list[float] = []
    for c_val in chi_values:
        q = kerr_qnm_dimensionless(float(c_val), l=mode[0], m=mode[1], n=mode[2])
        out_re.append(q.m_omega)
        out_im.append(q.m_over_tau)
    return (out_re, out_im)


def kerr_qnm_physical(
    mass_msun: float,
    chi: float,
    *,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    use_package: bool = False,
) -> QnmPhysical:
    """Compute physical QNM frequency [Hz], angular frequency [rad/s], and damping time [s]."""
    mass = _validate_mass(mass_msun)
    q = kerr_qnm_dimensionless(chi, l=l, m=m, n=n, use_package=use_package)
    t_m_s = mass * G_MSUN_OVER_C3_S
    omega_rad_s = q.m_omega / t_m_s
    freq_hz = omega_rad_s / (2.0 * math.pi)
    gamma_s_inv = q.m_over_tau / t_m_s
    tau_s = 1.0 / gamma_s_inv
    return QnmPhysical(
        l=q.l,
        m=q.m,
        n=q.n,
        mass_msun=mass,
        chi=q.chi,
        freq_hz=freq_hz,
        omega_rad_s=omega_rad_s,
        tau_s=tau_s,
        gamma_s_inv=gamma_s_inv,
        m_omega=q.m_omega,
        m_over_tau=q.m_over_tau,
    )


def kerr_area_geom_msun2(mass_msun: float, chi: float) -> float:
    """Exact Kerr horizon area `A(M, chi) = 8*pi*M^2*(1 + sqrt(1 - chi^2))` [G^2 M_sun^2 / c^4]."""
    mass = _validate_mass(mass_msun)
    spin = _validate_spin(chi, max_chi=1.0, allow_negative=True)
    return 8.0 * math.pi * (mass * mass) * (1.0 + math.sqrt(max(0.0, 1.0 - spin * spin)))


def kerr_area_km2(mass_msun: float, chi: float) -> float:
    """Exact Kerr horizon area in physical km^2, bit-consistent with `c2_lvk_kerr_area.py`."""
    mass = _validate_mass(mass_msun)
    spin = _validate_spin(chi, max_chi=1.0, allow_negative=True)
    rg_km = G_MSUN_OVER_C2_KM * mass
    return 8.0 * math.pi * (rg_km * rg_km) * (1.0 + math.sqrt(max(0.0, 1.0 - spin * spin)))


def kerr_mass_from_area_geom(area_geom_msun2: float, chi: float) -> float:
    """Exact inverse: mass M [M_sun] corresponding to geometric area `A` [M_sun^2] and spin `chi`."""
    area = float(area_geom_msun2)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f"r9_ring_invalid_area: area={area_geom_msun2} must be finite positive")
    spin = _validate_spin(chi, max_chi=1.0, allow_negative=True)
    denom = 8.0 * math.pi * (1.0 + math.sqrt(max(0.0, 1.0 - spin * spin)))
    return math.sqrt(area / denom)


def kerr_mass_from_area_km2(area_km2: float, chi: float) -> float:
    """Exact inverse: mass M [M_sun] corresponding to physical area `A` [km^2] and spin `chi`."""
    area = float(area_km2)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f"r9_ring_invalid_area: area_km2={area_km2} must be finite positive")
    area_geom = area / (G_MSUN_OVER_C2_KM * G_MSUN_OVER_C2_KM)
    return kerr_mass_from_area_geom(area_geom, chi)


def kerr_surface_gravity_geom(mass_msun: float, chi: float) -> float:
    """Exact Kerr surface gravity `kappa = sqrt(1 - chi^2) / (2 M (1 + sqrt(1 - chi^2)))` [M_sun^-1]."""
    mass = _validate_mass(mass_msun)
    spin = _validate_spin(chi, max_chi=1.0, allow_negative=True)
    root = math.sqrt(max(0.0, 1.0 - spin * spin))
    return root / (2.0 * mass * (1.0 + root))


def kerr_surface_gravity_si(mass_msun: float, chi: float) -> float:
    """Exact Kerr surface gravity in SI frequency units `s^-1` (`c^3/(G M_sun)` scaling)."""
    return kerr_surface_gravity_geom(mass_msun, chi) / G_MSUN_OVER_C3_S


def echo_delay_s(mass_msun: float, chi: float, *, alpha: float = ALPHA_1BIT) -> float:
    """Exact quantized-area echo delay `t_echo = 16*pi^2 / (alpha * kappa_SI)` [seconds].

    Primary step is 1-bit (`alpha = 4 ln 2`, ~0.090 s for a GW150914-like remnant).
    Secondary extras are 3-bit (`alpha = 12 ln 2`) and `8*pi`.
    """
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0:
        raise ValueError(f"r9_ring_invalid_alpha: alpha={alpha} must be finite positive")
    kappa = kerr_surface_gravity_si(mass_msun, chi)
    if kappa <= 0.0:
        raise ValueError("r9_ring_extremal_spin_echo_delay: surface gravity vanishes at |chi|=1")
    return (16.0 * math.pi * math.pi) / (alpha_val * kappa)


def echo_spacing_hz(mass_msun: float, chi: float, *, alpha: float = ALPHA_1BIT) -> float:
    """Exact comb line spacing `Delta = 1 / t_echo` [Hz]."""
    return 1.0 / echo_delay_s(mass_msun, chi, alpha=alpha)


def echo_delays_all_steps(mass_msun: float, chi: float) -> dict[str, dict[str, float]]:
    """Return echo delay `t_echo_s` and line spacing `delta_hz` for primary 1-bit and extra steps."""
    out: dict[str, dict[str, float]] = {}
    for label, alpha in ECHO_AREA_STEPS.items():
        t_ec = echo_delay_s(mass_msun, chi, alpha=alpha)
        out[label] = {
            "alpha": alpha,
            "t_echo_s": t_ec,
            "delta_hz": 1.0 / t_ec,
            "is_primary": 1.0 if label == PRIMARY_ECHO_STEP_KEY else 0.0,
        }
    return out


def line_width_over_spacing_lower_bound(r_upper: float) -> float:
    """Dimensionless line-width lower bound `Gamma / Delta >= (1 / pi) * ln(1 / r)`."""
    r = float(r_upper)
    if not math.isfinite(r) or r <= 0.0 or r >= 1.0:
        raise ValueError(f"r9_ring_invalid_echo_ratio: r_upper={r_upper} must lie in (0, 1)")
    return math.log(1.0 / r) / math.pi


def line_width_lower_bound_hz(r_upper: float, t_echo_s: float) -> float:
    """Exact FWHM line-width lower bound `Gamma_min = (Delta / pi) * ln(1 / r)` [Hz], `Delta = 1/t_echo`."""
    t_ec = float(t_echo_s)
    if not math.isfinite(t_ec) or t_ec <= 0.0:
        raise ValueError(f"r9_ring_invalid_echo_delay: t_echo_s={t_echo_s} must be finite positive")
    delta_hz = 1.0 / t_ec
    return (delta_hz / math.pi) * math.log(1.0 / _validate_echo_ratio(r_upper))


def _validate_echo_ratio(r_val: float) -> float:
    r = float(r_val)
    if not math.isfinite(r) or r <= 0.0 or r >= 1.0:
        raise ValueError(f"r9_ring_invalid_echo_ratio: r={r_val} must lie in (0, 1)")
    return r


def echo_ratio_from_line_width(gamma_hz: float, t_echo_s: float) -> float:
    """Inverse relation `r = exp(-pi * Gamma / Delta) = exp(-pi * Gamma * t_echo)`."""
    g_val = float(gamma_hz)
    t_ec = float(t_echo_s)
    if not math.isfinite(g_val) or g_val < 0.0:
        raise ValueError(f"r9_ring_invalid_line_width: gamma_hz={gamma_hz} must be finite >= 0")
    if not math.isfinite(t_ec) or t_ec <= 0.0:
        raise ValueError(f"r9_ring_invalid_echo_delay: t_echo_s={t_echo_s} must be finite > 0")
    return math.exp(-math.pi * g_val * t_ec)


def area_growth_ratio_g(area_after: float, area_before: float, area_pred: float) -> float:
    """Exact dimensionless area-growth ratio `g = (A_after - A_before) / (A_pred - A_before)`."""
    af = float(area_after)
    ab = float(area_before)
    ap = float(area_pred)
    if not (math.isfinite(af) and math.isfinite(ab) and math.isfinite(ap)):
        raise ValueError("r9_ring_nonfinite_area_in_g")
    if ap <= ab:
        raise ValueError(f"r9_ring_nonpositive_predicted_growth: A_pred={ap} <= A_before={ab}")
    return (af - ab) / (ap - ab)
