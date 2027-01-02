"""Independent clean-room second pipeline (`RING-SECOND`) for PhysProof Round 9 job RING.

Provides a self-contained, algebraically independent implementation of both AREA and ECHO
analyses for the `R5` independent cross-check (`RING-PLAN.md §6 R5, §9`):
  - First-principles Leaver continued-fraction Kerr QNM solver (`(2,2,0)` and `(2,2,1)` across
    `0 <= chi <= 0.99`) with rational Pade cross-check and optional lazy `qnm`/`jqnm` checks.
  - Off-source Hann-Welch PSD estimation (strict event-window exclusion) + exact `O(N^2)`
    Levinson-Durbin predictive Toeplitz inverse-Cholesky whitening and excised-merger-gap
    joint Schur-complement conditional whitening (`t_pre_end <= t_peak`, `t_post_start >= t_peak + Delta_post`),
    running identically in pure Python stdlib and NumPy.
  - Multi-detector 1-tone and 2-tone damped-sinusoid ringdown inference with scale-invariant
    Zellner g-prior (zero pure-noise tilt toward small `M_f` / negative `g`), exact anti-aliasing
    enforcement (`f_mode <= 0.85 * f_Nyquist`), exact detector time shifts & antenna factors,
    and exact Gauss-Hermite calibration amplitude/phase nuisance marginalization.
  - Exact Kerr horizon area, independent published NR remnant fits (`UIB2016` arXiv:1611.00332
    and `HLZ2014` arXiv:1406.7295), strictly pre-cut truncated inspiral inference (analytical
    2PN+1.5PN-SO TaylorT3 plus lazy `jaxNRSur`/`gwsurrogate` hooks with zero post-cut fill-in),
    exact per-event likelihood `L_i(g)` under both pre-registered spin priors, single-hyperprior
    multi-event combination `p(g | {d_i}) proportional to p_pop(g) * prod_i L_i(g)` (never
    multiplying per-event priors), and `R5` agreement comparator.
  - Independent quantized-area repeated-echo comb matched-filter & phase-profiled/marginalized
    likelihood ratio (`alpha = 4 ln 2`) marginalized over the pre-peak GR remnant `(M_f, chi_f)`
    posterior, applying the exact same marginalized statistic on `E3` strictly non-overlapping
    noise stretches (`N >= 2,000`, `min_gap_s >= 0.25 s`), Bayesian `r_95`, and spectral
    line-width lower bound `Gamma >= (Delta / pi) ln(1 / r_95)`.

Epistemic ceiling: maximum grade `E3.5` (`kernel_authority == 0`). Every numerical output is
computed, not proved.
"""
from __future__ import annotations

import cmath
from dataclasses import dataclass
import hashlib
import importlib
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants, Epistemic Metadata, Lazy Optional Imports & Clean-Room Firewall
# ---------------------------------------------------------------------------

# SI / IAU 2015 Resolution B3 exact/nominal constants
GM_SUN_SI = 1.3271244e20  # m^3 / s^2
C_SI = 299792458.0  # m / s (exact)
T_SUN_S = GM_SUN_SI / (C_SI ** 3)  # ~4.9254909476412675e-6 s per M_sun (G = c = 1)
MPC_M = 3.085677581491367e22  # m per Mpc

# Quantized-area step sizes (in Planck areas); 1-bit is the sole primary headline model
ALPHA_1BIT = 4.0 * math.log(2.0)
ALPHA_3BIT_APPENDIX = 12.0 * math.log(2.0)
ALPHA_8PI_APPENDIX = 8.0 * math.pi

# Pre-registered RING-SECOND deterministic PRNG seed base & analysis guards
RING_SECOND_SEED_BASE = 20279900
DEFAULT_EXCLUSION_HALF_WIDTH_S = 16.0
MIN_EXCLUSION_HALF_WIDTH_S = 2.0
DEFAULT_NYQUIST_FRACTION = 0.85
DEFAULT_ECHO_MIN_STRETCHES = 2000
DEFAULT_ECHO_MIN_GAP_S = 0.25
DEFAULT_ZELLNER_G = 100.0

EPISTEMIC_METADATA: dict[str, Any] = {
    "pipeline": "physproof-r9-ring-second",
    "epistemic_grade_max": "E3.5",
    "kernel_authority": 0,
    "status_note": "computed_not_proved",
    "echo_caveat": (
        "Echo upper limits and line-width bounds constrain a phenomenological repeated-QNM "
        "spectral-line model; this is not a test of general relativity, and physical echoes "
        "(if any existed) could have a different pulse shape, dispersion, or damping profile."
    ),
}

# Packages explicitly excluded from import (copyleft or transitive copyleft dependencies)
_BLOCKED_OPTIONAL_PACKAGES: frozenset[str] = frozenset(
    {
        "ringdown",
        "surfinBH",
        "jimgw",
        "lalsuite",
        "lal",
        "lalsimulation",
        "pycbc",
        "gwpy",
        "ripplegw",
    }
)

_ALLOWED_LAZY_PACKAGES: frozenset[str] = frozenset(
    {
        "numpy",
        "scipy",
        "h5py",
        "jax",
        "jaxNRSur",
        "qnm",
        "jqnm",
        "gwsurrogate",
    }
)


def _lazy_import(package_name: str) -> Any | None:
    """Strictly lazy, fail-closed importer for approved optional scientific packages."""
    root = package_name.split(".", 1)[0]
    if root in _BLOCKED_OPTIONAL_PACKAGES:
        raise RuntimeError(f"ring_second_blocked_package: import of {package_name!r} is forbidden")
    if root not in _ALLOWED_LAZY_PACKAGES:
        raise ValueError(f"ring_second_unapproved_lazy_package: {package_name!r}")
    try:
        return importlib.import_module(package_name)
    except Exception:
        return None


def _get_numpy(use_numpy: bool = True) -> Any | None:
    if not use_numpy:
        return None
    return _lazy_import("numpy")


def second_program_seed(box_index: int) -> int:
    """Return the pre-registered RING-SECOND deterministic seed `20279900 + 100 * box_index`."""
    if not isinstance(box_index, int) or box_index < 0:
        raise ValueError(f"invalid box_index={box_index!r}")
    return RING_SECOND_SEED_BASE + 100 * box_index


# ---------------------------------------------------------------------------
# Compact Frozen 27-Event Reference Metadata & GWOSC Manifest Verification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SecondEventRef:
    """Minimal frozen metadata for one merger in the 27-event RING rule catalog."""

    box_index: int
    short_name: str
    common_name: str
    gwosc_version_key: str
    catalog: str
    gps_merger_s: float
    network_snr: float
    mass_1_source_msun: float
    mass_2_source_msun: float
    final_mass_source_msun: float
    redshift: float
    detectors: tuple[str, ...]
    catalog_glitch_in_window: bool = False
    include_in_primary_sum_by_default: bool = True
    trap_flags: tuple[str, ...] = ()
    exclusion_reason: str | None = None

    @property
    def final_mass_det_msun(self) -> float:
        return self.final_mass_source_msun * (1.0 + self.redshift)


# Quietest-to-loudest frozen 27-event table (`2027-01-01` GWOSC rule: SNR >= 20, m1, m2 >= 5 M_sun).
# Per blind Plan Critic update:
#   - GW190521_074359 uses GWTC-2.1-confident `-v2` reference params (final_mass=72.6 M_sun)
#   - GW250701_231746 is L1-only (`TRAP7_SINGLE_DETECTOR`)
#   - GW200129_065458 is excluded pre-opening (`CATALOG_GLITCH_IN_ANALYSIS_WINDOW`: L1 CAT2/3 veto)
#   - GW250207_115645 defaults to L1+V1 excluded from primary `g_all` (`TRAP4_H1_CALIBRATION_UNCERTAIN`)
FROZEN_EVENTS_27: tuple[SecondEventRef, ...] = (
    SecondEventRef(1, "GW200224", "GW200224_222234", "GW200224_222234-v1", "GWTC-3-confident", 1266618172.4, 20.0, 40.0, 32.7, 68.7, 0.32, ("H1", "L1", "V1")),
    SecondEventRef(2, "GW250830", "GW250830_102418", "GW250830_102418-v1", "GWTC-6.0", 1440584676.8, 20.2, 10.3, 8.26, 17.73, 0.10, ("H1", "L1", "V1")),
    SecondEventRef(3, "GW230927", "GW230927_153832", "GW230927_153832-v2", "GWTC-4.1", 1379864330.9, 20.3, 21.7, 16.6, 36.5, 0.23, ("H1", "L1")),
    SecondEventRef(4, "GW250119", "GW250119_190238", "GW250119_190238-v1", "GWTC-5.0", 1421348576.3, 21.3, 11.54, 9.95, 20.56, 0.07, ("H1", "L1", "V1")),
    SecondEventRef(5, "GW241102", "GW241102_124058", "GW241102_124058-v1", "GWTC-5.0", 1414586476.8, 21.7, 10.9, 8.0, 18.1, 0.08, ("H1", "L1", "V1")),
    SecondEventRef(
        6, "GW231123", "GW231123_135430", "GW231123_135430-v3", "GWTC-4.1", 1384782888.7, 21.8, 137.0, 101.0, 222.0, 0.40, ("H1", "L1"),
        trap_flags=("TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT",),
    ),
    SecondEventRef(7, "GW250813", "GW250813_021200", "GW250813_021200-v1", "GWTC-6.0", 1439086338.4, 21.8, 34.2, 28.8, 60.1, 0.14, ("H1", "L1", "V1")),
    SecondEventRef(8, "GW231206", "GW231206_233901", "GW231206_233901-v2", "GWTC-4.1", 1385941159.5, 21.9, 37.6, 28.5, 63.1, 0.28, ("H1", "L1")),
    SecondEventRef(9, "GW231028", "GW231028_153006", "GW231028_153006-v2", "GWTC-4.1", 1382542224.3, 22.4, 94.0, 59.0, 144.0, 0.68, ("H1", "L1")),
    SecondEventRef(10, "GW251014", "GW251014_113323", "GW251014_113323-v1", "GWTC-6.0", 1444476821.4, 22.5, 15.7, 11.0, 25.7, 0.14, ("H1", "L1")),
    SecondEventRef(11, "GW190521_074359", "GW190521_074359", "GW190521_074359-v2", "GWTC-2.1-confident", 1242459857.4, 25.9, 43.4, 33.4, 72.6, 0.21, ("H1", "L1")),
    SecondEventRef(12, "GW250331", "GW250331_013448", "GW250331_013448-v1", "GWTC-6.0", 1427420106.4, 24.4, 25.8, 18.2, 42.1, 0.13, ("H1", "L1", "V1")),
    SecondEventRef(
        13, "GW250701_231746", "GW250701_231746", "GW250701_231746-v1", "GWTC-6.0", 1435447084.9, 25.3, 52.8, 13.1, 64.0, 0.10, ("L1",),
        trap_flags=("TRAP7_SINGLE_DETECTOR",),
    ),
    SecondEventRef(14, "GW250328", "GW250328_054027", "GW250328_054027-v1", "GWTC-6.0", 1427175645.4, 25.6, 10.4, 8.21, 17.76, 0.12, ("H1", "L1", "V1")),
    SecondEventRef(15, "GW150914", "GW150914", "GW150914-v4", "GWTC-2.1-confident", 1126259462.4, 26.0, 34.6, 30.0, 61.5, 0.10, ("H1", "L1")),
    SecondEventRef(16, "GW240615", "GW240615_113620", "GW240615_113620-v1", "GWTC-5.0", 1402486598.7, 26.4, 34.0, 26.4, 57.8, 0.29, ("H1", "L1", "V1")),
    SecondEventRef(
        17, "GW200129", "GW200129_065458", "GW200129_065458-v1", "GWTC-3-confident", 1264316116.4, 26.8, 34.5, 29.0, 60.2, 0.18, ("H1", "L1", "V1"),
        catalog_glitch_in_window=True,
        include_in_primary_sum_by_default=False,
        trap_flags=("NOTE_GWOSC_L1_CBC_CAT2_VETO",),
        exclusion_reason="CATALOG_GLITCH_IN_ANALYSIS_WINDOW",
    ),
    SecondEventRef(
        18, "GW240621", "GW240621_195059", "GW240621_195059-v1", "GWTC-5.0", 1403034677.4, 28.2, 36.8, 29.7, 62.9, 0.23, ("H1", "L1", "V1"),
        trap_flags=("NOTE_GWTC5_HIGH_FREQ_SPURIOUS",),
    ),
    SecondEventRef(19, "GW230627", "GW230627_015337", "GW230627_015337-v2", "GWTC-4.1", 1371866035.8, 28.7, 8.4, 5.74, 13.57, 0.07, ("H1", "L1")),
    SecondEventRef(
        20, "GW240925", "GW240925_005809", "GW240925_005809-v2", "GWTC-5.0", 1411261108.0, 31.2, 9.02, 6.99, 15.32, 0.08, ("H1", "L1", "V1"),
        trap_flags=("TRAP4_H1_CALIBRATION_C01_VERIFIED", "NOTE_L1_GLITCH_POST_1P4S"),
    ),
    SecondEventRef(21, "GW241127", "GW241127_061008", "GW241127_061008-v1", "GWTC-5.0", 1416723026.2, 31.3, 63.8, 20.8, 83.0, 0.21, ("H1", "L1", "V1")),
    SecondEventRef(22, "GW231226", "GW231226_101520", "GW231226_101520-v2", "GWTC-4.1", 1387620938.3, 34.7, 40.2, 35.1, 71.6, 0.23, ("H1", "L1")),
    SecondEventRef(23, "GW241011", "GW241011_233834", "GW241011_233834-v2", "GWTC-5.0", 1412725133.0, 35.8, 19.5, 5.96, 24.4, 0.05, ("H1", "V1")),
    SecondEventRef(24, "GW240920", "GW240920_124024", "GW240920_124024-v1", "GWTC-5.0", 1410871242.9, 37.4, 37.1, 31.9, 65.6, 0.21, ("H1", "L1")),
    SecondEventRef(
        25, "GW230814", "GW230814_230901", "GW230814_230901-v3", "GWTC-4.1", 1376089759.8, 43.0, 33.7, 28.2, 59.0, 0.06, ("L1",),
        trap_flags=("TRAP7_SINGLE_DETECTOR",),
    ),
    SecondEventRef(
        26, "GW250207", "GW250207_115645", "GW250207_115645-v2", "GWTC-6.0", 1422964623.3, 48.3, 35.3, 30.6, 62.7, 0.04, ("L1", "V1"),
        include_in_primary_sum_by_default=False,
        trap_flags=("TRAP4_H1_CALIBRATION_UNCERTAIN",),
    ),
    SecondEventRef(27, "GW250114", "GW250114_082203", "GW250114_082203-v2", "GWTC-5.0", 1420878141.2, 78.6, 33.76, 32.26, 62.9, 0.09, ("H1", "L1")),
)

LOUDEST_5_EVENT_NAMES: tuple[str, ...] = (
    "GW250114_082203",
    "GW250207_115645",
    "GW230814_230901",
    "GW240920_124024",
    "GW241011_233834",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def lookup_frozen_event(name: str) -> SecondEventRef:
    """Look up a merger in `FROZEN_EVENTS_27` by `common_name` or `short_name`."""
    key = name.strip()
    for ev in FROZEN_EVENTS_27:
        if ev.common_name == key or ev.short_name == key:
            return ev
    raise KeyError(f"ring_second_unknown_event: {name!r}")


def load_gwosc_hdf5_strain(
    hdf5_path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> tuple[Any, float, float]:
    """Lazily read a GWOSC HDF5 strain file via optional `h5py` with optional SHA-256 verification.

    Returns `(strain_array, fs_hz, t0_gps)`.
    """
    path = Path(hdf5_path)
    if expected_sha256 is not None:
        if not _SHA256_RE.match(expected_sha256):
            raise ValueError(f"invalid expected_sha256={expected_sha256!r}")
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"ring_second_sha256_mismatch: expected={expected_sha256} actual={actual}")

    h5py = _lazy_import("h5py")
    if h5py is None:
        raise RuntimeError("ring_second_missing_h5py: install optional `h5py` to read GWOSC HDF5 files")
    with h5py.File(path, "r") as f:
        dset = f["strain/Strain"]
        strain = dset[()]
        xspacing = float(dset.attrs["Xspacing"])
        t0_gps = float(dset.attrs["Xstart"])
    if xspacing <= 0.0:
        raise ValueError(f"invalid Xspacing={xspacing}")
    return strain, 1.0 / xspacing, t0_gps


# ---------------------------------------------------------------------------
# 1. Independent Kerr QNM Solver: First-Principles Leaver Continued Fraction
#    + Pade Approximant Cross-Check + Optional Lazy `qnm`/`jqnm` Cross-Check
# ---------------------------------------------------------------------------
# Equations verified directly from Cook & Zalutskiy (2014), Phys. Rev. D 90,
# 124021 (arXiv:1410.7698), Sec. II.B-D (confluent Heun formulation of Leaver
# 1985 angular + radial 3-term recurrences with Nollert 1993 asymptotic tail),
# cross-checked against Berti, Cardoso, Will (2006), Phys. Rev. D 73, 064030
# (arXiv:gr-qc/0512160), Table I.


def _leaver_angular_cf(
    sep_a: complex,
    oblateness_c: complex,
    *,
    s: int = -2,
    m: int = 2,
    n_inv: int = 0,
    depth: int = 60,
) -> complex:
    """Evaluate the `n_inv`-th inversion of the angular Teukolsky confluent-Heun continued fraction."""
    k_plus = abs(m + s) * 0.5
    k_minus = abs(m - s) * 0.5
    mu = k_plus + k_minus
    nu = k_plus - k_minus
    p = oblateness_c
    lam = sep_a + s * (s + 1) + oblateness_c * oblateness_c
    gamma = mu + nu + 1.0
    delta = mu - nu + 1.0
    alpha = -s + mu + 1.0
    sigma = lam - 2.0 * p * (s - mu - nu - 1.0) - mu * (mu + 1.0)

    tail = 0.0j
    for k in range(depth, n_inv, -1):
        fk_prev = -k * (k - 1.0 + gamma)
        gk = k * (k - 4.0 * p + gamma + delta - 1.0) - sigma
        hk = 4.0 * p * (k + alpha - 1.0)
        tail = -fk_prev * hk / (gk + tail)

    head = 0.0j
    for k in range(0, n_inv):
        fk = -(k + 1.0) * (k + gamma)
        gk = k * (k - 4.0 * p + gamma + delta - 1.0) - sigma
        hk_next = 4.0 * p * (k + alpha)
        head = -fk * hk_next / (gk + head)

    gn = n_inv * (n_inv - 4.0 * p + gamma + delta - 1.0) - sigma
    return gn + head + tail


def solve_angular_separation_constant(
    oblateness_c: complex,
    *,
    l: int = 2,
    m: int = 2,
    s: int = -2,
    a_init: complex | None = None,
    tol: float = 1e-13,
    max_iter: int = 40,
) -> complex:
    """Solve for the spin-weighted spheroidal eigenvalue `{}_s A_{lm}(c)` by continued fractions."""
    if l < max(abs(m), abs(s)):
        raise ValueError(f"invalid harmonic indices (s={s}, l={l}, m={m})")
    spherical_val = complex(l * (l + 1) - s * (s + 1), 0.0)
    if abs(oblateness_c) < 1e-15:
        return spherical_val
    n_inv = l - max(abs(m), abs(s))
    a0 = spherical_val if a_init is None else complex(a_init)
    a1 = a0 + (1e-5 + 1e-6j)
    f0 = _leaver_angular_cf(a0, oblateness_c, s=s, m=m, n_inv=n_inv)
    f1 = _leaver_angular_cf(a1, oblateness_c, s=s, m=m, n_inv=n_inv)
    for _ in range(max_iter):
        if abs(f1) < tol:
            break
        diff = f1 - f0
        if abs(diff) < 1e-30:
            break
        step = f1 * (a1 - a0) / diff
        if abs(step) > 0.5:
            step *= 0.5 / abs(step)
        a0, f0 = a1, f1
        a1 = a1 - step
        f1 = _leaver_angular_cf(a1, oblateness_c, s=s, m=m, n_inv=n_inv)
    return a1


def _leaver_radial_cf(
    omega: complex,
    chi: float,
    sep_a: complex,
    *,
    s: int = -2,
    m: int = 2,
    n_inv: int = 0,
    depth: int = 200,
) -> complex:
    """Evaluate the `n_inv`-th inversion of Leaver's radial continued fraction with Nollert tail."""
    root = math.sqrt(1.0 - chi * chi)
    r_plus = 1.0 + root
    r_minus = 1.0 - root
    dr = 2.0 * root
    sigma_plus = (2.0 * omega * r_plus - m * chi) / dr
    sigma_minus = (2.0 * omega * r_minus - m * chi) / dr

    zeta = 1j * omega
    xi = -s - 1j * sigma_plus
    eta = -s + 1j * sigma_minus
    p = 0.5 * dr * zeta
    alpha = 1.0 + s + xi + eta - 2.0 * zeta + s * (1j * omega) / zeta
    gamma = 1.0 + s + 2.0 * eta
    delta = 1.0 + s + 2.0 * xi
    sigma = (
        sep_a
        + (chi * chi - 8.0) * omega * omega
        + p * (2.0 * alpha + gamma - delta)
        + (1.0 + s - 0.5 * (gamma + delta)) * (s + 0.5 * (gamma + delta))
    )

    d0 = delta
    d1 = 4.0 * p - 2.0 * alpha + gamma - delta - 2.0
    d2 = 2.0 * alpha - gamma + 2.0
    d3 = alpha * (4.0 * p - delta) - sigma
    d4 = alpha * (alpha - gamma + 1.0)

    # Nollert (1993) minimal-solution asymptotic ratio r_N (Re(u1) < 0)
    u1 = cmath.sqrt(-4.0 * p)
    if u1.real > 0.0:
        u1 = -u1
    u2 = -0.25 * (8.0 * p - 4.0 * alpha + 2.0 * gamma + 2.0 * delta + 3.0)
    u3 = (
        32.0 * p * (2.0 * p - 4.0 * alpha + gamma + 3.0 * delta + 4.0)
        + 4.0 * (gamma + delta) * (gamma + delta - 2.0)
        + 16.0 * sigma
        + 3.0
    ) / (32.0 * u1)
    r_k = 1.0 + u1 / math.sqrt(depth) + u2 / depth + u3 / (depth ** 1.5)

    c_al = d0 + 1.0
    c_be = d1 + 2.0
    c_ga = d2 - 3.0
    d_ga = d4 - d2 + 2.0

    for k in range(depth, n_inv, -1):
        al_k = k * (k + c_al) + d0
        be_k = k * (-2.0 * k + c_be) + d3
        ga_k = k * (k + c_ga) + d_ga
        r_k = -ga_k / (be_k + al_k * r_k)

    head = 0.0j
    for k in range(0, n_inv):
        al_k = k * (k + c_al) + d0
        be_k = k * (-2.0 * k + c_be) + d3
        k1 = k + 1
        ga_k1 = k1 * (k1 + c_ga) + d_ga
        head = -al_k * ga_k1 / (be_k + head)

    al_n = n_inv * (n_inv + c_al) + d0
    be_n = n_inv * (-2.0 * n_inv + c_be) + d3
    return be_n + head + al_n * r_k


def _leaver_solve_point(
    chi: float,
    omega_init: complex,
    sep_a_init: complex,
    *,
    l: int = 2,
    m: int = 2,
    n: int = 0,
    s: int = -2,
    tol: float = 1e-12,
    max_iter: int = 45,
) -> tuple[complex, complex]:
    """Solve coupled angular + radial Leaver continued fractions at fixed spin `chi`."""
    depth = 160 if chi < 0.85 else (340 if chi < 0.96 else 750)
    sep_a_curr = sep_a_init

    def residual(om: complex) -> complex:
        nonlocal sep_a_curr
        sep_a_curr = solve_angular_separation_constant(
            chi * om, l=l, m=m, s=s, a_init=sep_a_curr
        )
        return _leaver_radial_cf(om, chi, sep_a_curr, s=s, m=m, n_inv=n, depth=depth)

    w0 = complex(omega_init)
    w1 = w0 + (1e-5 + 1e-6j)
    f0 = residual(w0)
    f1 = residual(w1)
    for _ in range(max_iter):
        if abs(f1) < tol:
            break
        diff = f1 - f0
        if abs(diff) < 1e-30:
            break
        step = f1 * (w1 - w0) / diff
        if abs(step) > 0.015:
            step *= 0.015 / abs(step)
        w0, f0 = w1, f1
        w1 = w1 - step
        f1 = residual(w1)
    if abs(f1) > 1e-7 or w1.real <= 0.0 or w1.imag >= 0.0:
        raise RuntimeError(
            f"leaver_qnm_convergence_failed: chi={chi}, mode=({l},{m},{n}), w={w1}, |res|={abs(f1)}"
        )
    return w1, sep_a_curr


@dataclass(frozen=True)
class LeaverQNMTable:
    """Cached first-principles Leaver continuation table parameterized by `u = sqrt(1 - chi)`."""

    mode: tuple[int, int, int]
    u_nodes: tuple[float, ...]
    omega_nodes: tuple[complex, ...]
    sep_a_nodes: tuple[complex, ...]

    def eval_interpolated(self, chi: float) -> tuple[complex, complex]:
        """Evaluate `(M*omega, A_lm)` at `0 <= chi <= 0.995` by 4-point cubic Lagrange interpolation in `u`."""
        if not math.isfinite(chi) or chi < 0.0 or chi > 0.995:
            raise ValueError(f"chi={chi} outside supported Kerr QNM domain [0.0, 0.995]")
        u = math.sqrt(1.0 - chi)
        u_max = self.u_nodes[0]
        u_min = self.u_nodes[-1]
        n_seg = len(self.u_nodes) - 1
        step = (u_max - u_min) / n_seg
        pos = int((u_max - u) / step)
        i0 = max(0, min(n_seg - 3, pos - 1))
        om_val = 0.0j
        a_val = 0.0j
        for j in range(4):
            uj = self.u_nodes[i0 + j]
            lj = 1.0
            for k in range(4):
                if k != j:
                    lj *= (u - self.u_nodes[i0 + k]) / (uj - self.u_nodes[i0 + k])
            om_val += self.omega_nodes[i0 + j] * lj
            a_val += self.sep_a_nodes[i0 + j] * lj
        return om_val, a_val


_LEAVER_TABLE_CACHE: dict[tuple[int, int, int], LeaverQNMTable] = {}
_SCHWARZSCHILD_SEEDS: dict[tuple[int, int, int], complex] = {
    (2, 2, 0): 0.3736716844 - 0.0889623157j,
    (2, 2, 1): 0.3467109969 - 0.2739148753j,
}


def build_leaver_qnm_table(
    mode: tuple[int, int, int] = (2, 2, 0),
    *,
    n_intervals: int = 72,
    u_min: float = 0.07,
) -> LeaverQNMTable:
    """Build (and cache) the exact Leaver continued-fraction table over `0 <= chi <= 1 - u_min^2`."""
    if mode in _LEAVER_TABLE_CACHE and n_intervals == 72 and abs(u_min - 0.07) < 1e-12:
        return _LEAVER_TABLE_CACHE[mode]
    if mode not in _SCHWARZSCHILD_SEEDS:
        raise ValueError(f"unsupported QNM mode={mode}; supported: {sorted(_SCHWARZSCHILD_SEEDS)}")
    l, m, n = mode
    u_nodes = tuple(1.0 - (1.0 - u_min) * i / n_intervals for i in range(n_intervals + 1))
    om_list: list[complex] = []
    a_list: list[complex] = []
    om = _SCHWARZSCHILD_SEEDS[mode]
    sep_a = complex(l * (l + 1) - (-2) * (-1), 0.0)

    for idx, u in enumerate(u_nodes):
        chi = max(0.0, 1.0 - u * u)
        if idx >= 2:
            du = u_nodes[idx] - u_nodes[idx - 1]
            du_prev = u_nodes[idx - 1] - u_nodes[idx - 2]
            om_guess = om_list[-1] + (om_list[-1] - om_list[-2]) * (du / du_prev)
            a_guess = a_list[-1] + (a_list[-1] - a_list[-2]) * (du / du_prev)
        else:
            om_guess, a_guess = om, sep_a
        om, sep_a = _leaver_solve_point(chi, om_guess, a_guess, l=l, m=m, n=n, s=-2)
        om_list.append(om)
        a_list.append(sep_a)

    table = LeaverQNMTable(
        mode=mode,
        u_nodes=u_nodes,
        omega_nodes=tuple(om_list),
        sep_a_nodes=tuple(a_list),
    )
    if n_intervals == 72 and abs(u_min - 0.07) < 1e-12:
        _LEAVER_TABLE_CACHE[mode] = table
    return table


def leaver_kerr_qnm(
    chi: float,
    *,
    mode: tuple[int, int, int] = (2, 2, 0),
    exact_refine: bool = False,
) -> complex:
    """Return dimensionless Kerr QNM frequency `M * omega = M * omega_R - i * M / tau` for `0 <= chi <= 0.99`.

    Uses our first-principles Leaver continued-fraction continuation table in `u = sqrt(1 - chi)`
    (interpolation accuracy `< 1e-7`), with optional exact Leaver refinement (`< 1e-12`).
    """
    table = build_leaver_qnm_table(mode)
    om_interp, sep_a_interp = table.eval_interpolated(chi)
    if not exact_refine:
        return om_interp
    l, m, n = mode
    om_exact, _ = _leaver_solve_point(chi, om_interp, sep_a_interp, l=l, m=m, n=n, s=-2)
    return om_exact


def _solve_linear_system_stdlib(mat: list[list[float]], rhs: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting for small dense systems."""
    n = len(rhs)
    a = [row[:] + [float(rhs[i])] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            raise ValueError("singular linear system")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        diag = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


@dataclass(frozen=True)
class RationalPadeModel:
    """Independent `[4/4]` rational Pade interpolant in `u = sqrt(1 - chi)` built from Leaver nodes."""

    num_real: tuple[float, ...]
    den_real: tuple[float, ...]
    num_imag: tuple[float, ...]
    den_imag: tuple[float, ...]

    @staticmethod
    def _eval_poly(coeffs: Sequence[float], x: float) -> float:
        acc = 0.0
        for c in reversed(coeffs):
            acc = acc * x + c
        return acc

    def eval_omega(self, chi: float) -> complex:
        if not math.isfinite(chi) or chi < 0.0 or chi > 0.995:
            raise ValueError(f"chi={chi} outside [0.0, 0.995]")
        u = math.sqrt(1.0 - chi)
        re = self._eval_poly(self.num_real, u) / self._eval_poly(self.den_real, u)
        im = self._eval_poly(self.num_imag, u) / self._eval_poly(self.den_imag, u)
        return complex(re, im)


_PADE_CACHE: dict[tuple[int, int, int], RationalPadeModel] = {}


def build_pade_qnm_approximant(mode: tuple[int, int, int] = (2, 2, 0)) -> RationalPadeModel:
    """Construct an independent `[4/4]` multipoint rational Pade approximant in `u = sqrt(1 - chi)`."""
    if mode in _PADE_CACHE:
        return _PADE_CACHE[mode]
    u_pts = [0.10 + 0.90 * 0.5 * (1.0 - math.cos(math.pi * k / 8.0)) for k in range(9)]
    oms = [leaver_kerr_qnm(max(0.0, 1.0 - u * u), mode=mode, exact_refine=True) for u in u_pts]

    def fit_rational_44(xs: Sequence[float], ys: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
        mat: list[list[float]] = []
        rhs: list[float] = []
        for x, y in zip(xs, ys):
            row = [x ** j for j in range(5)] + [-y * (x ** k) for k in range(1, 5)]
            mat.append(row)
            rhs.append(y)
        sol = _solve_linear_system_stdlib(mat, rhs)
        return tuple(sol[:5]), (1.0,) + tuple(sol[5:])

    nr, dr = fit_rational_44(u_pts, [w.real for w in oms])
    ni, di = fit_rational_44(u_pts, [w.imag for w in oms])
    model = RationalPadeModel(num_real=nr, den_real=dr, num_imag=ni, den_imag=di)
    _PADE_CACHE[mode] = model
    return model


def kerr_qnm_frequency_damping(
    mass_msun: float,
    chi: float,
    *,
    mode: tuple[int, int, int] = (2, 2, 0),
    exact_refine: bool = False,
) -> tuple[float, float, float, float]:
    """Return `(f_hz, tau_s, M_omega_real, M_over_tau)` for a Kerr BH of detector-frame mass `mass_msun`."""
    if not math.isfinite(mass_msun) or mass_msun <= 0.0:
        raise ValueError(f"mass_msun must be positive, got {mass_msun}")
    om = leaver_kerr_qnm(chi, mode=mode, exact_refine=exact_refine)
    m_sec = mass_msun * T_SUN_S
    omega_r = om.real
    gamma_d = -om.imag
    f_hz = omega_r / (2.0 * math.pi * m_sec)
    tau_s = m_sec / gamma_d
    return f_hz, tau_s, omega_r, gamma_d


def recommended_sample_rate_hz(
    final_mass_det_msun: float,
    *,
    chi_max: float = 0.99,
    mass_min_fraction: float = 0.4,
    nyquist_fraction: float = DEFAULT_NYQUIST_FRACTION,
) -> float:
    """Return `4096.0` Hz if `f_220(0.4 M_f, chi_max) <= 0.85 * 2048 Hz`, else `16384.0` Hz."""
    f_max_grid, _, _, _ = kerr_qnm_frequency_damping(
        mass_min_fraction * final_mass_det_msun, chi_max, mode=(2, 2, 0)
    )
    return 4096.0 if f_max_grid <= nyquist_fraction * 2048.0 else 16384.0


def low_mass_16khz_events(
    catalog: Sequence[SecondEventRef] = FROZEN_EVENTS_27,
    *,
    chi_max: float = 0.99,
    mass_min_fraction: float = 0.4,
    nyquist_fraction: float = DEFAULT_NYQUIST_FRACTION,
) -> list[str]:
    """Return common names of events whose `(M_f, chi_f)` grid exceeds `0.85 * f_Nyquist` at 4096 Hz."""
    out: list[str] = []
    for ev in catalog:
        if (
            recommended_sample_rate_hz(
                ev.final_mass_det_msun,
                chi_max=chi_max,
                mass_min_fraction=mass_min_fraction,
                nyquist_fraction=nyquist_fraction,
            )
            > 4096.0
        ):
            out.append(ev.common_name)
    return out


def cross_check_qnm_with_optional_package(
    chi: float,
    *,
    mode: tuple[int, int, int] = (2, 2, 0),
) -> dict[str, Any]:
    """Cross-check our Leaver solver against our `[4/4]` Pade model and lazily installed `qnm`/`jqnm`."""
    om_leaver = leaver_kerr_qnm(chi, mode=mode, exact_refine=True)
    om_pade = build_pade_qnm_approximant(mode).eval_omega(chi)
    out: dict[str, Any] = {
        "chi": chi,
        "mode": mode,
        "leaver_omega": om_leaver,
        "pade_omega": om_pade,
        "leaver_vs_pade_abs_diff": abs(om_leaver - om_pade),
        "optional_package": None,
        "optional_omega": None,
        "leaver_vs_optional_abs_diff": None,
    }
    qnm_mod = _lazy_import("qnm")
    if qnm_mod is not None:
        l, m, n = mode
        grav = qnm_mod.modes_cache(s=-2, l=l, m=m, n=n)
        om_pkg, _, _ = grav(a=chi)
        om_pkg_c = complex(om_pkg)
        out["optional_package"] = "qnm"
        out["optional_omega"] = om_pkg_c
        out["leaver_vs_optional_abs_diff"] = abs(om_leaver - om_pkg_c)
        return out
    jqnm_mod = _lazy_import("jqnm")
    if jqnm_mod is not None:
        l, m, n = mode
        if hasattr(jqnm_mod, "modes_cache"):
            grav = jqnm_mod.modes_cache(s=-2, l=l, m=m, n=n)
            om_pkg, _, _ = grav(a=chi)
            om_pkg_c = complex(om_pkg)
            out["optional_package"] = "jqnm"
            out["optional_omega"] = om_pkg_c
            out["leaver_vs_optional_abs_diff"] = abs(om_leaver - om_pkg_c)
    return out


# ---------------------------------------------------------------------------
# 2. Independent Kerr Horizon Area & Published NR Remnant Fits
#    Primary: UIB2016 (Jimenez-Forteza et al. 2017, PRD 95, 064024, arXiv:1611.00332)
#    Cross-check: HLZ2014 (Healy, Lousto, Zlochower 2014, PRD 90, 104004, arXiv:1406.7295)
# ---------------------------------------------------------------------------


def kerr_horizon_area(mass: float, chi: float) -> float:
    """Exact Kerr event-horizon area `A(M, chi) = 8 * pi * M^2 * (1 + sqrt(1 - chi^2))`."""
    if not (math.isfinite(mass) and math.isfinite(chi)):
        raise ValueError(f"non-finite Kerr parameters: mass={mass}, chi={chi}")
    if mass <= 0.0:
        raise ValueError(f"mass must be positive, got {mass}")
    if abs(chi) > 1.0:
        raise ValueError(f"|chi| must be <= 1.0, got {chi}")
    return 8.0 * math.pi * (mass * mass) * (1.0 + math.sqrt(max(0.0, 1.0 - chi * chi)))


def kerr_mass_from_area(area: float, chi: float) -> float:
    """Exact analytic inverse of Kerr horizon area: `M(A, chi) = sqrt(A / (8 pi (1 + sqrt(1 - chi^2))))`."""
    if not (math.isfinite(area) and math.isfinite(chi)):
        raise ValueError(f"non-finite arguments: area={area}, chi={chi}")
    if area <= 0.0:
        raise ValueError(f"area must be positive, got {area}")
    if abs(chi) > 1.0:
        raise ValueError(f"|chi| must be <= 1.0, got {chi}")
    return math.sqrt(area / (8.0 * math.pi * (1.0 + math.sqrt(max(0.0, 1.0 - chi * chi)))))


def kerr_surface_gravity_hz(mass_msun: float, chi: float) -> float:
    """Kerr horizon surface gravity `kappa = sqrt(1 - chi^2) / (2 M T_sun (1 + sqrt(1 - chi^2)))` [s^-1]."""
    if not (math.isfinite(mass_msun) and math.isfinite(chi)):
        raise ValueError(f"non-finite Kerr parameters: mass={mass_msun}, chi={chi}")
    if mass_msun <= 0.0:
        raise ValueError(f"mass_msun must be positive, got {mass_msun}")
    if abs(chi) >= 1.0:
        raise ValueError(f"|chi| must be < 1.0 for nonzero surface gravity, got {chi}")
    root = math.sqrt(1.0 - chi * chi)
    return root / (2.0 * mass_msun * T_SUN_S * (1.0 + root))


def compute_growth_ratio(a_before: float, a_after: float, a_pred: float) -> float:
    """Hawking area-growth ratio `g = (A_after - A_before) / (A_pred - A_before)`."""
    denom = a_pred - a_before
    if not (math.isfinite(a_before) and math.isfinite(a_after) and math.isfinite(a_pred)):
        raise ValueError("non-finite horizon areas in compute_growth_ratio")
    if denom <= 0.0:
        raise ValueError(f"predicted area must exceed initial area: a_before={a_before}, a_pred={a_pred}")
    return (a_after - a_before) / denom


def predict_remnant_uib2016(
    m1: float,
    m2: float,
    chi1z: float = 0.0,
    chi2z: float = 0.0,
    *,
    chi1_xy: tuple[float, float] = (0.0, 0.0),
    chi2_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float]:
    """Predict remnant `(M_f, chi_f, E_rad_frac)` via UIB2016 (`arXiv:1611.00332`, PRD 95, 064024).

    Coefficients verified directly from Tables I-IV & VI-IX and Eqs. (15)-(24), (27)-(33) of
    Jimenez-Forteza et al. (2017). Supports precessing binaries via Eq. (24) in-plane spin
    quadrature augmentation capped at the Kerr bound `|chi_f| <= 1`.
    """
    if not all(
        math.isfinite(v)
        for v in (m1, m2, chi1z, chi2z, chi1_xy[0], chi1_xy[1], chi2_xy[0], chi2_xy[1])
    ):
        raise ValueError("non-finite progenitor parameter in predict_remnant_uib2016")
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError(f"component masses must be positive: m1={m1}, m2={m2}")
    a1_sq = chi1z * chi1z + chi1_xy[0] * chi1_xy[0] + chi1_xy[1] * chi1_xy[1]
    a2_sq = chi2z * chi2z + chi2_xy[0] * chi2_xy[0] + chi2_xy[1] * chi2_xy[1]
    if a1_sq > 1.0 + 1e-12 or a2_sq > 1.0 + 1e-12:
        raise ValueError(f"component spin magnitudes exceed Kerr bound: |chi1|^2={a1_sq}, |chi2|^2={a2_sq}")

    if m2 > m1:
        m1, m2 = m2, m1
        chi1z, chi2z = chi2z, chi1z
        chi1_xy, chi2_xy = chi2_xy, chi1_xy

    mtot = m1 + m2
    eta = (m1 * m2) / (mtot * mtot)
    m1_h = m1 / mtot
    m2_h = m2 / mtot
    s_tot = m1_h * m1_h * chi1z + m2_h * m2_h * chi2z
    s_hat = s_tot / (m1_h * m1_h + m2_h * m2_h)
    dchi = chi1z - chi2z
    dm = math.sqrt(max(0.0, 1.0 - 4.0 * eta))

    # --- Final spin L_orb (Sec. III, Tables I-IV) ---
    a2_s, a3_s, a5_s = 3.833, -9.49, 2.513
    b1_s, b2_s, b3_s, b5_s = 1.00096, 0.788, 0.654, 0.840
    f21_s, f31_s, f50_s = 8.774, 22.83, 1.8805
    f11_s = 0.345225 * f21_s + 0.0321306 * f31_s - 3.66556 * f50_s + 7.5397
    d10_s, d11_s, d20_s, d30_s, d31_s = 0.322, 9.33, -0.0598, 2.32, -3.26
    f12_s, f22_s, f32_s, f51_s, f52_s = 0.512, -32.1, -154.0, -4.77, 0.0
    f13_s = 64.0 - 16.0 * f11_s - 4.0 * f12_s
    f23_s = 64.0 - 16.0 * f21_s - 4.0 * f22_s
    f33_s = 64.0 - 16.0 * f31_s - 4.0 * f32_s
    f53_s = 64.0 - 64.0 * f50_s - 16.0 * f51_s - 4.0 * f52_s

    eta2 = eta * eta
    eta3 = eta2 * eta
    l_orb_eta = (2.0 * math.sqrt(3.0) * eta + 5.24 * a2_s * eta2 + 1.3 * a3_s * eta3) / (
        1.0 + 2.88 * a5_s * eta
    )
    b1_e = b1_s * (f11_s * eta + f12_s * eta2 + f13_s * eta3)
    b2_e = b2_s * (f21_s * eta + f22_s * eta2 + f23_s * eta3)
    b3_e = b3_s * (f31_s * eta + f32_s * eta2 + f33_s * eta3)
    b5_e = b5_s * (f50_s + f51_s * eta + f52_s * eta2 + f53_s * eta3)

    l_orb_2d = l_orb_eta + (
        (0.00954 * b3_e * (s_hat ** 3) + 0.0851 * b2_e * (s_hat ** 2) - 0.194 * b1_e * s_hat)
        / (1.0 - 0.579 * b5_e * s_hat)
    )
    dl_orb = (
        d10_s * dm * eta2 * (1.0 + d11_s * eta) * dchi
        + d20_s * eta3 * (dchi * dchi)
        + d30_s * dm * eta3 * (1.0 + d31_s * eta) * s_hat * dchi
    )
    af_aligned = s_tot + l_orb_2d + dl_orb
    s_perp_x = m1_h * m1_h * chi1_xy[0] + m2_h * m2_h * chi2_xy[0]
    s_perp_y = m1_h * m1_h * chi1_xy[1] + m2_h * m2_h * chi2_xy[1]
    s_perp = math.hypot(s_perp_x, s_perp_y)
    if s_perp > 0.0:
        af_mag = min(math.hypot(af_aligned, s_perp), 1.0)
        af = af_mag if af_aligned >= 0.0 else -af_mag
    else:
        af = max(-1.0, min(1.0, af_aligned))

    # --- Radiated energy E_rad (Sec. IV, Tables VI-IX) ---
    a2_e, a3_e, a4_e = 0.5610, -0.847, 3.145
    b1_r, b2_r, b3_r, b5_r = -0.209, -0.197, -0.159, 2.985
    f20_r, f30_r, f50_r = 4.27, 31.09, 1.56735
    f10_r = -0.574752 * f20_r - 0.280958 * f30_r + 64.6408 * f50_r - 88.3165
    d10_r, d11_r, d20_r, d30_r, d31_r = -0.098, -3.23, 0.0112, -0.0198, -4.92
    f11_r, f21_r, f31_r, f51_r = 15.7, 0.0, -243.6, -0.58
    f12_r = 16.0 - 16.0 * f10_r - 4.0 * f11_r
    f22_r = 16.0 - 16.0 * f20_r - 4.0 * f21_r
    f32_r = 16.0 - 16.0 * f30_r - 4.0 * f31_r
    f52_r = 16.0 - 16.0 * f50_r - 4.0 * f51_r

    e_rad_eta = (
        (1.0 - 2.0 * math.sqrt(2.0) / 3.0) * eta
        + a2_e * eta2
        + a3_e * eta3
        + a4_e * (eta2 * eta2)
    )
    b1_re = b1_r * (f10_r + f11_r * eta + f12_r * eta2)
    b2_re = b2_r * (f20_r + f21_r * eta + f22_r * eta2)
    b3_re = b3_r * (f30_r + f31_r * eta + f32_r * eta2)
    b5_re = b5_r * (f50_r + f51_r * eta + f52_r * eta2)

    e_rad_2d = e_rad_eta * (
        (1.0 + 0.346 * b1_re * s_hat + 0.211 * b2_re * (s_hat ** 2) + 0.128 * b3_re * (s_hat ** 3))
        / (1.0 - 0.212 * b5_re * s_hat)
    )
    de_rad = (
        d10_r * dm * eta2 * (1.0 + d11_r * eta) * dchi
        + d20_r * eta3 * (dchi * dchi)
        + d30_r * dm * eta * (1.0 + d31_r * eta) * s_hat * dchi
    )
    e_rad = e_rad_2d + de_rad
    mf = mtot * (1.0 - e_rad)
    return mf, af, e_rad


def _kerr_isco_radius(a: float) -> float:
    """Bardeen-Press-Teukolsky (1972) dimensionless Kerr ISCO radius `r_ISCO(a) / M`."""
    a_c = max(-1.0, min(1.0, a))
    z1 = 1.0 + ((1.0 - a_c * a_c) ** (1.0 / 3.0)) * (
        ((1.0 + a_c) ** (1.0 / 3.0)) + ((1.0 - a_c) ** (1.0 / 3.0))
    )
    z2 = math.sqrt(3.0 * a_c * a_c + z1 * z1)
    sgn = 1.0 if a_c >= 0.0 else -1.0
    return 3.0 + z2 - sgn * math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))


def predict_remnant_hlz2014(
    m1: float,
    m2: float,
    chi1z: float = 0.0,
    chi2z: float = 0.0,
) -> tuple[float, float]:
    """Secondary independent NR remnant fit: Healy, Lousto, Zlochower (2014, arXiv:1406.7295, Table III)."""
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError(f"component masses must be positive: m1={m1}, m2={m2}")
    mtot = m1 + m2
    eta = (m1 * m2) / (mtot * mtot)
    dm = (m1 - m2) / mtot
    st = (m1 * m1 * chi1z + m2 * m2 * chi2z) / (mtot * mtot)
    dt = (m2 * chi2z - m1 * chi1z) / mtot

    m0, k1, k2a, k2b, k2c, k2d = 0.951507, -0.051379, -0.004804, -0.054522, -0.000022, 1.995246
    k3a, k3b, k3c, k3d = 0.007064, -0.017599, -0.119175, 0.025000
    k4a, k4b, k4c, k4d, k4e, k4f, k4g, k4h, k4i = (
        -0.068981, -0.011383, -0.002284, -0.165658, 0.019403, 2.980990, 0.020250, -0.004091, 0.078441
    )
    l0, l1, l2a, l2b, l2c, l2d = 0.686710, 0.613247, -0.145427, -0.115689, -0.005254, 0.801838
    l3a, l3b, l3c, l3d = -0.073839, 0.004759, -0.078377, 1.585809
    l4a, l4b, l4c, l4d, l4e, l4f, l4g, l4h, l4i = (
        -0.003050, -0.002968, 0.004364, -0.047204, -0.053099, 0.953458, -0.067998, 0.001629, -0.066693
    )

    poly_l = (
        l0 + l1 * st + l2a * dt * dm + l2b * st ** 2 + l2c * dt ** 2 + l2d * dm ** 2
        + l3a * dt * st * dm + l3b * st * dt ** 2 + l3c * st ** 3 + l3d * st * dm ** 2
        + l4a * dt * st ** 2 * dm + l4b * dt ** 3 * dm + l4c * dt ** 4 + l4d * st ** 4
        + l4e * dt ** 2 * st ** 2 + l4f * dm ** 4 + l4g * dt * dm ** 3 + l4h * dt ** 2 * dm ** 2
        + l4i * st ** 2 * dm ** 2
    )
    poly_m = (
        m0 + k1 * st + k2a * dt * dm + k2b * st ** 2 + k2c * dt ** 2 + k2d * dm ** 2
        + k3a * dt * st * dm + k3b * st * dt ** 2 + k3c * st ** 3 + k3d * st * dm ** 2
        + k4a * dt * st ** 2 * dm + k4b * dt ** 3 * dm + k4c * dt ** 4 + k4d * st ** 4
        + k4e * dt ** 2 * st ** 2 + k4f * dm ** 4 + k4g * dt * dm ** 3 + k4h * dt ** 2 * dm ** 2
        + k4i * st ** 2 * dm ** 2
    )

    af = max(-1.0, min(1.0, st))
    for _ in range(30):
        r_isco = _kerr_isco_radius(af)
        j_isco = 2.0 * (3.0 * math.sqrt(r_isco) - 2.0 * af) / math.sqrt(3.0 * r_isco)
        af_new = ((4.0 * eta) ** 2) * poly_l + st * (1.0 + 8.0 * eta) * (dm ** 4) + eta * j_isco * (dm ** 6)
        af_new = max(-1.0, min(1.0, af_new))
        if abs(af_new - af) < 1e-12:
            af = af_new
            break
        af = af_new
    r_isco = _kerr_isco_radius(af)
    e_isco = math.sqrt(1.0 - 2.0 / (3.0 * r_isco))
    mf_frac = ((4.0 * eta) ** 2) * poly_m + (1.0 + eta * (e_isco + 11.0)) * (dm ** 6)
    return mtot * mf_frac, af


# ---------------------------------------------------------------------------
# 3. Detector ECEF Geometry, GMST, Antenna Patterns & Inter-Detector Delays
#    Verified from Anderson, Brady, Creighton, Flanagan (2001, PRD 63, 042003,
#    arXiv:gr-qc/0008066), Table I.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectorSite:
    """Earth-centered Earth-fixed (ECEF) vertex [m] and orthonormal arm unit vectors."""

    name: str
    vertex_m: tuple[float, float, float]
    arm_x: tuple[float, float, float]
    arm_y: tuple[float, float, float]


DETECTOR_SITES: dict[str, DetectorSite] = {
    "H1": DetectorSite(
        name="H1",
        vertex_m=(-2.161415e6, -3.834695e6, 4.600350e6),
        arm_x=(-0.2239, 0.7998, 0.5569),
        arm_y=(-0.9140, 0.0261, -0.4049),
    ),
    "L1": DetectorSite(
        name="L1",
        vertex_m=(-0.074276e6, -5.496284e6, 3.224257e6),
        arm_x=(-0.9546, -0.1416, -0.2622),
        arm_y=(0.2977, -0.4879, -0.8205),
    ),
    "V1": DetectorSite(
        name="V1",
        vertex_m=(4.546374e6, 0.842990e6, 4.378577e6),
        arm_x=(-0.7005, 0.2085, 0.6826),
        arm_y=(-0.0538, -0.9691, 0.2408),
    ),
}


def gps_to_gmst_rad(gps_s: float) -> float:
    """Convert GPS time [s] to Greenwich Mean Sidereal Time [rad] (IAU 1982)."""
    utc_offset_s = 18.0 if gps_s >= 1167264018.0 else 17.0
    jd = 2444244.5 + (gps_s - utc_offset_s) / 86400.0
    tu = (jd - 2451545.0) / 36525.0
    gmst_s = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * tu
        + 0.093104 * (tu * tu)
        - 6.2e-6 * (tu * tu * tu)
    )
    return ((gmst_s % 86400.0) / 86400.0) * (2.0 * math.pi)


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _detector_tensor(site: DetectorSite) -> tuple[tuple[float, float, float], ...]:
    nx, ny = site.arm_x, site.arm_y
    return tuple(
        tuple(0.5 * (nx[i] * nx[j] - ny[i] * ny[j]) for j in range(3))
        for i in range(3)
    )


def antenna_response_and_delay(
    detector: str,
    *,
    ra_rad: float,
    dec_rad: float,
    psi_rad: float,
    gps_s: float,
    ref_detector: str | None = None,
) -> tuple[float, float, float]:
    """Compute `(F_plus, F_cross, dt_s)` for `detector` relative to Earth center (or `ref_detector`)."""
    if detector not in DETECTOR_SITES:
        raise KeyError(f"unknown detector {detector!r}; known: {sorted(DETECTOR_SITES)}")
    site = DETECTOR_SITES[detector]
    gmst = gps_to_gmst_rad(gps_s)
    gha = gmst - ra_rad

    cos_dec = math.cos(dec_rad)
    sin_dec = math.sin(dec_rad)
    cos_gha = math.cos(gha)
    sin_gha = math.sin(gha)
    n_src = (cos_dec * cos_gha, -cos_dec * sin_gha, sin_dec)

    u_vec = (sin_gha, cos_gha, 0.0)
    v_vec = (-sin_dec * cos_gha, sin_dec * sin_gha, cos_dec)
    cos_psi = math.cos(psi_rad)
    sin_psi = math.sin(psi_rad)
    x_hat = tuple(cos_psi * u_vec[i] - sin_psi * v_vec[i] for i in range(3))
    y_hat = tuple(sin_psi * u_vec[i] + cos_psi * v_vec[i] for i in range(3))

    d_mat = _detector_tensor(site)
    dx = tuple(_dot3(d_mat[i], x_hat) for i in range(3))
    dy = tuple(_dot3(d_mat[i], y_hat) for i in range(3))
    f_plus = _dot3(x_hat, dx) - _dot3(y_hat, dy)
    f_cross = _dot3(x_hat, dy) + _dot3(y_hat, dx)

    if ref_detector is None:
        dt_s = -_dot3(site.vertex_m, n_src) / C_SI
    else:
        if ref_detector not in DETECTOR_SITES:
            raise KeyError(f"unknown ref_detector {ref_detector!r}")
        ref_site = DETECTOR_SITES[ref_detector]
        rel = tuple(site.vertex_m[i] - ref_site.vertex_m[i] for i in range(3))
        dt_s = -_dot3(rel, n_src) / C_SI
    return f_plus, f_cross, dt_s


# ---------------------------------------------------------------------------
# 4. Pure-Stdlib Radix-2 FFT + Off-Source Welch PSD + Levinson-Durbin Whitener
#    + Excised-Merger-Gap Joint Schur-Complement Conditional Whitener
# ---------------------------------------------------------------------------


def _fft_radix2_stdlib(buf: Sequence[complex], inverse: bool = False) -> list[complex]:
    """Iterative Cooley-Tukey radix-2 FFT in pure Python stdlib (length must be a power of 2)."""
    n = len(buf)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"radix-2 FFT length must be a positive power of 2, got {n}")
    a = [complex(x) for x in buf]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length >> 1
        ang = sign * (2.0 * math.pi / length)
        w_len = complex(math.cos(ang), math.sin(ang))
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= w_len
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        return [z * inv_n for z in a]
    return a


def assert_noise_excludes_event(
    segment_windows_gps: Sequence[tuple[float, float]],
    t_merger_gps: float,
    *,
    exclusion_half_width_s: float = DEFAULT_EXCLUSION_HALF_WIDTH_S,
) -> None:
    """Fail-closed Trap-5 guard: every off-source noise window MUST exclude `[t_merger +- excl]`."""
    if not math.isfinite(exclusion_half_width_s) or exclusion_half_width_s < MIN_EXCLUSION_HALF_WIDTH_S:
        raise ValueError(
            f"ring_second_trap5_exclusion_too_small: {exclusion_half_width_s} < {MIN_EXCLUSION_HALF_WIDTH_S}"
        )
    if len(segment_windows_gps) == 0:
        raise ValueError("ring_second_trap5_no_noise_windows")
    excl_lo = t_merger_gps - exclusion_half_width_s
    excl_hi = t_merger_gps + exclusion_half_width_s
    for idx, (w_lo, w_hi) in enumerate(segment_windows_gps):
        if not (math.isfinite(w_lo) and math.isfinite(w_hi)) or w_hi <= w_lo:
            raise ValueError(f"ring_second_invalid_noise_window_{idx}: ({w_lo}, {w_hi})")
        if w_lo < excl_hi and w_hi > excl_lo:
            raise ValueError(
                f"ring_second_trap5_event_leakage: noise window [{w_lo:.3f}, {w_hi:.3f}] "
                f"overlaps excluded merger guard [{excl_lo:.3f}, {excl_hi:.3f}]"
            )


def assert_disjoint_pre_post_gap(
    t_pre_end_s: float,
    t_post_start_s: float,
    t_peak_s: float,
    *,
    min_delta_post_s: float = 0.0,
    tol_s: float = 1e-12,
) -> float:
    """Fail-closed excised-merger-gap guard: `t_pre_end <= t_peak` and `t_post_start >= t_peak + Delta_post`.

    Returns the excised merger gap duration `t_post_start_s - t_pre_end_s >= min_delta_post_s`.
    """
    if not all(math.isfinite(v) for v in (t_pre_end_s, t_post_start_s, t_peak_s, min_delta_post_s)):
        raise ValueError("non-finite time boundary in assert_disjoint_pre_post_gap")
    if min_delta_post_s < 0.0:
        raise ValueError(f"min_delta_post_s must be >= 0, got {min_delta_post_s}")
    if t_pre_end_s > t_peak_s + tol_s:
        raise ValueError(
            f"ring_second_pre_exceeds_peak: t_pre_end={t_pre_end_s:.9f} > t_peak={t_peak_s:.9f}"
        )
    if t_post_start_s < t_peak_s + min_delta_post_s - tol_s:
        raise ValueError(
            f"ring_second_post_before_gap: t_post_start={t_post_start_s:.9f} < "
            f"t_peak + Delta_post = {t_peak_s + min_delta_post_s:.9f}"
        )
    gap = t_post_start_s - t_pre_end_s
    if gap < -tol_s:
        raise ValueError(f"ring_second_pre_post_overlap: gap={gap:.9f} < 0")
    return max(0.0, gap)


def extract_off_source_noise_segments(
    strain: Sequence[float],
    fs_hz: float,
    t0_gps: float,
    t_merger_gps: float,
    *,
    exclusion_half_width_s: float = DEFAULT_EXCLUSION_HALF_WIDTH_S,
    veto_intervals_gps: Sequence[tuple[float, float]] = (),
    min_segment_samples: int = 256,
) -> tuple[list[Any], list[tuple[float, float]]]:
    """Slice strictly off-source contiguous strain segments excluding merger guard & glitch vetoes."""
    if fs_hz <= 0.0 or not math.isfinite(fs_hz):
        raise ValueError(f"invalid fs_hz={fs_hz}")
    if exclusion_half_width_s < MIN_EXCLUSION_HALF_WIDTH_S:
        raise ValueError(f"exclusion_half_width_s={exclusion_half_width_s} < {MIN_EXCLUSION_HALF_WIDTH_S}")
    n_total = len(strain)
    t_end_gps = t0_gps + n_total / fs_hz

    blocked = [(t_merger_gps - exclusion_half_width_s, t_merger_gps + exclusion_half_width_s)]
    for v_lo, v_hi in veto_intervals_gps:
        if v_hi > v_lo:
            blocked.append((float(v_lo), float(v_hi)))
    blocked.sort()

    merged: list[tuple[float, float]] = []
    for lo, hi in blocked:
        if not merged or lo > merged[-1][1]:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))

    allowed_spans: list[tuple[float, float]] = []
    cursor = t0_gps
    for b_lo, b_hi in merged:
        if b_lo > cursor:
            allowed_spans.append((cursor, min(b_lo, t_end_gps)))
        cursor = max(cursor, b_hi)
        if cursor >= t_end_gps:
            break
    if cursor < t_end_gps:
        allowed_spans.append((cursor, t_end_gps))

    segments: list[Any] = []
    windows: list[tuple[float, float]] = []
    for s_lo, s_hi in allowed_spans:
        i0 = int(math.ceil((s_lo - t0_gps) * fs_hz))
        i1 = int(math.floor((s_hi - t0_gps) * fs_hz))
        i0 = max(0, min(n_total, i0))
        i1 = max(0, min(n_total, i1))
        if i1 - i0 >= min_segment_samples:
            segments.append(strain[i0:i1])
            windows.append((t0_gps + i0 / fs_hz, t0_gps + i1 / fs_hz))

    assert_noise_excludes_event(windows, t_merger_gps, exclusion_half_width_s=exclusion_half_width_s)
    return segments, windows


def estimate_welch_psd_off_source(
    off_source_segments: Sequence[Sequence[float]],
    fs_hz: float,
    *,
    nperseg: int = 256,
    overlap_frac: float = 0.5,
    use_median: bool = False,
    psd_floor_rel: float = 1e-8,
    use_numpy: bool = True,
) -> tuple[list[float], list[float]]:
    """Independent Hann-windowed Welch one-sided PSD estimator from strictly off-source segments."""
    if fs_hz <= 0.0:
        raise ValueError(f"invalid fs_hz={fs_hz}")
    if nperseg < 16 or (nperseg & (nperseg - 1)) != 0:
        raise ValueError(f"nperseg must be a power of 2 >= 16, got {nperseg}")
    if not (0.0 <= overlap_frac < 1.0):
        raise ValueError(f"overlap_frac must be in [0, 1), got {overlap_frac}")
    step = max(1, int(round(nperseg * (1.0 - overlap_frac))))
    n_bins = nperseg // 2 + 1
    np = _get_numpy(use_numpy)

    if np is not None:
        win = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(nperseg, dtype=np.float64) / nperseg))
        win_norm = float(np.sum(win * win))
        blocks: list[Any] = []
        for seg in off_source_segments:
            arr = np.asarray(seg, dtype=np.float64)
            if arr.size < nperseg:
                continue
            for start in range(0, arr.size - nperseg + 1, step):
                chunk = arr[start : start + nperseg]
                chunk = (chunk - float(np.mean(chunk))) * win
                spec = np.fft.rfft(chunk)
                p = (spec.real * spec.real + spec.imag * spec.imag) / (fs_hz * win_norm)
                p[1:-1] *= 2.0
                blocks.append(p)
        if not blocks:
            raise ValueError("no off-source segments long enough for Welch nperseg")
        stacked = np.vstack(blocks)
        if use_median:
            psd_arr = np.median(stacked, axis=0) / math.log(2.0)
        else:
            psd_arr = np.mean(stacked, axis=0)
        max_p = float(np.max(psd_arr))
        floor = max(max_p * psd_floor_rel, 1e-300)
        psd_arr = np.maximum(psd_arr, floor)
        freqs = [k * (fs_hz / nperseg) for k in range(n_bins)]
        return freqs, [float(v) for v in psd_arr]

    win_py = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / nperseg)) for i in range(nperseg)]
    win_norm_py = sum(w * w for w in win_py)
    periodograms: list[list[float]] = []
    for seg in off_source_segments:
        seg_len = len(seg)
        if seg_len < nperseg:
            continue
        for start in range(0, seg_len - nperseg + 1, step):
            chunk = [float(seg[start + i]) for i in range(nperseg)]
            mean_c = sum(chunk) / nperseg
            windowed = [complex((chunk[i] - mean_c) * win_py[i], 0.0) for i in range(nperseg)]
            spec = _fft_radix2_stdlib(windowed, inverse=False)
            p = [0.0] * n_bins
            scale = 1.0 / (fs_hz * win_norm_py)
            for k in range(n_bins):
                z = spec[k]
                val = (z.real * z.real + z.imag * z.imag) * scale
                if 0 < k < n_bins - 1:
                    val *= 2.0
                p[k] = val
            periodograms.append(p)
    if not periodograms:
        raise ValueError("no off-source segments long enough for Welch nperseg")

    psd_py = [0.0] * n_bins
    n_blk = len(periodograms)
    for k in range(n_bins):
        col = [blk[k] for blk in periodograms]
        if use_median:
            col.sort()
            mid = n_blk // 2
            med = col[mid] if n_blk % 2 == 1 else 0.5 * (col[mid - 1] + col[mid])
            psd_py[k] = med / math.log(2.0)
        else:
            psd_py[k] = sum(col) / n_blk
    max_p = max(psd_py)
    floor = max(max_p * psd_floor_rel, 1e-300)
    psd_py = [max(v, floor) for v in psd_py]
    freqs = [k * (fs_hz / nperseg) for k in range(n_bins)]
    return freqs, psd_py


def psd_to_autocovariance(
    psd_one_sided: Sequence[float],
    fs_hz: float,
    max_lag: int,
    *,
    diag_jitter_rel: float = 1e-9,
    use_numpy: bool = True,
) -> list[float]:
    """Convert one-sided discrete PSD `S_n(f_k)` to stationary autocovariance `R[0..max_lag-1]`."""
    n_bins = len(psd_one_sided)
    if n_bins < 2:
        raise ValueError("psd_one_sided must have at least 2 frequency bins")
    n_fft = 2 * (n_bins - 1)
    if max_lag > n_fft // 2 + 1:
        raise ValueError(f"max_lag={max_lag} exceeds Nyquist ACF length {n_fft // 2 + 1}; increase nperseg")
    np = _get_numpy(use_numpy)
    if np is not None:
        two_sided = np.asarray(psd_one_sided, dtype=np.float64) * (0.5 * fs_hz)
        acf_full = np.fft.irfft(two_sided, n=n_fft)
        acf = [float(acf_full[i]) for i in range(max_lag)]
    else:
        full_spec = [complex(float(psd_one_sided[k]) * (0.5 * fs_hz), 0.0) for k in range(n_bins)]
        for k in range(n_bins - 2, 0, -1):
            full_spec.append(full_spec[k])
        acf_c = _fft_radix2_stdlib(full_spec, inverse=True)
        acf = [float(acf_c[i].real) for i in range(max_lag)]
    if acf[0] <= 0.0:
        raise ValueError(f"non-positive zero-lag autocovariance R[0]={acf[0]}")
    if diag_jitter_rel > 0.0:
        acf[0] *= 1.0 + diag_jitter_rel
    return acf


def _cholesky_small_stdlib(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Lower-triangular Cholesky factor `L` (`L L^T = mat`) for SPD matrices in pure stdlib."""
    p = len(mat)
    l_mat = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i + 1):
            s = float(mat[i][j])
            for k in range(j):
                s -= l_mat[i][k] * l_mat[j][k]
            if i == j:
                if s <= 0.0:
                    raise ValueError(f"matrix not SPD at pivot {i}: s={s}")
                l_mat[i][j] = math.sqrt(s)
            else:
                l_mat[i][j] = s / l_mat[j][j]
    return l_mat


def _forward_solve_lower_stdlib(l_mat: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    p = len(rhs)
    y = [0.0] * p
    for i in range(p):
        s = float(rhs[i])
        row = l_mat[i]
        for k in range(i):
            s -= row[k] * y[k]
        y[i] = s / row[i]
    return y


def _chol_solve_and_logdet(mat: Sequence[Sequence[float]], rhs: Sequence[float]) -> tuple[list[float], float]:
    """Solve `mat @ x = rhs` and return `(x, ln det(mat))` using exact Cholesky."""
    p = len(rhs)
    l_mat = _cholesky_small_stdlib(mat)
    log_det = 2.0 * sum(math.log(l_mat[i][i]) for i in range(p))
    y = _forward_solve_lower_stdlib(l_mat, rhs)
    x = [0.0] * p
    for i in range(p - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, p):
            s -= l_mat[k][i] * x[k]
        x[i] = s / l_mat[i][i]
    return x, log_det


def _dot_py(a: Sequence[float], b: Sequence[float]) -> float:
    if hasattr(math, "sumprod"):
        return float(math.sumprod(a, b))
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


class LevinsonDurbinWhitener:
    """Exact `O(N^2)` Levinson-Durbin predictive Toeplitz inverse-Cholesky whitener.

    Given stationary autocovariance `acf[0..N-1]` defining symmetric positive-definite Toeplitz
    matrix `T[i, j] = acf[|i - j|]`, computes the exact lower-triangular matrix `W` via backward
    prediction filters such that:
        `W @ T @ W^T == I_N`,    `T^{-1} == W^T @ W`,    `ln det(T) == sum_k ln(v_k)`.
    """

    def __init__(self, acf: Sequence[float], *, use_numpy: bool = True) -> None:
        self.n = len(acf)
        if self.n == 0:
            raise ValueError("empty autocovariance sequence")
        self.acf = tuple(float(v) for v in acf)
        if not math.isfinite(self.acf[0]) or self.acf[0] <= 0.0:
            raise ValueError(f"acf[0] must be finite and positive, got {self.acf[0]}")
        self._np = _get_numpy(use_numpy)
        self._w_matrix: Any | None = None
        self._rows_py: list[list[float]] | None = None
        self.innovation_vars: tuple[float, ...] = ()
        self.log_det: float = 0.0
        self._factorize()

    def _factorize(self) -> None:
        n = self.n
        np = self._np
        if np is not None:
            acf_arr = np.asarray(self.acf, dtype=np.float64)
            w = np.zeros((n, n), dtype=np.float64)
            v = float(acf_arr[0])
            invs = 1.0 / math.sqrt(v)
            w[0, 0] = invs
            log_det = math.log(v)
            v_list = [v]
            a = np.empty(0, dtype=np.float64)
            for k in range(1, n):
                if k == 1:
                    acc = float(acf_arr[1])
                else:
                    acc = float(acf_arr[k] + np.dot(a, acf_arr[k - 1 : 0 : -1]))
                kappa = -acc / v
                if not math.isfinite(kappa) or abs(kappa) >= 1.0:
                    raise ValueError(
                        f"non-PD Toeplitz covariance in Levinson-Durbin at order {k}: kappa={kappa}"
                    )
                if k == 1:
                    a = np.array([kappa], dtype=np.float64)
                else:
                    a_new = np.empty(k, dtype=np.float64)
                    a_new[: k - 1] = a + kappa * a[::-1]
                    a_new[k - 1] = kappa
                    a = a_new
                v = v * (1.0 - kappa * kappa)
                if v <= 0.0:
                    raise ValueError(f"non-positive innovation variance at order {k}: v={v}")
                v_list.append(v)
                log_det += math.log(v)
                invs = 1.0 / math.sqrt(v)
                w[k, :k] = a[::-1] * invs
                w[k, k] = invs
            self._w_matrix = w
            self.innovation_vars = tuple(v_list)
            self.log_det = log_det
            return

        v = self.acf[0]
        invs = 1.0 / math.sqrt(v)
        rows: list[list[float]] = [[invs]]
        log_det = math.log(v)
        v_list = [v]
        a_py: list[float] = []
        for k in range(1, n):
            acc = self.acf[k]
            for j in range(1, k):
                acc += a_py[j - 1] * self.acf[k - j]
            kappa = -acc / v
            if not math.isfinite(kappa) or abs(kappa) >= 1.0:
                raise ValueError(
                    f"non-PD Toeplitz covariance in Levinson-Durbin at order {k}: kappa={kappa}"
                )
            a_new = [0.0] * k
            for j in range(k - 1):
                a_new[j] = a_py[j] + kappa * a_py[k - 2 - j]
            a_new[k - 1] = kappa
            a_py = a_new
            v = v * (1.0 - kappa * kappa)
            if v <= 0.0:
                raise ValueError(f"non-positive innovation variance at order {k}: v={v}")
            v_list.append(v)
            log_det += math.log(v)
            invs = 1.0 / math.sqrt(v)
            row = [a_py[k - 1 - j] * invs for j in range(k)]
            row.append(invs)
            rows.append(row)
        self._rows_py = rows
        self.innovation_vars = tuple(v_list)
        self.log_det = log_det

    def whiten(self, vec: Sequence[float]) -> Any:
        """Return `W @ vec` (whitened innovation vector)."""
        if len(vec) != self.n:
            raise ValueError(f"vector length {len(vec)} != whitener size {self.n}")
        if self._w_matrix is not None:
            return self._w_matrix @ self._np.asarray(vec, dtype=self._np.float64)
        assert self._rows_py is not None
        out = [0.0] * self.n
        for k, row in enumerate(self._rows_py):
            s = 0.0
            for j, wkj in enumerate(row):
                s += wkj * float(vec[j])
            out[k] = s
        return out

    def apply_transpose(self, vec: Sequence[float]) -> Any:
        """Return `W^T @ vec`."""
        if len(vec) != self.n:
            raise ValueError(f"vector length {len(vec)} != whitener size {self.n}")
        if self._w_matrix is not None:
            return self._w_matrix.T @ self._np.asarray(vec, dtype=self._np.float64)
        assert self._rows_py is not None
        out = [0.0] * self.n
        for k, row in enumerate(self._rows_py):
            vk = float(vec[k])
            for j, wkj in enumerate(row):
                out[j] += wkj * vk
        return out

    def solve_toeplitz(self, vec: Sequence[float]) -> Any:
        """Return exact `T^{-1} @ vec = W^T (W @ vec)`."""
        return self.apply_transpose(self.whiten(vec))

    def whiten_matrix(self, columns: Sequence[Sequence[float]]) -> Any:
        """Whiten a list of `P` columns of length `N`; returns shape `(N, P)` ndarray or list of columns."""
        if self._w_matrix is not None:
            mat = self._np.column_stack([self._np.asarray(c, dtype=self._np.float64) for c in columns])
            return self._w_matrix @ mat
        return [self.whiten(c) for c in columns]

    def log_likelihood_residual(self, residual: Sequence[float]) -> float:
        """Exact Gaussian log-likelihood `-0.5 * (r^T T^{-1} r + ln det T + N ln(2 pi))`."""
        w_r = self.whiten(residual)
        if self._w_matrix is not None:
            quad = float(self._np.dot(w_r, w_r))
        else:
            quad = sum(x * x for x in w_r)
        return -0.5 * (quad + self.log_det + self.n * math.log(2.0 * math.pi))

    def conditional_post_whiten(
        self,
        pre_residual: Sequence[float],
        post_data: Sequence[float],
        post_columns: Sequence[Sequence[float]],
    ) -> tuple[Any, Any]:
        """Exact zero-gap contiguous conditional whitening of `post` given `pre_residual`."""
        n_pre = len(pre_residual)
        n_post = len(post_data)
        if n_pre + n_post != self.n:
            raise ValueError(f"n_pre({n_pre}) + n_post({n_post}) != whitener size {self.n}")
        if self._w_matrix is not None:
            np = self._np
            w21 = self._w_matrix[n_pre:, :n_pre]
            w22 = self._w_matrix[n_pre:, n_pre:]
            d_tilde = w21 @ np.asarray(pre_residual, dtype=np.float64) + w22 @ np.asarray(
                post_data, dtype=np.float64
            )
            if post_columns:
                x_mat = np.column_stack([np.asarray(c, dtype=np.float64) for c in post_columns])
                x_tilde = w22 @ x_mat
            else:
                x_tilde = np.zeros((n_post, 0), dtype=np.float64)
            return d_tilde, x_tilde

        assert self._rows_py is not None
        d_tilde_py = [0.0] * n_post
        for i in range(n_post):
            row = self._rows_py[n_pre + i]
            s = 0.0
            for j in range(n_pre):
                s += row[j] * float(pre_residual[j])
            for j in range(n_post):
                s += row[n_pre + j] * float(post_data[j])
            d_tilde_py[i] = s
        x_tilde_cols: list[list[float]] = []
        for col in post_columns:
            out_c = [0.0] * n_post
            for i in range(n_post):
                row = self._rows_py[n_pre + i]
                s = 0.0
                for j in range(n_post):
                    if n_pre + j <= n_pre + i:
                        s += row[n_pre + j] * float(col[j])
                out_c[i] = s
            x_tilde_cols.append(out_c)
        return d_tilde_py, x_tilde_cols


class JointGapConditionalWhitener:
    """Exact Trap-1 Schur-complement joint whitener for disjoint pre/post windows with excised merger gap.

    Handles `t_pre_end <= t_peak` and `t_post_start >= t_peak + Delta_post` separated by
    `n_gap >= 0` excised samples so boundary noise precision does not blow up while preserving
    exact cross-gap stationary Toeplitz correlations `T_21[i, j] = R[(n_pre + n_gap + i) - j]`.
    """

    def __init__(
        self,
        acf: Sequence[float],
        n_pre: int,
        n_post: int,
        *,
        n_gap: int = 0,
        use_numpy: bool = True,
    ) -> None:
        if n_pre <= 0 or n_post <= 0 or n_gap < 0:
            raise ValueError(f"invalid joint gap sizes: n_pre={n_pre}, n_post={n_post}, n_gap={n_gap}")
        needed_lags = n_pre + n_gap + n_post
        if len(acf) < needed_lags:
            raise ValueError(f"acf length {len(acf)} < required span n_pre+n_gap+n_post={needed_lags}")
        self.n_pre = n_pre
        self.n_post = n_post
        self.n_gap = n_gap
        self.acf = tuple(float(v) for v in acf[:needed_lags])
        self._np = _get_numpy(use_numpy)
        self.pre_whitener = LevinsonDurbinWhitener(self.acf[:n_pre], use_numpy=use_numpy)

        # Cross-covariance T_12[j, i] = R[(n_pre + n_gap + i) - j]
        # U = W_pre @ T_12  (shape n_pre x n_post)
        # Schur complement: Sigma_{post|pre} = T_22 - U^T @ U
        if self._np is not None:
            np = self._np
            idx_post = np.arange(n_post, dtype=np.int64)
            idx_pre = np.arange(n_pre, dtype=np.int64)
            acf_arr = np.asarray(self.acf, dtype=np.float64)
            lags_12 = (n_pre + n_gap + idx_post[None, :]) - idx_pre[:, None]
            t12 = acf_arr[lags_12]
            self._u_mat = self.pre_whitener._w_matrix @ t12
            lags_22 = np.abs(idx_post[:, None] - idx_post[None, :])
            t22 = acf_arr[lags_22]
            sigma_cond = t22 - (self._u_mat.T @ self._u_mat)
            sigma_cond = 0.5 * (sigma_cond + sigma_cond.T)
            l_cond = np.linalg.cholesky(sigma_cond)
            # Invert lower-triangular L_cond cleanly so whitening is a single matmul
            self._w_cond = np.linalg.solve(l_cond, np.eye(n_post, dtype=np.float64))
            self.cond_log_det = float(2.0 * np.sum(np.log(np.diag(l_cond))))
            self.joint_log_det = self.pre_whitener.log_det + self.cond_log_det
            self._l_cond_py: list[list[float]] | None = None
            self._u_cols_py: list[list[float]] | None = None
        else:
            u_cols: list[list[float]] = []
            for i in range(n_post):
                col_t12 = [self.acf[(n_pre + n_gap + i) - j] for j in range(n_pre)]
                u_cols.append(self.pre_whitener.whiten(col_t12))
            sigma_cond_py = [[0.0] * n_post for _ in range(n_post)]
            for a in range(n_post):
                ua = u_cols[a]
                for b in range(a, n_post):
                    ub = u_cols[b]
                    val = self.acf[abs(a - b)] - sum(ua[k] * ub[k] for k in range(n_pre))
                    sigma_cond_py[a][b] = val
                    sigma_cond_py[b][a] = val
            l_cond_py = _cholesky_small_stdlib(sigma_cond_py)
            self._l_cond_py = l_cond_py
            self._u_cols_py = u_cols
            self._u_mat = None
            self._w_cond = None
            self.cond_log_det = 2.0 * sum(math.log(l_cond_py[i][i]) for i in range(n_post))
            self.joint_log_det = self.pre_whitener.log_det + self.cond_log_det

    def conditional_post_whiten(
        self,
        pre_residual: Sequence[float],
        post_data: Sequence[float],
        post_columns: Sequence[Sequence[float]],
    ) -> tuple[Any, Any]:
        """Return exact conditional `(d_tilde_post, X_tilde_post)` across the excised merger gap."""
        if len(pre_residual) != self.n_pre or len(post_data) != self.n_post:
            raise ValueError(
                f"dimension mismatch: got ({len(pre_residual)}, {len(post_data)}), "
                f"expected ({self.n_pre}, {self.n_post})"
            )
        w_r1 = self.pre_whitener.whiten(pre_residual)
        if self._np is not None and self._w_cond is not None:
            np = self._np
            mu_post = self._u_mat.T @ w_r1
            d_tilde = self._w_cond @ (np.asarray(post_data, dtype=np.float64) - mu_post)
            if post_columns:
                x_mat = np.column_stack([np.asarray(c, dtype=np.float64) for c in post_columns])
                x_tilde = self._w_cond @ x_mat
            else:
                x_tilde = np.zeros((self.n_post, 0), dtype=np.float64)
            return d_tilde, x_tilde

        assert self._l_cond_py is not None and self._u_cols_py is not None
        centered = [
            float(post_data[i]) - sum(self._u_cols_py[i][k] * w_r1[k] for k in range(self.n_pre))
            for i in range(self.n_post)
        ]
        d_tilde_py = _forward_solve_lower_stdlib(self._l_cond_py, centered)
        x_tilde_cols = [_forward_solve_lower_stdlib(self._l_cond_py, col) for col in post_columns]
        return d_tilde_py, x_tilde_cols

    def joint_log_likelihood(
        self,
        pre_residual: Sequence[float],
        post_residual: Sequence[float],
    ) -> float:
        """Exact joint Gaussian log-likelihood of `(pre_residual, post_residual)` across the gap."""
        w_r1 = self.pre_whitener.whiten(pre_residual)
        w_r2, _ = self.conditional_post_whiten(pre_residual, post_residual, ())
        if self._np is not None and self._w_cond is not None:
            quad = float(self._np.dot(w_r1, w_r1) + self._np.dot(w_r2, w_r2))
        else:
            quad = sum(x * x for x in w_r1) + sum(x * x for x in w_r2)
        n_tot = self.n_pre + self.n_post
        return -0.5 * (quad + self.joint_log_det + n_tot * math.log(2.0 * math.pi))


# ---------------------------------------------------------------------------
# 5. Independent Multi-Detector Ringdown Marginal, Zellner & Profile Likelihood
#    + Anti-Aliasing (`f <= 0.85 * f_Nyquist`)
#    + Exact Gauss-Hermite Calibration Amplitude/Phase Marginalization
# ---------------------------------------------------------------------------

_GH3_Z: tuple[float, ...] = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
_GH3_W: tuple[float, ...] = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
_GH5_Z: tuple[float, ...] = (
    -math.sqrt(5.0 + math.sqrt(10.0)),
    -math.sqrt(5.0 - math.sqrt(10.0)),
    0.0,
    math.sqrt(5.0 - math.sqrt(10.0)),
    math.sqrt(5.0 + math.sqrt(10.0)),
)
_GH5_W: tuple[float, ...] = (
    (7.0 - 2.0 * math.sqrt(10.0)) / 60.0,
    (7.0 + 2.0 * math.sqrt(10.0)) / 60.0,
    8.0 / 15.0,
    (7.0 + 2.0 * math.sqrt(10.0)) / 60.0,
    (7.0 - 2.0 * math.sqrt(10.0)) / 60.0,
)


@dataclass(frozen=True)
class DetectorRingdownData:
    """Post-cut strain, whitener, antenna response, and calibration uncertainty for one detector."""

    name: str
    strain_post: Sequence[float]
    fs_hz: float
    whitener: LevinsonDurbinWhitener
    f_plus: float = 1.0
    f_cross: float = 0.0
    dt_offset_s: float = 0.0
    cal_amp_sigma: float = 0.0
    cal_phase_sigma_rad: float = 0.0
    pre_residual: Sequence[float] | None = None
    gap_whitener: JointGapConditionalWhitener | None = None


def build_ringdown_basis_columns(
    n_samples: int,
    fs_hz: float,
    mass_msun: float,
    chi: float,
    *,
    modes: Sequence[tuple[int, int, int]] = ((2, 2, 0),),
    f_plus: float = 1.0,
    f_cross: float = 0.0,
    start_shift_s: float = 0.0,
    inclination_rad: float = 0.0,
    use_numpy: bool = True,
) -> list[Any]:
    """Build real damped-sinusoid quadrature basis columns `[c_0, s_0, c_1, s_1, ...]` for one detector."""
    cos_i = math.cos(inclination_rad)
    a_plus = f_plus * 0.5 * (1.0 + cos_i * cos_i)
    a_cross = f_cross * cos_i
    np = _get_numpy(use_numpy)
    cols: list[Any] = []

    if np is not None:
        t = np.arange(n_samples, dtype=np.float64) / fs_hz - start_shift_s
        active = t >= -1e-12
        t_pos = np.where(active, np.maximum(t, 0.0), 0.0)
        for mode in modes:
            f_hz, tau_s, _, _ = kerr_qnm_frequency_damping(mass_msun, chi, mode=mode)
            env = np.where(active, np.exp(-t_pos / tau_s), 0.0)
            phase = (2.0 * math.pi * f_hz) * t_pos
            cos_p = np.cos(phase)
            sin_p = np.sin(phase)
            cols.append(env * (a_plus * cos_p - a_cross * sin_p))
            cols.append(env * (a_plus * sin_p + a_cross * cos_p))
        return cols

    inv_fs = 1.0 / fs_hz
    t_list = [i * inv_fs - start_shift_s for i in range(n_samples)]
    for mode in modes:
        f_hz, tau_s, _, _ = kerr_qnm_frequency_damping(mass_msun, chi, mode=mode)
        w = 2.0 * math.pi * f_hz
        inv_tau = 1.0 / tau_s
        col_x = [0.0] * n_samples
        col_y = [0.0] * n_samples
        for i, ti in enumerate(t_list):
            if ti < -1e-12:
                continue
            tp = ti if ti > 0.0 else 0.0
            env = math.exp(-tp * inv_tau)
            c = math.cos(w * tp)
            s = math.sin(w * tp)
            col_x[i] = env * (a_plus * c - a_cross * s)
            col_y[i] = env * (a_plus * s + a_cross * c)
        cols.append(col_x)
        cols.append(col_y)
    return cols


def _rotate_scale_block_2x2(
    f_mat: Sequence[Sequence[float]],
    b_vec: Sequence[float],
    amp_scale: float,
    dphi: float,
) -> tuple[list[list[float]], list[float]]:
    """Apply exact calibration scaling `(1 + dA)` and phase rotation `dphi` to each `(X_k, Y_k)` pair."""
    p = len(b_vec)
    c = amp_scale * math.cos(dphi)
    s = amp_scale * math.sin(dphi)
    b_rot = [0.0] * p
    for k in range(0, p, 2):
        b0, b1 = b_vec[k], b_vec[k + 1]
        b_rot[k] = c * b0 - s * b1
        b_rot[k + 1] = s * b0 + c * b1

    tmp = [[0.0] * p for _ in range(p)]
    for i in range(p):
        row_i = f_mat[i]
        for k in range(0, p, 2):
            f0, f1 = row_i[k], row_i[k + 1]
            tmp[i][k] = f0 * c - f1 * s
            tmp[i][k + 1] = f0 * s + f1 * c

    out = [[0.0] * p for _ in range(p)]
    for k in range(0, p, 2):
        for j in range(p):
            t0, t1 = tmp[k][j], tmp[k + 1][j]
            out[k][j] = c * t0 - s * t1
            out[k + 1][j] = s * t0 + c * t1
    return out, b_rot


def _eval_linear_quad_loglik(
    f_tot: Sequence[Sequence[float]],
    b_tot: Sequence[float],
    *,
    prior_sigma: float | None = None,
    zellner_g: float = DEFAULT_ZELLNER_G,
    f_ref: Sequence[Sequence[float]] | None = None,
    mode: str = "zellner",
) -> tuple[float, list[float]]:
    """Evaluate exact scale-invariant Zellner, fixed-isotropic marginal, or profile log-likelihood ratio.

    In `mode == "zellner"` (default, scale-invariant per Plan Critic §3), the linear-amplitude prior
    is `theta ~ N(0, g_Z * F_ref^{-1})`. At nominal calibration (`F == F_ref`):
        `ln B_Zellner = 0.5 * (g_Z / (1 + g_Z)) * b^T F^{-1} b - 0.5 * P * ln(1 + g_Z)`
    whose Occam factor `-0.5 * P * ln(1 + g_Z)` is strictly independent of `(M_f, chi_f)`, `tau`,
    and PSD scale, yielding `E_noise[B_Zellner] == 1` with zero tilt toward small `M_f` / negative `g`.
    """
    p = len(b_tot)
    if mode == "zellner":
        if not math.isfinite(zellner_g) or zellner_g <= 0.0:
            raise ValueError(f"zellner_g must be positive, got {zellner_g}")
        ref = f_tot if f_ref is None else f_ref
        tr_ref = sum(ref[i][i] for i in range(p))
        ridge = max(tr_ref * 1e-12, 1e-30)
        inv_g = 1.0 / zellner_g
        if f_ref is None:
            f_reg = [[float(f_tot[i][j]) + (ridge if i == j else 0.0) for j in range(p)] for i in range(p)]
            theta_mle, _ = _chol_solve_and_logdet(f_reg, b_tot)
            quad = sum(b_tot[i] * theta_mle[i] for i in range(p))
            shrink = zellner_g / (1.0 + zellner_g)
            theta_post = [shrink * v for v in theta_mle]
            ll = 0.5 * shrink * quad - 0.5 * p * math.log(1.0 + zellner_g)
            return ll, theta_post
        # Calibration-shifted network: prior precision Lambda_0 = (1 / g_Z) * F_ref
        lam0 = [[inv_g * float(ref[i][j]) + (inv_g * ridge if i == j else 0.0) for j in range(p)] for i in range(p)]
        h_mat = [[float(f_tot[i][j]) + lam0[i][j] for j in range(p)] for i in range(p)]
        _, log_det_lam0 = _chol_solve_and_logdet(lam0, [0.0] * p)
        theta_post, log_det_h = _chol_solve_and_logdet(h_mat, b_tot)
        quad = sum(b_tot[i] * theta_post[i] for i in range(p))
        # ln B = 0.5 * b^T H^{-1} b - 0.5 * (ln det H - ln det Lambda_0)
        return 0.5 * quad - 0.5 * (log_det_h - log_det_lam0), theta_post

    if mode == "marginal":
        if prior_sigma is None or prior_sigma <= 0.0:
            raise ValueError(f"marginal likelihood requires positive prior_sigma, got {prior_sigma}")
        inv_s2 = 1.0 / (prior_sigma * prior_sigma)
        h_mat = [[float(f_tot[i][j]) + (inv_s2 if i == j else 0.0) for j in range(p)] for i in range(p)]
        theta_hat, log_det_h = _chol_solve_and_logdet(h_mat, b_tot)
        quad = sum(b_tot[i] * theta_hat[i] for i in range(p))
        log_det_factor = log_det_h + p * 2.0 * math.log(prior_sigma)
        return 0.5 * quad - 0.5 * log_det_factor, theta_hat

    if mode == "profile":
        tr = sum(f_tot[i][i] for i in range(p))
        ridge = max(tr * 1e-12, 1e-30)
        h_mat = [[float(f_tot[i][j]) + (ridge if i == j else 0.0) for j in range(p)] for i in range(p)]
        theta_hat, _ = _chol_solve_and_logdet(h_mat, b_tot)
        quad = sum(b_tot[i] * theta_hat[i] for i in range(p))
        return 0.5 * quad, theta_hat

    raise ValueError(f"unknown ringdown likelihood mode={mode!r}; expected 'zellner', 'marginal', or 'profile'")


def ringdown_log_likelihood_ratio(
    detectors: Sequence[DetectorRingdownData],
    mass_msun: float,
    chi: float,
    *,
    modes: Sequence[tuple[int, int, int]] = ((2, 2, 0),),
    prior_sigma: float = 1e-20,
    zellner_g: float = DEFAULT_ZELLNER_G,
    likelihood_mode: str = "zellner",
    inclination_rad: float = 0.0,
    cal_quadrature_order: int = 3,
    nyquist_fraction: float | None = DEFAULT_NYQUIST_FRACTION,
    use_numpy: bool = True,
) -> tuple[float, list[float]]:
    """Compute multi-detector ringdown log-likelihood ratio at `(M_f, chi_f)`.

    Supports 1-tone `(2,2,0)` or 2-tone `(2,2,0)+(2,2,1)`, Trap-1 excised-gap Schur-complement
    whitening (`det.gap_whitener`) or contiguous whitening, scale-invariant Zellner amplitude prior,
    anti-aliasing check (`f_mode <= nyquist_fraction * f_Nyquist`), and exact Gauss-Hermite
    calibration amplitude/phase nuisance marginalization.
    """
    if not detectors:
        raise ValueError("ringdown_log_likelihood_ratio requires at least one detector")
    if nyquist_fraction is not None:
        min_nyq = 0.5 * min(det.fs_hz for det in detectors)
        f_limit = nyquist_fraction * min_nyq
        for mode in modes:
            f_hz, _, _, _ = kerr_qnm_frequency_damping(mass_msun, chi, mode=mode)
            if f_hz > f_limit:
                raise ValueError(
                    f"ring_second_aliasing_violation: mode {mode} freq {f_hz:.2f} Hz > "
                    f"{nyquist_fraction:.2f} * f_Nyquist ({f_limit:.2f} Hz)"
                )

    p = 2 * len(modes)
    np = _get_numpy(use_numpy)

    per_det_fb: list[tuple[list[list[float]], list[float], float, float]] = []
    for det in detectors:
        cols = build_ringdown_basis_columns(
            len(det.strain_post),
            det.fs_hz,
            mass_msun,
            chi,
            modes=modes,
            f_plus=det.f_plus,
            f_cross=det.f_cross,
            start_shift_s=det.dt_offset_s,
            inclination_rad=inclination_rad,
            use_numpy=use_numpy,
        )
        used_numpy_mat = False
        if det.gap_whitener is not None:
            if det.pre_residual is None:
                raise ValueError(f"detector {det.name!r} supplied gap_whitener without pre_residual")
            d_w, x_w = det.gap_whitener.conditional_post_whiten(det.pre_residual, det.strain_post, cols)
            used_numpy_mat = np is not None and det.gap_whitener._w_cond is not None
        elif det.pre_residual is not None:
            d_w, x_w = det.whitener.conditional_post_whiten(det.pre_residual, det.strain_post, cols)
            used_numpy_mat = np is not None and det.whitener._w_matrix is not None
        else:
            d_w = det.whitener.whiten(det.strain_post)
            x_w = det.whitener.whiten_matrix(cols)
            used_numpy_mat = np is not None and det.whitener._w_matrix is not None

        if used_numpy_mat:
            f_i = (x_w.T @ x_w).tolist()
            b_i = (x_w.T @ d_w).tolist()
        else:
            f_i = [[0.0] * p for _ in range(p)]
            b_i = [0.0] * p
            n_w = len(d_w)
            for a in range(p):
                xa = x_w[a]
                b_i[a] = sum(xa[t] * d_w[t] for t in range(n_w))
                for b in range(a, p):
                    xb = x_w[b]
                    val = sum(xa[t] * xb[t] for t in range(n_w))
                    f_i[a][b] = val
                    f_i[b][a] = val
        per_det_fb.append((f_i, b_i, det.cal_amp_sigma, det.cal_phase_sigma_rad))

    # Nominal summed Fisher matrix (serves as F_ref for Zellner calibration marginalization)
    f_nom = [[0.0] * p for _ in range(p)]
    b_nom = [0.0] * p
    for f_i, b_i, _, _ in per_det_fb:
        for r in range(p):
            b_nom[r] += b_i[r]
            for c in range(p):
                f_nom[r][c] += f_i[r][c]

    cal_indices = [idx for idx, (_, _, sa, sp) in enumerate(per_det_fb) if sa > 0.0 or sp > 0.0]
    if not cal_indices:
        return _eval_linear_quad_loglik(
            f_nom,
            b_nom,
            prior_sigma=prior_sigma,
            zellner_g=zellner_g,
            mode=likelihood_mode,
        )

    z_nodes, w_nodes = (_GH3_Z, _GH3_W) if cal_quadrature_order <= 3 else (_GH5_Z, _GH5_W)
    det_nodes: list[list[tuple[float, float, float]]] = []
    for _, _, sa, sp in per_det_fb:
        if sa <= 0.0 and sp <= 0.0:
            det_nodes.append([(1.0, 0.0, 0.0)])
        elif sa > 0.0 and sp <= 0.0:
            det_nodes.append([(max(0.05, 1.0 + sa * z), 0.0, math.log(w)) for z, w in zip(z_nodes, w_nodes)])
        elif sp > 0.0 and sa <= 0.0:
            det_nodes.append([(1.0, sp * z, math.log(w)) for z, w in zip(z_nodes, w_nodes)])
        else:
            pairs: list[tuple[float, float, float]] = []
            for za, wa in zip(z_nodes, w_nodes):
                for zp, wp in zip(z_nodes, w_nodes):
                    pairs.append((max(0.05, 1.0 + sa * za), sp * zp, math.log(wa * wp)))
            det_nodes.append(pairs)

    rot_cache: list[list[tuple[list[list[float]], list[float], float]]] = []
    for (f_i, b_i, _, _), nodes in zip(per_det_fb, det_nodes):
        entries: list[tuple[list[list[float]], list[float], float]] = []
        for amp_s, dphi, log_w in nodes:
            if amp_s == 1.0 and dphi == 0.0:
                entries.append((f_i, b_i, log_w))
            else:
                fr, br = _rotate_scale_block_2x2(f_i, b_i, amp_s, dphi)
                entries.append((fr, br, log_w))
        rot_cache.append(entries)

    log_terms: list[float] = []
    best_ll = -math.inf
    best_theta = [0.0] * p

    def recurse(det_idx: int, f_acc: list[list[float]], b_acc: list[float], log_w_acc: float) -> None:
        nonlocal best_ll, best_theta
        if det_idx == len(rot_cache):
            ll, theta = _eval_linear_quad_loglik(
                f_acc,
                b_acc,
                prior_sigma=prior_sigma,
                zellner_g=zellner_g,
                f_ref=f_nom if likelihood_mode == "zellner" else None,
                mode=likelihood_mode,
            )
            log_terms.append(log_w_acc + ll)
            if ll > best_ll:
                best_ll = ll
                best_theta = theta
            return
        for fr, br, lw in rot_cache[det_idx]:
            f_next = [[f_acc[r][c] + fr[r][c] for c in range(p)] for r in range(p)]
            b_next = [b_acc[r] + br[r] for r in range(p)]
            recurse(det_idx + 1, f_next, b_next, log_w_acc + lw)

    recurse(0, [[0.0] * p for _ in range(p)], [0.0] * p, 0.0)
    return _logsumexp(log_terms), best_theta


def _truncnorm_log_prior(chi: float, mu: float = 0.68, sigma: float = 0.15) -> float:
    z = (chi - mu) / sigma
    return -0.5 * z * z


def weighted_quantiles(
    values: Sequence[float],
    weights: Sequence[float],
    probs: Sequence[float] = (0.05, 0.50, 0.95),
) -> list[float]:
    """Compute exact linear-interpolated weighted quantiles on arbitrary weighted samples."""
    if len(values) != len(weights) or len(values) == 0:
        raise ValueError("values and weights must be non-empty and equal length")
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights) if w > 0.0)
    if not pairs:
        raise ValueError("no positive weights in weighted_quantiles")
    total_w = sum(w for _, w in pairs)
    cdf: list[float] = []
    xs: list[float] = []
    acc = 0.0
    for v, w in pairs:
        acc += w / total_w
        xs.append(v)
        cdf.append(acc)
    out: list[float] = []
    for p in probs:
        if p <= cdf[0]:
            out.append(xs[0])
        elif p >= cdf[-1]:
            out.append(xs[-1])
        else:
            lo, hi = 0, len(cdf) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if cdf[mid] < p:
                    lo = mid
                else:
                    hi = mid
            frac = (p - cdf[lo]) / max(cdf[hi] - cdf[lo], 1e-300)
            out.append(xs[lo] + frac * (xs[hi] - xs[lo]))
    return out


@dataclass(frozen=True)
class RingdownGridPosterior:
    """2D `(M_f, chi_f)` ringdown posterior with anti-aliasing mask under primary & secondary spin priors."""

    mass_grid_msun: tuple[float, ...]
    chi_grid: tuple[float, ...]
    log_likelihood_grid: tuple[tuple[float, ...], ...]  # -inf on masked aliased cells
    valid_mask: tuple[tuple[bool, ...], ...]
    area_grid: tuple[tuple[float, ...], ...]
    weights_uniform_chi: tuple[tuple[float, ...], ...]
    weights_truncnorm_chi: tuple[tuple[float, ...], ...]
    summary_uniform_chi: dict[str, float]
    summary_truncnorm_chi: dict[str, float]
    map_mass_msun: float
    map_chi: float
    map_log_likelihood: float
    modes: tuple[tuple[int, int, int], ...]
    likelihood_mode: str
    null_baseline_ll: float
    nyquist_limit_hz: float
    n_aliased_masked: int
    max_unmasked_freq_hz: float


def infer_ringdown_grid(
    detectors: Sequence[DetectorRingdownData],
    mass_grid_msun: Sequence[float],
    chi_grid: Sequence[float],
    *,
    modes: Sequence[tuple[int, int, int]] = ((2, 2, 0),),
    prior_sigma: float = 1e-20,
    zellner_g: float = DEFAULT_ZELLNER_G,
    likelihood_mode: str = "zellner",
    inclination_rad: float = 0.0,
    cal_quadrature_order: int = 3,
    nyquist_fraction: float = DEFAULT_NYQUIST_FRACTION,
    aliasing_policy: str = "mask",
    use_numpy: bool = True,
) -> RingdownGridPosterior:
    """Evaluate 2D `(M_f, chi_f)` ringdown grid with anti-aliasing `f_mode <= 0.85 * f_Nyquist`."""
    if not detectors:
        raise ValueError("infer_ringdown_grid requires at least one detector")
    if aliasing_policy not in ("mask", "raise"):
        raise ValueError(f"unknown aliasing_policy={aliasing_policy!r}; expected 'mask' or 'raise'")
    masses = tuple(float(m) for m in mass_grid_msun)
    chis = tuple(float(c) for c in chi_grid)
    if len(masses) < 2 or len(chis) < 2:
        raise ValueError("mass_grid_msun and chi_grid must each have >= 2 points")

    min_nyq = 0.5 * min(det.fs_hz for det in detectors)
    f_limit = nyquist_fraction * min_nyq

    ll_rows: list[tuple[float, ...]] = []
    mask_rows: list[tuple[bool, ...]] = []
    area_rows: list[tuple[float, ...]] = []
    best_ll = -math.inf
    best_m = masses[0]
    best_c = chis[0]
    n_masked = 0
    max_unmasked_f = 0.0

    for m_val in masses:
        row_ll: list[float] = []
        row_mask: list[bool] = []
        row_a: list[float] = []
        for c_val in chis:
            f_max_node = max(kerr_qnm_frequency_damping(m_val, c_val, mode=md)[0] for md in modes)
            row_a.append(kerr_horizon_area(m_val, c_val))
            if f_max_node > f_limit:
                if aliasing_policy == "raise":
                    raise ValueError(
                        f"ring_second_aliasing_violation: (M={m_val:.3f}, chi={c_val:.3f}) has "
                        f"f={f_max_node:.2f} Hz > {nyquist_fraction:.2f} * f_Nyquist ({f_limit:.2f} Hz)"
                    )
                n_masked += 1
                row_mask.append(False)
                row_ll.append(-math.inf)
                continue
            max_unmasked_f = max(max_unmasked_f, f_max_node)
            ll, _ = ringdown_log_likelihood_ratio(
                detectors,
                m_val,
                c_val,
                modes=modes,
                prior_sigma=prior_sigma,
                zellner_g=zellner_g,
                likelihood_mode=likelihood_mode,
                inclination_rad=inclination_rad,
                cal_quadrature_order=cal_quadrature_order,
                nyquist_fraction=None,
                use_numpy=use_numpy,
            )
            row_mask.append(True)
            row_ll.append(ll)
            if ll > best_ll:
                best_ll = ll
                best_m = m_val
                best_c = c_val
        ll_rows.append(tuple(row_ll))
        mask_rows.append(tuple(row_mask))
        area_rows.append(tuple(row_a))

    if n_masked == len(masses) * len(chis):
        raise ValueError(
            f"ring_second_all_grid_aliased: every (M_f, chi_f) cell exceeds {f_limit:.2f} Hz; use higher fs_hz"
        )

    def cell_widths(grid: Sequence[float]) -> list[float]:
        n = len(grid)
        w = [0.0] * n
        w[0] = 0.5 * (grid[1] - grid[0])
        w[-1] = 0.5 * (grid[-1] - grid[-2])
        for i in range(1, n - 1):
            w[i] = 0.5 * (grid[i + 1] - grid[i - 1])
        return w

    dm = cell_widths(masses)
    dc = cell_widths(chis)

    def normalize_with_prior(
        log_chi_prior_fn: Callable[[float], float],
    ) -> tuple[tuple[tuple[float, ...], ...], dict[str, float]]:
        log_w_flat: list[float] = []
        for im in range(len(masses)):
            for ic, c_val in enumerate(chis):
                if not mask_rows[im][ic]:
                    log_w_flat.append(-math.inf)
                else:
                    log_w_flat.append(
                        ll_rows[im][ic]
                        + log_chi_prior_fn(c_val)
                        + math.log(max(dm[im] * dc[ic], 1e-300))
                    )
        lse = _logsumexp(log_w_flat)
        w_rows: list[tuple[float, ...]] = []
        flat_m: list[float] = []
        flat_c: list[float] = []
        flat_a: list[float] = []
        flat_w: list[float] = []
        idx = 0
        for im, m_val in enumerate(masses):
            r: list[float] = []
            for ic, c_val in enumerate(chis):
                lw = log_w_flat[idx]
                idx += 1
                wv = math.exp(lw - lse) if math.isfinite(lw) else 0.0
                r.append(wv)
                if wv > 0.0:
                    flat_m.append(m_val)
                    flat_c.append(c_val)
                    flat_a.append(area_rows[im][ic])
                    flat_w.append(wv)
            w_rows.append(tuple(r))
        m05, m50, m95 = weighted_quantiles(flat_m, flat_w)
        c05, c50, c95 = weighted_quantiles(flat_c, flat_w)
        a05, a50, a95 = weighted_quantiles(flat_a, flat_w)
        summary = {
            "mass_q05": m05, "mass_median": m50, "mass_q95": m95,
            "chi_q05": c05, "chi_median": c50, "chi_q95": c95,
            "area_q05": a05, "area_median": a50, "area_q95": a95,
        }
        return tuple(w_rows), summary

    w_unif, sum_unif = normalize_with_prior(lambda _c: 0.0)
    w_tn, sum_tn = normalize_with_prior(lambda c: _truncnorm_log_prior(c, 0.68, 0.15))

    if likelihood_mode == "zellner":
        null_baseline_ll = -0.5 * (2 * len(modes)) * math.log(1.0 + zellner_g)
    else:
        null_baseline_ll = 0.0

    return RingdownGridPosterior(
        mass_grid_msun=masses,
        chi_grid=chis,
        log_likelihood_grid=tuple(ll_rows),
        valid_mask=tuple(mask_rows),
        area_grid=tuple(area_rows),
        weights_uniform_chi=w_unif,
        weights_truncnorm_chi=w_tn,
        summary_uniform_chi=sum_unif,
        summary_truncnorm_chi=sum_tn,
        map_mass_msun=best_m,
        map_chi=best_c,
        map_log_likelihood=best_ll,
        modes=tuple(modes),
        likelihood_mode=likelihood_mode,
        null_baseline_ll=null_baseline_ll,
        nyquist_limit_hz=f_limit,
        n_aliased_masked=n_masked,
        max_unmasked_freq_hz=max_unmasked_f,
    )


# ---------------------------------------------------------------------------
# 6. Independent Strictly Pre-Cut Truncated Inspiral Waveform & Inference
#    Analytical 2PN TaylorT3 (arXiv:0907.0700 Eq. 3.8) + 1.5PN Spin-Orbit
#    (arXiv:gr-qc/9506022 Eq. 4.13) + Lazy `jaxNRSur` / `gwsurrogate` Hooks
# ---------------------------------------------------------------------------


def assert_strict_pre_cut_truncation(
    times_s: Sequence[float],
    t_cut_s: float,
    *,
    tol_s: float = 1e-12,
) -> None:
    """Fail-closed guard ensuring zero post-cut samples enter pre-merger inference."""
    if len(times_s) == 0:
        raise ValueError("ring_second_empty_pre_cut_window")
    max_t = max(float(t) for t in times_s)
    if max_t > t_cut_s + tol_s:
        raise ValueError(
            f"ring_second_post_cut_leakage: max sample time {max_t:.9f} > t_cut {t_cut_s:.9f}"
        )


def analytical_inspiral_hp_hc(
    times_s: Sequence[float],
    *,
    t_coalescence_s: float,
    t_cut_s: float,
    m1_msun: float,
    m2_msun: float,
    chi1z: float = 0.0,
    chi2z: float = 0.0,
    amp_scale: float = 1e-21,
    phi_c: float = 0.0,
    inclination_rad: float = 0.0,
    use_numpy: bool = True,
) -> tuple[Any, Any]:
    """Generate strictly pre-cut `(h_+, h_x)` using 2PN TaylorT3 + 1.5PN Kidder spin-orbit phasing."""
    assert_strict_pre_cut_truncation(times_s, t_cut_s)
    if m1_msun <= 0.0 or m2_msun <= 0.0:
        raise ValueError(f"component masses must be positive: ({m1_msun}, {m2_msun})")
    mtot = m1_msun + m2_msun
    eta = (m1_msun * m2_msun) / (mtot * mtot)
    m_sec = mtot * T_SUN_S
    m1_h = m1_msun / mtot
    m2_h = m2_msun / mtot

    beta_so = (
        (113.0 * m1_h * m1_h + 75.0 * eta) * chi1z + (113.0 * m2_h * m2_h + 75.0 * eta) * chi2z
    ) / 12.0
    c2_phi = 3715.0 / 8064.0 + (55.0 / 96.0) * eta
    c3_phi = -0.75 * (math.pi - 0.25 * beta_so)
    c4_phi = 9275495.0 / 14450688.0 + (284875.0 / 258048.0) * eta + (1855.0 / 2048.0) * (eta * eta)

    c2_f = 743.0 / 2688.0 + (11.0 / 32.0) * eta
    c3_f = -0.3 * (math.pi - 0.25 * beta_so)
    c4_f = 1855099.0 / 14450688.0 + (56975.0 / 258048.0) * eta + (371.0 / 2048.0) * (eta * eta)

    cos_i = math.cos(inclination_rad)
    amp_plus_factor = amp_scale * (4.0 * eta) * (mtot / 60.0) * 0.5 * (1.0 + cos_i * cos_i)
    amp_cross_factor = amp_scale * (4.0 * eta) * (mtot / 60.0) * cos_i
    dt_floor = 0.5 * m_sec

    np = _get_numpy(use_numpy)
    if np is not None:
        t_arr = np.asarray(times_s, dtype=np.float64)
        dt = np.maximum(t_coalescence_s - t_arr, dt_floor)
        tau_pn = (eta / (5.0 * m_sec)) * dt
        theta = np.power(tau_pn, -0.125)
        th2 = theta * theta
        th3 = th2 * theta
        th4 = th2 * th2
        phi_orb = phi_c - (1.0 / (eta * theta * th4)) * (1.0 + c2_phi * th2 + c3_phi * th3 + c4_phi * th4)
        phi_gw = 2.0 * phi_orb
        f_gw = (th3 / (8.0 * math.pi * m_sec)) * np.maximum(0.05, 1.0 + c2_f * th2 + c3_f * th3 + c4_f * th4)
        v_sq = np.power(math.pi * m_sec * f_gw, 2.0 / 3.0)
        amp = np.minimum(v_sq * 6.0, 1.5)
        hp = (amp_plus_factor * amp) * np.cos(phi_gw)
        hc = (amp_cross_factor * amp) * np.sin(phi_gw)
        return hp, hc

    n = len(times_s)
    hp_py = [0.0] * n
    hc_py = [0.0] * n
    for i, t_val in enumerate(times_s):
        dt = max(t_coalescence_s - float(t_val), dt_floor)
        tau_pn = (eta / (5.0 * m_sec)) * dt
        theta = tau_pn ** (-0.125)
        th2 = theta * theta
        th3 = th2 * theta
        th4 = th2 * th2
        phi_orb = phi_c - (1.0 / (eta * theta * th4)) * (1.0 + c2_phi * th2 + c3_phi * th3 + c4_phi * th4)
        phi_gw = 2.0 * phi_orb
        f_gw = (th3 / (8.0 * math.pi * m_sec)) * max(0.05, 1.0 + c2_f * th2 + c3_f * th3 + c4_f * th4)
        v_sq = (math.pi * m_sec * f_gw) ** (2.0 / 3.0)
        amp = min(v_sq * 6.0, 1.5)
        hp_py[i] = amp_plus_factor * amp * math.cos(phi_gw)
        hc_py[i] = amp_cross_factor * amp * math.sin(phi_gw)
    return hp_py, hc_py


def generate_pre_cut_inspiral_waveform(
    times_s: Sequence[float],
    *,
    t_coalescence_s: float,
    t_cut_s: float,
    m1_msun: float,
    m2_msun: float,
    chi1z: float = 0.0,
    chi2z: float = 0.0,
    amp_scale: float = 1e-21,
    phi_c: float = 0.0,
    inclination_rad: float = 0.0,
    backend: str = "analytical",
    use_numpy: bool = True,
) -> tuple[Any, Any]:
    """Dispatch strictly pre-cut inspiral waveform generation (`analytical`, `jaxNRSur`, `gwsurrogate`)."""
    assert_strict_pre_cut_truncation(times_s, t_cut_s)
    if backend == "analytical":
        return analytical_inspiral_hp_hc(
            times_s,
            t_coalescence_s=t_coalescence_s,
            t_cut_s=t_cut_s,
            m1_msun=m1_msun,
            m2_msun=m2_msun,
            chi1z=chi1z,
            chi2z=chi2z,
            amp_scale=amp_scale,
            phi_c=phi_c,
            inclination_rad=inclination_rad,
            use_numpy=use_numpy,
        )
    if backend == "jaxNRSur":
        jax_nrsur = _lazy_import("jaxNRSur")
        if jax_nrsur is None:
            raise RuntimeError("ring_second_missing_jaxNRSur: install optional `jaxNRSur` extra")
        np = _get_numpy(True)
        model = jax_nrsur.NRSur7dq4Model()
        q = max(m1_msun, m2_msun) / min(m1_msun, m2_msun)
        if q > 6.0:
            raise ValueError(f"mass ratio q={q:.2f} exceeds NRSur7dq4 domain [1, 6]")
        mtot_s = (m1_msun + m2_msun) * T_SUN_S
        t_geom = (np.asarray(times_s, dtype=np.float64) - t_coalescence_s) / mtot_s
        if float(np.min(t_geom)) < -4300.0:
            raise ValueError("times_s starts before NRSur7dq4 native domain (-4300 M); zero fill-in enforced")
        params = [q, 0.0, 0.0, chi1z, 0.0, 0.0, chi2z]
        _, hp, hc = model(t_geom, params, inclination_rad, phi_c)
        return np.asarray(hp, dtype=np.float64) * amp_scale, np.asarray(hc, dtype=np.float64) * amp_scale
    if backend == "gwsurrogate":
        gws = _lazy_import("gwsurrogate")
        if gws is None:
            raise RuntimeError("ring_second_missing_gwsurrogate: install optional `gwsurrogate` extra")
        np = _get_numpy(True)
        sur = gws.LoadSurrogate("NRSur7dq4")
        q = max(m1_msun, m2_msun) / min(m1_msun, m2_msun)
        if q > 6.0:
            raise ValueError(f"mass ratio q={q:.2f} exceeds NRSur7dq4 domain [1, 6]")
        mtot = m1_msun + m2_msun
        t_rel = np.asarray(times_s, dtype=np.float64) - t_coalescence_s
        _, h_complex, _ = sur(
            q, [0.0, 0.0, chi1z], [0.0, 0.0, chi2z],
            times=t_rel, M=mtot, dist_mpc=400.0, inclination=inclination_rad, phi_ref=phi_c, units="mks",
        )
        return np.real(h_complex), -np.imag(h_complex)
    raise ValueError(f"unknown inspiral backend={backend!r}")


@dataclass(frozen=True)
class DetectorInspiralData:
    """Strictly pre-cut detector strain, timestamps, whitener, and antenna factors."""

    name: str
    times_pre_s: Sequence[float]
    strain_pre: Sequence[float]
    whitener: LevinsonDurbinWhitener
    f_plus: float = 1.0
    f_cross: float = 0.0
    dt_offset_s: float = 0.0


@dataclass(frozen=True)
class PreMergerPosteriorSample:
    """One posterior sample from strictly pre-cut inspiral inference."""

    m1_msun: float
    m2_msun: float
    chi1z: float
    chi2z: float
    area_before: float
    mf_pred_msun: float
    chif_pred: float
    area_pred: float
    weight: float
    log_likelihood: float


def pre_merger_log_likelihood_profiled(
    detectors: Sequence[DetectorInspiralData],
    *,
    t_coalescence_s: float,
    t_cut_s: float,
    m1_msun: float,
    m2_msun: float,
    chi1z: float = 0.0,
    chi2z: float = 0.0,
    inclination_rad: float = 0.0,
    prior_sigma: float = 1e-20,
    zellner_g: float = DEFAULT_ZELLNER_G,
    likelihood_mode: str = "zellner",
    backend: str = "analytical",
    use_numpy: bool = True,
) -> float:
    """Evaluate strictly pre-cut multi-detector inspiral log-likelihood over `(A, phi_c)`."""
    if not detectors:
        raise ValueError("pre_merger_log_likelihood_profiled requires at least one detector")
    np = _get_numpy(use_numpy)
    f_tot = [[0.0, 0.0], [0.0, 0.0]]
    b_tot = [0.0, 0.0]

    for det in detectors:
        assert_strict_pre_cut_truncation(det.times_pre_s, t_cut_s + det.dt_offset_s)
        t_shifted = [float(t) - det.dt_offset_s for t in det.times_pre_s]
        hp0, hc0 = generate_pre_cut_inspiral_waveform(
            t_shifted,
            t_coalescence_s=t_coalescence_s,
            t_cut_s=t_cut_s,
            m1_msun=m1_msun,
            m2_msun=m2_msun,
            chi1z=chi1z,
            chi2z=chi2z,
            amp_scale=1.0,
            phi_c=0.0,
            inclination_rad=inclination_rad,
            backend=backend,
            use_numpy=use_numpy,
        )
        hp90, hc90 = generate_pre_cut_inspiral_waveform(
            t_shifted,
            t_coalescence_s=t_coalescence_s,
            t_cut_s=t_cut_s,
            m1_msun=m1_msun,
            m2_msun=m2_msun,
            chi1z=chi1z,
            chi2z=chi2z,
            amp_scale=1.0,
            phi_c=0.25 * math.pi,
            inclination_rad=inclination_rad,
            backend=backend,
            use_numpy=use_numpy,
        )
        if np is not None and det.whitener._w_matrix is not None:
            col0 = det.f_plus * hp0 + det.f_cross * hc0
            col1 = det.f_plus * hp90 + det.f_cross * hc90
            d_w = det.whitener.whiten(det.strain_pre)
            x_w = det.whitener.whiten_matrix([col0, col1])
            fi = x_w.T @ x_w
            bi = x_w.T @ d_w
            for r in range(2):
                b_tot[r] += float(bi[r])
                for c in range(2):
                    f_tot[r][c] += float(fi[r, c])
        else:
            n = len(det.strain_pre)
            col0 = [det.f_plus * float(hp0[i]) + det.f_cross * float(hc0[i]) for i in range(n)]
            col1 = [det.f_plus * float(hp90[i]) + det.f_cross * float(hc90[i]) for i in range(n)]
            d_w = det.whitener.whiten(det.strain_pre)
            x0 = det.whitener.whiten(col0)
            x1 = det.whitener.whiten(col1)
            b_tot[0] += sum(x0[i] * d_w[i] for i in range(n))
            b_tot[1] += sum(x1[i] * d_w[i] for i in range(n))
            f_tot[0][0] += sum(x0[i] * x0[i] for i in range(n))
            f_tot[0][1] += sum(x0[i] * x1[i] for i in range(n))
            f_tot[1][0] = f_tot[0][1]
            f_tot[1][1] += sum(x1[i] * x1[i] for i in range(n))

    ll, _ = _eval_linear_quad_loglik(
        f_tot, b_tot, prior_sigma=prior_sigma, zellner_g=zellner_g, mode=likelihood_mode
    )
    return ll


def infer_pre_merger_grid(
    detectors: Sequence[DetectorInspiralData],
    *,
    t_coalescence_s: float,
    t_cut_s: float,
    m1_grid_msun: Sequence[float],
    m2_grid_msun: Sequence[float],
    chi_eff_grid: Sequence[float] = (0.0,),
    inclination_rad: float = 0.0,
    prior_sigma: float = 1e-20,
    zellner_g: float = DEFAULT_ZELLNER_G,
    likelihood_mode: str = "zellner",
    backend: str = "analytical",
    use_numpy: bool = True,
) -> list[PreMergerPosteriorSample]:
    """Infer pre-merger progenitor posterior samples `(A_before, A_pred)` via UIB2016 remnant fit."""
    candidates: list[tuple[float, float, float, float, float]] = []
    for m1 in m1_grid_msun:
        for m2 in m2_grid_msun:
            if m1 < m2 or m2 <= 0.0 or (m1 / m2) > 6.0:
                continue
            for ce in chi_eff_grid:
                ll = pre_merger_log_likelihood_profiled(
                    detectors,
                    t_coalescence_s=t_coalescence_s,
                    t_cut_s=t_cut_s,
                    m1_msun=float(m1),
                    m2_msun=float(m2),
                    chi1z=float(ce),
                    chi2z=float(ce),
                    inclination_rad=inclination_rad,
                    prior_sigma=prior_sigma,
                    zellner_g=zellner_g,
                    likelihood_mode=likelihood_mode,
                    backend=backend,
                    use_numpy=use_numpy,
                )
                candidates.append((float(m1), float(m2), float(ce), float(ce), ll))
    if not candidates:
        raise ValueError("no valid (m1 >= m2, q <= 6) grid points in infer_pre_merger_grid")

    lse = _logsumexp([c[4] for c in candidates])
    samples: list[PreMergerPosteriorSample] = []
    for m1, m2, c1, c2, ll in candidates:
        w = math.exp(ll - lse)
        a_before = kerr_horizon_area(m1, c1) + kerr_horizon_area(m2, c2)
        mf, chif, _ = predict_remnant_uib2016(m1, m2, c1, c2)
        a_pred = kerr_horizon_area(mf, chif)
        samples.append(
            PreMergerPosteriorSample(
                m1_msun=m1,
                m2_msun=m2,
                chi1z=c1,
                chi2z=c2,
                area_before=a_before,
                mf_pred_msun=mf,
                chif_pred=chif,
                area_pred=a_pred,
                weight=w,
                log_likelihood=ll,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# 7. Exact Per-Event Likelihood `L_i(g)`, Single-Hyperprior Multi-Event
#    Combination `p(g | {d_i}) proportional to p_pop(g) * prod_i L_i(g)`,
#    and `R5` Agreement Comparator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrowthPosteriorResult:
    """Computed per-event likelihood `L_i(g)` and posterior summary for `g`."""

    g_grid: tuple[float, ...]
    log_likelihood_primary: tuple[float, ...]
    log_likelihood_secondary: tuple[float, ...]
    density_primary: tuple[float, ...]
    density_secondary: tuple[float, ...]
    primary_summary: dict[str, float]
    secondary_summary: dict[str, float]
    epistemic_grade: str = "E3.5"
    kernel_authority: int = 0
    status_note: str = "computed_not_proved"


def _summarize_1d_density(grid: Sequence[float], density: Sequence[float]) -> dict[str, float]:
    dg = grid[1] - grid[0]
    weights = [max(0.0, float(d)) * dg for d in density]
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("zero total probability mass in _summarize_1d_density")
    norm_w = [w / total for w in weights]
    q05, q50, q95 = weighted_quantiles(grid, norm_w, (0.05, 0.50, 0.95))
    mean_v = sum(g * w for g, w in zip(grid, norm_w))
    var_v = sum(w * (g - mean_v) ** 2 for g, w in zip(grid, norm_w))
    p_gt_0 = sum(w for g, w in zip(grid, norm_w) if g > 0.0)
    p_gt_1 = sum(w for g, w in zip(grid, norm_w) if g > 1.0)
    return {
        "q05": q05,
        "median": q50,
        "q95": q95,
        "ci90_width": q95 - q05,
        "mean": mean_v,
        "std": math.sqrt(max(var_v, 0.0)),
        "prob_area_grew": p_gt_0,
        "prob_exceeds_gr": p_gt_1,
    }


def _interp_ll_along_mass_at_chi(
    m_query: float,
    masses: Sequence[float],
    ll_col: Sequence[float],
    mask_col: Sequence[bool],
    *,
    null_baseline_ll: float = 0.0,
) -> float | None:
    """Linearly interpolate `ln L_post(M_f, chi_j)` along `masses` at fixed spin `chi_j`.

    Returns `None` if `m_query` falls in an aliased region (`mask_col` False), or
    `null_baseline_ll` (exact zero-SNR baseline) if `m_query` lies outside the evaluated mass box.
    """
    if m_query < masses[0] or m_query > masses[-1]:
        return null_baseline_ll
    lo, hi = 0, len(masses) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if masses[mid] <= m_query:
            lo = mid
        else:
            hi = mid
    if not (mask_col[lo] and mask_col[hi]):
        return None
    frac = (m_query - masses[lo]) / max(masses[hi] - masses[lo], 1e-300)
    return (1.0 - frac) * ll_col[lo] + frac * ll_col[hi]


def estimate_g_posterior(
    pre_samples: Sequence[PreMergerPosteriorSample],
    ringdown_post: RingdownGridPosterior,
    *,
    g_min: float = -2.0,
    g_max: float = 3.5,
    n_g: int = 221,
) -> GrowthPosteriorResult:
    """Compute exact per-event marginal likelihood `L_i(g)` and flat-prior posterior for `g`.

    Uses exact analytic inversion `M_f(A_after, chi_f) = sqrt(A_after / (8 pi (1 + sqrt(1 - chi_f^2))))`:
        `L_i(g) = sum_s w_s * int pi(chi_f) * L_post(M_f(A_before^(s) + g * dA^(s), chi_f), chi_f) dchi_f`
    Notice:
      - When `L_post == const` (zero SNR / pure noise), `L_i(g) == const` EXACTLY for every `g`
        (zero `A^{-1/2}` mass-grid Jacobian distortion and zero prior pile-up when combining events).
      - Evaluated under both pre-registered spin priors:
        - Primary: `chi_f ~ Uniform[0.0, 0.99]`
        - Secondary: `chi_f ~ TruncatedNormal(0.68, 0.15, [0.0, 0.99])`
    """
    if not pre_samples:
        raise ValueError("pre_samples must be non-empty")
    if n_g < 11 or g_max <= g_min:
        raise ValueError(f"invalid g grid: [{g_min}, {g_max}] with n_g={n_g}")

    valid_pre = [s for s in pre_samples if s.weight > 1e-12 and (s.area_pred - s.area_before) > 0.0]
    if not valid_pre:
        raise ValueError("no valid pre-merger samples with positive predicted area growth")
    tot_pre_w = sum(s.weight for s in valid_pre)
    log_pre_w = [math.log(s.weight / tot_pre_w) for s in valid_pre]

    g_grid = tuple(g_min + (g_max - g_min) * i / (n_g - 1) for i in range(n_g))
    dg = g_grid[1] - g_grid[0]
    masses = ringdown_post.mass_grid_msun
    chis = ringdown_post.chi_grid
    n_chi = len(chis)

    # Pre-transpose columns by spin index for fast mass interpolation
    ll_cols = [[ringdown_post.log_likelihood_grid[im][ic] for im in range(len(masses))] for ic in range(n_chi)]
    mask_cols = [[ringdown_post.valid_mask[im][ic] for im in range(len(masses))] for ic in range(n_chi)]

    # Trapezoidal spin integration weights
    dc = [0.0] * n_chi
    dc[0] = 0.5 * (chis[1] - chis[0])
    dc[-1] = 0.5 * (chis[-1] - chis[-2])
    for ic in range(1, n_chi - 1):
        dc[ic] = 0.5 * (chis[ic + 1] - chis[ic - 1])

    def build_spin_log_weights(log_prior_fn: Callable[[float], float]) -> list[float]:
        raw = [log_prior_fn(chis[ic]) + math.log(max(dc[ic], 1e-300)) for ic in range(n_chi)]
        lse = _logsumexp(raw)
        return [v - lse for v in raw]

    log_w_unif = build_spin_log_weights(lambda _c: 0.0)
    log_w_tn = build_spin_log_weights(lambda c: _truncnorm_log_prior(c, 0.68, 0.15))

    def eval_log_lik_over_g(spin_log_w: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...], dict[str, float]]:
        log_lik_g: list[float] = []
        for g_val in g_grid:
            pre_terms: list[float] = []
            for s, lpw in zip(valid_pre, log_pre_w):
                da = s.area_pred - s.area_before
                a_after = s.area_before + g_val * da
                if a_after <= 0.0:
                    continue
                chi_terms: list[float] = []
                chi_norm_terms: list[float] = []
                for ic, c_val in enumerate(chis):
                    m_q = kerr_mass_from_area(a_after, c_val)
                    ll_q = _interp_ll_along_mass_at_chi(
                        m_q,
                        masses,
                        ll_cols[ic],
                        mask_cols[ic],
                        null_baseline_ll=ringdown_post.null_baseline_ll,
                    )
                    if ll_q is None:
                        continue
                    chi_terms.append(spin_log_w[ic] + ll_q)
                    chi_norm_terms.append(spin_log_w[ic])
                if chi_terms:
                    # Normalize over unmasked spin prior mass so aliasing mask does not create prior bias
                    log_l_area = _logsumexp(chi_terms) - _logsumexp(chi_norm_terms)
                    pre_terms.append(lpw + log_l_area)
            log_lik_g.append(_logsumexp(pre_terms) if pre_terms else -math.inf)

        lse_g = _logsumexp(log_lik_g)
        dens = tuple(math.exp(v - lse_g) / dg if math.isfinite(v) else 0.0 for v in log_lik_g)
        return tuple(log_lik_g), dens, _summarize_1d_density(g_grid, dens)

    ll_prim, dens_prim, sum_prim = eval_log_lik_over_g(log_w_unif)
    ll_sec, dens_sec, sum_sec = eval_log_lik_over_g(log_w_tn)
    return GrowthPosteriorResult(
        g_grid=g_grid,
        log_likelihood_primary=ll_prim,
        log_likelihood_secondary=ll_sec,
        density_primary=dens_prim,
        density_secondary=dens_sec,
        primary_summary=sum_prim,
        secondary_summary=sum_sec,
    )


def combine_event_g_posteriors(
    event_results: Mapping[str, GrowthPosteriorResult],
    *,
    use_secondary_prior: bool = False,
    log_hyperprior_fn: Callable[[float], float] | None = None,
) -> dict[str, Any]:
    """Combine per-event likelihoods `L_i(g)` with ONE population hyperprior `p(g | {d_i}) proportional to p_pop(g) * prod_i L_i(g)`.

    Strictly NEVER multiplies per-event priors `p_i(g)` across events (Plan Critic §2).
    Always reports together:
      - `all_included`
      - `without_gw250114`
      - `without_gw250207`
      - `without_both_gw250114_and_gw250207`
    """
    if not event_results:
        raise ValueError("event_results must be non-empty")
    first = next(iter(event_results.values()))
    g_grid = first.g_grid
    dg = g_grid[1] - g_grid[0]
    for name, res in event_results.items():
        if res.g_grid != g_grid:
            raise ValueError(f"event {name!r} has mismatched g_grid")

    hyper_log = [0.0 if log_hyperprior_fn is None else float(log_hyperprior_fn(g)) for g in g_grid]

    def combine_subset(names: Sequence[str]) -> dict[str, Any] | None:
        if not names:
            return None
        log_comb = list(hyper_log)
        for name in names:
            res = event_results[name]
            ll_vec = res.log_likelihood_secondary if use_secondary_prior else res.log_likelihood_primary
            for i, ll_v in enumerate(ll_vec):
                if math.isfinite(log_comb[i]) and math.isfinite(ll_v):
                    log_comb[i] += ll_v
                else:
                    log_comb[i] = -math.inf
        lse = _logsumexp(log_comb)
        comb_dens = [math.exp(v - lse) / dg if math.isfinite(v) else 0.0 for v in log_comb]
        summary = _summarize_1d_density(g_grid, comb_dens)
        summary["n_events"] = len(names)
        summary["events"] = list(names)
        return summary

    all_names = list(event_results.keys())
    no_250114 = [n for n in all_names if not n.startswith("GW250114")]
    no_250207 = [n for n in all_names if not n.startswith("GW250207")]
    no_both = [n for n in all_names if not (n.startswith("GW250114") or n.startswith("GW250207"))]

    return {
        "prior": "secondary_truncnorm" if use_secondary_prior else "primary_uniform",
        "combination_rule": "single_hyperprior_product_of_likelihoods",
        "all_included": combine_subset(all_names),
        "without_gw250114": combine_subset(no_250114),
        "without_gw250207": combine_subset(no_250207),
        "without_both_gw250114_and_gw250207": combine_subset(no_both),
        **EPISTEMIC_METADATA,
    }


def _extract_g_interval(obj: Any) -> tuple[float, float, float]:
    if isinstance(obj, GrowthPosteriorResult):
        s = obj.primary_summary
        lo, mid, hi = float(s["q05"]), float(s["median"]), float(s["q95"])
    elif isinstance(obj, Mapping):
        lo_k = next((k for k in ("lo", "q05", "ci90_low", "low") if k in obj), None)
        mid_k = next((k for k in ("mid", "median", "q50", "g") if k in obj), None)
        hi_k = next((k for k in ("hi", "q95", "ci90_high", "high") if k in obj), None)
        if lo_k is None or mid_k is None or hi_k is None:
            raise KeyError(f"missing (lo, mid, hi) keys in {sorted(obj.keys())}")
        lo, mid, hi = float(obj[lo_k]), float(obj[mid_k]), float(obj[hi_k])
    elif isinstance(obj, (tuple, list)) and len(obj) == 3:
        lo, mid, hi = float(obj[0]), float(obj[1]), float(obj[2])
    else:
        raise TypeError(f"unsupported g summary type: {type(obj).__name__}")

    if not (math.isfinite(lo) and math.isfinite(mid) and math.isfinite(hi)):
        raise ValueError(f"non-finite g interval: ({lo}, {mid}, {hi})")
    if hi <= lo:
        raise ValueError(f"degenerate or inverted credible interval: lo={lo} >= hi={hi}")
    return lo, mid, hi


def compare_r5_agreement(
    primary_g: Any,
    second_g: Any,
    *,
    width_fraction: float = 0.25,
) -> dict[str, Any]:
    """Pre-registered `R5` agreement comparator (`RING-PLAN.md §6 R5`).

    Checks `|mid_1 - mid_2| <= width_fraction * (hi_1 - lo_1)` with `width_fraction = 0.25`.
    """
    if not math.isfinite(width_fraction) or width_fraction <= 0.0:
        raise ValueError(f"invalid width_fraction={width_fraction}")

    if (
        isinstance(primary_g, Mapping)
        and isinstance(second_g, Mapping)
        and "mid" not in primary_g
        and "median" not in primary_g
        and "q50" not in primary_g
        and "g" not in primary_g
    ):
        missing_in_second = sorted(set(primary_g.keys()) - set(second_g.keys()))
        if missing_in_second:
            raise KeyError(f"r5_missing_second_events: {missing_in_second}")
        per_event: dict[str, dict[str, Any]] = {}
        for name in sorted(primary_g.keys()):
            per_event[name] = compare_r5_agreement(
                primary_g[name], second_g[name], width_fraction=width_fraction
            )
        all_pass = all(r["passes_r5"] for r in per_event.values()) and len(per_event) > 0
        max_ratio = max((r["ratio_to_primary_width"] for r in per_event.values()), default=0.0)
        return {
            "mode": "batch",
            "n_events": len(per_event),
            "width_fraction": width_fraction,
            "all_pass_r5": all_pass,
            "max_ratio_to_primary_width": max_ratio,
            "per_event": per_event,
        }

    lo1, mid1, hi1 = _extract_g_interval(primary_g)
    lo2, mid2, hi2 = _extract_g_interval(second_g)
    width1 = hi1 - lo1
    width2 = hi2 - lo2
    delta_mid = abs(mid1 - mid2)
    tolerance = width_fraction * width1
    passes = delta_mid <= tolerance + 1e-12
    return {
        "mode": "single",
        "primary": {"lo": lo1, "mid": mid1, "hi": hi1, "width": width1},
        "second": {"lo": lo2, "mid": mid2, "hi": hi2, "width": width2},
        "delta_mid": delta_mid,
        "width_fraction": width_fraction,
        "tolerance": tolerance,
        "ratio_to_primary_width": delta_mid / width1,
        "passes_r5": passes,
    }


# ---------------------------------------------------------------------------
# 8. Independent Quantized-Area Echo Pipeline (`E1..E4`)
#    1-bit area step `alpha = 4 ln 2`, `t_echo` marginalized over pre-peak GR
#    remnant `(M_f, chi_f)` posterior, exact same marginalized statistic on
#    `E3` stretches (`N >= 2,000`, `min_gap_s >= 0.25 s`), Bayesian `r_95`,
#    and spectral line-width lower bound `Gamma >= (Delta / pi) ln(1 / r_95)`
# ---------------------------------------------------------------------------


def echo_delay_and_spacing(
    mass_msun: float,
    chi: float,
    *,
    alpha: float = ALPHA_1BIT,
) -> tuple[float, float, float]:
    """Compute `(t_echo_s, delta_hz, kappa_hz)` for quantized horizon area step `alpha` (Planck areas)."""
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    kappa_hz = kerr_surface_gravity_hz(mass_msun, chi)
    t_echo_s = (16.0 * math.pi * math.pi) / (alpha * kappa_hz)
    delta_hz = 1.0 / t_echo_s
    return t_echo_s, delta_hz, kappa_hz


def line_width_lower_bound_hz(delta_hz: float, r_upper: float) -> float:
    """Spectral line-width lower bound `Gamma_min = (Delta / pi) * ln(1 / r_95)` [Hz] (`RING-L1`)."""
    if not math.isfinite(delta_hz) or delta_hz <= 0.0:
        raise ValueError(f"delta_hz must be positive, got {delta_hz}")
    if not math.isfinite(r_upper) or r_upper <= 0.0:
        raise ValueError(f"r_upper must be positive, got {r_upper}")
    if r_upper >= 1.0:
        return 0.0
    return (delta_hz / math.pi) * math.log(1.0 / r_upper)


def assert_non_overlapping_stretches(
    stretch_intervals: Sequence[tuple[float, float]],
    *,
    min_gap_s: float = DEFAULT_ECHO_MIN_GAP_S,
    t_merger_gps: float | None = None,
    exclusion_half_width_s: float = DEFAULT_EXCLUSION_HALF_WIDTH_S,
) -> None:
    """Fail-closed `E3` guard: verify noise stretches are non-overlapping with separation `>= min_gap_s`."""
    if len(stretch_intervals) == 0:
        raise ValueError("ring_second_e3_empty_stretches")
    if not math.isfinite(min_gap_s) or min_gap_s < 0.0:
        raise ValueError(f"invalid min_gap_s={min_gap_s}")
    ordered = sorted((float(a), float(b)) for a, b in stretch_intervals)
    for idx, (lo, hi) in enumerate(ordered):
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"ring_second_e3_invalid_stretch_{idx}: ({lo}, {hi})")
        if idx > 0 and lo < ordered[idx - 1][1] + min_gap_s - 1e-12:
            raise ValueError(
                f"ring_second_e3_stretch_gap_violation: [{ordered[idx - 1][0]:.6f}, {ordered[idx - 1][1]:.6f}] "
                f"and [{lo:.6f}, {hi:.6f}] separated by {lo - ordered[idx - 1][1]:.6f} s < min_gap_s={min_gap_s:.3f} s"
            )
    if t_merger_gps is not None:
        assert_noise_excludes_event(ordered, t_merger_gps, exclusion_half_width_s=exclusion_half_width_s)


def build_echo_comb_basis(
    n_samples: int,
    fs_hz: float,
    *,
    f_qnm_hz: float,
    tau_qnm_s: float,
    t_echo_s: float,
    primary_amplitude: float,
    r_amp: float,
    n_echoes: int = 3,
    t_start_window_s: float = 0.0,
    phase_mode: str = "coherent",
    use_numpy: bool = True,
) -> tuple[Any, Any]:
    """Build quadrature comb templates `(u_cos, u_sin)` for repeated damped-QNM echoes."""
    if n_echoes < 1:
        raise ValueError(f"n_echoes must be >= 1, got {n_echoes}")
    if r_amp < 0.0 or r_amp > 1.0:
        raise ValueError(f"r_amp must be in [0, 1], got {r_amp}")
    if phase_mode != "coherent":
        raise ValueError(f"build_echo_comb_basis expects phase_mode='coherent', got {phase_mode!r}")

    np = _get_numpy(use_numpy)
    w = 2.0 * math.pi * f_qnm_hz
    inv_tau = 1.0 / tau_qnm_s

    if np is not None:
        t = t_start_window_s + np.arange(n_samples, dtype=np.float64) / fs_hz
        uc = np.zeros(n_samples, dtype=np.float64)
        us = np.zeros(n_samples, dtype=np.float64)
        for m in range(1, n_echoes + 1):
            amp_m = primary_amplitude * (r_amp ** m)
            if amp_m == 0.0:
                continue
            dt = t - m * t_echo_s
            mask = dt >= 0.0
            if not np.any(mask):
                continue
            dt_m = dt[mask]
            env = amp_m * np.exp(-dt_m * inv_tau)
            ph = w * dt_m
            uc[mask] += env * np.cos(ph)
            us[mask] += env * np.sin(ph)
        return uc, us

    uc_py = [0.0] * n_samples
    us_py = [0.0] * n_samples
    inv_fs = 1.0 / fs_hz
    for m in range(1, n_echoes + 1):
        amp_m = primary_amplitude * (r_amp ** m)
        if amp_m == 0.0:
            continue
        t_m = m * t_echo_s
        for i in range(n_samples):
            dt = (t_start_window_s + i * inv_fs) - t_m
            if dt < 0.0:
                continue
            env = amp_m * math.exp(-dt * inv_tau)
            ph = w * dt
            uc_py[i] += env * math.cos(ph)
            us_py[i] += env * math.sin(ph)
    return uc_py, us_py


_PHI_24_COS: tuple[float, ...] = tuple(math.cos(2.0 * math.pi * k / 24.0) for k in range(24))
_PHI_24_SIN: tuple[float, ...] = tuple(math.sin(2.0 * math.pi * k / 24.0) for k in range(24))
_LOG_24 = math.log(24.0)


def _echo_phase_loglik_fast(
    xc: float,
    xs: float,
    gcc: float,
    gss: float,
    gcs: float,
) -> tuple[float, float, float]:
    """Exact 24-point periodic trapezoidal phase marginalization & profiling over `phi in [0, 2 pi)`."""
    vals = [0.0] * 24
    best_ll = -math.inf
    best_k = 0
    for k in range(24):
        c = _PHI_24_COS[k]
        s = _PHI_24_SIN[k]
        ll = (c * xc + s * xs) - 0.5 * (c * c * gcc + s * s * gss + 2.0 * c * s * gcs)
        vals[k] = ll
        if ll > best_ll:
            best_ll = ll
            best_k = k
    m = best_ll
    acc = 0.0
    for v in vals:
        acc += math.exp(v - m)
    ll_marg = m + math.log(acc) - _LOG_24
    return ll_marg, best_ll, best_k * (2.0 * math.pi / 24.0)


@dataclass(frozen=True)
class PrecomputedEchoCombFilter:
    """Precomputed exact Toeplitz matched-filter vectors `q_m = T^{-1} u_m` for one `(M_f, chi_f)`."""

    r_grid: tuple[float, ...]
    n_echoes: int
    n_samples: int
    t_echo_s: float
    delta_hz: float
    q_cos_by_echo: tuple[Any, ...]
    q_sin_by_echo: tuple[Any, ...]
    # Precomputed per-r Gram scalars (length len(r_grid))
    gcc_by_r: tuple[float, ...]
    gss_by_r: tuple[float, ...]
    gcs_by_r: tuple[float, ...]
    r_pows: tuple[tuple[float, ...], ...]
    use_numpy: bool

    def _echo_projections(self, strain_window: Sequence[float]) -> tuple[list[float], list[float]]:
        if self.use_numpy:
            np = _get_numpy(True)
            y = np.asarray(strain_window, dtype=np.float64)
            xc_m = [float(np.dot(y, q)) for q in self.q_cos_by_echo]
            xs_m = [float(np.dot(y, q)) for q in self.q_sin_by_echo]
            return xc_m, xs_m
        xc_m = [_dot_py(strain_window, q) for q in self.q_cos_by_echo]
        xs_m = [_dot_py(strain_window, q) for q in self.q_sin_by_echo]
        return xc_m, xs_m

    def evaluate_ll_curves(
        self,
        strain_window: Sequence[float],
    ) -> tuple[list[float], list[float], float, float, float]:
        """Return `(ll_marg_by_r, ll_prof_by_r, best_prof, best_r, best_phi)` for one window."""
        if len(strain_window) != self.n_samples:
            raise ValueError(f"window length {len(strain_window)} != filter length {self.n_samples}")
        xc_m, xs_m = self._echo_projections(strain_window)
        k_e = self.n_echoes
        ll_marg: list[float] = []
        ll_prof: list[float] = []
        best_prof = -math.inf
        best_r = 0.0
        best_phi = 0.0
        for ir, pows in enumerate(self.r_pows):
            xc = 0.0
            xs = 0.0
            for m in range(k_e):
                pm = pows[m]
                xc += pm * xc_m[m]
                xs += pm * xs_m[m]
            ll_m, ll_p, phi_p = _echo_phase_loglik_fast(
                xc, xs, self.gcc_by_r[ir], self.gss_by_r[ir], self.gcs_by_r[ir]
            )
            ll_marg.append(ll_m)
            ll_prof.append(ll_p)
            if ll_p > best_prof:
                best_prof = ll_p
                best_r = self.r_grid[ir]
                best_phi = phi_p
        return ll_marg, ll_prof, best_prof, best_r, best_phi

    def evaluate_window(self, strain_window: Sequence[float]) -> dict[str, Any]:
        """Evaluate point-remnant echo LLR(r), Bayes factor, and Bayesian `r_95`."""
        ll_marg, ll_prof, best_prof, best_r, best_phi = self.evaluate_ll_curves(strain_window)
        dr = self.r_grid[1] - self.r_grid[0]
        trap_w = [dr] * len(self.r_grid)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        log_post = [ll_marg[i] + math.log(trap_w[i]) for i in range(len(self.r_grid))]
        lse = _logsumexp(log_post)
        post_w = [math.exp(v - lse) for v in log_post]
        r_median, r_95 = weighted_quantiles(self.r_grid, post_w, (0.50, 0.95))
        return {
            "stat_max_log_lr": max(0.0, best_prof),
            "stat_max_log_lr_marg": max(0.0, max(ll_marg)),
            "log_bayes_factor": lse,
            "r_mle": best_r,
            "phi_mle": best_phi,
            "r_median": r_median,
            "r_95": r_95,
            "ll_marg_grid": tuple(ll_marg),
            "ll_prof_grid": tuple(ll_prof),
        }


def build_echo_comb_filter(
    whitener: LevinsonDurbinWhitener,
    fs_hz: float,
    *,
    mass_msun: float,
    chi: float,
    primary_amplitude: float,
    alpha: float = ALPHA_1BIT,
    n_echoes: int = 3,
    t_start_window_s: float = 0.0,
    n_r_grid: int = 51,
    use_numpy: bool = True,
) -> tuple[PrecomputedEchoCombFilter, float, float]:
    """Precompute exact Toeplitz inverse-covariance echo comb filter for a given remnant & PSD."""
    f_qnm, tau_qnm, _, _ = kerr_qnm_frequency_damping(mass_msun, chi, mode=(2, 2, 0))
    t_echo_s, delta_hz, _ = echo_delay_and_spacing(mass_msun, chi, alpha=alpha)
    n_samples = whitener.n
    np = _get_numpy(use_numpy and whitener._w_matrix is not None)
    w_qnm = 2.0 * math.pi * f_qnm
    inv_tau = 1.0 / tau_qnm

    wc_list: list[Any] = []
    ws_list: list[Any] = []
    qc_list: list[Any] = []
    qs_list: list[Any] = []

    for m in range(1, n_echoes + 1):
        t_m = m * t_echo_s
        if np is not None:
            t = t_start_window_s + np.arange(n_samples, dtype=np.float64) / fs_hz
            dt = t - t_m
            mask = dt >= 0.0
            uc = np.zeros(n_samples, dtype=np.float64)
            us = np.zeros(n_samples, dtype=np.float64)
            if np.any(mask):
                dt_m = dt[mask]
                env = primary_amplitude * np.exp(-dt_m * inv_tau)
                uc[mask] = env * np.cos(w_qnm * dt_m)
                us[mask] = env * np.sin(w_qnm * dt_m)
        else:
            uc = [0.0] * n_samples
            us = [0.0] * n_samples
            inv_fs = 1.0 / fs_hz
            for i in range(n_samples):
                dt = (t_start_window_s + i * inv_fs) - t_m
                if dt >= 0.0:
                    env = primary_amplitude * math.exp(-dt * inv_tau)
                    uc[i] = env * math.cos(w_qnm * dt)
                    us[i] = env * math.sin(w_qnm * dt)
        wc = whitener.whiten(uc)
        ws = whitener.whiten(us)
        qc = whitener.apply_transpose(wc)
        qs = whitener.apply_transpose(ws)
        wc_list.append(wc)
        ws_list.append(ws)
        qc_list.append(qc)
        qs_list.append(qs)

    def dot_vec(a: Any, b: Any) -> float:
        if np is not None:
            return float(np.dot(a, b))
        return sum(a[i] * b[i] for i in range(n_samples))

    gram_cc = [[dot_vec(wc_list[a], wc_list[b]) for b in range(n_echoes)] for a in range(n_echoes)]
    gram_ss = [[dot_vec(ws_list[a], ws_list[b]) for b in range(n_echoes)] for a in range(n_echoes)]
    gram_cs = [[dot_vec(wc_list[a], ws_list[b]) for b in range(n_echoes)] for a in range(n_echoes)]
    r_grid = tuple(i / (n_r_grid - 1) for i in range(n_r_grid))
    r_pows = tuple(tuple(r_val ** (m + 1) for m in range(n_echoes)) for r_val in r_grid)

    gcc_by_r: list[float] = []
    gss_by_r: list[float] = []
    gcs_by_r: list[float] = []
    for pows in r_pows:
        gcc = 0.0
        gss = 0.0
        gcs = 0.0
        for a in range(n_echoes):
            pa = pows[a]
            for b in range(n_echoes):
                pab = pa * pows[b]
                gcc += pab * gram_cc[a][b]
                gss += pab * gram_ss[a][b]
                gcs += pab * gram_cs[a][b]
        gcc_by_r.append(gcc)
        gss_by_r.append(gss)
        gcs_by_r.append(gcs)

    filt = PrecomputedEchoCombFilter(
        r_grid=r_grid,
        n_echoes=n_echoes,
        n_samples=n_samples,
        t_echo_s=t_echo_s,
        delta_hz=delta_hz,
        q_cos_by_echo=tuple(qc_list),
        q_sin_by_echo=tuple(qs_list),
        gcc_by_r=tuple(gcc_by_r),
        gss_by_r=tuple(gss_by_r),
        gcs_by_r=tuple(gcs_by_r),
        r_pows=r_pows,
        use_numpy=(np is not None),
    )
    return filt, t_echo_s, delta_hz


class MarginalizedEchoCombBank:
    """Remnant-posterior-marginalized echo comb filter bank (`Plan Critic §6`).

    Marginalizes `t_echo(M_f, chi_f)` and `(f_220, tau_220)` over weighted pre-peak GR remnant
    posterior samples `[(M_f, chi_f, weight), ...]`, and exposes fast vectorized batch evaluation
    so the EXACT SAME marginalized statistic runs on both the on-source window and `>= 2,000`
    `E3` background noise stretches.
    """

    def __init__(
        self,
        whitener: LevinsonDurbinWhitener,
        fs_hz: float,
        remnant_samples: Sequence[tuple[float, float, float]],
        *,
        primary_amplitude: float,
        alpha: float = ALPHA_1BIT,
        n_echoes: int = 3,
        t_start_window_s: float = 0.0,
        n_r_grid: int = 51,
        use_numpy: bool = True,
    ) -> None:
        if not remnant_samples:
            raise ValueError("remnant_samples must be non-empty")
        raw_w = [float(w) for _, _, w in remnant_samples]
        tot_w = sum(w for w in raw_w if w > 0.0)
        if tot_w <= 0.0:
            raise ValueError("remnant_samples must contain positive weights")

        self.remnant_samples: tuple[tuple[float, float, float], ...] = tuple(
            (float(m), float(c), float(w) / tot_w) for m, c, w in remnant_samples if float(w) > 0.0
        )
        self.log_remnant_weights: tuple[float, ...] = tuple(math.log(w) for _, _, w in self.remnant_samples)
        self.n_samples = whitener.n
        self.n_echoes = n_echoes
        self.alpha = alpha
        self._np = _get_numpy(use_numpy and whitener._w_matrix is not None)

        filters: list[PrecomputedEchoCombFilter] = []
        t_echoes: list[float] = []
        deltas: list[float] = []
        for m_val, c_val, _ in self.remnant_samples:
            filt, te, dh = build_echo_comb_filter(
                whitener,
                fs_hz,
                mass_msun=m_val,
                chi=c_val,
                primary_amplitude=primary_amplitude,
                alpha=alpha,
                n_echoes=n_echoes,
                t_start_window_s=t_start_window_s,
                n_r_grid=n_r_grid,
                use_numpy=use_numpy,
            )
            filters.append(filt)
            t_echoes.append(te)
            deltas.append(dh)

        self.filters = tuple(filters)
        self.r_grid = filters[0].r_grid
        self.t_echo_samples_s = tuple(t_echoes)
        self.delta_samples_hz = tuple(deltas)
        ws = [w for _, _, w in self.remnant_samples]
        self.t_echo_median_s = weighted_quantiles(t_echoes, ws, (0.50,))[0]
        self.delta_q05_hz, self.delta_median_hz = weighted_quantiles(deltas, ws, (0.05, 0.50))

        # Precompute trapezoidal integration log-weights over r_grid
        dr = self.r_grid[1] - self.r_grid[0]
        tw = [dr] * len(self.r_grid)
        tw[0] *= 0.5
        tw[-1] *= 0.5
        self._log_trap_r = tuple(math.log(v) for v in tw)

        # Build vectorized NumPy batch tensors if NumPy is enabled
        if self._np is not None:
            np = self._np
            s_cnt = len(self.filters)
            n_r = len(self.r_grid)
            # Q_cos, Q_sin shapes: (n_samples, s_cnt * n_echoes)
            qc_all = np.column_stack([q for f in self.filters for q in f.q_cos_by_echo])
            qs_all = np.column_stack([q for f in self.filters for q in f.q_sin_by_echo])
            self._qc_mat = qc_all
            self._qs_mat = qs_all
            self._r_pow_mat = np.asarray(self.filters[0].r_pows, dtype=np.float64)  # (n_r, n_echoes)
            self._gcc_sr = np.asarray([f.gcc_by_r for f in self.filters], dtype=np.float64)  # (S, n_r)
            self._gss_sr = np.asarray([f.gss_by_r for f in self.filters], dtype=np.float64)
            self._gcs_sr = np.asarray([f.gcs_by_r for f in self.filters], dtype=np.float64)
            self._cos_phi = np.asarray(_PHI_24_COS, dtype=np.float64)
            self._sin_phi = np.asarray(_PHI_24_SIN, dtype=np.float64)
            self._log_w_s = np.asarray(self.log_remnant_weights, dtype=np.float64)
            self._log_trap_r_arr = np.asarray(self._log_trap_r, dtype=np.float64)
            # Precompute half-norm term -0.5*(c^2 gcc + s^2 gss + 2 c s gcs) of shape (S, n_r, 24)
            c2 = self._cos_phi[None, None, :] ** 2
            s2 = self._sin_phi[None, None, :] ** 2
            cs2 = 2.0 * (self._cos_phi * self._sin_phi)[None, None, :]
            self._neg_half_norm = -0.5 * (
                self._gcc_sr[:, :, None] * c2
                + self._gss_sr[:, :, None] * s2
                + self._gcs_sr[:, :, None] * cs2
            )

    def evaluate_window(self, strain_window: Sequence[float]) -> dict[str, Any]:
        """Evaluate exact remnant-posterior-marginalized echo LLR(r), Bayes factor, and `r_95`."""
        n_r = len(self.r_grid)
        s_cnt = len(self.filters)
        if self._np is not None:
            stats = self._evaluate_batch_numpy(self._np.asarray(strain_window, dtype=self._np.float64)[None, :])
            ll_marg_r = [float(v) for v in stats["ll_marg_r"][0]]
            log_bf = float(stats["log_bf"][0])
            stat_max = float(stats["stat_max"][0])
        else:
            per_s_ll = [f.evaluate_ll_curves(strain_window)[0] for f in self.filters]
            ll_marg_r = [
                _logsumexp([self.log_remnant_weights[s] + per_s_ll[s][ir] for s in range(s_cnt)])
                for ir in range(n_r)
            ]
            stat_max = max(0.0, max(ll_marg_r))
            log_bf = _logsumexp([ll_marg_r[ir] + self._log_trap_r[ir] for ir in range(n_r)])

        log_post = [ll_marg_r[ir] + self._log_trap_r[ir] for ir in range(n_r)]
        lse = _logsumexp(log_post)
        post_w = [math.exp(v - lse) for v in log_post]
        r_median, r_95 = weighted_quantiles(self.r_grid, post_w, (0.50, 0.95))
        best_ir = max(range(n_r), key=lambda i: ll_marg_r[i])
        return {
            "stat_max_log_lr_marg": stat_max,
            "log_bayes_factor": log_bf,
            "r_mle": self.r_grid[best_ir],
            "r_median": r_median,
            "r_95": r_95,
            "ll_marg_grid": tuple(ll_marg_r),
        }

    def _evaluate_batch_numpy(self, y_batch: Any) -> dict[str, Any]:
        """Vectorized batch evaluation for shape `(B, n_samples)` windows in chunked NumPy."""
        np = self._np
        b_cnt = int(y_batch.shape[0])
        s_cnt = len(self.filters)
        n_r = len(self.r_grid)
        k_e = self.n_echoes

        # Chunk over B to strictly cap peak memory (<= 2 GB host limit)
        chunk_sz = 256
        out_ll_r = np.empty((b_cnt, n_r), dtype=np.float64)
        out_bf = np.empty(b_cnt, dtype=np.float64)
        out_max = np.empty(b_cnt, dtype=np.float64)

        for start in range(0, b_cnt, chunk_sz):
            end = min(b_cnt, start + chunk_sz)
            yc = y_batch[start:end]  # (bc, n_samples)
            bc = end - start
            # Projections (bc, S, k_e)
            xc_m = (yc @ self._qc_mat).reshape(bc, s_cnt, k_e)
            xs_m = (yc @ self._qs_mat).reshape(bc, s_cnt, k_e)
            # Combine over echoes -> (bc, S, n_r)
            xc_sr = np.einsum("bsm,rm->bsr", xc_m, self._r_pow_mat)
            xs_sr = np.einsum("bsm,rm->bsr", xs_m, self._r_pow_mat)
            # Phase grid (bc, S, n_r, 24)
            ll_phi = (
                xc_sr[:, :, :, None] * self._cos_phi[None, None, None, :]
                + xs_sr[:, :, :, None] * self._sin_phi[None, None, None, :]
                + self._neg_half_norm[None, :, :, :]
            )
            # Log-sum-exp over phase (24) -> (bc, S, n_r)
            m_phi = np.max(ll_phi, axis=-1)
            ll_s_r = m_phi + np.log(np.sum(np.exp(ll_phi - m_phi[:, :, :, None]), axis=-1)) - _LOG_24
            # Marginalize over remnant posterior S -> (bc, n_r)
            w_ll = ll_s_r + self._log_w_s[None, :, None]
            m_s = np.max(w_ll, axis=1)
            ll_r = m_s + np.log(np.sum(np.exp(w_ll - m_s[:, None, :]), axis=1))
            out_ll_r[start:end] = ll_r
            out_max[start:end] = np.maximum(0.0, np.max(ll_r, axis=1))
            # Marginalize over r ~ Uniform[0, 1] -> log Bayes factor
            r_terms = ll_r + self._log_trap_r_arr[None, :]
            m_r = np.max(r_terms, axis=1)
            out_bf[start:end] = m_r + np.log(np.sum(np.exp(r_terms - m_r[:, None]), axis=1))

        return {"ll_marg_r": out_ll_r, "log_bf": out_bf, "stat_max": out_max}

    def evaluate_background_stats(
        self,
        background_stretches: Sequence[Sequence[float]],
        *,
        statistic: str = "log_bayes_factor",
    ) -> list[float]:
        """Compute the exact same marginalized detection statistic on all background stretches."""
        if statistic not in ("log_bayes_factor", "stat_max_log_lr_marg"):
            raise ValueError(f"unknown echo statistic={statistic!r}")
        if self._np is not None:
            y_batch = self._np.asarray(background_stretches, dtype=self._np.float64)
            res = self._evaluate_batch_numpy(y_batch)
            arr = res["log_bf"] if statistic == "log_bayes_factor" else res["stat_max"]
            return [float(v) for v in arr]
        return [self.evaluate_window(s)[statistic] for s in background_stretches]


def run_independent_echo_search(
    on_source_window: Sequence[float],
    background_stretches: Sequence[Sequence[float]],
    background_intervals_gps: Sequence[tuple[float, float]],
    whitener: LevinsonDurbinWhitener,
    fs_hz: float,
    *,
    mass_msun: float | None = None,
    chi: float | None = None,
    remnant_samples: Sequence[tuple[float, float, float]] | None = None,
    primary_amplitude: float = 1.0,
    t_merger_gps: float | None = None,
    exclusion_half_width_s: float = DEFAULT_EXCLUSION_HALF_WIDTH_S,
    alpha: float = ALPHA_1BIT,
    n_echoes: int = 3,
    t_start_window_s: float = 0.0,
    min_background_stretches: int = DEFAULT_ECHO_MIN_STRETCHES,
    min_gap_s: float = DEFAULT_ECHO_MIN_GAP_S,
    statistic: str = "log_bayes_factor",
    n_r_grid: int = 51,
    include_appendix_alphas: bool = False,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Run independent quantized-area echo search marginalized over remnant `(M_f, chi_f)` posterior.

    Applies the EXACT SAME remnant-posterior-marginalized detection statistic to the on-source
    window and to all `N >= 2,000` strictly non-overlapping background noise stretches separated
    by `>= min_gap_s` (default `0.25 s`).
    """
    if remnant_samples is None:
        if mass_msun is None or chi is None:
            raise ValueError("supply either `remnant_samples` or both (`mass_msun`, `chi`)")
        rem_list: list[tuple[float, float, float]] = [(float(mass_msun), float(chi), 1.0)]
    else:
        rem_list = [(float(m), float(c), float(w)) for m, c, w in remnant_samples]

    if len(background_stretches) != len(background_intervals_gps):
        raise ValueError("background_stretches and background_intervals_gps length mismatch")
    if len(background_stretches) < min_background_stretches:
        raise ValueError(
            f"ring_second_e3_too_few_stretches: {len(background_stretches)} < {min_background_stretches}"
        )
    assert_non_overlapping_stretches(
        background_intervals_gps,
        min_gap_s=min_gap_s,
        t_merger_gps=t_merger_gps,
        exclusion_half_width_s=exclusion_half_width_s,
    )

    def _run_for_alpha(alpha_val: float, appendix_only: bool) -> dict[str, Any]:
        bank = MarginalizedEchoCombBank(
            whitener,
            fs_hz,
            rem_list,
            primary_amplitude=primary_amplitude,
            alpha=alpha_val,
            n_echoes=n_echoes,
            t_start_window_s=t_start_window_s,
            n_r_grid=n_r_grid,
            use_numpy=use_numpy,
        )
        on_res = bank.evaluate_window(on_source_window)
        bg_stats = bank.evaluate_background_stats(background_stretches, statistic=statistic)
        n_bg = len(bg_stats)
        t_obs = on_res[statistic]
        n_ge = sum(1 for v in bg_stats if v >= t_obs)
        p_emp = (1.0 + n_ge) / (1.0 + n_bg)

        # Exact leave-one-out empirical p-value calibration across all pure-noise stretches
        sorted_bg = sorted(bg_stats)
        n_bg_p_lt_005 = 0
        for val in bg_stats:
            lo, hi = 0, n_bg
            while lo < hi:
                mid = (lo + hi) // 2
                if sorted_bg[mid] < val:
                    lo = mid + 1
                else:
                    hi = mid
            count_other_ge = (n_bg - lo) - 1
            p_loo = (1.0 + count_other_ge) / float(n_bg)
            if p_loo < 0.05:
                n_bg_p_lt_005 += 1

        gamma_min_hz = line_width_lower_bound_hz(bank.delta_median_hz, on_res["r_95"])
        gamma_min_conservative_hz = line_width_lower_bound_hz(bank.delta_q05_hz, on_res["r_95"])
        return {
            "alpha": alpha_val,
            "appendix_only": appendix_only,
            "n_remnant_posterior_samples": len(bank.remnant_samples),
            "t_echo_median_s": bank.t_echo_median_s,
            "delta_median_hz": bank.delta_median_hz,
            "delta_q05_hz": bank.delta_q05_hz,
            "statistic_name": statistic,
            "statistic_value": t_obs,
            "stat_max_log_lr_marg": on_res["stat_max_log_lr_marg"],
            "log_bayes_factor": on_res["log_bayes_factor"],
            "r_mle": on_res["r_mle"],
            "r_median": on_res["r_median"],
            "r_95": on_res["r_95"],
            "gamma_min_hz": gamma_min_hz,
            "gamma_min_conservative_hz": gamma_min_conservative_hz,
            "gamma_min_over_delta": gamma_min_hz / bank.delta_median_hz,
            "n_background_stretches": n_bg,
            "min_gap_s": min_gap_s,
            "empirical_p_value": p_emp,
            "background_n_p_lt_005": n_bg_p_lt_005,
            "background_frac_p_lt_005": n_bg_p_lt_005 / float(n_bg),
        }

    primary = _run_for_alpha(alpha, appendix_only=False)
    result: dict[str, Any] = {
        "primary_1bit": primary,
        "appendix_diagnostics": [],
        **EPISTEMIC_METADATA,
    }
    if include_appendix_alphas:
        result["appendix_diagnostics"] = [
            _run_for_alpha(ALPHA_3BIT_APPENDIX, appendix_only=True),
            _run_for_alpha(ALPHA_8PI_APPENDIX, appendix_only=True),
        ]
    return result


# ---------------------------------------------------------------------------
# 9. Colored Noise & Planted-Signal Synthetic Generator (Pure-Stdlib + NumPy)
# ---------------------------------------------------------------------------


def generate_ar2_colored_noise(
    n_samples: int,
    *,
    phi1: float = 1.15,
    phi2: float = -0.45,
    innovation_sigma: float = 1.0,
    seed: int = 20279901,
    burn_in: int = 256,
) -> list[float]:
    """Generate stationary colored AR(2) Gaussian noise `x_t = phi1 x_{t-1} + phi2 x_{t-2} + e_t`."""
    rng = random.Random(seed)
    x_m2 = 0.0
    x_m1 = 0.0
    out: list[float] = []
    for i in range(n_samples + burn_in):
        x = phi1 * x_m1 + phi2 * x_m2 + rng.gauss(0.0, innovation_sigma)
        x_m2, x_m1 = x_m1, x
        if i >= burn_in:
            out.append(x)
    return out


def analytic_ar2_acf(
    n_lags: int,
    *,
    phi1: float = 1.15,
    phi2: float = -0.45,
    innovation_sigma: float = 1.0,
) -> list[float]:
    """Exact theoretical autocovariance `R[0..n_lags-1]` of stationary AR(2) noise."""
    rho1 = phi1 / (1.0 - phi2)
    rho2 = phi1 * rho1 + phi2
    r0 = (innovation_sigma * innovation_sigma) / (1.0 - phi1 * rho1 - phi2 * rho2)
    acf = [r0]
    if n_lags > 1:
        acf.append(r0 * rho1)
    if n_lags > 2:
        acf.append(r0 * rho2)
    for k in range(3, n_lags):
        acf.append(phi1 * acf[k - 1] + phi2 * acf[k - 2])
    return acf


__all__ = [
    "ALPHA_1BIT",
    "ALPHA_3BIT_APPENDIX",
    "ALPHA_8PI_APPENDIX",
    "C_SI",
    "DEFAULT_ECHO_MIN_GAP_S",
    "DEFAULT_ECHO_MIN_STRETCHES",
    "DEFAULT_EXCLUSION_HALF_WIDTH_S",
    "DEFAULT_NYQUIST_FRACTION",
    "DEFAULT_ZELLNER_G",
    "DETECTOR_SITES",
    "DetectorInspiralData",
    "DetectorRingdownData",
    "DetectorSite",
    "EPISTEMIC_METADATA",
    "FROZEN_EVENTS_27",
    "GM_SUN_SI",
    "GrowthPosteriorResult",
    "JointGapConditionalWhitener",
    "LOUDEST_5_EVENT_NAMES",
    "LeaverQNMTable",
    "LevinsonDurbinWhitener",
    "MIN_EXCLUSION_HALF_WIDTH_S",
    "MarginalizedEchoCombBank",
    "PreMergerPosteriorSample",
    "PrecomputedEchoCombFilter",
    "RING_SECOND_SEED_BASE",
    "RationalPadeModel",
    "RingdownGridPosterior",
    "SecondEventRef",
    "T_SUN_S",
    "analytic_ar2_acf",
    "analytical_inspiral_hp_hc",
    "antenna_response_and_delay",
    "assert_disjoint_pre_post_gap",
    "assert_noise_excludes_event",
    "assert_non_overlapping_stretches",
    "assert_strict_pre_cut_truncation",
    "build_echo_comb_basis",
    "build_echo_comb_filter",
    "build_leaver_qnm_table",
    "build_pade_qnm_approximant",
    "build_ringdown_basis_columns",
    "combine_event_g_posteriors",
    "compare_r5_agreement",
    "compute_growth_ratio",
    "cross_check_qnm_with_optional_package",
    "echo_delay_and_spacing",
    "estimate_g_posterior",
    "estimate_welch_psd_off_source",
    "extract_off_source_noise_segments",
    "generate_ar2_colored_noise",
    "generate_pre_cut_inspiral_waveform",
    "gps_to_gmst_rad",
    "infer_pre_merger_grid",
    "infer_ringdown_grid",
    "kerr_horizon_area",
    "kerr_mass_from_area",
    "kerr_qnm_frequency_damping",
    "kerr_surface_gravity_hz",
    "leaver_kerr_qnm",
    "line_width_lower_bound_hz",
    "load_gwosc_hdf5_strain",
    "lookup_frozen_event",
    "low_mass_16khz_events",
    "pre_merger_log_likelihood_profiled",
    "predict_remnant_hlz2014",
    "predict_remnant_uib2016",
    "psd_to_autocovariance",
    "recommended_sample_rate_hz",
    "ringdown_log_likelihood_ratio",
    "run_independent_echo_search",
    "second_program_seed",
    "solve_angular_separation_constant",
    "weighted_quantiles",
]
