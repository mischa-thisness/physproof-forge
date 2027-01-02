"""Round 9 RING (RING-BEFORE): Pre-Merger Truncated Inspiral Likelihood, NR Remnant Fits & Checkpointed Sampler.

Pure-Python standard library core (`pyproject.toml` `dependencies = []`), with strictly lazy/optional
imports for verified permissive packages (`numpy`, `scipy`, `jax`, `gwsurrogate`, `jaxNRSur`,
`flowMC`, `numpyro`, `blackjax`; zero copyleft or transitive-copyleft packages imported or copied).

Implements `RING-PLAN.md` sections 1, 4, 5, 6, 7 and `SHARED.md` section 4:
  - Strict pre-merger truncation (`t_model_start <= t <= t_cut`) with zero fill-in / zero-padding
    before the waveform model starts and fail-closed rejection of any post-cut sample leak.
  - Primary `NRSur7dq4` pre-merger waveform backend (lazy `gwsurrogate` / `jaxNRSur`) plus a
    clean, self-contained time-domain 1.5PN spinning-inspiral surrogate built directly from
    published post-Newtonian phasing (Buonanno et al. 2009 `arXiv:0907.0700` Eq. 3.11;
    Blanchet, Buonanno, & Faye 2006 `arXiv:gr-qc/0605140` Eqs. 12, 16) and Earth-fixed detector
    response geometry (Anderson et al. 2001 `arXiv:gr-qc/0008066` Table I, Sec. IV).
  - Remnant mass, spin, and spinning Kerr horizon area predictions (`M_f_pred`, `chi_f_pred`,
    `A_before`, `A_pred`) via clean pure-Python/NumPy published NR fits (zero external remnant
    packages with copyleft transitive dependencies):
      * UIB2016: Jimenez-Forteza et al. 2017, Phys. Rev. D 95, 064024 (`arXiv:1611.00332`,
        Tables I-VIII, Eq. 17 in-plane spin augmentation).
      * HBR2016: Hofmann, Barausse, & Rezzolla 2016, ApJL 825, L19 (`arXiv:1605.01938`,
        Table 1 `n_M=1, n_J=2`, Eqs. 8-16 precessing-spin cross-check).
  - Trap 2 sky direction modes: `fixed_catalog` (with explicit shared-sky disclosure) and
    `free_premerger` (sampling RA/Dec strictly from the truncated pre-merger data).
  - Trap 4 per-detector amplitude and phase calibration nuisance parameters `(delta_a, delta_phi)`
    with published Gaussian calibration envelope priors applied directly in the time domain.
  - Trap 6 FP32-vs-FP64 likelihood verifier (`verify_fp32_vs_fp64_likelihood`) across 20 planted
    signals with fail-closed `max_abs_delta_lnL < 0.01` gate and automatic fallback to hybrid
    FP64-whitening + FP32-waveform evaluation for L4/G4 cards.
  - Atomic checkpointed sampler (`tmp -> fsync -> os.replace`) with exact `--resume` state
    restoration and compliant `[WATCH|ring|...]` live-feed line emission (`<= 3,500` chars).

Epistemic note: outputs of numerical inference, fits, and benchmarks are computed quantities
(`class_c_empirical_unverified_by_kernel`, `kernel_authority == 0`), never formal kernel proofs.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii
from campaigns.r9_ring.watch_bridge import (
    MAX_LINE as WATCH_MAX_LINE,
    MAX_NUMBERS as WATCH_MAX_NUMBERS,
    MAX_POINTS as WATCH_MAX_POINTS,
    MAX_SERIES as WATCH_MAX_SERIES,
    MAX_TEXT as WATCH_MAX_TEXT,
    STATE_S as WATCH_STATE_S,
    TICK_S as WATCH_TICK_S,
    Watch as _BridgeWatch,
    make as format_watch_line,
    parse as parse_watch_line,
    problems as watch_line_problems,
    short as _short_num,
    thin as _bridge_thin,
)

# ---------------------------------------------------------------------------
# Physical Constants (IAU 2015 / SI 2019 exact nominal definitions)
# ---------------------------------------------------------------------------
G_MSUN_M3_S2: float = 1.3271244e20  # IAU 2015 nominal solar mass parameter GM_sun [m^3 s^-2]
C_LIGHT_M_S: float = 299_792_458.0  # Exact SI speed of light [m s^-1]
T_MSUN_S: float = G_MSUN_M3_S2 / (C_LIGHT_M_S ** 3)  # GM_sun / c^3 [s] (~4.9254909476e-6 s)
G_MSUN_OVER_C2_M: float = G_MSUN_M3_S2 / (C_LIGHT_M_S ** 2)  # GM_sun / c^2 [m] (~1476.625 m)
G_MSUN_OVER_C2_KM: float = G_MSUN_OVER_C2_M / 1000.0  # GM_sun / c^2 [km] (~1.476625 km)
AU_M: float = 149_597_870_700.0  # IAU 2012 exact astronomical unit [m]
PC_M: float = AU_M * (648_000.0 / math.pi)  # Parsec [m]
MPC_M: float = 1.0e6 * PC_M  # Megaparsec [m] (~3.0856775815e22 m)

RING_BEFORE_SCHEMA_VERSION = "physproof-r9-ring-before-v1"
RING_BEFORE_TRUST_TIER = "class_c_empirical_unverified_by_kernel"

# Trap 2 sky modes
SKY_MODE_FIXED_CATALOG = "fixed_catalog"
SKY_MODE_FREE_PREMERGER = "free_premerger"
VALID_SKY_MODES: frozenset[str] = frozenset({SKY_MODE_FIXED_CATALOG, SKY_MODE_FREE_PREMERGER})

# Trap 6 precision modes and threshold (`RING-PLAN.md` Sec. 4)
TRAP6_DELTA_LNL_THRESHOLD: float = 0.01
TRAP6_MIN_PLANTED_SIGNALS: int = 20
PRECISION_MODE_PURE_FP32 = "pure_fp32"
PRECISION_MODE_HYBRID = "hybrid_fp64_noise_fp32_wave"
PRECISION_MODE_FP64 = "fp64_required"

# NRSur7dq4 domain bounds & seismic/duration guards (`RING-PLAN.md` Sec. 3-4)
NRSUR7DQ4_START_OFFSET_M: float = 4300.0
NRSUR7DQ4_MAX_MASS_RATIO: float = 6.0
MIN_SEISMIC_F_START_HZ: float = 15.0
DEFAULT_F_START_HZ: float = 20.0
MAX_PREMERGER_DURATION_S: float = 4.0

# ---------------------------------------------------------------------------
# Earth-Fixed Detector Geometry (`arXiv:gr-qc/0008066`, Anderson et al. 2001, Table I)
# Coordinates x in meters, unit arm vectors n_x and n_y in Earth-fixed WGS-84 Cartesian frame.
# ---------------------------------------------------------------------------
DETECTOR_GEOMETRY: dict[str, dict[str, tuple[float, float, float]]] = {
    "H1": {
        "vertex_m": (-2.161415e6, -3.834695e6, 4.600350e6),
        "n_x": (-0.2239, 0.7998, 0.5569),
        "n_y": (-0.9140, 0.0261, -0.4049),
    },
    "L1": {
        "vertex_m": (-0.074276e6, -5.496284e6, 3.224257e6),
        "n_x": (-0.9546, -0.1416, -0.2622),
        "n_y": (0.2977, -0.4879, -0.8205),
    },
    "V1": {
        "vertex_m": (4.546374e6, 0.842990e6, 4.378577e6),
        "n_x": (-0.7005, 0.2085, 0.6826),
        "n_y": (-0.0538, -0.9691, 0.2408),
    },
}

# ---------------------------------------------------------------------------
# `[WATCH|ring|...]` Rate-Limited Emitter (delegates directly to `watch_bridge.py`)
# ---------------------------------------------------------------------------


def _thin_series_rows(rows: Sequence[Sequence[float]], most: int = WATCH_MAX_POINTS) -> list[list[float]]:
    return [list(r) for r in _bridge_thin(list(rows), most=most)]


class RingWatchEmitter:
    """Rate-limited `[WATCH|ring|...]` telemetry emitter delegating to `watch_bridge.Watch`."""

    def __init__(
        self,
        run: str,
        plan: str,
        *,
        job: str = "ring",
        out: Any = None,
        clock: Callable[[], float] = time.time,
        enabled: bool = True,
        tick_s: float = WATCH_TICK_S,
        state_s: float = WATCH_STATE_S,
    ) -> None:
        self.job = job
        self.run = run
        self.plan = plan
        self.out = out
        self.clock = clock
        self.enabled = enabled
        self.tick_s = float(tick_s)
        self.state_s = float(state_s)
        self._watch = _BridgeWatch(job, run, plan, out=out, clock=clock)
        self.last: dict[str, float] = {"tick": -math.inf, "state": -math.inf}
        self.emitted_lines: list[str] = []

    @property
    def n(self) -> int:
        return self._watch.n

    @property
    def left_out(self) -> int:
        return self._watch.left_out

    def _emit(self, kind: str, part: str, done: float, of: float, **more: Any) -> str | None:
        if not self.enabled:
            return None
        now = self.clock()
        payload: dict[str, Any] = {
            "v": 1,
            "run": self.run,
            "n": self._watch.n + 1,
            "t": int(now),
            "plan": self.plan,
            "part": part,
            "done": done,
            "of": of,
        }
        payload.update({k: v for k, v in more.items() if v})
        try:
            line = format_watch_line(self.job, kind, payload)
        except (ValueError, TypeError) as exc:
            self._watch.left_out += 1
            if self._watch.left_out <= 3:
                print(f"watch: a line was left out: {exc}", file=sys.stderr, flush=True)
            return None
        self._watch.n += 1
        self.emitted_lines.append(line)
        print(line, file=self.out or sys.stdout, flush=True)
        return line

    def _due(self, kind: str, every: float) -> bool:
        now = self.clock()
        if now - self.last[kind] < every:
            return False
        self.last[kind] = now
        return True

    def tick(
        self,
        part: str,
        done: float,
        of: float,
        num: dict[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> str | None:
        if force:
            self.last["tick"] = -math.inf
        if not self._due("tick", self.tick_s):
            return None
        return self._emit("tick", part, done, of, num=num)

    def state(
        self,
        part: str,
        done: float,
        of: float,
        num: dict[str, Any] | None = None,
        series: dict[str, Sequence[Sequence[float]]] | None = None,
        note: str = "",
        *,
        now: bool = False,
    ) -> str | None:
        if now:
            self.last["state"] = -math.inf
        if not self._due("state", self.state_s):
            return None
        compact_series = (
            {
                k: [[_short_num(x) for x in row] for row in _thin_series_rows(rows)]
                for k, rows in series.items()
            }
            if series
            else None
        )
        return self._emit("state", part, done, of, num=num, series=compact_series, note=note)

    def end(
        self,
        status: str,
        part: str = "end",
        done: float = 1,
        of: float = 1,
        num: dict[str, Any] | None = None,
        note: str = "",
    ) -> str | None:
        return self._emit("end", part, done, of, num=num, note=note, status=status)


# ---------------------------------------------------------------------------
# Lazy Optional Module Loaders (zero top-level third-party imports)
# ---------------------------------------------------------------------------
_OPTIONAL_CACHE: dict[str, Any] = {}


def _try_import(module_name: str) -> Any | None:
    """Lazily import a permitted optional dependency; return None if unavailable."""
    if module_name in _OPTIONAL_CACHE:
        return _OPTIONAL_CACHE[module_name]
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        _OPTIONAL_CACHE[module_name] = None
        return None
    _OPTIONAL_CACHE[module_name] = mod
    return mod


def optional_dependencies_status() -> dict[str, bool]:
    """Report which permitted optional libraries are importable without raising."""
    names = (
        "numpy",
        "scipy",
        "jax",
        "gwsurrogate",
        "jaxnrsur",
        "jaxNRSur",
        "flowMC",
        "numpyro",
        "blackjax",
    )
    out: dict[str, bool] = {}
    for name in names:
        try:
            out[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            out[name] = False
    return out


# ---------------------------------------------------------------------------
# Atomic Disk Persistence (`tmp -> fsync -> os.replace`)
# ---------------------------------------------------------------------------
def atomic_write_json(path: str | Path, payload: Mapping[str, Any], *, scrub_pii: bool = True) -> Path:
    """Atomically persist a JSON document (`write tmp -> flush -> fsync -> os.replace`)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if scrub_pii:
        assert_zero_pii(text, context=dest.name)
    tmp_name = f".{dest.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_path = dest.parent / tmp_name
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        try:
            dir_fd = os.open(str(dest.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return dest


# ---------------------------------------------------------------------------
# Exact IEEE-754 Binary32 Rounding Helper (pure-stdlib fallback without NumPy)
# ---------------------------------------------------------------------------
def _to_f32(x: float) -> float:
    """Round a Python float to exact IEEE-754 binary32 precision."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _vec_to_f32(xs: Sequence[float]) -> list[float]:
    return [struct.unpack("<f", struct.pack("<f", float(v)))[0] for v in xs]


# ---------------------------------------------------------------------------
# Kerr Horizon Area & Growth Ratio (`RING-PLAN.md` Sec. 1 & 4)
# ---------------------------------------------------------------------------
def _normalize_spin_vec(chi: float | Sequence[float]) -> tuple[float, float, float]:
    """Normalize aligned scalar spin or 3-vector spin to `(chi_x, chi_y, chi_z)` and enforce `|chi| <= 1`."""
    if isinstance(chi, (int, float)) and not isinstance(chi, bool):
        vec = (0.0, 0.0, float(chi))
    else:
        seq = list(chi)
        if len(seq) != 3:
            raise ValueError(f"spin vector must have length 3, got {len(seq)}")
        vec = (float(seq[0]), float(seq[1]), float(seq[2]))
    if not all(math.isfinite(c) for c in vec):
        raise ValueError(f"non-finite spin vector: {vec}")
    mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    if mag > 1.0 + 1e-12:
        raise ValueError(f"super-extremal spin magnitude |chi|={mag:.6f} > 1.0")
    if mag > 1.0:
        scale = 1.0 / mag
        vec = (vec[0] * scale, vec[1] * scale, vec[2] * scale)
    return vec


def _spin_magnitude(chi: float | Sequence[float]) -> float:
    vx, vy, vz = _normalize_spin_vec(chi)
    return min(1.0, math.sqrt(vx * vx + vy * vy + vz * vz))


def kerr_area_geom(mass_msun: float, spin: float | Sequence[float]) -> float:
    """Spinning Kerr horizon area `8*pi*M^2*(1 + sqrt(1 - |chi|^2))` in geometric units `[G^2 M_sun^2 / c^4]`."""
    m = float(mass_msun)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError(f"mass_msun must be finite positive, got {mass_msun!r}")
    chi_mag = _spin_magnitude(spin)
    return 8.0 * math.pi * (m * m) * (1.0 + math.sqrt(max(0.0, 1.0 - chi_mag * chi_mag)))


def kerr_area_km2(mass_msun: float, spin: float | Sequence[float]) -> float:
    """Spinning Kerr horizon area in physical `km^2`."""
    return kerr_area_geom(mass_msun, spin) * (G_MSUN_OVER_C2_KM ** 2)


def A_before(
    m1: float,
    chi1: float | Sequence[float],
    m2: float,
    chi2: float | Sequence[float],
    *,
    unit: str = "geom",
) -> float:
    """Sum of progenitor Kerr horizon areas `A_Kerr(m1, chi1) + A_Kerr(m2, chi2)`."""
    if unit == "geom":
        return kerr_area_geom(m1, chi1) + kerr_area_geom(m2, chi2)
    if unit == "km2":
        return kerr_area_km2(m1, chi1) + kerr_area_km2(m2, chi2)
    raise ValueError(f"unsupported area unit {unit!r}; expected 'geom' or 'km2'")


def A_pred(
    m_final: float,
    chi_final: float | Sequence[float],
    *,
    unit: str = "geom",
) -> float:
    """Predicted remnant Kerr horizon area `A_Kerr(M_f, chi_f)`."""
    if unit == "geom":
        return kerr_area_geom(m_final, chi_final)
    if unit == "km2":
        return kerr_area_km2(m_final, chi_final)
    raise ValueError(f"unsupported area unit {unit!r}; expected 'geom' or 'km2'")


def compute_growth_ratio_g(a_before: float, a_after: float, a_predicted: float) -> float:
    """Normalized area growth ratio `g = (A_after - A_before) / (A_pred - A_before)` (`RING-PLAN.md` Sec. 1)."""
    denom = float(a_predicted) - float(a_before)
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError(
            f"invalid growth denominator A_pred - A_before = {denom!r} (must be positive)"
        )
    return (float(a_after) - float(a_before)) / denom


# ---------------------------------------------------------------------------
# Published NR Remnant Fits (`arXiv:1611.00332` UIB2016 and `arXiv:1605.01938` HBR2016)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RemnantPrediction:
    """Predicted BBH merger remnant properties and horizon areas."""

    m1: float
    m2: float
    mass_ratio_q: float
    symmetric_mass_ratio_eta: float
    e_rad_frac: float
    m_final: float
    chi_final: float
    chi_final_signed: float
    a_before_geom: float
    a_pred_geom: float
    a_before_km2: float
    a_pred_km2: float
    delta_a_pred_geom: float
    backend_used: str
    within_nrsur7dq4_domain: bool
    cross_check_hbr2016_chi_f: float | None = None
    cross_check_delta_chi_f: float | None = None


def _canonicalize_binary(
    m1: float,
    m2: float,
    chi1: float | Sequence[float],
    chi2: float | Sequence[float],
) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
    """Enforce positive finite masses, valid Kerr spins, and canonical ordering `m1 >= m2`."""
    fm1, fm2 = float(m1), float(m2)
    if not (math.isfinite(fm1) and math.isfinite(fm2) and fm1 > 0.0 and fm2 > 0.0):
        raise ValueError(f"component masses must be finite positive, got ({m1!r}, {m2!r})")
    v1 = _normalize_spin_vec(chi1)
    v2 = _normalize_spin_vec(chi2)
    if fm2 > fm1:
        return fm2, fm1, v2, v1
    return fm1, fm2, v1, v2


def _uib2016_aligned_erad_and_chif(
    m1: float,
    m2: float,
    chi1_z: float,
    chi2_z: float,
) -> tuple[float, float]:
    """Jimenez-Forteza et al. 2017 (`arXiv:1611.00332`, Phys. Rev. D 95, 064024) 3D UIB2016 fit.

    Expects `m1 >= m2 > 0` and aligned spin components `chi1_z, chi2_z in [-1, 1]`.
    Returns `(E_rad_fraction, chi_f_signed)`.
    """
    mtot = m1 + m2
    u1 = m1 / mtot
    u2 = m2 / mtot
    eta = u1 * u2
    s_tot = (u1 * u1) * chi1_z + (u2 * u2) * chi2_z
    s_hat = s_tot / (u1 * u1 + u2 * u2)
    dchi = chi1_z - chi2_z
    sqrt_1m4eta = math.sqrt(max(0.0, 1.0 - 4.0 * eta))

    # --- Final spin L_orb fit (Sec. III, Tables I-IV of arXiv:1611.00332) ---
    a2, a3, a5 = 3.833, -9.49, 2.513
    lorb_eta = (1.3 * a3 * (eta ** 3) + 5.24 * a2 * (eta ** 2) + 2.0 * math.sqrt(3.0) * eta) / (
        2.88 * a5 * eta + 1.0
    )
    b1, b2, b3, b5 = 1.00096, 0.788, 0.654, 0.840
    f21, f31, f50 = 8.774, 22.83, 1.8805
    # Eq. (11) derivative constraint (`FinalStateUIB2016_spin_derivconstr.tex`)
    f11 = 0.345225 * f21 + 0.0321306 * f31 - 3.66556 * f50 + 7.5397
    f12, f22, f32, f51, f52 = 0.512, -32.1, -154.0, -4.77, 0.0

    def _poly3(f0: float, f1: float, f2: float) -> float:
        f3 = 64.0 - 64.0 * f0 - 16.0 * f1 - 4.0 * f2
        return f0 + f1 * eta + f2 * (eta ** 2) + f3 * (eta ** 3)

    b1e = b1 * _poly3(0.0, f11, f12)
    b2e = b2 * _poly3(0.0, f21, f22)
    b3e = b3 * _poly3(0.0, f31, f32)
    b5e = b5 * _poly3(f50, f51, f52)
    lorb_s = (
        0.00954 * b3e * (s_hat ** 3) + 0.0851 * b2e * (s_hat ** 2) - 0.194 * b1e * s_hat
    ) / (1.0 - 0.579 * b5e * s_hat)

    d10, d11, d20, d30, d31 = 0.322, 9.33, -0.0598, 2.32, -3.26
    a1_spin = d10 * sqrt_1m4eta * (eta ** 2) * (d11 * eta + 1.0)
    a2_spin = d20 * (eta ** 3)
    a3_spin = d30 * sqrt_1m4eta * (eta ** 3) * (d31 * eta + 1.0)
    lorb = lorb_eta + lorb_s + a1_spin * dchi + a2_spin * (dchi ** 2) + a3_spin * s_hat * dchi
    chi_f_aligned = max(-1.0, min(1.0, lorb + s_tot))

    # --- Radiated energy E_rad fit (Sec. IV, Tables VII-X of arXiv:1611.00332) ---
    ea2, ea3, ea4 = 0.5610, -0.847, 3.145
    e_eta = (
        ea4 * (eta ** 4)
        + ea3 * (eta ** 3)
        + ea2 * (eta ** 2)
        + (1.0 - (2.0 * math.sqrt(2.0)) / 3.0) * eta
    )
    eb1, eb2, eb3, eb5 = -0.209, -0.197, -0.159, 2.985
    ef20, ef30, ef50 = 4.27, 31.09, 1.56735
    # Eq. (27) extremal-spin constraint (`FinalStateUIB2016_Erad_derivconstr.tex`)
    ef10 = -0.574752 * ef20 - 0.280958 * ef30 + 64.6408 * ef50 - 88.3165
    ef11, ef21, ef31, ef51 = 15.7, 0.0, -243.6, -0.58

    def _poly2(f0: float, f1: float) -> float:
        f2 = 16.0 - 16.0 * f0 - 4.0 * f1
        return f0 + f1 * eta + f2 * (eta ** 2)

    eb1e = eb1 * _poly2(ef10, ef11)
    eb2e = eb2 * _poly2(ef20, ef21)
    eb3e = eb3 * _poly2(ef30, ef31)
    eb5e = eb5 * _poly2(ef50, ef51)
    e_s_factor = (
        0.128 * eb3e * (s_hat ** 3)
        + 0.211 * eb2e * (s_hat ** 2)
        + 0.346 * eb1e * s_hat
        + 1.0
    ) / (1.0 - 0.212 * eb5e * s_hat)

    ed10, ed11, ed20, ed30, ed31 = -0.098, -3.23, 0.0112, -0.0198, -4.92
    ea1_term = ed10 * sqrt_1m4eta * (eta ** 2) * (ed11 * eta + 1.0)
    ea2_term = ed20 * (eta ** 3)
    ea3_term = ed30 * sqrt_1m4eta * eta * (ed31 * eta + 1.0)
    e_rad = e_eta * e_s_factor + ea1_term * dchi + ea2_term * (dchi ** 2) + ea3_term * s_hat * dchi
    e_rad = max(0.0, min(0.5, e_rad))
    return e_rad, chi_f_aligned


def _hbr2016_final_spin(
    m1: float,
    m2: float,
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> tuple[float, float]:
    """Hofmann, Barausse, & Rezzolla 2016 (`arXiv:1605.01938`, ApJL 825, L19) final spin fit.

    Uses the recommended optimal `n_M = 1, n_J = 2` Table 1 block (6 parameters, `chi^2_red = 0.985`)
    and Eqs. (8)-(16) precessing-spin generalization with angle adjustment `eps_beta = eps_gamma = 0.024`.
    Returns `(chi_f_mag, chi_f_signed_z)`.
    """
    q = m2 / m1  # Convention in arXiv:1605.01938: q = M_2 / M_1 <= 1
    nu = q / ((1.0 + q) ** 2)
    a1_mag = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    a2_mag = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])

    # Adjusted polar angles beta*, gamma* via Eq. (16) second equality (`eps = 0.024`)
    def _adjust_cos(vec: tuple[float, float, float], mag: float) -> float:
        if mag <= 1e-15:
            return 0.0
        cos_th = max(-1.0, min(1.0, vec[2] / mag))
        th = math.acos(cos_th)
        th_adj = max(0.0, min(math.pi, th + 0.024 * math.sin(th)))
        return math.cos(th_adj)

    is_aligned = (abs(v1[0]) + abs(v1[1]) + abs(v2[0]) + abs(v2[1])) <= 1e-14
    cos_b = (v1[2] / a1_mag if a1_mag > 1e-15 else 0.0) if is_aligned else _adjust_cos(v1, a1_mag)
    cos_g = (v2[2] / a2_mag if a2_mag > 1e-15 else 0.0) if is_aligned else _adjust_cos(v2, a2_mag)
    if a1_mag > 1e-15 and a2_mag > 1e-15:
        cos_alpha = max(
            -1.0,
            min(1.0, (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (a1_mag * a2_mag)),
        )
    else:
        cos_alpha = 0.0

    # Table 1 top block (`n_M = 1, n_J = 2`)
    k01, k02, k10, k11, k12, xi = -1.2019, -1.20764, 3.79245, 1.18385, 4.90494, 0.41616
    # Eq. (11) equal-mass nonspinning constraint (`a_fin = 0.68646`)
    k00 = 16.0 * (0.68646 - 0.5 * math.sqrt(3.0) - k10 / 64.0)

    a1_z_eff = a1_mag * cos_b
    a2_z_eff = a2_mag * cos_g
    a_tot = (a1_z_eff + a2_z_eff * (q * q)) / ((1.0 + q) ** 2)
    a_eff = a_tot + xi * nu * (a1_z_eff + a2_z_eff)

    a_clamped = max(-1.0, min(1.0, a_eff))
    z1 = 1.0 + ((1.0 - a_clamped * a_clamped) ** (1.0 / 3.0)) * (
        ((1.0 + a_clamped) ** (1.0 / 3.0)) + ((1.0 - a_clamped) ** (1.0 / 3.0))
    )
    z2 = math.sqrt(3.0 * a_clamped * a_clamped + z1 * z1)
    sgn = 1.0 if a_clamped >= 0.0 else -1.0
    r_isco = 3.0 + z2 - sgn * math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    e_isco = math.sqrt(max(0.0, 1.0 - 2.0 / (3.0 * r_isco)))
    l_isco = (2.0 / (3.0 * math.sqrt(3.0))) * (1.0 + 2.0 * math.sqrt(max(0.0, 3.0 * r_isco - 2.0)))

    poly_nu = (k00 + k01 * a_eff + k02 * (a_eff ** 2)) * nu + (
        k10 + k11 * a_eff + k12 * (a_eff ** 2)
    ) * (nu * nu)
    ell_signed = l_isco - 2.0 * a_tot * (e_isco - 1.0) + poly_nu
    a_fin_z = max(-1.0, min(1.0, a_tot + nu * ell_signed))

    if is_aligned:
        return abs(a_fin_z), a_fin_z

    ell_mag = abs(ell_signed)
    radicand = (
        a1_mag * a1_mag
        + (a2_mag * a2_mag) * (q ** 4)
        + 2.0 * a1_mag * a2_mag * (q ** 2) * cos_alpha
        + 2.0 * (a1_mag * cos_b + a2_mag * (q ** 2) * cos_g) * ell_mag * q
        + (ell_mag * ell_mag) * (q ** 2)
    )
    a_fin_mag = min(1.0, math.sqrt(max(0.0, radicand)) / ((1.0 + q) ** 2))
    return a_fin_mag, a_fin_z


def remnant_predict(
    m1: float,
    m2: float,
    chi1: float | Sequence[float],
    chi2: float | Sequence[float],
    *,
    backend: str = "auto",
) -> RemnantPrediction:
    """Compute remnant `(M_f, chi_f, A_before, A_pred)` from progenitor `(m1, m2, chi1, chi2)`.

    `backend`:
      - `"auto"` / `"uib2016"`: Jimenez-Forteza et al. 2017 (`arXiv:1611.00332`) with Eq. (17)
        in-plane spin augmentation, automatically cross-checked against HBR2016 (`arXiv:1605.01938`).
      - `"hbr2016"`: Hofmann-Barausse-Rezzolla 2016 (`arXiv:1605.01938`) spin + UIB2016 radiated energy.
    """
    cm1, cm2, v1, v2 = _canonicalize_binary(m1, m2, chi1, chi2)
    mtot = cm1 + cm2
    q = cm1 / cm2
    eta = (cm1 * cm2) / (mtot * mtot)
    within_domain = q <= NRSUR7DQ4_MAX_MASS_RATIO

    e_rad_uib, chif_z_uib = _uib2016_aligned_erad_and_chif(cm1, cm2, v1[2], v2[2])
    u1, u2 = cm1 / mtot, cm2 / mtot
    s_perp_x = (u1 * u1) * v1[0] + (u2 * u2) * v2[0]
    s_perp_y = (u1 * u1) * v1[1] + (u2 * u2) * v2[1]
    s_perp_mag = math.sqrt(s_perp_x * s_perp_x + s_perp_y * s_perp_y)
    # Eq. (17) of arXiv:1611.00332: in-plane spin augmentation truncated at Kerr bound 1.0
    chif_mag_uib = min(1.0, math.sqrt(chif_z_uib * chif_z_uib + s_perp_mag * s_perp_mag))

    chif_mag_hbr, chif_z_hbr = _hbr2016_final_spin(cm1, cm2, v1, v2)

    if backend in ("auto", "uib2016"):
        e_rad, chif_mag, chif_signed = e_rad_uib, chif_mag_uib, chif_z_uib
        backend_used = "uib2016"
    elif backend == "hbr2016":
        e_rad, chif_mag, chif_signed = e_rad_uib, chif_mag_hbr, chif_z_hbr
        backend_used = "hbr2016"
    else:
        raise ValueError(f"unknown remnant fit backend {backend!r}")

    m_final = mtot * (1.0 - e_rad)
    a_bef_g = A_before(cm1, v1, cm2, v2, unit="geom")
    a_prd_g = A_pred(m_final, chif_mag, unit="geom")
    scale_km2 = G_MSUN_OVER_C2_KM ** 2

    return RemnantPrediction(
        m1=cm1,
        m2=cm2,
        mass_ratio_q=q,
        symmetric_mass_ratio_eta=eta,
        e_rad_frac=e_rad,
        m_final=m_final,
        chi_final=chif_mag,
        chi_final_signed=chif_signed,
        a_before_geom=a_bef_g,
        a_pred_geom=a_prd_g,
        a_before_km2=a_bef_g * scale_km2,
        a_pred_km2=a_prd_g * scale_km2,
        delta_a_pred_geom=a_prd_g - a_bef_g,
        backend_used=backend_used,
        within_nrsur7dq4_domain=within_domain,
        cross_check_hbr2016_chi_f=chif_mag_hbr,
        cross_check_delta_chi_f=abs(chif_mag - chif_mag_hbr),
    )


def M_f_pred(
    m1: float,
    m2: float,
    chi1: float | Sequence[float],
    chi2: float | Sequence[float],
    *,
    backend: str = "auto",
) -> float:
    """Predicted remnant mass `M_f` in the same mass units as `(m1, m2)`."""
    return remnant_predict(m1, m2, chi1, chi2, backend=backend).m_final


def chi_f_pred(
    m1: float,
    m2: float,
    chi1: float | Sequence[float],
    chi2: float | Sequence[float],
    *,
    backend: str = "auto",
) -> float:
    """Predicted dimensionless remnant Kerr spin magnitude `|chi_f| in [0, 1]`."""
    return remnant_predict(m1, m2, chi1, chi2, backend=backend).chi_final


# ---------------------------------------------------------------------------
# Strict Pre-Merger Windowing Gate (`RING-PLAN.md` Sec. 4)
# ---------------------------------------------------------------------------
class PreMergerWindowError(ValueError):
    """Raised fail-closed whenever pre-merger truncation or zero-fill-in invariants are violated."""


@dataclass(frozen=True)
class PreMergerWindow:
    """Validated pre-merger time-domain window with zero fill-in and strict post-cut truncation."""

    detector: str
    t_model_start_s: float
    t_start_s: float
    t_cut_s: float
    sample_rate_hz: float
    start_index: int
    end_index: int  # exclusive
    n_samples: int
    times_s: tuple[float, ...]
    data: tuple[float, ...]


def compute_safe_premerger_window_bounds(
    *,
    t_peak_s: float,
    m_tot_min_prior_msun: float,
    m_tot_ref_msun: float,
    t_pre_end_s: float | None = None,
    f_start_hz: float = DEFAULT_F_START_HZ,
    max_duration_s: float = MAX_PREMERGER_DURATION_S,
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
) -> dict[str, Any]:
    """Compute fail-closed per-event pre-merger GPS bounds `[t_start_s, t_pre_end_s]` and downsampling rate.

    Enforces ALL NRSur7dq4 domain & duration safety guards simultaneously:
      1. Zero-padding ban across the ENTIRE prior support:
           `t_start_s >= t_peak_s - model_duration_m * m_tot_min_prior_msun * T_MSUN_S`
         (so every posterior draw with `M_tot >= m_tot_min_prior_msun` starts on or before `t_start_s`).
      2. Low-frequency seismic floor (`f_start_hz >= 15.0 Hz`, default `20.0 Hz`, `30.0 Hz` for GW241127):
         limits inspiral lookback to the leading Newtonian chirp time from `f_start_hz`.
      3. Hard duration cap `t_pre_end_s - t_start_s <= max_duration_s` (`<= 4.0 s`) to keep the
         time-domain Toeplitz matrix well-conditioned and RAM bounded.
      4. Clean power-of-2 downsampling rate (`1024 Hz` for heavy systems like GW231123 `M_tot_det >= 150 M_sun`,
         `2048 Hz` for mid-mass, `4096 Hz` for low-mass `M_tot_det < 35 M_sun`).
    """
    if not (
        math.isfinite(t_peak_s)
        and math.isfinite(m_tot_min_prior_msun)
        and m_tot_min_prior_msun > 0.0
        and math.isfinite(m_tot_ref_msun)
        and m_tot_ref_msun >= m_tot_min_prior_msun
        and math.isfinite(max_duration_s)
        and max_duration_s > 0.0
        and math.isfinite(model_duration_m)
        and model_duration_m > 0.0
    ):
        raise PreMergerWindowError("invalid_safe_premerger_window_arguments")
    if not math.isfinite(f_start_hz) or f_start_hz < MIN_SEISMIC_F_START_HZ:
        raise PreMergerWindowError(
            f"premerger_f_start_below_seismic_floor: f_start_hz={f_start_hz} < {MIN_SEISMIC_F_START_HZ} Hz"
        )

    eff_pre_end = float(t_peak_s) if t_pre_end_s is None else float(t_pre_end_s)
    if eff_pre_end > t_peak_s + 1e-12:
        raise PreMergerWindowError(
            f"premerger_end_after_t_peak: t_pre_end_s={eff_pre_end} > t_peak_s={t_peak_s}"
        )

    # 1. NRSur7dq4 domain floor across the entire mass prior (no zero-padding!)
    nrsur_span_s = float(model_duration_m) * float(m_tot_min_prior_msun) * T_MSUN_S
    t_start_nrsur = float(t_peak_s) - nrsur_span_s

    # 2. Newtonian equal-mass chirp time from f_start_hz (upper bound on in-band inspiral duration)
    m_c_s = float(m_tot_ref_msun) * (0.25 ** 0.6) * T_MSUN_S
    t_chirp_s = (5.0 / 256.0) * m_c_s * ((math.pi * m_c_s * float(f_start_hz)) ** (-8.0 / 3.0))
    t_start_fstart = float(t_peak_s) - t_chirp_s

    # 3. Hard duration cap relative to eff_pre_end
    t_start_cap = eff_pre_end - float(max_duration_s)

    t_start_safe = max(t_start_nrsur, t_start_fstart, t_start_cap)
    if eff_pre_end <= t_start_safe:
        raise PreMergerWindowError(
            f"empty_safe_premerger_window: t_start_safe={t_start_safe} >= t_pre_end={eff_pre_end}"
        )

    if m_tot_ref_msun >= 150.0:
        fs_rec = 1024.0
    elif m_tot_ref_msun >= 35.0:
        fs_rec = 2048.0
    else:
        fs_rec = 4096.0

    duration_s = eff_pre_end - t_start_safe
    return {
        "t_peak_s": float(t_peak_s),
        "t_start_s": float(t_start_safe),
        "t_pre_end_s": float(eff_pre_end),
        "duration_s": float(duration_s),
        "nrsur_min_prior_start_s": float(t_start_nrsur),
        "f_start_hz": float(f_start_hz),
        "recommended_premerger_sample_rate_hz": fs_rec,
        "estimated_samples": int(round(duration_s * fs_rec)),
        "zero_padding_guaranteed": True,
    }


def validate_and_slice_premerger_window(
    times_s: Sequence[float],
    data: Sequence[float],
    *,
    t_model_start_s: float,
    t_cut_s: float,
    t_start_s: float | None = None,
    detector: str = "H1",
    min_samples: int = 16,
    tol_s: float = 1e-12,
    reject_post_cut_in_presliced: bool = False,
    t_peak_s: float | None = None,
    m_tot_min_prior_msun: float | None = None,
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
) -> PreMergerWindow:
    """Slice and fail-closed validate a strict pre-merger window `[t_start_s, t_cut_s]`.

    Enforces `RING-PLAN.md` Sec. 4:
      1. `t_start_s >= t_model_start_s` (ZERO zero-padding or artificial fill-in before the
         waveform model starts). If `t_peak_s` and `m_tot_min_prior_msun` are supplied, also
         enforces `t_start_s >= t_peak_s - model_duration_m * m_tot_min_prior_msun * T_MSUN_S`.
      2. Every selected sample satisfies `t_model_start_s - tol <= t <= t_cut_s + tol`.
      3. No sample strictly after `t_cut_s` enters the returned pre-merger window (and when
         `reject_post_cut_in_presliced=True`, fails closed if the supplied array already contains
         any sample after `t_cut_s` or before `t_model_start_s`).
    """
    eff_model_start = float(t_model_start_s)
    if t_peak_s is not None and m_tot_min_prior_msun is not None:
        if not (math.isfinite(t_peak_s) and math.isfinite(m_tot_min_prior_msun) and m_tot_min_prior_msun > 0.0):
            raise PreMergerWindowError("invalid_m_tot_min_prior_msun_or_t_peak")
        prior_floor = float(t_peak_s) - float(model_duration_m) * float(m_tot_min_prior_msun) * T_MSUN_S
        eff_model_start = max(eff_model_start, prior_floor)
    t_model_start_s = eff_model_start
    n_tot = len(times_s)
    if n_tot != len(data) or n_tot < min_samples:
        raise PreMergerWindowError(
            f"invalid time/data length: len(times)={n_tot}, len(data)={len(data)}, min={min_samples}"
        )
    if not (math.isfinite(t_model_start_s) and math.isfinite(t_cut_s)):
        raise PreMergerWindowError("t_model_start_s and t_cut_s must be finite")
    if t_cut_s <= t_model_start_s:
        raise PreMergerWindowError(
            f"empty_or_inverted_model_window: t_cut_s={t_cut_s} <= t_model_start_s={t_model_start_s}"
        )

    t_list = [float(t) for t in times_s]
    d_list = [float(y) for y in data]
    if not all(math.isfinite(t) for t in t_list) or not all(math.isfinite(y) for y in d_list):
        raise PreMergerWindowError("non_finite_time_or_strain_sample")
    for i in range(1, n_tot):
        if t_list[i] <= t_list[i - 1]:
            raise PreMergerWindowError(
                f"non_monotonic_times at index {i}: {t_list[i]} <= {t_list[i - 1]}"
            )

    if reject_post_cut_in_presliced:
        if t_list[0] < t_model_start_s - tol_s:
            raise PreMergerWindowError(
                f"premerger_window_before_model_start: sample t={t_list[0]} < t_model_start={t_model_start_s} "
                "(zero-padding or fill-in before model start is forbidden)"
            )
        if t_list[-1] > t_cut_s + tol_s:
            raise PreMergerWindowError(
                f"post_cut_sample_leak: sample t={t_list[-1]} > t_cut={t_cut_s} entered pre-merger likelihood"
            )

    eff_start = max(t_list[0], t_model_start_s) if t_start_s is None else float(t_start_s)
    if not math.isfinite(eff_start):
        raise PreMergerWindowError("t_start_s must be finite")
    if eff_start < t_model_start_s - tol_s:
        raise PreMergerWindowError(
            f"premerger_window_before_model_start: requested t_start={eff_start} < "
            f"t_model_start={t_model_start_s} (zero-padding/fill-in forbidden)"
        )
    if t_cut_s <= eff_start:
        raise PreMergerWindowError(
            f"empty_or_inverted_premerger_window: t_cut={t_cut_s} <= t_start={eff_start}"
        )

    sel_indices = [
        idx for idx, t in enumerate(t_list) if (eff_start - tol_s) <= t <= (t_cut_s + tol_s)
    ]
    if len(sel_indices) < min_samples:
        raise PreMergerWindowError(
            f"insufficient_premerger_samples: got {len(sel_indices)} < {min_samples} in [{eff_start}, {t_cut_s}]"
        )
    start_idx = sel_indices[0]
    end_idx = sel_indices[-1] + 1
    if end_idx - start_idx != len(sel_indices):
        raise PreMergerWindowError("non_contiguous_premerger_slice")

    sel_t = tuple(t_list[start_idx:end_idx])
    sel_d = tuple(d_list[start_idx:end_idx])
    # Final defense-in-depth invariant check on the sliced window
    if sel_t[0] < t_model_start_s - tol_s:
        raise PreMergerWindowError("premerger_window_before_model_start: post-slice invariant failed")
    if sel_t[-1] > t_cut_s + tol_s:
        raise PreMergerWindowError("post_cut_sample_leak: post-slice invariant failed")

    dt = (sel_t[-1] - sel_t[0]) / float(len(sel_t) - 1)
    sample_rate = 1.0 / dt if dt > 0.0 else 0.0
    return PreMergerWindow(
        detector=detector,
        t_model_start_s=float(t_model_start_s),
        t_start_s=sel_t[0],
        t_cut_s=float(t_cut_s),
        sample_rate_hz=sample_rate,
        start_index=start_idx,
        end_index=end_idx,
        n_samples=len(sel_t),
        times_s=sel_t,
        data=sel_d,
    )


def assert_waveform_covers_premerger_window(
    window_times_s: Sequence[float],
    t_model_start_s: float,
    t_cut_s: float,
    *,
    tol_s: float = 1e-12,
) -> None:
    """Fail closed if any likelihood sample lies before `t_model_start_s` or after `t_cut_s`."""
    if not window_times_s:
        raise PreMergerWindowError("empty_window_times")
    t_min = float(min(window_times_s))
    t_max = float(max(window_times_s))
    if t_min < t_model_start_s - tol_s:
        raise PreMergerWindowError(
            f"premerger_window_before_model_start: window starts at {t_min} < model start {t_model_start_s}"
        )
    if t_max > t_cut_s + tol_s:
        raise PreMergerWindowError(
            f"post_cut_sample_leak: window extends to {t_max} > t_cut {t_cut_s}"
        )


# ---------------------------------------------------------------------------
# Antenna Response & Time Delay (`arXiv:gr-qc/0008066`, Anderson et al. 2001)
# ---------------------------------------------------------------------------
def gmst_rad_from_gps(t_gps: float) -> float:
    """Approximate Greenwich Mean Sidereal Time [rad] from GPS seconds (IAU 2006 / J2000 linear)."""
    # GPS epoch 1980-01-06T00:00:00 UTC -> JD 2444244.5; J2000.0 = JD 2451545.0 (offset 630763200 s - 13 leap s)
    # Using UT1 ~ GPS - 18 s (accurate to < 1 s for modern O1-O5 epochs, sufficient for sky projection)
    jd_ut1 = 2444244.5 + (float(t_gps) - 18.0) / 86400.0
    du = jd_ut1 - 2451545.0
    theta_era = 2.0 * math.pi * ((0.7790572732640 + 1.00273781191135448 * du) % 1.0)
    return theta_era


def detector_antenna_and_delay(
    detector: str,
    ra_rad: float,
    dec_rad: float,
    psi_rad: float,
    t_gps: float,
    *,
    custom_geometry: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
) -> tuple[float, float, float]:
    """Compute `(F_plus, F_cross, time_delay_s)` for detector `detector` per `arXiv:gr-qc/0008066` Sec. IV.

    `time_delay_s` is `t_detector - t_geocenter = m . x_det / c` where `m = -n_source` is the
    unit propagation vector from source toward Earth.
    """
    geom_table = custom_geometry if custom_geometry is not None else DETECTOR_GEOMETRY
    if detector not in geom_table:
        raise ValueError(f"unknown detector {detector!r}; known: {sorted(geom_table)}")
    geom = geom_table[detector]
    vx, vy, vz = (float(geom["vertex_m"][0]), float(geom["vertex_m"][1]), float(geom["vertex_m"][2]))
    nx = (float(geom["n_x"][0]), float(geom["n_x"][1]), float(geom["n_x"][2]))
    ny = (float(geom["n_y"][0]), float(geom["n_y"][1]), float(geom["n_y"][2]))

    gmst = gmst_rad_from_gps(t_gps)
    phi = float(ra_rad) - gmst
    theta = 0.5 * math.pi - float(dec_rad)
    sp, cp = math.sin(phi), math.cos(phi)
    st, ct = math.sin(theta), math.cos(theta)
    spsi, cpsi = math.sin(psi_rad), math.cos(psi_rad)

    # Wave-frame axes X, Y from Eqs. (B4)-(B5) of arXiv:gr-qc/0008066
    x_vec = (
        sp * cpsi - spsi * cp * ct,
        -(cp * cpsi + spsi * sp * ct),
        spsi * st,
    )
    y_vec = (
        -sp * spsi - cpsi * cp * ct,
        cp * spsi - cpsi * sp * ct,
        st * cpsi,
    )
    # Unit vector toward source in Earth-fixed frame: (sin theta cos phi, sin theta sin phi, cos theta)
    # Propagation vector m = -n_source (from source toward Earth), Eq. (4.3) of arXiv:gr-qc/0008066
    m_vec = (-st * cp, -st * sp, -ct)
    dt_s = (m_vec[0] * vx + m_vec[1] * vy + m_vec[2] * vz) / C_LIGHT_M_S

    def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    # Detector tensor D = 0.5*(n_x otimes n_x - n_y otimes n_y) contracted with e_+ and e_x
    nx_x, ny_x = _dot(nx, x_vec), _dot(ny, x_vec)
    nx_y, ny_y = _dot(nx, y_vec), _dot(ny, y_vec)
    f_plus = 0.5 * ((nx_x * nx_x - nx_y * nx_y) - (ny_x * ny_x - ny_y * ny_y))
    f_cross = (nx_x * nx_y) - (ny_x * ny_y)
    return f_plus, f_cross, dt_s


# ---------------------------------------------------------------------------
# Trap 4: Detector Calibration Nuisance Priors (`RING-PLAN.md` Sec. 4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationPrior:
    """Per-detector Gaussian calibration envelope prior `(delta_a, delta_phi)` (Trap 4)."""

    detector: str
    mean_a: float = 0.0
    sigma_a: float = 0.05  # ~5% fractional amplitude calibration envelope
    mean_phi_rad: float = 0.0
    sigma_phi_rad: float = 0.05  # ~0.05 rad (~2.9 deg) phase calibration envelope
    calibration_flag: str = "nominal"  # e.g. "non_nominal_flag_exclude_from_sum" for GW250207 H1

    def validate(self) -> None:
        if not (
            math.isfinite(self.mean_a)
            and math.isfinite(self.sigma_a)
            and self.sigma_a > 0.0
            and math.isfinite(self.mean_phi_rad)
            and math.isfinite(self.sigma_phi_rad)
            and self.sigma_phi_rad > 0.0
        ):
            raise ValueError(f"invalid CalibrationPrior for {self.detector}: {self}")

    def log_prior(self, delta_a: float, delta_phi_rad: float) -> float:
        self.validate()
        za = (float(delta_a) - self.mean_a) / self.sigma_a
        zp = (float(delta_phi_rad) - self.mean_phi_rad) / self.sigma_phi_rad
        return -0.5 * (
            za * za
            + zp * zp
            + 2.0 * math.log(2.0 * math.pi * self.sigma_a * self.sigma_phi_rad)
        )


# ---------------------------------------------------------------------------
# Pre-Merger Inspiral Parameters & Waveform Models (`NRSur7dq4` + 1.5PN Spinning Surrogate)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InspiralParams:
    """Full pre-merger BBH + extrinsic + Trap-4 calibration parameter point."""

    m1_det: float  # Detector-frame primary mass [M_sun]
    m2_det: float  # Detector-frame secondary mass [M_sun]
    chi1z: float = 0.0
    chi2z: float = 0.0
    chi1x: float = 0.0
    chi1y: float = 0.0
    chi2x: float = 0.0
    chi2y: float = 0.0
    d_l_mpc: float = 400.0
    iota: float = 0.4
    phi_ref: float = 0.0
    psi: float = 0.5
    t_c_geo: float = 1126259462.423  # Geocenter peak/merger GPS time [s]
    ra: float = 1.95
    dec: float = -1.27
    # Trap 4 per-detector calibration shifts: detector -> (delta_a, delta_phi_rad)
    cal_shifts: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def total_mass_det(self) -> float:
        return float(self.m1_det) + float(self.m2_det)

    def t_model_start_geo(self, model_duration_m: float = NRSUR7DQ4_START_OFFSET_M) -> float:
        """Earliest geocenter timestamp covered by the model (`t_c_geo - duration_M * M_tot * T_MSUN`)."""
        return float(self.t_c_geo) - float(model_duration_m) * self.total_mass_det() * T_MSUN_S

    def validate(self) -> None:
        if not (
            math.isfinite(self.m1_det)
            and math.isfinite(self.m2_det)
            and self.m1_det > 0.0
            and self.m2_det > 0.0
        ):
            raise ValueError("component masses must be finite positive")
        _normalize_spin_vec((self.chi1x, self.chi1y, self.chi1z))
        _normalize_spin_vec((self.chi2x, self.chi2y, self.chi2z))
        if not (math.isfinite(self.d_l_mpc) and self.d_l_mpc > 0.0):
            raise ValueError("d_l_mpc must be finite positive")
        for val in (self.iota, self.phi_ref, self.psi, self.t_c_geo, self.ra, self.dec):
            if not math.isfinite(val):
                raise ValueError("extrinsic parameters must be finite")


def _pn_inspiral_polarizations_pure(
    times_geo_s: Sequence[float],
    params: InspiralParams,
    *,
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
    t_cut_geo_s: float | None = None,
    t_offset_m: float = 25.0,
    fp32_wave: bool = False,
    strain_scale: float = 1.0,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Clean time-domain 1.5PN spinning-inspiral surrogate (pure Python stdlib).

    Uses TaylorT3 1.5PN phasing (Buonanno et al. 2009 `arXiv:0907.0700` Eq. 3.11) with
    1.5PN spin-orbit phasing (`beta_SO = sum_i ((113/12)*(m_i/M)^2 + (25/4)*eta)*chi_{iz}`,
    Blanchet, Buonanno, & Faye 2006 `arXiv:gr-qc/0605140` Eqs. 12, 16) plus leading `(2,2)`
    and subdominant `(3,3)` mass-asymmetry harmonic.

    Returns `(h_plus, h_cross, h_plus_quad, h_cross_quad)` scaled by `strain_scale`.
    Fails closed if any timestamp precedes `t_model_start_geo` or exceeds `t_cut_geo_s`.
    """
    params.validate()
    t_model_start = params.t_model_start_geo(model_duration_m=model_duration_m)
    t_cut_eff = float(params.t_c_geo) if t_cut_geo_s is None else float(t_cut_geo_s)
    assert_waveform_covers_premerger_window(times_geo_s, t_model_start, t_cut_eff)

    cm1, cm2, v1, v2 = _canonicalize_binary(
        params.m1_det,
        params.m2_det,
        (params.chi1x, params.chi1y, params.chi1z),
        (params.chi2x, params.chi2y, params.chi2z),
    )
    mtot = cm1 + cm2
    u1, u2 = cm1 / mtot, cm2 / mtot
    eta = u1 * u2
    delta_m = (cm1 - cm2) / mtot
    m_sec = mtot * T_MSUN_S
    t_ref = float(params.t_c_geo) + float(t_offset_m) * m_sec

    # Exact 1.5PN spin-orbit parameter beta_SO from arXiv:gr-qc/0605140 Eqs. (12) & (16)
    beta_so = ((113.0 / 12.0) * (u1 * u1) + (25.0 / 4.0) * eta) * v1[2] + (
        (113.0 / 12.0) * (u2 * u2) + (25.0 / 4.0) * eta
    ) * v2[2]
    # Small in-plane precession amplitude modulation parameter chi_p (non-zero for misaligned spins)
    chi1_p = math.hypot(v1[0], v1[1])
    chi2_p = math.hypot(v2[0], v2[1])
    chi_p = max(chi1_p, (u2 * (4.0 * u2 + 3.0 * u1)) / (u1 * (4.0 * u1 + 3.0 * u2)) * chi2_p)

    # Physical quadrupole strain prefactor: 4 * eta * (GM/c^2) / d_L
    amp0 = (4.0 * eta * (mtot * G_MSUN_OVER_C2_M) / (float(params.d_l_mpc) * MPC_M)) * float(strain_scale)
    ci = math.cos(params.iota)
    si = math.sin(params.iota)
    f_plus_inc = 0.5 * (1.0 + ci * ci)
    f_cross_inc = ci
    c1_pn = 3715.0 / 8064.0 + (55.0 / 96.0) * eta
    c15_pn = -0.75 * math.pi + (3.0 / 16.0) * beta_so
    f1_pn = 743.0 / 2688.0 + (11.0 / 32.0) * eta
    f15_pn = -0.3 * math.pi + (3.0 / 40.0) * beta_so

    # Evaluate TaylorT3 powers at t_c_geo: theta = tau^(-1/8) => theta^(-5)=tau^(5/8), theta^(-3)=tau^(3/8), theta^(-2)=tau^(1/4)
    tau_c = max(1e-9, eta * (t_ref - float(params.t_c_geo)) / (5.0 * m_sec))
    tau_c_58 = tau_c ** 0.625
    tau_c_38 = tau_c ** 0.375
    tau_c_14 = tau_c ** 0.25

    hp: list[float] = []
    hx: list[float] = []
    hp_q: list[float] = []
    hx_q: list[float] = []

    if fp32_wave:
        amp0 = _to_f32(amp0)
        f_plus_inc = _to_f32(f_plus_inc)
        f_cross_inc = _to_f32(f_cross_inc)
        c1_pn = _to_f32(c1_pn)
        c15_pn = _to_f32(c15_pn)
        f1_pn = _to_f32(f1_pn)
        f15_pn = _to_f32(f15_pn)
        inv_eta_w = _to_f32(1.0 / eta)
        tau_scale_w = _to_f32(eta / (5.0 * m_sec))
        tau_c_58_w = _to_f32(tau_c_58)
        tau_c_38_w = _to_f32(tau_c_38)
        tau_c_14_w = _to_f32(tau_c_14)
        phi_ref_w = _to_f32(params.phi_ref)
        delta_m_w = _to_f32(delta_m)
        si_w = _to_f32(si)
        chi_p_w = _to_f32(chi_p)
        for t in times_geo_s:
            # Time offset (t_ref - t) kept relative to t_c_geo so FP32 doesn't lose GPS epoch digits
            dt_rel = _to_f32(float(t_ref - float(t)))
            tau = _to_f32(max(1e-9, _to_f32(tau_scale_w * dt_rel)))
            tau_18 = _to_f32(tau ** 0.125)
            tau_14 = _to_f32(tau_18 * tau_18)
            tau_38 = _to_f32(tau_14 * tau_18)
            tau_58 = _to_f32(tau_38 * tau_14)
            # Cancellation-free TaylorT3 phase relative to merger anchor t_c_geo
            phi_orb = _to_f32(
                -inv_eta_w
                * _to_f32(
                    _to_f32(tau_58 - tau_c_58_w)
                    + _to_f32(c1_pn * _to_f32(tau_38 - tau_c_38_w))
                    + _to_f32(c15_pn * _to_f32(tau_14 - tau_c_14_w))
                )
            )
            th2 = _to_f32(1.0 / tau_14)
            th3 = _to_f32(1.0 / tau_38)
            f_dimless = _to_f32(
                (_to_f32(th3 / (8.0 * math.pi)))
                * max(0.05, _to_f32(1.0 + _to_f32(f1_pn * th2) + _to_f32(f15_pn * th3)))
            )
            x_pn = _to_f32((_to_f32(math.pi * f_dimless)) ** (2.0 / 3.0))
            prec_mod = _to_f32(1.0 + _to_f32(0.08 * chi_p_w * math.sin(_to_f32(0.15 * phi_orb))))
            amp = _to_f32(amp0 * x_pn * prec_mod)
            phase22 = _to_f32(_to_f32(2.0 * phi_orb) + phi_ref_w)
            c22, s22 = _to_f32(math.cos(phase22)), _to_f32(math.sin(phase22))
            amp33 = _to_f32(amp * _to_f32(0.35 * delta_m_w * math.sqrt(max(0.0, x_pn)) * si_w))
            phase33 = _to_f32(_to_f32(3.0 * phi_orb) + _to_f32(1.5 * phi_ref_w))
            c33, s33 = _to_f32(math.cos(phase33)), _to_f32(math.sin(phase33))

            hp.append(_to_f32(-amp * f_plus_inc * c22 - amp33 * f_plus_inc * c33))
            hx.append(_to_f32(-amp * f_cross_inc * s22 - amp33 * f_cross_inc * s33))
            hp_q.append(_to_f32(-amp * f_plus_inc * s22 - amp33 * f_plus_inc * s33))
            hx_q.append(_to_f32(amp * f_cross_inc * c22 + amp33 * f_cross_inc * c33))
        return hp, hx, hp_q, hx_q

    inv_eta = 1.0 / eta
    tau_scale = eta / (5.0 * m_sec)
    for t in times_geo_s:
        dt_rel = float(t_ref - float(t))
        tau = max(1e-9, tau_scale * dt_rel)
        tau_18 = tau ** 0.125
        tau_14 = tau_18 * tau_18
        tau_38 = tau_14 * tau_18
        tau_58 = tau_38 * tau_14
        phi_orb = -inv_eta * (
            (tau_58 - tau_c_58)
            + c1_pn * (tau_38 - tau_c_38)
            + c15_pn * (tau_14 - tau_c_14)
        )
        th2 = 1.0 / tau_14
        th3 = 1.0 / tau_38
        f_dimless = (th3 / (8.0 * math.pi)) * max(0.05, 1.0 + f1_pn * th2 + f15_pn * th3)
        x_pn = (math.pi * f_dimless) ** (2.0 / 3.0)
        prec_mod = 1.0 + 0.08 * chi_p * math.sin(0.15 * phi_orb)
        amp = amp0 * x_pn * prec_mod
        phase22 = 2.0 * phi_orb + float(params.phi_ref)
        c22, s22 = math.cos(phase22), math.sin(phase22)
        amp33 = amp * 0.35 * delta_m * math.sqrt(max(0.0, x_pn)) * si
        phase33 = 3.0 * phi_orb + 1.5 * float(params.phi_ref)
        c33, s33 = math.cos(phase33), math.sin(phase33)

        hp.append(-amp * f_plus_inc * c22 - amp33 * f_plus_inc * c33)
        hx.append(-amp * f_cross_inc * s22 - amp33 * f_cross_inc * s33)
        hp_q.append(-amp * f_plus_inc * s22 - amp33 * f_plus_inc * s33)
        hx_q.append(amp * f_cross_inc * c22 + amp33 * f_cross_inc * c33)
    return hp, hx, hp_q, hx_q


def _pn_inspiral_polarizations_array(
    times_geo_s: Any,
    params: InspiralParams,
    *,
    xp: Any,
    dtype: Any,
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
    t_cut_geo_s: float | None = None,
    t_offset_m: float = 25.0,
    strain_scale: float = 1.0,
) -> tuple[Any, Any, Any, Any]:
    """Vectorized NumPy or JAX 1.5PN spinning-inspiral polarizations (zero pure callbacks)."""
    params.validate()
    t_model_start = params.t_model_start_geo(model_duration_m=model_duration_m)
    t_cut_eff = float(params.t_c_geo) if t_cut_geo_s is None else float(t_cut_geo_s)
    # Check bounds on Python floats when concrete (outside JAX tracing)
    if not hasattr(times_geo_s, "aval"):
        t_min = float(xp.min(times_geo_s))
        t_max = float(xp.max(times_geo_s))
        assert_waveform_covers_premerger_window((t_min, t_max), t_model_start, t_cut_eff)

    cm1, cm2, v1, v2 = _canonicalize_binary(
        params.m1_det,
        params.m2_det,
        (params.chi1x, params.chi1y, params.chi1z),
        (params.chi2x, params.chi2y, params.chi2z),
    )
    mtot = cm1 + cm2
    u1, u2 = cm1 / mtot, cm2 / mtot
    eta = u1 * u2
    delta_m = (cm1 - cm2) / mtot
    m_sec = mtot * T_MSUN_S
    t_ref = float(params.t_c_geo) + float(t_offset_m) * m_sec

    beta_so = ((113.0 / 12.0) * (u1 * u1) + (25.0 / 4.0) * eta) * v1[2] + (
        (113.0 / 12.0) * (u2 * u2) + (25.0 / 4.0) * eta
    ) * v2[2]
    chi1_p = math.hypot(v1[0], v1[1])
    chi2_p = math.hypot(v2[0], v2[1])
    chi_p = max(chi1_p, (u2 * (4.0 * u2 + 3.0 * u1)) / (u1 * (4.0 * u1 + 3.0 * u2)) * chi2_p)

    amp0 = dtype((4.0 * eta * (mtot * G_MSUN_OVER_C2_M) / (float(params.d_l_mpc) * MPC_M)) * float(strain_scale))
    ci = math.cos(params.iota)
    si = math.sin(params.iota)
    f_plus_inc = dtype(0.5 * (1.0 + ci * ci))
    f_cross_inc = dtype(ci)
    c1_pn = dtype(3715.0 / 8064.0 + (55.0 / 96.0) * eta)
    c15_pn = dtype(-0.75 * math.pi + (3.0 / 16.0) * beta_so)
    f1_pn = dtype(743.0 / 2688.0 + (11.0 / 32.0) * eta)
    f15_pn = dtype(-0.3 * math.pi + (3.0 / 40.0) * beta_so)

    tau_c = max(1e-9, eta * (t_ref - float(params.t_c_geo)) / (5.0 * m_sec))
    tau_c_58 = dtype(tau_c ** 0.625)
    tau_c_38 = dtype(tau_c ** 0.375)
    tau_c_14 = dtype(tau_c ** 0.25)

    # Subtract t_ref in FP64 first so GPS epoch ~1e9 doesn't wipe out FP32 dt resolution
    dt_rel = xp.asarray(t_ref - times_geo_s, dtype=dtype)
    tau = xp.maximum(dtype(1e-9), dtype(eta / (5.0 * m_sec)) * dt_rel)
    tau_18 = tau ** dtype(0.125)
    tau_14 = tau_18 * tau_18
    tau_38 = tau_14 * tau_18
    tau_58 = tau_38 * tau_14
    phi_orb = -dtype(1.0 / eta) * (
        (tau_58 - tau_c_58) + c1_pn * (tau_38 - tau_c_38) + c15_pn * (tau_14 - tau_c_14)
    )
    th2 = dtype(1.0) / tau_14
    th3 = dtype(1.0) / tau_38
    f_dimless = (th3 / dtype(8.0 * math.pi)) * xp.maximum(
        dtype(0.05), dtype(1.0) + f1_pn * th2 + f15_pn * th3
    )
    x_pn = (dtype(math.pi) * f_dimless) ** dtype(2.0 / 3.0)
    prec_mod = dtype(1.0) + dtype(0.08 * chi_p) * xp.sin(dtype(0.15) * phi_orb)
    amp = amp0 * x_pn * prec_mod
    phase22 = dtype(2.0) * phi_orb + dtype(params.phi_ref)
    c22, s22 = xp.cos(phase22), xp.sin(phase22)
    amp33 = amp * dtype(0.35 * delta_m * si) * xp.sqrt(xp.maximum(dtype(0.0), x_pn))
    phase33 = dtype(3.0) * phi_orb + dtype(1.5 * params.phi_ref)
    c33, s33 = xp.cos(phase33), xp.sin(phase33)

    hp = -amp * f_plus_inc * c22 - amp33 * f_plus_inc * c33
    hx = -amp * f_cross_inc * s22 - amp33 * f_cross_inc * s33
    hp_q = -amp * f_plus_inc * s22 - amp33 * f_plus_inc * s33
    hx_q = amp * f_cross_inc * c22 + amp33 * f_cross_inc * c33
    return hp, hx, hp_q, hx_q


_NRSUR_CACHE: dict[str, Any] = {}
_NRSUR_H5_PATH: str | None = None


class _JaxNrsurJnpComplexShim:
    """Compatibility wrapper replacing bare `complex`/`complexfloating` with concrete JAX complex dtypes."""

    def __init__(self, real_jnp: Any, jax_mod: Any) -> None:
        self._jnp = real_jnp
        self._jax = jax_mod

    def _complex_dtype(self) -> Any:
        return self._jnp.complex128 if getattr(self._jax.config, "jax_enable_x64", False) else self._jnp.complex64

    @property
    def complexfloating(self) -> Any:
        return self._complex_dtype()

    def _normalize_dtype(self, dtype: Any) -> Any:
        if dtype is complex or dtype is self._jnp.complexfloating:
            return self._complex_dtype()
        return dtype

    def zeros(self, shape: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._jnp.zeros(shape, dtype=self._normalize_dtype(dtype), *args, **kwargs)

    def ones(self, shape: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._jnp.ones(shape, dtype=self._normalize_dtype(dtype), *args, **kwargs)

    def empty(self, shape: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._jnp.empty(shape, dtype=self._normalize_dtype(dtype), *args, **kwargs)

    def array(self, obj: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._jnp.array(obj, dtype=self._normalize_dtype(dtype), *args, **kwargs)

    def asarray(self, obj: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._jnp.asarray(obj, dtype=self._normalize_dtype(dtype), *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._jnp, name)


def ensure_jaxnrsur_complex_dtype_shim(jax_nrsur_mod: Any, jax_mod: Any) -> None:
    """Idempotently wrap `jaxnrsur.NRSur7dq4.jnp` so `wigner_d_coefficients` uses concrete JAX complex dtypes."""
    if jax_nrsur_mod is None or jax_mod is None:
        return
    cur_jnp = getattr(jax_nrsur_mod, "jnp", None)
    if cur_jnp is None or isinstance(cur_jnp, _JaxNrsurJnpComplexShim):
        return
    jax_nrsur_mod.jnp = _JaxNrsurJnpComplexShim(jax_mod.numpy, jax_mod)


def set_nrsur7dq4_path(path: str | Path | None) -> None:
    """Configure an explicit local path to `NRSur7dq4.h5` (avoids network downloads)."""
    global _NRSUR_H5_PATH
    resolved = str(Path(path)) if path is not None else None
    if resolved != _NRSUR_H5_PATH:
        _NRSUR_H5_PATH = resolved
        _NRSUR_CACHE.pop("gwsurrogate", None)
        _NRSUR_CACHE.pop("jaxnrsur", None)


def _resolve_nrsur7dq4_h5_path() -> str:
    if _NRSUR_H5_PATH:
        return _NRSUR_H5_PATH
    env_path = os.environ.get("RING_NRSUR7DQ4_H5", "").strip()
    if env_path:
        return env_path
    return "NRSur7dq4"


def load_gwsurrogate_nrsur7dq4(h5_path: str | Path | None = None) -> Any:
    """Lazily load and cache `gwsurrogate` `NRSur7dq4` model from a local HDF5 path or default name."""
    gws = _try_import("gwsurrogate")
    if gws is None:
        raise RuntimeError(
            "NRSur7dq4 backend requires optional MIT `gwsurrogate` + `numpy`; "
            "use backend='pn_inspiral' for offline / pure-stdlib execution."
        )
    target = str(Path(h5_path)) if h5_path is not None else _resolve_nrsur7dq4_h5_path()
    cache_key = f"gwsurrogate::{target}"
    if cache_key not in _NRSUR_CACHE:
        _NRSUR_CACHE[cache_key] = gws.LoadSurrogate(target)
    return _NRSUR_CACHE[cache_key]


def _nrsur7dq4_polarizations(
    times_geo_s: Sequence[float],
    params: InspiralParams,
    *,
    t_cut_geo_s: float | None = None,
    prefer_jax: bool = False,
    strain_scale: float = 1.0,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Evaluate `NRSur7dq4` via lazy MIT `jaxNRSur` or `gwsurrogate` with strict zero fill-in."""
    params.validate()
    cm1, cm2, v1, v2 = _canonicalize_binary(
        params.m1_det,
        params.m2_det,
        (params.chi1x, params.chi1y, params.chi1z),
        (params.chi2x, params.chi2y, params.chi2z),
    )
    q = cm1 / cm2
    if q > NRSUR7DQ4_MAX_MASS_RATIO:
        raise PreMergerWindowError(f"nrsur7dq4_mass_ratio_out_of_range: q={q:.3f} > {NRSUR7DQ4_MAX_MASS_RATIO}")
    mtot = cm1 + cm2
    m_sec = mtot * T_MSUN_S
    t_model_start = params.t_model_start_geo(model_duration_m=NRSUR7DQ4_START_OFFSET_M)
    t_cut_eff = float(params.t_c_geo) if t_cut_geo_s is None else float(t_cut_geo_s)
    assert_waveform_covers_premerger_window(times_geo_s, t_model_start, t_cut_eff)

    if prefer_jax:
        jax_nrsur_mod = _try_import("jaxnrsur.NRSur7dq4")
        jax_mod = _try_import("jax")
        np = _try_import("numpy")
        if jax_nrsur_mod is not None and jax_mod is not None and np is not None and hasattr(jax_nrsur_mod, "NRSur7dq4Model"):
            ensure_jaxnrsur_complex_dtype_shim(jax_nrsur_mod, jax_mod)
            t_arr_m = np.asarray([(float(t) - float(params.t_c_geo)) / m_sec for t in times_geo_s], dtype=np.float64)
            if float(np.min(t_arr_m)) < -NRSUR7DQ4_START_OFFSET_M - 1e-6:
                raise PreMergerWindowError("premerger_window_before_model_start: jaxnrsur domain exceeded")
            if "jaxnrsur" not in _NRSUR_CACHE:
                # If a local NRSur7dq4.h5 sits alongside `.jaxNRSur/NRSur7dq4.h5`, point HOME temporarily for offline load
                h5_target = Path(_resolve_nrsur7dq4_h5_path())
                alt_home = h5_target.parent if (h5_target.parent / ".jaxNRSur" / "NRSur7dq4.h5").is_file() else None
                old_home = os.environ.get("HOME")
                try:
                    if alt_home is not None:
                        os.environ["HOME"] = str(alt_home)
                    _NRSUR_CACHE["jaxnrsur"] = jax_nrsur_mod.NRSur7dq4Model()
                finally:
                    if alt_home is not None:
                        if old_home is None:
                            os.environ.pop("HOME", None)
                        else:
                            os.environ["HOME"] = old_home
            sur_jax = _NRSUR_CACHE["jaxnrsur"]
            jnp = jax_mod.numpy
            f_dtype = jnp.float64 if getattr(jax_mod.config, "jax_enable_x64", False) else jnp.float32
            p_vec = jnp.asarray([q, v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]], dtype=f_dtype)
            hp_j, hx_j = sur_jax.get_waveform_geometric(
                jnp.asarray(t_arr_m, dtype=f_dtype),
                p_vec,
                theta=float(params.iota),
                phi=float(params.phi_ref),
            )
            scale = (mtot * G_MSUN_OVER_C2_M) / (float(params.d_l_mpc) * MPC_M) * float(strain_scale)
            hp_arr = np.asarray(hp_j, dtype=np.float64) * scale
            hx_arr = np.asarray(hx_j, dtype=np.float64) * scale
            hp = [float(x) for x in hp_arr]
            hx = [float(x) for x in hx_arr]
            hp_q = [float(x) for x in hx_arr]
            hx_q = [float(-x) for x in hp_arr]
            return hp, hx, hp_q, hx_q

    np = _try_import("numpy")
    if np is None:
        raise RuntimeError(
            "NRSur7dq4 backend requires optional MIT `gwsurrogate` (or `jaxNRSur`) + `numpy`; "
            "use backend='pn_inspiral' for offline / pure-stdlib execution."
        )
    sur = load_gwsurrogate_nrsur7dq4()
    t_arr_m = np.asarray([(float(t) - float(params.t_c_geo)) / m_sec for t in times_geo_s], dtype=np.float64)
    if float(np.min(t_arr_m)) < -NRSUR7DQ4_START_OFFSET_M - 1e-6:
        raise PreMergerWindowError("premerger_window_before_model_start: nrsur7dq4 domain exceeded")
    _t_sur, h_sur, _dyn = sur(
        q,
        list(v1),
        list(v2),
        times=t_arr_m,
        f_low=0.0,
        inclination=float(params.iota),
        phi_ref=float(params.phi_ref),
        units="dimensionless",
    )
    scale = (mtot * G_MSUN_OVER_C2_M) / (float(params.d_l_mpc) * MPC_M) * float(strain_scale)
    hc = np.asarray(h_sur, dtype=np.complex128) * scale
    hp = [float(x) for x in np.real(hc)]
    hx = [float(-y) for y in np.imag(hc)]
    hp_q = [float(-y) for y in np.imag(hc)]
    hx_q = [float(-x) for x in np.real(hc)]
    return hp, hx, hp_q, hx_q


def evaluate_detector_premerger_waveform(
    times_det_s: Sequence[float],
    params: InspiralParams,
    detector: str,
    *,
    t_cut_det_s: float,
    backend: str = "pn_inspiral",
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
    fp32_wave: bool = False,
    strain_scale: float = 1.0,
    custom_geometry: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
) -> list[float]:
    """Evaluate detector-projected, Trap-4-calibrated pre-merger waveform strictly on `[t_model_start_d, t_cut_d]`.

    Applies:
      - Earth-fixed detector antenna pattern `(F_+, F_x)` and time delay `dt_d` (`arXiv:gr-qc/0008066`).
      - Strict zero fill-in (`t_det >= t_model_start_geo + dt_d`) and strict pre-cut truncation (`t_det <= t_cut_det_s`).
      - Trap-4 time-domain calibration `(1 + delta_a_d) * (h_d cos(delta_phi_d) - h_d_quad sin(delta_phi_d))`.
    """
    f_plus, f_cross, dt_d = detector_antenna_and_delay(
        detector, params.ra, params.dec, params.psi, params.t_c_geo, custom_geometry=custom_geometry
    )
    t_model_start_det = params.t_model_start_geo(model_duration_m=model_duration_m) + dt_d
    assert_waveform_covers_premerger_window(times_det_s, t_model_start_det, float(t_cut_det_s))

    # Map detector arrival times back to geocenter frame: h_det(t_det) = h_geo(t_det - dt_d)
    times_geo = [float(t) - dt_d for t in times_det_s]
    t_cut_geo = float(t_cut_det_s) - dt_d

    if backend == "pn_inspiral":
        hp, hx, hp_q, hx_q = _pn_inspiral_polarizations_pure(
            times_geo,
            params,
            model_duration_m=model_duration_m,
            t_cut_geo_s=t_cut_geo,
            fp32_wave=fp32_wave,
            strain_scale=strain_scale,
        )
    elif backend in ("nrsur7dq4", "jaxnrsur"):
        hp, hx, hp_q, hx_q = _nrsur7dq4_polarizations(
            times_geo,
            params,
            t_cut_geo_s=t_cut_geo,
            prefer_jax=(backend == "jaxnrsur"),
            strain_scale=strain_scale,
        )
        if fp32_wave:
            hp, hx, hp_q, hx_q = _vec_to_f32(hp), _vec_to_f32(hx), _vec_to_f32(hp_q), _vec_to_f32(hx_q)
    else:
        raise ValueError(f"unknown waveform backend {backend!r}")

    delta_a, delta_phi = params.cal_shifts.get(detector, (0.0, 0.0))
    amp_cal = 1.0 + float(delta_a)
    c_phi = math.cos(float(delta_phi))
    s_phi = math.sin(float(delta_phi))

    if fp32_wave:
        fp_w, fx_w = _to_f32(f_plus), _to_f32(f_cross)
        amp_w, cp_w, sp_w = _to_f32(amp_cal), _to_f32(c_phi), _to_f32(s_phi)
        out: list[float] = []
        for a, b, aq, bq in zip(hp, hx, hp_q, hx_q):
            h_raw = _to_f32(_to_f32(fp_w * a) + _to_f32(fx_w * b))
            h_quad = _to_f32(_to_f32(fp_w * aq) + _to_f32(fx_w * bq))
            out.append(_to_f32(amp_w * _to_f32(_to_f32(h_raw * cp_w) - _to_f32(h_quad * sp_w))))
        return out

    return [
        amp_cal * ((f_plus * a + f_cross * b) * c_phi - (f_plus * aq + f_cross * bq) * s_phi)
        for a, b, aq, bq in zip(hp, hx, hp_q, hx_q)
    ]


# ---------------------------------------------------------------------------
# Time-Domain Toeplitz Noise Covariance & Cholesky Whitening (Pure Python + NumPy)
# ---------------------------------------------------------------------------
def build_colored_gw_acf(
    n_samples: int,
    sample_rate_hz: float,
    *,
    sigma_strain: float = 1.0e-21,
    f_low_hz: float = 35.0,
    f_mid_hz: float = 90.0,
    corr_decay_s: float = 0.018,
    white_floor_frac: float = 1.0e-6,
) -> list[float]:
    """Build a physically realistic positive-definite stationary colored GW noise ACF `C(|lag|)`.

    Combines smooth Gaussian-enveloped low-frequency seismic + mid-band thermal coloration with
    a small shot-noise white floor so the resulting `N x N` Toeplitz covariance reproduces realistic
    LIGO-like spectral dynamic range (`cond(C_pre) ~ 10^5 - 10^7`) at physical strain scale `10^{-21}`.
    """
    if n_samples < 2 or sample_rate_hz <= 0.0 or sigma_strain <= 0.0:
        raise ValueError("invalid ACF parameters")
    dt = 1.0 / float(sample_rate_hz)
    var = float(sigma_strain) ** 2
    acf: list[float] = []
    for k in range(n_samples):
        tau = k * dt
        # Sum of two Gaussian-enveloped cosines -> strictly positive-definite Bochner kernel
        # with smooth spectral roll-off mimicking seismic + thermal walls above a shot-noise floor.
        c_low = 0.65 * math.exp(-((tau / corr_decay_s) ** 2)) * math.cos(2.0 * math.pi * f_low_hz * tau)
        c_mid = 0.35 * math.exp(-((tau / (0.8 * corr_decay_s)) ** 2)) * math.cos(2.0 * math.pi * f_mid_hz * tau)
        val = (1.0 - white_floor_frac) * (c_low + c_mid)
        if k == 0:
            val += white_floor_frac
        acf.append(var * val)
    return acf


def toeplitz_matrix_from_acf(acf: Sequence[float]) -> list[list[float]]:
    """Construct symmetric `N x N` Toeplitz covariance matrix from 1D autocovariance `acf`."""
    n = len(acf)
    return [[float(acf[abs(i - j)]) for j in range(n)] for i in range(n)]


def cholesky_lower_pure(matrix: Sequence[Sequence[float]], *, fp32: bool = False) -> list[list[float]]:
    """Pure-Python Cholesky decomposition `A = L L^T` in FP64 or exact IEEE-754 binary32."""
    n = len(matrix)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L[i]
        for j in range(i + 1):
            s = 0.0
            row_j = L[j]
            if fp32:
                for k in range(j):
                    s = _to_f32(s + _to_f32(row_i[k] * row_j[k]))
                diff = _to_f32(_to_f32(matrix[i][j]) - s)
                if i == j:
                    if not math.isfinite(diff) or diff <= 0.0:
                        raise ValueError(f"fp32_cholesky_not_positive_definite at pivot {i}: {diff}")
                    row_i[j] = _to_f32(math.sqrt(diff))
                else:
                    row_i[j] = _to_f32(diff / row_j[j])
            else:
                for k in range(j):
                    s += row_i[k] * row_j[k]
                diff = float(matrix[i][j]) - s
                if i == j:
                    if not math.isfinite(diff) or diff <= 0.0:
                        raise ValueError(f"fp64_cholesky_not_positive_definite at pivot {i}: {diff}")
                    row_i[j] = math.sqrt(diff)
                else:
                    row_i[j] = diff / row_j[j]
    return L


def forward_solve_lower_pure(L: Sequence[Sequence[float]], b: Sequence[float], *, fp32: bool = False) -> list[float]:
    """Solve `L x = b` for lower-triangular `L` in FP64 or exact IEEE-754 binary32."""
    n = len(b)
    x = [0.0] * n
    for i in range(n):
        row_i = L[i]
        s = 0.0
        if fp32:
            for j in range(i):
                s = _to_f32(s + _to_f32(row_i[j] * x[j]))
            x[i] = _to_f32(_to_f32(_to_f32(b[i]) - s) / _to_f32(row_i[i]))
        else:
            for j in range(i):
                s += row_i[j] * x[j]
            x[i] = (float(b[i]) - s) / row_i[i]
    return x


def invert_lower_triangular_pure(L: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute exact FP64 whitening matrix `W = L^{-1}` once on CPU."""
    n = len(L)
    W = [[0.0] * n for _ in range(n)]
    for col in range(n):
        e_col = [1.0 if i == col else 0.0 for i in range(n)]
        sol = forward_solve_lower_pure(L, e_col, fp32=False)
        for row in range(col, n):
            W[row][col] = sol[row]
    return W


@dataclass
class DetectorPreMergerLikelihoodData:
    """Pre-whitened time-domain data bundle for one detector on its validated pre-merger window."""

    window: PreMergerWindow
    strain_scale: float  # 1 / sqrt(C[0,0]) -> maps strain to dimensionless O(1) units
    cholesky_l_fp64: Any  # FP64 lower-triangular Cholesky factor of scaled C_pre
    whitening_w_fp64: Any  # FP64 whitening operator W = L^{-1} factored once on CPU
    whitened_data_fp64: Any  # FP64 d_w = W * (strain_scale * data)
    scaled_cov_fp64: Any  # Scaled covariance C_scaled = (strain_scale^2) * C_pre
    uses_numpy: bool = False


def prepare_detector_premerger_data(
    window: PreMergerWindow,
    acf: Sequence[float],
    *,
    prefer_numpy: bool = True,
) -> DetectorPreMergerLikelihoodData:
    """Factor off-source pre-merger noise covariance `C_pre` ONCE in FP64 on CPU (`RING-PLAN.md` Trap 5 & 6)."""
    if len(acf) < window.n_samples:
        raise ValueError(f"ACF length {len(acf)} < window n_samples {window.n_samples}")
    c0 = float(acf[0])
    if not math.isfinite(c0) or c0 <= 0.0:
        raise ValueError(f"invalid zero-lag noise variance C[0]={c0!r}")
    strain_scale = 1.0 / math.sqrt(c0)
    scaled_acf = [float(acf[k]) / c0 for k in range(window.n_samples)]
    scaled_data = [float(y) * strain_scale for y in window.data]

    np = _try_import("numpy") if prefer_numpy else None
    if np is not None:
        idx = np.arange(window.n_samples)
        acf_arr = np.asarray(scaled_acf, dtype=np.float64)
        cov64 = acf_arr[np.abs(idx[:, None] - idx[None, :])]
        L64 = np.linalg.cholesky(cov64)
        W64 = np.linalg.solve(L64, np.eye(window.n_samples, dtype=np.float64))
        d_arr = np.asarray(scaled_data, dtype=np.float64)
        dw64 = W64 @ d_arr
        return DetectorPreMergerLikelihoodData(
            window=window,
            strain_scale=strain_scale,
            cholesky_l_fp64=L64,
            whitening_w_fp64=W64,
            whitened_data_fp64=dw64,
            scaled_cov_fp64=cov64,
            uses_numpy=True,
        )

    cov64_p = toeplitz_matrix_from_acf(scaled_acf)
    L64_p = cholesky_lower_pure(cov64_p, fp32=False)
    W64_p = invert_lower_triangular_pure(L64_p)
    dw64_p = forward_solve_lower_pure(L64_p, scaled_data, fp32=False)
    return DetectorPreMergerLikelihoodData(
        window=window,
        strain_scale=strain_scale,
        cholesky_l_fp64=L64_p,
        whitening_w_fp64=W64_p,
        whitened_data_fp64=dw64_p,
        scaled_cov_fp64=cov64_p,
        uses_numpy=False,
    )


def compute_premerger_residuals(
    params: InspiralParams,
    detector_bundles: Mapping[str, DetectorPreMergerLikelihoodData],
    *,
    backend: str = "pn_inspiral",
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
    custom_geometry: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
) -> dict[str, list[float]]:
    """Compute exact physical-strain pre-merger residuals `r_pre_d = d_pre_d - h_pre_d(theta_pre)`.

    Passed directly into `ringdown_grid.condition_post_on_pre` / `compute_schur_coupled_g_posterior`
    for exact Trap-1 Schur-complement coupling (`tilde_d_post = d_post - Sigma_21 Sigma_11^{-1} r_pre`).
    """
    if not detector_bundles:
        raise ValueError("detector_bundles must be non-empty")
    residuals: dict[str, list[float]] = {}
    for det_name, bundle in detector_bundles.items():
        win = bundle.window
        assert_waveform_covers_premerger_window(win.times_s, win.t_model_start_s, win.t_cut_s)
        h_phys = evaluate_detector_premerger_waveform(
            win.times_s,
            params,
            det_name,
            t_cut_det_s=win.t_cut_s,
            backend=backend,
            model_duration_m=model_duration_m,
            fp32_wave=False,
            strain_scale=1.0,
            custom_geometry=custom_geometry,
        )
        residuals[det_name] = [float(y) - float(hv) for y, hv in zip(win.data, h_phys)]
    return residuals


def premerger_log_likelihood(
    params: InspiralParams,
    detector_bundles: Mapping[str, DetectorPreMergerLikelihoodData],
    *,
    backend: str = "pn_inspiral",
    precision_mode: str = PRECISION_MODE_FP64,
    model_duration_m: float = NRSUR7DQ4_START_OFFSET_M,
    custom_geometry: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    waveform_eval_hook: Callable[[Sequence[float], InspiralParams, str, float, float], Sequence[float]] | None = None,
) -> float:
    """Compute time-domain truncated pre-merger log-likelihood `-0.5 * sum_d || L_d^{-1} (d_d - h_d) ||^2`.

    Supports:
      - `precision_mode="fp64_required"`: full FP64 whitening + FP64 waveform.
      - `precision_mode="hybrid_fp64_noise_fp32_wave"`: FP64 noise whitening operator `W_d = L_d^{-1}`
        factored once on CPU + scaled `O(1)` FP32 waveform evaluation (Trap 6 L4/G4 mode).
      - `precision_mode="pure_fp32"`: FP32 Cholesky whitening + FP32 waveform + FP32 inner product.
    """
    if not detector_bundles:
        raise ValueError("detector_bundles must be non-empty")
    total_lnl = 0.0
    np = _try_import("numpy")

    for det_name, bundle in detector_bundles.items():
        win = bundle.window
        # Defense-in-depth strict pre-merger window check on every call
        assert_waveform_covers_premerger_window(win.times_s, win.t_model_start_s, win.t_cut_s)
        fp32_wave = precision_mode in (PRECISION_MODE_PURE_FP32, PRECISION_MODE_HYBRID)
        if waveform_eval_hook is not None:
            h_scaled = list(
                waveform_eval_hook(win.times_s, params, det_name, win.t_cut_s, bundle.strain_scale)
            )
        else:
            h_scaled = evaluate_detector_premerger_waveform(
                win.times_s,
                params,
                det_name,
                t_cut_det_s=win.t_cut_s,
                backend=backend,
                model_duration_m=model_duration_m,
                fp32_wave=fp32_wave,
                strain_scale=bundle.strain_scale,
                custom_geometry=custom_geometry,
            )

        if precision_mode == PRECISION_MODE_PURE_FP32:
            if bundle.uses_numpy and np is not None:
                cov32 = np.asarray(bundle.scaled_cov_fp64, dtype=np.float32)
                try:
                    L32 = np.linalg.cholesky(cov32)
                except np.linalg.LinAlgError as exc:
                    raise ValueError(f"pure_fp32_cholesky_failed: {exc}") from exc
                d32 = np.asarray(win.data, dtype=np.float64) * bundle.strain_scale
                r32 = d32.astype(np.float32) - np.asarray(h_scaled, dtype=np.float32)
                # Forward solve in FP32
                w32 = np.linalg.solve(L32, r32).astype(np.float32)
                lnl_d = float(np.float32(-0.5) * np.dot(w32, w32))
            else:
                L32_p = cholesky_lower_pure(bundle.scaled_cov_fp64, fp32=True)
                r32_p = [
                    _to_f32(_to_f32(y * bundle.strain_scale) - _to_f32(hv))
                    for y, hv in zip(win.data, h_scaled)
                ]
                w32_p = forward_solve_lower_pure(L32_p, r32_p, fp32=True)
                sq = 0.0
                for v in w32_p:
                    sq = _to_f32(sq + _to_f32(v * v))
                lnl_d = _to_f32(-0.5 * sq)
            total_lnl += lnl_d
        elif precision_mode in (PRECISION_MODE_HYBRID, PRECISION_MODE_FP64):
            # In hybrid mode, h_scaled was evaluated in FP32 in O(1) units, then whitened with
            # the precomputed FP64 CPU whitening operator W64 and FP64 whitened data d_w64.
            if bundle.uses_numpy and np is not None:
                h64 = np.asarray(h_scaled, dtype=np.float64)
                hw64 = bundle.whitening_w_fp64 @ h64
                res_w = bundle.whitened_data_fp64 - hw64
                total_lnl += float(-0.5 * np.dot(res_w, res_w))
            else:
                W64_p = bundle.whitening_w_fp64
                dw64_p = bundle.whitened_data_fp64
                n = win.n_samples
                sq_sum = 0.0
                for i in range(n):
                    row = W64_p[i]
                    hw_i = 0.0
                    for j in range(i + 1):
                        hw_i += row[j] * float(h_scaled[j])
                    diff = dw64_p[i] - hw_i
                    sq_sum += diff * diff
                total_lnl += -0.5 * sq_sum
        else:
            raise ValueError(f"unknown precision_mode {precision_mode!r}")

    return float(total_lnl)


# ---------------------------------------------------------------------------
# Synthetic Planted Signal Generator (Pure Python / NumPy, Colored Noise)
# ---------------------------------------------------------------------------
def plant_premerger_signal(
    true_params: InspiralParams,
    detectors: Sequence[str] = ("H1", "L1"),
    *,
    sample_rate_hz: float = 1024.0,
    window_duration_s: float = 0.25,
    t_cut_offset_m: float = -10.0,
    sigma_strain: float = 1.0e-21,
    white_floor_frac: float = 1.0e-5,
    seed: int = 20270101,
    backend: str = "pn_inspiral",
    inject_noise: bool = True,
    prefer_numpy: bool = True,
) -> tuple[dict[str, DetectorPreMergerLikelihoodData], dict[str, list[float]]]:
    """Plant a synthetic BBH pre-merger signal into colored Gaussian noise across `detectors`.

    Returns `(detector_bundles, acf_by_detector)` with every window strictly obeying
    `t_model_start <= t <= t_cut` (zero fill-in, zero post-cut samples).
    """
    true_params.validate()
    rng = random.Random(seed)
    n_samples = max(32, int(round(window_duration_s * sample_rate_hz)))
    dt = 1.0 / float(sample_rate_hz)
    m_sec = true_params.total_mass_det() * T_MSUN_S
    t_cut_geo = float(true_params.t_c_geo) + float(t_cut_offset_m) * m_sec
    t_model_start_geo = true_params.t_model_start_geo()
    # Start window no earlier than t_model_start_geo (zero fill-in!)
    t_start_geo = max(t_model_start_geo, t_cut_geo - (n_samples - 1) * dt)
    eff_n = int(math.floor((t_cut_geo - t_start_geo) / dt)) + 1
    if eff_n < 16:
        raise PreMergerWindowError(f"planted window too short after zero-fill-in clamp: {eff_n}")

    acf = build_colored_gw_acf(
        eff_n,
        sample_rate_hz,
        sigma_strain=sigma_strain,
        white_floor_frac=white_floor_frac,
    )
    np = _try_import("numpy") if prefer_numpy else None
    if np is not None:
        idx = np.arange(eff_n)
        acf_arr = np.asarray(acf, dtype=np.float64)
        L_noise = np.linalg.cholesky(acf_arr[np.abs(idx[:, None] - idx[None, :])])
    else:
        L_noise = cholesky_lower_pure(toeplitz_matrix_from_acf(acf), fp32=False)

    bundles: dict[str, DetectorPreMergerLikelihoodData] = {}
    acfs: dict[str, list[float]] = {}
    for det in detectors:
        _fp, _fx, dt_d = detector_antenna_and_delay(
            det, true_params.ra, true_params.dec, true_params.psi, true_params.t_c_geo
        )
        t_cut_d = t_cut_geo + dt_d
        t_model_start_d = t_model_start_geo + dt_d
        t_start_d = t_start_geo + dt_d
        times_d = [t_start_d + k * dt for k in range(eff_n)]
        signal_d = evaluate_detector_premerger_waveform(
            times_d,
            true_params,
            det,
            t_cut_det_s=t_cut_d,
            backend=backend,
            fp32_wave=False,
            strain_scale=1.0,
        )
        if inject_noise:
            z = [rng.gauss(0.0, 1.0) for _ in range(eff_n)]
            if np is not None:
                noise_d = (L_noise @ np.asarray(z, dtype=np.float64)).tolist()
            else:
                noise_d = [
                    sum(L_noise[i][j] * z[j] for j in range(i + 1)) for i in range(eff_n)
                ]
            data_d = [s + n for s, n in zip(signal_d, noise_d)]
        else:
            data_d = list(signal_d)

        win = validate_and_slice_premerger_window(
            times_d,
            data_d,
            t_model_start_s=t_model_start_d,
            t_cut_s=t_cut_d,
            t_start_s=t_start_d,
            detector=det,
            reject_post_cut_in_presliced=True,
        )
        bundles[det] = prepare_detector_premerger_data(win, acf, prefer_numpy=prefer_numpy)
        acfs[det] = list(acf)
    return bundles, acfs


# ---------------------------------------------------------------------------
# Trap 6: 32-bit vs 64-bit Likelihood Verifier (`RING-PLAN.md` Sec. 4 Trap 6)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Trap6VerificationResult:
    """Result of the 20-signal Trap 6 FP32-vs-FP64 (and hybrid) likelihood precision gate."""

    n_signals: int
    threshold: float
    max_abs_delta_pure_fp32: float | None
    pure_fp32_ok: bool
    pure_fp32_failure_reason: str | None
    max_abs_delta_hybrid: float | None
    hybrid_ok: bool
    hybrid_failure_reason: str | None
    selected_mode: str
    gate_ok: bool
    per_signal_deltas_fp32: tuple[float | None, ...]
    per_signal_deltas_hybrid: tuple[float | None, ...]


def verify_fp32_vs_fp64_likelihood(
    *,
    n_signals: int = TRAP6_MIN_PLANTED_SIGNALS,
    threshold: float = TRAP6_DELTA_LNL_THRESHOLD,
    sample_rate_hz: float = 512.0,
    window_duration_s: float = 0.20,
    white_floor_frac: float = 3.0e-5,
    seed: int = 20270106,
    backend: str = "pn_inspiral",
    strict_min_signals: bool = True,
    prefer_numpy: bool = True,
    degraded_wave_quant_bits: int | None = None,
) -> Trap6VerificationResult:
    """Run Trap 6 (`RING-PLAN.md` Sec. 4): compare FP64 CPU vs pure-FP32 and hybrid FP64-noise + FP32-wave.

    Across `n_signals` (minimum 20 in strict mode) planted BBH signals in colored noise:
      - Evaluates exact FP64 CPU log-likelihood `lnL_64`.
      - Evaluates pure-FP32 log-likelihood `lnL_32` (Cholesky + whitening + waveform in FP32).
      - Evaluates hybrid log-likelihood `lnL_hybrid` (FP64 noise whitening `W = L^{-1}` factored once
        on CPU + `O(1)` scaled FP32 waveform evaluation).
      - Selects `pure_fp32` if `max |lnL_32 - lnL_64| < threshold`; otherwise falls back automatically
        to `hybrid_fp64_noise_fp32_wave` and checks `max |lnL_hybrid - lnL_64| < threshold`.
      - Fails closed (`gate_ok=False`, `selected_mode="fp64_required"`) if neither passes `< threshold`.
      - Optional `degraded_wave_quant_bits` allows negative-control tests to inject a precision mutant
        (e.g., 10-bit quantization simulating coarse low-precision arithmetic) and confirm fail-closed detection.
    """
    if strict_min_signals and n_signals < TRAP6_MIN_PLANTED_SIGNALS:
        raise ValueError(
            f"Trap 6 requires at least {TRAP6_MIN_PLANTED_SIGNALS} planted signals, got {n_signals}"
        )
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"threshold must be finite positive, got {threshold!r}")

    rng = random.Random(seed)
    deltas_fp32: list[float | None] = []
    deltas_hybrid: list[float | None] = []
    fp32_err: str | None = None
    hybrid_err: str | None = None

    def _make_degraded_hook(bits: int) -> Callable[[Sequence[float], InspiralParams, str, float, float], Sequence[float]]:
        levels = float(1 << bits)

        def _hook(
            times_det_s: Sequence[float],
            p: InspiralParams,
            det: str,
            t_cut_d: float,
            s_scale: float,
        ) -> Sequence[float]:
            raw = evaluate_detector_premerger_waveform(
                times_det_s, p, det, t_cut_det_s=t_cut_d, backend=backend, fp32_wave=True, strain_scale=s_scale
            )
            peak = max((abs(v) for v in raw), default=1.0)
            step = max(peak / levels, 1e-30)
            return [round(v / step) * step for v in raw]

        return _hook

    mutant_hook = _make_degraded_hook(degraded_wave_quant_bits) if degraded_wave_quant_bits is not None else None

    for idx in range(n_signals):
        m1 = rng.uniform(22.0, 55.0)
        m2 = m1 * rng.uniform(0.35, 1.0)
        chi1z = rng.uniform(-0.75, 0.75)
        chi2z = rng.uniform(-0.75, 0.75)
        d_l = rng.uniform(220.0, 850.0)
        true_p = InspiralParams(
            m1_det=m1,
            m2_det=m2,
            chi1z=chi1z,
            chi2z=chi2z,
            d_l_mpc=d_l,
            iota=rng.uniform(0.15, 2.95),
            phi_ref=rng.uniform(0.0, 2.0 * math.pi),
            psi=rng.uniform(0.0, math.pi),
            t_c_geo=1126259462.423 + idx * 17.3,
            ra=rng.uniform(0.0, 2.0 * math.pi),
            dec=math.asin(rng.uniform(-0.95, 0.95)),
            cal_shifts={
                "H1": (rng.gauss(0.0, 0.03), rng.gauss(0.0, 0.03)),
                "L1": (rng.gauss(0.0, 0.03), rng.gauss(0.0, 0.03)),
            },
        )
        bundles, _acfs = plant_premerger_signal(
            true_p,
            detectors=("H1", "L1"),
            sample_rate_hz=sample_rate_hz,
            window_duration_s=window_duration_s,
            t_cut_offset_m=-10.0,
            white_floor_frac=white_floor_frac,
            seed=seed + 1000 + idx,
            backend=backend,
            inject_noise=True,
            prefer_numpy=prefer_numpy,
        )
        # Evaluate at slightly perturbed trial point (representative MCMC draw near truth)
        trial_p = dataclasses.replace(
            true_p,
            m1_det=true_p.m1_det * (1.0 + rng.gauss(0.0, 0.015)),
            m2_det=true_p.m2_det * (1.0 + rng.gauss(0.0, 0.015)),
            chi1z=max(-0.95, min(0.95, true_p.chi1z + rng.gauss(0.0, 0.04))),
            phi_ref=(true_p.phi_ref + rng.gauss(0.0, 0.05)) % (2.0 * math.pi),
        )

        lnl_64 = premerger_log_likelihood(
            trial_p, bundles, backend=backend, precision_mode=PRECISION_MODE_FP64
        )

        # 1) Pure FP32
        try:
            lnl_32 = premerger_log_likelihood(
                trial_p,
                bundles,
                backend=backend,
                precision_mode=PRECISION_MODE_PURE_FP32,
                waveform_eval_hook=mutant_hook,
            )
            if not math.isfinite(lnl_32):
                deltas_fp32.append(None)
                fp32_err = fp32_err or f"signal_{idx}_non_finite_fp32"
            else:
                deltas_fp32.append(abs(lnl_32 - lnl_64))
        except Exception as exc:
            deltas_fp32.append(None)
            fp32_err = fp32_err or f"signal_{idx}:{exc}"

        # 2) Hybrid FP64-noise + FP32-waveform
        try:
            lnl_hyb = premerger_log_likelihood(
                trial_p,
                bundles,
                backend=backend,
                precision_mode=PRECISION_MODE_HYBRID,
                waveform_eval_hook=mutant_hook,
            )
            if not math.isfinite(lnl_hyb):
                deltas_hybrid.append(None)
                hybrid_err = hybrid_err or f"signal_{idx}_non_finite_hybrid"
            else:
                deltas_hybrid.append(abs(lnl_hyb - lnl_64))
        except Exception as exc:
            deltas_hybrid.append(None)
            hybrid_err = hybrid_err or f"signal_{idx}:{exc}"

    fp32_valid = [d for d in deltas_fp32 if d is not None]
    hyb_valid = [d for d in deltas_hybrid if d is not None]
    max_fp32 = max(fp32_valid) if (len(fp32_valid) == n_signals) else None
    max_hyb = max(hyb_valid) if (len(hyb_valid) == n_signals) else None

    pure_fp32_ok = max_fp32 is not None and math.isfinite(max_fp32) and max_fp32 < threshold
    hybrid_ok = max_hyb is not None and math.isfinite(max_hyb) and max_hyb < threshold

    if pure_fp32_ok:
        selected = PRECISION_MODE_PURE_FP32
        gate_ok = True
    elif hybrid_ok:
        selected = PRECISION_MODE_HYBRID
        gate_ok = True
    else:
        selected = PRECISION_MODE_FP64
        gate_ok = False

    return Trap6VerificationResult(
        n_signals=n_signals,
        threshold=threshold,
        max_abs_delta_pure_fp32=max_fp32,
        pure_fp32_ok=pure_fp32_ok,
        pure_fp32_failure_reason=fp32_err
        if fp32_err is not None
        else (None if pure_fp32_ok else f"max_abs_delta_fp32={max_fp32:.6g} >= {threshold}"),
        max_abs_delta_hybrid=max_hyb,
        hybrid_ok=hybrid_ok,
        hybrid_failure_reason=hybrid_err
        if hybrid_err is not None
        else (None if hybrid_ok else f"max_abs_delta_hybrid={max_hyb:.6g} >= {threshold}"),
        selected_mode=selected,
        gate_ok=gate_ok,
        per_signal_deltas_fp32=tuple(deltas_fp32),
        per_signal_deltas_hybrid=tuple(deltas_hybrid),
    )


# ---------------------------------------------------------------------------
# Pre-Merger Posterior Parameterization (Trap 2 Sky + Trap 4 Calibration)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreMergerSamplerConfig:
    """Configuration for checkpointed pre-merger Bayesian sampling."""

    run_id: str = "ring-plant-01"
    plan_commit: str = "ed9ef04"
    backend: str = "pn_inspiral"
    sampler: str = "adaptive_mcmc"  # "adaptive_mcmc", "jax_nuts", "blackjax", "auto"
    precision_mode: str = PRECISION_MODE_HYBRID
    sky_mode: str = SKY_MODE_FIXED_CATALOG
    sample_calibration: bool = True
    n_chains: int = 2
    n_steps: int = 600
    burn_in: int = 200
    thin: int = 2
    seed: int = 20270101
    ckpt_minutes: float = 30.0
    ckpt_every_steps: int | None = None
    remnant_backend: str = "uib2016"

    def validate(self) -> None:
        if self.sky_mode not in VALID_SKY_MODES:
            raise ValueError(f"invalid sky_mode {self.sky_mode!r}; expected one of {sorted(VALID_SKY_MODES)}")
        if self.n_chains < 1 or self.n_steps < 10:
            raise ValueError("n_chains must be >= 1 and n_steps >= 10")
        if self.burn_in < 0 or self.burn_in >= self.n_steps:
            raise ValueError("burn_in must satisfy 0 <= burn_in < n_steps")
        if self.thin < 1:
            raise ValueError("thin must be >= 1")
        if self.ckpt_minutes <= 0.0:
            raise ValueError("ckpt_minutes must be > 0")

    def config_hash(self) -> str:
        payload = {
            "backend": self.backend,
            "sampler": self.sampler,
            "precision_mode": self.precision_mode,
            "sky_mode": self.sky_mode,
            "sample_calibration": self.sample_calibration,
            "n_chains": self.n_chains,
            "n_steps": self.n_steps,
            "burn_in": self.burn_in,
            "thin": self.thin,
            "seed": self.seed,
            "remnant_backend": self.remnant_backend,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _encode_rng_state(state: tuple[Any, ...]) -> list[Any]:
    """Convert `random.Random.getstate()` tuple into a strict JSON-serializable nested list."""
    version, internal_tuple, gauss_next = state
    return [int(version), [int(x) for x in internal_tuple], None if gauss_next is None else float(gauss_next)]


def _decode_rng_state(encoded: Sequence[Any]) -> tuple[Any, ...]:
    """Reconstruct exact `random.Random.setstate(...)` tuple from JSON checkpoint."""
    if len(encoded) != 3:
        raise ValueError("corrupted rng_state in checkpoint")
    return (int(encoded[0]), tuple(int(x) for x in encoded[1]), encoded[2])


def _active_param_spec(
    detectors: Sequence[str],
    sky_mode: str,
    sample_calibration: bool,
) -> tuple[list[str], list[float]]:
    """Return `(param_names, initial_step_sigmas)` for the pre-merger sampler."""
    names = ["m1_det", "m2_det", "chi1z", "chi2z", "d_l_mpc", "iota", "phi_ref", "psi", "dt_c_ms"]
    scales = [0.35, 0.35, 0.04, 0.04, 15.0, 0.05, 0.06, 0.06, 0.15]
    if sky_mode == SKY_MODE_FREE_PREMERGER:
        names.extend(["ra", "dec"])
        scales.extend([0.05, 0.05])
    if sample_calibration:
        for det in sorted(detectors):
            names.extend([f"delta_a_{det}", f"delta_phi_{det}"])
            scales.extend([0.015, 0.015])
    return names, scales


def _vector_to_params(
    vec: Sequence[float],
    names: Sequence[str],
    anchor: InspiralParams,
    detectors: Sequence[str],
) -> InspiralParams:
    kv = dict(zip(names, vec))
    cal: dict[str, tuple[float, float]] = dict(anchor.cal_shifts)
    for det in detectors:
        ka, kp = f"delta_a_{det}", f"delta_phi_{det}"
        if ka in kv or kp in kv:
            base_a, base_p = cal.get(det, (0.0, 0.0))
            cal[det] = (float(kv.get(ka, base_a)), float(kv.get(kp, base_p)))
    return InspiralParams(
        m1_det=float(kv["m1_det"]),
        m2_det=float(kv["m2_det"]),
        chi1z=float(kv["chi1z"]),
        chi2z=float(kv["chi2z"]),
        chi1x=anchor.chi1x,
        chi1y=anchor.chi1y,
        chi2x=anchor.chi2x,
        chi2y=anchor.chi2y,
        d_l_mpc=float(kv["d_l_mpc"]),
        iota=float(kv["iota"]),
        phi_ref=float(kv["phi_ref"]),
        psi=float(kv["psi"]),
        t_c_geo=float(anchor.t_c_geo) + 1.0e-3 * float(kv["dt_c_ms"]),
        ra=float(kv.get("ra", anchor.ra)),
        dec=float(kv.get("dec", anchor.dec)),
        cal_shifts=cal,
    )


def _params_to_vector(
    p: InspiralParams,
    names: Sequence[str],
    anchor: InspiralParams,
) -> list[float]:
    out: list[float] = []
    for nm in names:
        if nm == "m1_det":
            out.append(float(p.m1_det))
        elif nm == "m2_det":
            out.append(float(p.m2_det))
        elif nm == "chi1z":
            out.append(float(p.chi1z))
        elif nm == "chi2z":
            out.append(float(p.chi2z))
        elif nm == "d_l_mpc":
            out.append(float(p.d_l_mpc))
        elif nm == "iota":
            out.append(float(p.iota))
        elif nm == "phi_ref":
            out.append(float(p.phi_ref))
        elif nm == "psi":
            out.append(float(p.psi))
        elif nm == "dt_c_ms":
            out.append((float(p.t_c_geo) - float(anchor.t_c_geo)) * 1.0e3)
        elif nm == "ra":
            out.append(float(p.ra))
        elif nm == "dec":
            out.append(float(p.dec))
        elif nm.startswith("delta_a_"):
            det = nm[len("delta_a_") :]
            out.append(float(p.cal_shifts.get(det, (0.0, 0.0))[0]))
        elif nm.startswith("delta_phi_"):
            det = nm[len("delta_phi_") :]
            out.append(float(p.cal_shifts.get(det, (0.0, 0.0))[1]))
        else:
            raise ValueError(f"unknown parameter name {nm!r}")
    return out


def _premerger_log_prior(
    p: InspiralParams,
    anchor: InspiralParams,
    *,
    sky_mode: str,
    cal_priors: Mapping[str, CalibrationPrior],
    max_mass_ratio: float = NRSUR7DQ4_MAX_MASS_RATIO,
) -> float:
    """Physical pre-merger log-prior over masses, spins, distance, angles, Trap 2 sky, and Trap 4 calibration."""
    # Mass bounds: >= 5 M_sun (RING-PLAN.md Sec. 3), m1 >= m2, q <= 6
    if p.m1_det < 5.0 or p.m2_det < 5.0 or p.m1_det > 300.0 or p.m2_det > 300.0:
        return -math.inf
    if p.m2_det > p.m1_det:
        return -math.inf
    if (p.m1_det / p.m2_det) > max_mass_ratio:
        return -math.inf
    # Kerr spin bounds
    if abs(p.chi1z) >= 0.99 or abs(p.chi2z) >= 0.99:
        return -math.inf
    # Extrinsic bounds
    if p.d_l_mpc < 10.0 or p.d_l_mpc > 10_000.0:
        return -math.inf
    if p.iota <= 0.0 or p.iota >= math.pi:
        return -math.inf
    if abs(p.t_c_geo - anchor.t_c_geo) > 0.05:
        return -math.inf

    # Volumetric d_L^2 prior + isotropic inclination sin(iota)
    lp = 2.0 * math.log(p.d_l_mpc) + math.log(max(1e-12, math.sin(p.iota)))

    # Trap 2: isotropic sky prior p(ra, dec) propto cos(dec) when sampling sky from pre-merger half
    if sky_mode == SKY_MODE_FREE_PREMERGER:
        if p.dec <= -0.5 * math.pi or p.dec >= 0.5 * math.pi:
            return -math.inf
        lp += math.log(max(1e-12, math.cos(p.dec)))

    # Trap 4: Gaussian calibration envelopes
    for det, cprior in cal_priors.items():
        da, dphi = p.cal_shifts.get(det, (0.0, 0.0))
        if abs(da) > 0.5 or abs(dphi) > 1.0:
            return -math.inf
        lp += cprior.log_prior(da, dphi)
    return lp


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty sample list for quantile")
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_1d(vals: Sequence[float]) -> dict[str, float]:
    s = sorted(float(v) for v in vals)
    mean = sum(s) / len(s)
    var = sum((x - mean) ** 2 for x in s) / max(1, len(s) - 1)
    return {
        "mean": mean,
        "std": math.sqrt(max(0.0, var)),
        "q05": _quantile(s, 0.05),
        "q50": _quantile(s, 0.50),
        "q95": _quantile(s, 0.95),
    }


@dataclass
class PreMergerInferenceResult:
    """Posterior summary and sample trace from checkpointed pre-merger inference."""

    run_id: str
    plan_commit: str
    config_hash: str
    sampler_used: str
    waveform_backend: str
    precision_mode: str
    sky_mode: str
    sky_shared_with_full_imr_disclosure: bool
    calibration_sampled: bool
    steps_completed: int
    total_steps: int
    n_chains: int
    acceptance_rate: float
    wall_seconds: float
    likelihood_evals: int
    posterior_samples: list[dict[str, float]]
    remnant_summary: dict[str, dict[str, float]]
    checkpoint_path: str | None = None
    resumed_from_step: int = 0
    checkpoint_saves: int = 0


def _try_jax_blackjax_or_numpyro_available(requested: str) -> str | None:
    """Check whether a permitted JAX sampler (`numpyro` or `blackjax`, native JAX ops only) is ready."""
    if requested == "adaptive_mcmc":
        return None
    jax = _try_import("jax")
    if jax is None:
        return None
    if requested in ("jax_nuts", "numpyro", "auto") and _try_import("numpyro") is not None:
        return "numpyro"
    if requested in ("blackjax", "auto") and _try_import("blackjax") is not None:
        return "blackjax"
    return None


def _run_jax_hmc_sampler(
    detector_bundles: Mapping[str, DetectorPreMergerLikelihoodData],
    anchor: InspiralParams,
    cal_priors: Mapping[str, CalibrationPrior],
    config: PreMergerSamplerConfig,
    watch: RingWatchEmitter | None,
) -> PreMergerInferenceResult | None:
    """Run differentiable JAX/BlackJAX RMH pre-merger sampler on GPU/CPU when installed.

    Uses native `jax.numpy` array operations only (no host-side Python callbacks) so the
    entire log-posterior is JIT-compilable and reverse-mode differentiable on Colab L4/A100.
    Returns `None` if JAX/BlackJAX cannot execute the requested backend (caller falls back cleanly).
    """
    if config.backend != "pn_inspiral":
        return None
    jax = _try_import("jax")
    blackjax = _try_import("blackjax")
    np = _try_import("numpy")
    if jax is None or blackjax is None or np is None:
        return None

    jnp = jax.numpy
    t0 = time.perf_counter()
    detectors = sorted(detector_bundles.keys())
    names, scales = _active_param_spec(detectors, config.sky_mode, config.sample_calibration)
    wave_dtype = jnp.float32 if config.precision_mode in (PRECISION_MODE_PURE_FP32, PRECISION_MODE_HYBRID) else jnp.float64

    # Pre-stage FP64 whitening matrices, detector geometry, and detector timestamps onto JAX device once
    gmst = gmst_rad_from_gps(anchor.t_c_geo)
    jax_det_data: list[tuple[str, Any, Any, Any, float, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    for det in detectors:
        b = detector_bundles[det]
        geom = DETECTOR_GEOMETRY[det]
        times_det = jnp.asarray(b.window.times_s, dtype=jnp.float64)
        W64 = jnp.asarray(b.whitening_w_fp64, dtype=jnp.float64)
        dw64 = jnp.asarray(b.whitened_data_fp64, dtype=jnp.float64)
        jax_det_data.append(
            (det, times_det, W64, dw64, float(b.strain_scale), geom["vertex_m"], geom["n_x"], geom["n_y"])
        )

    # Build pure-JAX log-posterior for BlackJAX RMH (zero Python callbacks!)
    def _logprob_jax(theta: Any) -> Any:
        m1, m2, chi1z, chi2z, d_l, iota, phi_ref, psi, dt_c_ms = (
            theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6], theta[7], theta[8]
        )
        if config.sky_mode == SKY_MODE_FREE_PREMERGER:
            ra_eff = theta[9]
            dec_eff = theta[10]
            sky_valid = (dec_eff > -0.5 * jnp.pi) & (dec_eff < 0.5 * jnp.pi)
            lp_sky = jnp.log(jnp.maximum(1e-12, jnp.cos(dec_eff)))
            cal_offset = 11
        else:
            ra_eff = jnp.asarray(anchor.ra, dtype=jnp.float64)
            dec_eff = jnp.asarray(anchor.dec, dtype=jnp.float64)
            sky_valid = jnp.asarray(True)
            lp_sky = jnp.asarray(0.0, dtype=jnp.float64)
            cal_offset = 9

        valid = (
            (m1 >= 5.0) & (m2 >= 5.0) & (m1 <= 300.0) & (m2 <= 300.0) & (m1 >= m2)
            & ((m1 / jnp.maximum(m2, 1e-6)) <= NRSUR7DQ4_MAX_MASS_RATIO)
            & (jnp.abs(chi1z) < 0.99) & (jnp.abs(chi2z) < 0.99)
            & (d_l >= 10.0) & (d_l <= 10000.0) & (iota > 0.0) & (iota < jnp.pi)
            & (jnp.abs(dt_c_ms) <= 50.0)
            & sky_valid
        )
        mtot = m1 + m2
        u1 = m1 / mtot
        u2 = m2 / mtot
        eta = u1 * u2
        delta_m = (m1 - m2) / mtot
        m_sec = mtot * T_MSUN_S
        t_c_eff = float(anchor.t_c_geo) + 1.0e-3 * dt_c_ms
        t_ref = t_c_eff + 25.0 * m_sec
        beta_so = ((113.0 / 12.0) * (u1 * u1) + (25.0 / 4.0) * eta) * chi1z + (
            (113.0 / 12.0) * (u2 * u2) + (25.0 / 4.0) * eta
        ) * chi2z
        c1_pn = 3715.0 / 8064.0 + (55.0 / 96.0) * eta
        c15_pn = -0.75 * jnp.pi + (3.0 / 16.0) * beta_so
        f1_pn = 743.0 / 2688.0 + (11.0 / 32.0) * eta
        f15_pn = -0.3 * jnp.pi + (3.0 / 40.0) * beta_so
        tau_c = jnp.maximum(1e-9, eta * 25.0 / 5.0)
        tau_c_58 = tau_c ** 0.625
        tau_c_38 = tau_c ** 0.375
        tau_c_14 = tau_c ** 0.25
        ci = jnp.cos(iota)
        si = jnp.sin(iota)
        fp_inc = 0.5 * (1.0 + ci * ci)
        fx_inc = ci

        phi_sky = ra_eff - gmst
        th_sky = 0.5 * jnp.pi - dec_eff
        sp, cp_s = jnp.sin(phi_sky), jnp.cos(phi_sky)
        st, ct = jnp.sin(th_sky), jnp.cos(th_sky)
        spsi, cpsi = jnp.sin(psi), jnp.cos(psi)
        xw = (sp * cpsi - spsi * cp_s * ct, -(cp_s * cpsi + spsi * sp * ct), spsi * st)
        yw = (-sp * spsi - cpsi * cp_s * ct, cp_s * spsi - cpsi * sp * ct, st * cpsi)
        mv = (-st * cp_s, -st * sp, -ct)

        lp = 2.0 * jnp.log(jnp.maximum(d_l, 1.0)) + jnp.log(jnp.maximum(1e-12, jnp.sin(iota))) + lp_sky
        lnl = jnp.asarray(0.0, dtype=jnp.float64)
        for d_i, (det, times_det, W64, dw64, s_scale, vx, nx, ny) in enumerate(jax_det_data):
            dt_d = (mv[0] * vx[0] + mv[1] * vx[1] + mv[2] * vx[2]) / C_LIGHT_M_S
            nx_x = nx[0] * xw[0] + nx[1] * xw[1] + nx[2] * xw[2]
            ny_x = ny[0] * xw[0] + ny[1] * xw[1] + ny[2] * xw[2]
            nx_y = nx[0] * yw[0] + nx[1] * yw[1] + nx[2] * yw[2]
            ny_y = ny[0] * yw[0] + ny[1] * yw[1] + ny[2] * yw[2]
            fp_eff = (0.5 * ((nx_x * nx_x - nx_y * nx_y) - (ny_x * ny_x - ny_y * ny_y))).astype(wave_dtype)
            fx_eff = ((nx_x * nx_y) - (ny_x * ny_y)).astype(wave_dtype)

            times_geo = times_det - dt_d
            dt_rel = (t_ref - times_geo).astype(wave_dtype)
            tau = jnp.maximum(wave_dtype(1e-9), (eta / (5.0 * m_sec)).astype(wave_dtype) * dt_rel)
            tau_18 = tau ** wave_dtype(0.125)
            tau_14 = tau_18 * tau_18
            tau_38 = tau_14 * tau_18
            tau_58 = tau_38 * tau_14
            phi_orb = -(wave_dtype(1.0) / eta.astype(wave_dtype)) * (
                (tau_58 - tau_c_58.astype(wave_dtype))
                + c1_pn.astype(wave_dtype) * (tau_38 - tau_c_38.astype(wave_dtype))
                + c15_pn.astype(wave_dtype) * (tau_14 - tau_c_14.astype(wave_dtype))
            )
            th2 = wave_dtype(1.0) / tau_14
            th3 = wave_dtype(1.0) / tau_38
            f_dim = (th3 / wave_dtype(8.0 * math.pi)) * jnp.maximum(
                wave_dtype(0.05), wave_dtype(1.0) + f1_pn.astype(wave_dtype) * th2 + f15_pn.astype(wave_dtype) * th3
            )
            x_pn = (wave_dtype(math.pi) * f_dim) ** wave_dtype(2.0 / 3.0)
            amp0 = (4.0 * eta * (mtot * G_MSUN_OVER_C2_M) / (d_l * MPC_M) * s_scale).astype(wave_dtype)
            amp = amp0 * x_pn
            ph22 = wave_dtype(2.0) * phi_orb + phi_ref.astype(wave_dtype)
            c22, s22 = jnp.cos(ph22), jnp.sin(ph22)
            amp33 = amp * (0.35 * delta_m * si).astype(wave_dtype) * jnp.sqrt(jnp.maximum(wave_dtype(0.0), x_pn))
            ph33 = wave_dtype(3.0) * phi_orb + wave_dtype(1.5) * phi_ref.astype(wave_dtype)
            c33, s33 = jnp.cos(ph33), jnp.sin(ph33)
            hp = -amp * fp_inc.astype(wave_dtype) * c22 - amp33 * fp_inc.astype(wave_dtype) * c33
            hx = -amp * fx_inc.astype(wave_dtype) * s22 - amp33 * fx_inc.astype(wave_dtype) * s33
            hp_q = -amp * fp_inc.astype(wave_dtype) * s22 - amp33 * fp_inc.astype(wave_dtype) * s33
            hx_q = amp * fx_inc.astype(wave_dtype) * c22 + amp33 * fx_inc.astype(wave_dtype) * c33
            h_raw = fp_eff * hp + fx_eff * hx
            h_quad = fp_eff * hp_q + fx_eff * hx_q
            if config.sample_calibration:
                da = theta[cal_offset + 2 * d_i]
                dp = theta[cal_offset + 2 * d_i + 1]
                cp = cal_priors.get(det, CalibrationPrior(detector=det))
                lp = lp - 0.5 * (((da - cp.mean_a) / cp.sigma_a) ** 2 + ((dp - cp.mean_phi_rad) / cp.sigma_phi_rad) ** 2)
                h_cal = (wave_dtype(1.0) + da.astype(wave_dtype)) * (
                    h_raw * jnp.cos(dp).astype(wave_dtype) - h_quad * jnp.sin(dp).astype(wave_dtype)
                )
            else:
                h_cal = h_raw
            hw64 = W64 @ h_cal.astype(jnp.float64)
            res = dw64 - hw64
            lnl = lnl - 0.5 * jnp.dot(res, res)
        return jnp.where(valid, lp + lnl, -1.0e30)

    init_vec = jnp.asarray(_params_to_vector(anchor, names, anchor), dtype=jnp.float64)
    step_sigma = jnp.asarray(scales, dtype=jnp.float64) * 0.25
    rmh = blackjax.rmh(_logprob_jax, blackjax.mcmc.random_walk.normal(step_sigma))

    def _run_one_chain(rng_key: Any, init_pos: Any) -> tuple[Any, Any]:
        state0 = rmh.init(init_pos)

        def _body(state: Any, key: Any) -> tuple[Any, tuple[Any, Any]]:
            new_state, info = rmh.step(key, state)
            return new_state, (new_state.position, info.is_accepted)

        keys = jax.random.split(rng_key, config.n_steps)
        _final_state, (positions, accepted) = jax.lax.scan(_body, state0, keys)
        return positions, accepted

    key = jax.random.PRNGKey(config.seed)
    chain_keys = jax.random.split(key, config.n_chains)
    init_positions = jnp.stack([init_vec for _ in range(config.n_chains)], axis=0)
    positions_all, acc_all = jax.vmap(_run_one_chain)(chain_keys, init_positions)
    positions_np = np.asarray(positions_all)
    acc_rate = float(np.mean(np.asarray(acc_all)))

    samples: list[dict[str, float]] = []
    for c_idx in range(config.n_chains):
        for s_idx in range(config.burn_in, config.n_steps, config.thin):
            vec = positions_np[c_idx, s_idx].tolist()
            p_draw = _vector_to_params(vec, names, anchor, detectors)
            rem = remnant_predict(p_draw.m1_det, p_draw.m2_det, p_draw.chi1z, p_draw.chi2z, backend=config.remnant_backend)
            row = {nm: float(v) for nm, v in zip(names, vec)}
            row["M_f_pred"] = rem.m_final
            row["chi_f_pred"] = rem.chi_final
            row["A_before_geom"] = rem.a_before_geom
            row["A_pred_geom"] = rem.a_pred_geom
            row["A_before_km2"] = rem.a_before_km2
            row["A_pred_km2"] = rem.a_pred_km2
            samples.append(row)

    wall_s = time.perf_counter() - t0
    if watch is not None:
        watch.tick(
            "premerger jax sampler",
            config.n_steps,
            config.n_steps,
            num={"acc": round(acc_rate, 4), "wall_s": round(wall_s, 3)},
            force=True,
        )

    rem_summary = {
        k: _summarize_1d([s[k] for s in samples])
        for k in ("m1_det", "m2_det", "chi1z", "chi2z", "M_f_pred", "chi_f_pred", "A_before_geom", "A_pred_geom")
    }
    return PreMergerInferenceResult(
        run_id=config.run_id,
        plan_commit=config.plan_commit,
        config_hash=config.config_hash(),
        sampler_used="jax_blackjax_rmh",
        waveform_backend=config.backend,
        precision_mode=config.precision_mode,
        sky_mode=config.sky_mode,
        sky_shared_with_full_imr_disclosure=(config.sky_mode == SKY_MODE_FIXED_CATALOG),
        calibration_sampled=config.sample_calibration,
        steps_completed=config.n_steps,
        total_steps=config.n_steps,
        n_chains=config.n_chains,
        acceptance_rate=acc_rate,
        wall_seconds=wall_s,
        likelihood_evals=config.n_chains * config.n_steps,
        posterior_samples=samples,
        remnant_summary=rem_summary,
    )


def run_checkpointed_premerger_sampler(
    detector_bundles: Mapping[str, DetectorPreMergerLikelihoodData],
    anchor_params: InspiralParams,
    config: PreMergerSamplerConfig,
    *,
    cal_priors: Mapping[str, CalibrationPrior] | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    stop_after_step: int | None = None,
    watch: RingWatchEmitter | None = None,
    clock: Callable[[], float] = time.time,
) -> PreMergerInferenceResult:
    """Run checkpointed pre-merger Bayesian inference with atomic saves and exact `--resume`.

    - Saves checkpoints atomically (`write tmp -> fsync -> os.replace`) every `config.ckpt_minutes`
      (and optionally every `config.ckpt_every_steps` steps or on `stop_after_step`).
    - When `resume=True`, reloads exact chain positions, adaptive proposal scales, RNG state,
      and sample history from `checkpoint_path` (verifying `config_hash` fail-closed) and continues
      deterministically to `config.n_steps`.
    - Emits `[WATCH|ring|tick]` and `[WATCH|ring|state]` lines when `watch` is provided.
    """
    config.validate()
    anchor_params.validate()
    detectors = sorted(detector_bundles.keys())
    if not detectors:
        raise ValueError("detector_bundles cannot be empty")
    eff_cal_priors: dict[str, CalibrationPrior] = (
        dict(cal_priors)
        if cal_priors is not None
        else {det: CalibrationPrior(detector=det) for det in detectors}
    )
    for cp in eff_cal_priors.values():
        cp.validate()

    # Optional JAX path when explicitly requested and no mid-run resume/stop hook is active
    if not resume and stop_after_step is None and config.sampler in ("jax_nuts", "blackjax", "auto"):
        jax_choice = _try_jax_blackjax_or_numpyro_available(config.sampler)
        if jax_choice == "blackjax":
            jax_res = _run_jax_hmc_sampler(detector_bundles, anchor_params, eff_cal_priors, config, watch)
            if jax_res is not None:
                return jax_res

    names, init_scales = _active_param_spec(detectors, config.sky_mode, config.sample_calibration)
    dim = len(names)
    cfg_hash = config.config_hash()
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    ckpt_interval_s = float(config.ckpt_minutes) * 60.0

    def _log_posterior(vec: Sequence[float]) -> float:
        p = _vector_to_params(vec, names, anchor_params, detectors)
        lp = _premerger_log_prior(
            p, anchor_params, sky_mode=config.sky_mode, cal_priors=eff_cal_priors
        )
        if not math.isfinite(lp):
            return -math.inf
        try:
            ll = premerger_log_likelihood(
                p,
                detector_bundles,
                backend=config.backend,
                precision_mode=config.precision_mode,
            )
        except PreMergerWindowError:
            raise
        except Exception:
            return -math.inf
        return lp + ll if math.isfinite(ll) else -math.inf

    rng = random.Random(config.seed)
    resumed_from_step = 0
    ckpt_saves = 0
    evals_count = 0
    prior_wall_s = 0.0

    if resume:
        if ckpt_file is None or not ckpt_file.is_file():
            raise FileNotFoundError(f"resume requested but checkpoint does not exist: {ckpt_file}")
        saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
        if saved.get("schema_version") != RING_BEFORE_SCHEMA_VERSION:
            raise ValueError(f"checkpoint schema mismatch: {saved.get('schema_version')!r}")
        if saved.get("config_hash") != cfg_hash:
            raise ValueError(
                f"checkpoint config_hash mismatch: saved={saved.get('config_hash')} vs current={cfg_hash}"
            )
        if list(saved.get("param_names", [])) != names:
            raise ValueError("checkpoint param_names mismatch")
        rng.setstate(_decode_rng_state(saved["rng_state"]))
        step_start = int(saved["steps_completed"])
        resumed_from_step = step_start
        positions: list[list[float]] = [[float(x) for x in row] for row in saved["positions"]]
        logps: list[float] = [float(x) for x in saved["logps"]]
        step_scales: list[list[float]] = [[float(x) for x in row] for row in saved["step_scales"]]
        accepted: list[int] = [int(x) for x in saved["accepted"]]
        proposed: list[int] = [int(x) for x in saved["proposed"]]
        saved_draws: list[list[float]] = [[float(x) for x in row] for row in saved["posterior_vectors"]]
        evals_count = int(saved.get("likelihood_evals", 0))
        prior_wall_s = float(saved.get("wall_seconds", 0.0))
    else:
        step_start = 0
        base_vec = _params_to_vector(anchor_params, names, anchor_params)
        positions = []
        logps = []
        step_scales = [list(init_scales) for _ in range(config.n_chains)]
        accepted = [0 for _ in range(config.n_chains)]
        proposed = [0 for _ in range(config.n_chains)]
        saved_draws = []
        for c_idx in range(config.n_chains):
            # Small reproducible chain dispersion around anchor while staying in-prior
            pos = list(base_vec)
            if c_idx > 0:
                for d_i in range(dim):
                    cand = list(pos)
                    cand[d_i] += rng.gauss(0.0, 0.08 * init_scales[d_i])
                    if math.isfinite(_log_posterior(cand)):
                        pos = cand
            lp_val = _log_posterior(pos)
            evals_count += 1
            if not math.isfinite(lp_val):
                raise ValueError(f"initial anchor point has non-finite log-posterior: {lp_val}")
            positions.append(pos)
            logps.append(lp_val)

    def _save_checkpoint(step_done: int, wall_elapsed: float) -> None:
        nonlocal ckpt_saves
        if ckpt_file is None:
            return
        payload = {
            "schema_version": RING_BEFORE_SCHEMA_VERSION,
            "trust_tier": RING_BEFORE_TRUST_TIER,
            "run_id": config.run_id,
            "plan_commit": config.plan_commit,
            "config_hash": cfg_hash,
            "param_names": names,
            "steps_completed": step_done,
            "total_steps": config.n_steps,
            "positions": positions,
            "logps": logps,
            "step_scales": step_scales,
            "accepted": accepted,
            "proposed": proposed,
            "posterior_vectors": saved_draws,
            "likelihood_evals": evals_count,
            "wall_seconds": round(prior_wall_s + wall_elapsed, 6),
            "rng_state": _encode_rng_state(rng.getstate()),
        }
        atomic_write_json(ckpt_file, payload, scrub_pii=True)
        ckpt_saves += 1

    target_step = config.n_steps if stop_after_step is None else min(config.n_steps, int(stop_after_step))
    t_wall0 = time.perf_counter()
    last_ckpt_t = clock()

    for step in range(step_start, target_step):
        # Component-blocked adaptive Metropolis-Hastings with exact deterministic RNG progression
        for c_idx in range(config.n_chains):
            cur = positions[c_idx]
            cur_lp = logps[c_idx]
            sc = step_scales[c_idx]
            # Update two random coordinates per step (well-conditioned block proposal in 9-15D)
            j1 = rng.randrange(dim)
            j2 = (j1 + 1 + rng.randrange(max(1, dim - 1))) % dim
            cand = list(cur)
            cand[j1] = cur[j1] + rng.gauss(0.0, sc[j1])
            cand[j2] = cur[j2] + rng.gauss(0.0, sc[j2])
            cand_lp = _log_posterior(cand)
            evals_count += 1
            proposed[c_idx] += 1

            u = rng.random()
            accept = math.isfinite(cand_lp) and (cand_lp >= cur_lp or math.log(max(u, 1e-300)) < (cand_lp - cur_lp))
            if accept:
                positions[c_idx] = cand
                logps[c_idx] = cand_lp
                accepted[c_idx] += 1

            # Robbins-Monro step-size adaptation strictly during burn-in (frozen post-burn-in for Markov invariance!)
            if step < config.burn_in:
                gain = 0.05 / math.sqrt(step + 10.0)
                mult = math.exp(gain * ((1.0 if accept else 0.0) - 0.30))
                sc[j1] = max(1e-5 * init_scales[j1], min(5.0 * init_scales[j1], sc[j1] * mult))
                sc[j2] = max(1e-5 * init_scales[j2], min(5.0 * init_scales[j2], sc[j2] * mult))

            if step >= config.burn_in and ((step - config.burn_in) % config.thin == 0):
                saved_draws.append(list(positions[c_idx]))

        step_done = step + 1
        now_t = clock()
        should_ckpt_time = (now_t - last_ckpt_t) >= ckpt_interval_s
        should_ckpt_step = (
            config.ckpt_every_steps is not None
            and config.ckpt_every_steps > 0
            and (step_done % config.ckpt_every_steps == 0)
        )
        if ckpt_file is not None and (should_ckpt_time or should_ckpt_step):
            _save_checkpoint(step_done, time.perf_counter() - t_wall0)
            last_ckpt_t = now_t

        if watch is not None:
            tot_prop = max(1, sum(proposed))
            acc_now = sum(accepted) / tot_prop
            elapsed_now = max(1e-6, time.perf_counter() - t_wall0)
            watch.tick(
                "premerger sampling",
                step_done,
                config.n_steps,
                num={
                    "acc": round(acc_now, 4),
                    "evals_s": round(evals_count / elapsed_now, 1),
                    "draws": len(saved_draws),
                },
            )

    wall_this = time.perf_counter() - t_wall0
    # Always write checkpoint at boundary if checkpoint_path was requested
    if ckpt_file is not None:
        _save_checkpoint(target_step, wall_this)

    tot_prop = max(1, sum(proposed))
    acc_rate = sum(accepted) / tot_prop

    # Map posterior samples through NR remnant fit -> (M_f_pred, chi_f_pred, A_before, A_pred)
    samples: list[dict[str, float]] = []
    vectors_to_summarize = saved_draws if saved_draws else list(positions)
    for vec in vectors_to_summarize:
        p_draw = _vector_to_params(vec, names, anchor_params, detectors)
        rem = remnant_predict(
            p_draw.m1_det,
            p_draw.m2_det,
            (p_draw.chi1x, p_draw.chi1y, p_draw.chi1z),
            (p_draw.chi2x, p_draw.chi2y, p_draw.chi2z),
            backend=config.remnant_backend,
        )
        if not math.isfinite(rem.delta_a_pred_geom) or rem.delta_a_pred_geom <= 0.0:
            raise ValueError(
                f"r9_ring_nonpositive_predicted_area_growth: A_pred={rem.a_pred_geom} <= A_before={rem.a_before_geom}"
            )
        row = {nm: float(v) for nm, v in zip(names, vec)}
        row["M_f_pred"] = rem.m_final
        row["chi_f_pred"] = rem.chi_final
        row["A_before_geom"] = rem.a_before_geom
        row["A_pred_geom"] = rem.a_pred_geom
        row["A_before_km2"] = rem.a_before_km2
        row["A_pred_km2"] = rem.a_pred_km2
        samples.append(row)

    summary_keys = (
        "m1_det",
        "m2_det",
        "chi1z",
        "chi2z",
        "M_f_pred",
        "chi_f_pred",
        "A_before_geom",
        "A_pred_geom",
        "A_before_km2",
        "A_pred_km2",
    )
    rem_summary = {k: _summarize_1d([s[k] for s in samples]) for k in summary_keys}

    if watch is not None:
        watch.state(
            "premerger summary",
            target_step,
            config.n_steps,
            num={
                "acc": round(acc_rate, 4),
                "draws": len(samples),
                "a_before_med": round(rem_summary["A_before_geom"]["q50"], 2),
                "a_pred_med": round(rem_summary["A_pred_geom"]["q50"], 2),
                "mf_med": round(rem_summary["M_f_pred"]["q50"], 3),
                "chif_med": round(rem_summary["chi_f_pred"]["q50"], 4),
            },
            now=True,
        )

    return PreMergerInferenceResult(
        run_id=config.run_id,
        plan_commit=config.plan_commit,
        config_hash=cfg_hash,
        sampler_used="adaptive_mcmc",
        waveform_backend=config.backend,
        precision_mode=config.precision_mode,
        sky_mode=config.sky_mode,
        sky_shared_with_full_imr_disclosure=(config.sky_mode == SKY_MODE_FIXED_CATALOG),
        calibration_sampled=config.sample_calibration,
        steps_completed=target_step,
        total_steps=config.n_steps,
        n_chains=config.n_chains,
        acceptance_rate=acc_rate,
        wall_seconds=prior_wall_s + wall_this,
        likelihood_evals=evals_count,
        posterior_samples=samples,
        remnant_summary=rem_summary,
        checkpoint_path=str(ckpt_file) if ckpt_file is not None else None,
        resumed_from_step=resumed_from_step,
        checkpoint_saves=ckpt_saves,
    )
