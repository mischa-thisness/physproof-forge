"""Quantized-area gravitational-wave echo search, calibration (E1..E4), and watch telemetry.

Pure Python standard-library core with lazy optional NumPy acceleration.

Implements:
- Repeated damped-copy echo template (`RING-PLAN.md §1, §6`): given primary
  ringdown tones `h_0(t)` and quantized-area echo delay `t_echo = 1 / Delta =
  16*pi^2 / (alpha * kappa)` (primary 1-bit `alpha = 4 ln 2`, plus extra steps
  3-bit `12 ln 2` and `8 pi`), models repeated echoes with geometric decay
  `r^k = exp(-k * pi * Gamma / Delta)` and free echo phase `phi_e`.
- Exact phase-marginalized log-likelihood ratio `log Lambda_marg(r)` and
  phase-maximized profile `log Lambda_prof(r)` in the whitened multi-detector
  subspace, yielding exact `log BF_echo`, Bayesian 95% upper bound `r_95`,
  profile 95% upper bound, and line-width lower bound
  `Gamma_min = (Delta / pi) * ln(1 / r_95)`.
- Remnant `(M_f, chi_f)` posterior marginalization for `r_95` and `Gamma_min`.
- Calibration & pass-mark runners with `[WATCH|ring|...]` telemetry lines
  conforming strictly to the round-9 watch wire format:
  - `E1`: planted echoes at `r = 0.6` (`p_E3 < 0.01`, `K = 3`, 200 trials, target >= 180 found)
  - `E2`: planted echoes of `r_true ~ Uniform[0, 1]` (300 trials, target `r_95` covers >= 274)
  - `E3`: >= 2,000 non-overlapping noise stretches (`min_gap_s >= 0.25 s`, zero NaN/DQ gaps; target 30..70 per 1,000 with `p < 0.05`)
  - Whole-catalog p-value uniformity suite (KS, exact Fisher, Anderson-Darling).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
import sys
import time
from typing import Any, Sequence

from campaigns.r9_ring.noise import (
    E3_MIN_GAP_S,
    E3_MIN_NON_OVERLAPPING_STRETCHES,
    assert_stretch_data_clean,
)
from campaigns.r9_ring.qnm import (
    ALPHA_1BIT,
    ECHO_AREA_STEPS,
    PRIMARY_ECHO_STEP_KEY,
    echo_delay_s,
    line_width_lower_bound_hz,
    line_width_over_spacing_lower_bound,
)
from campaigns.r9_ring.ringdown_grid import (
    DetectorData,
    PreparedDetector,
    _py_cholesky,
    _py_logsumexp,
    _py_mat_t_mat,
    _py_mat_t_vec,
    _py_solve_lower_mat,
    _py_solve_lower_vec,
    prepare_detector_whitening,
    synthesize_ringdown_strain,
)
from campaigns.r9_ring.watch_bridge import (
    MAX_LINE as WATCH_MAX_LINE,
    MAX_NUMBERS as WATCH_MAX_NUMBERS,
    MAX_POINTS as WATCH_MAX_POINTS,
    MAX_SERIES as WATCH_MAX_SERIES,
    MAX_TEXT as WATCH_MAX_TEXT,
    STATE_S as WATCH_STATE_S,
    TICK_S as WATCH_TICK_S,
    Watch,
    emit_echo_state,
    make as _bridge_make,
    short as _watch_short,
    thin as _bridge_thin,
)

ECHO_MODEL_CAVEAT: str = (
    "The template is a weaker repeated copy of the primary damped ringdown tones; "
    "a physical echo could have a different waveform or dispersion."
)

SUPPORTED_ECHO_PHASE_MODES: frozenset[str] = frozenset({"bounce", "common", "independent"})
DEFAULT_ECHO_TRAIN_K: int = 3
DEFAULT_E1_P_THRESHOLD: float = 0.01
WATCH_JOB = "ring"


def _lazy_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Unified `[WATCH|ring|...]` Telemetry Emitter (delegates to `watch_bridge.py`)
# ---------------------------------------------------------------------------


def _watch_thin(rows: Sequence[Sequence[float]], most: int = WATCH_MAX_POINTS) -> list[list[float | int]]:
    return [[_watch_short(v) for v in r] for r in _bridge_thin(list(rows), most=most)]


def format_watch_line(kind: str, payload: dict[str, Any]) -> str:
    """Format and validate a single `[WATCH|ring|<kind>] {...}` line via `watch_bridge.make`."""
    return _bridge_make(WATCH_JOB, kind, payload)


class RingWatchEmitter:
    """Rate-limited `[WATCH|ring|...]` line emitter delegating to `watch_bridge.Watch`."""

    def __init__(
        self,
        run: str,
        plan: str,
        *,
        out: Any = None,
        clock: Any = time.time,
        tick_s: float = WATCH_TICK_S,
        state_s: float = WATCH_STATE_S,
    ) -> None:
        self.run = run
        self.plan = plan
        self.out = out if out is not None else sys.stdout
        self.clock = clock
        self.tick_s = float(tick_s)
        self.state_s = float(state_s)
        self._watch = Watch(WATCH_JOB, run, plan, out=self.out, clock=clock)
        self.lines: list[str] = []
        self._last = {"tick": -math.inf, "state": -math.inf}

    @property
    def n(self) -> int:
        return self._watch.n

    @property
    def left_out(self) -> int:
        return self._watch.left_out

    def _emit(self, kind: str, part: str, done: float, of: float, **more: Any) -> bool:
        now = float(self.clock())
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
        for k, v in more.items():
            if v:
                payload[k] = v
        try:
            line = format_watch_line(kind, payload)
        except (ValueError, TypeError):
            self._watch.left_out += 1
            return False
        self._watch.n += 1
        self.lines.append(line)
        print(line, file=self.out, flush=True)
        return True

    def tick(self, part: str, done: float, of: float, num: dict[str, Any] | None = None, *, now: bool = False) -> bool:
        t_cur = float(self.clock())
        if not now and (t_cur - self._last["tick"]) < self.tick_s:
            return False
        self._last["tick"] = t_cur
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
    ) -> bool:
        t_cur = float(self.clock())
        if not now and (t_cur - self._last["state"]) < self.state_s:
            return False
        self._last["state"] = t_cur
        thinned = {k: _watch_thin(v) for k, v in (series or {}).items()}
        return self._emit("state", part, done, of, num=num, series=thinned, note=note)

    def echo_state(
        self,
        *,
        done: int,
        of: int,
        echo_t_ms: float,
        waveform_points: Sequence[Sequence[float]] = (),
        noise_hist_points: Sequence[Sequence[float]] = (),
        ev_echo_rows: Sequence[Sequence[float]] = (),
        echo_ev_stat: float | None = None,
        echo_p: float | None = None,
        echo_r95: float | None = None,
        echo_g_min: float | None = None,
        part: str = "echo search",
        note: str = "",
        now: bool = False,
    ) -> str | None:
        line = emit_echo_state(
            self._watch,
            done=done,
            of=of,
            echo_t_ms=echo_t_ms,
            waveform_points=waveform_points,
            noise_hist_points=noise_hist_points,
            ev_echo_rows=ev_echo_rows,
            echo_ev_stat=echo_ev_stat,
            echo_p=echo_p,
            echo_r95=echo_r95,
            echo_g_min=echo_g_min,
            part=part,
            note=note,
            now=now,
            strict=False,
        )
        if line is not None:
            self.lines.append(line)
        return line

    def end(
        self,
        status: str,
        part: str = "end",
        done: float = 1,
        of: float = 1,
        num: dict[str, Any] | None = None,
        note: str = "",
    ) -> bool:
        return self._emit("end", part, done, of, num=num, note=note, status=status)


# ---------------------------------------------------------------------------
# Echo Template Synthesis & Whitened Subspace Basis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EchoPrimarySpec:
    """Primary ringdown specification generating the repeated damped-copy echo templates."""

    mass_msun: float
    spin_chi: float
    amplitudes: tuple[float, ...]
    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0),)
    polarization_mode: str = "elliptical"
    inclination_rad: float = 0.0
    t_ref_geocenter_s: float = 0.0


def _infer_n_echoes(
    detectors: Sequence[DetectorData],
    t_ref_geocenter_s: float,
    t_echo_s: float,
    *,
    max_echoes: int = 8,
) -> int:
    max_span = 0.0
    for det in detectors:
        t_end = det.t_start_s + (len(det.strain_post) - 1) / det.sample_rate_hz
        span = t_end - (t_ref_geocenter_s + det.time_delay_s)
        if span > max_span:
            max_span = span
    n_fit = int(math.floor(max_span / t_echo_s))
    return max(1, min(int(max_echoes), n_fit))


def synthesize_echo_train_strain(
    times_s: Sequence[float],
    primary: EchoPrimarySpec,
    *,
    r_echo: float,
    phi_echo_rad: float = 0.0,
    alpha_step: float = ALPHA_1BIT,
    n_echoes: int = DEFAULT_ECHO_TRAIN_K,
    phase_mode: str = "bounce",
    f_plus: float = 1.0,
    f_cross: float = 0.0,
    time_delay_s: float = 0.0,
    cal_amp_offset: float = 0.0,
    cal_phase_rad: float = 0.0,
    cal_time_s: float = 0.0,
    echo_phases_rad: Sequence[float] | None = None,
    use_numpy: bool = True,
) -> Any:
    """Synthesize repeated damped-copy echo train `sum_{k=1}^K r^k h_0(t - k*t_echo; phi_k)` (`K = 3` default)."""
    if phase_mode not in SUPPORTED_ECHO_PHASE_MODES:
        raise ValueError(f"r9_ring_invalid_echo_phase_mode: {phase_mode!r}")
    r_val = float(r_echo)
    if not math.isfinite(r_val) or r_val < 0.0 or r_val > 1.0:
        raise ValueError(f"r9_ring_invalid_echo_r: r_echo={r_echo} must lie in [0, 1]")
    t_echo_s = echo_delay_s(primary.mass_msun, primary.spin_chi, alpha=alpha_step)
    np = _lazy_numpy() if use_numpy else None
    h_tot = np.zeros(len(times_s), dtype=np.float64) if np is not None else [0.0] * len(times_s)
    if r_val == 0.0 or n_echoes <= 0:
        return h_tot

    for k in range(1, n_echoes + 1):
        rk = r_val ** k
        if rk < 1e-12:
            break
        if echo_phases_rad is not None:
            phi_k = float(echo_phases_rad[k - 1])
        elif phase_mode == "bounce":
            phi_k = k * float(phi_echo_rad)
        else:
            phi_k = float(phi_echo_rad)
        t_start_k = primary.t_ref_geocenter_s + time_delay_s + k * t_echo_s
        hk = synthesize_ringdown_strain(
            times_s,
            primary.mass_msun,
            primary.spin_chi,
            primary.modes,
            primary.amplitudes,
            f_plus=f_plus,
            f_cross=f_cross,
            t_start_s=t_start_k,
            polarization_mode=primary.polarization_mode,
            inclination_rad=primary.inclination_rad,
            cal_amp_offset=cal_amp_offset,
            cal_phase_rad=cal_phase_rad + phi_k,
            cal_time_s=cal_time_s,
            use_numpy=(np is not None),
        )
        if np is not None:
            h_tot += rk * hk
        else:
            for i in range(len(h_tot)):
                h_tot[i] += rk * hk[i]
    return h_tot


@dataclass(frozen=True)
class EchoBasisCache:
    """Pre-whitened multi-detector echo subspace basis and exact Gram matrix."""

    primary: EchoPrimarySpec
    alpha_step: float
    t_echo_s: float
    delta_hz: float
    n_echoes: int
    phase_mode: str
    r_grid: tuple[float, ...]
    phi_grid: tuple[float, ...]
    gram: Any  # (2K, 2K)
    whitened_templates: tuple[Any, ...]  # per detector (N_d, 2K)
    preps: tuple[PreparedDetector, ...]
    basis_weights: Any  # (N_r, N_phi, 2K) or nested list
    quad_terms: Any  # (N_r, N_phi) = 0.5 * v^T G v
    use_numpy: bool


def _build_echo_weight_tensor(
    r_grid: Sequence[float],
    phi_grid: Sequence[float],
    n_echoes: int,
    phase_mode: str,
    gram: Any,
    use_numpy: bool,
) -> tuple[Any, Any]:
    """Build `(V, Q)` with `V[ir, ip, :]` and `Q[ir, ip] = 0.5 * v^T G v`."""
    n_r = len(r_grid)
    n_p = len(phi_grid)
    dim = 2 * n_echoes
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        r_arr = np.asarray(r_grid, dtype=np.float64)
        p_arr = np.asarray(phi_grid, dtype=np.float64)
        V = np.zeros((n_r, n_p, dim), dtype=np.float64)
        for k in range(1, n_echoes + 1):
            rk = (r_arr ** k)[:, None]  # (n_r, 1)
            ang = (k * p_arr)[None, :] if phase_mode == "bounce" else p_arr[None, :]
            V[:, :, 2 * (k - 1)] = rk * np.cos(ang)
            V[:, :, 2 * (k - 1) + 1] = rk * np.sin(ang)
        G = np.asarray(gram, dtype=np.float64)
        quad = 0.5 * np.einsum("rpk,kl,rpl->rp", V, G, V)
        return (V, quad)

    V_py: list[list[list[float]]] = []
    Q_py: list[list[float]] = []
    for rv in r_grid:
        row_v: list[list[float]] = []
        row_q: list[float] = []
        for pv in phi_grid:
            vec = [0.0] * dim
            for k in range(1, n_echoes + 1):
                rk = rv ** k
                ang = (k * pv) if phase_mode == "bounce" else pv
                vec[2 * (k - 1)] = rk * math.cos(ang)
                vec[2 * (k - 1) + 1] = rk * math.sin(ang)
            # 0.5 * v^T G v
            q_val = 0.0
            for a in range(dim):
                va = vec[a]
                if va == 0.0:
                    continue
                row_g = gram[a]
                q_val += va * sum(row_g[b] * vec[b] for b in range(dim))
            row_v.append(vec)
            row_q.append(0.5 * q_val)
        V_py.append(row_v)
        Q_py.append(row_q)
    return (V_py, Q_py)


def precompute_echo_basis(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    alpha_step: float = ALPHA_1BIT,
    n_echoes: int | None = None,
    max_echoes: int = DEFAULT_ECHO_TRAIN_K,
    phase_mode: str = "bounce",
    r_grid: Sequence[float] | None = None,
    n_r: int = 160,
    r_max: float = 1.0,
    n_phase_quad: int = 64,
    use_joint_conditioning: bool = False,
    use_numpy: bool = True,
    precomputed_preps: Sequence[Any] | None = None,
) -> EchoBasisCache:
    """Pre-whiten echo basis templates `(h_0^{(k)}, h_0^{\\perp (k)})` and exact Gram matrix."""
    if not detectors:
        raise ValueError("r9_ring_no_detectors")
    if phase_mode not in SUPPORTED_ECHO_PHASE_MODES:
        raise ValueError(f"r9_ring_invalid_echo_phase_mode: {phase_mode!r}")
    t_echo_s = echo_delay_s(primary.mass_msun, primary.spin_chi, alpha=alpha_step)
    k_cnt = int(n_echoes) if n_echoes is not None else _infer_n_echoes(
        detectors, primary.t_ref_geocenter_s, t_echo_s, max_echoes=max_echoes
    )
    if k_cnt <= 0:
        raise ValueError("r9_ring_invalid_n_echoes")

    if r_grid is None:
        r_vals = tuple(float(r_max) * i / float(max(1, n_r - 1)) for i in range(max(2, n_r)))
    else:
        r_vals = tuple(float(v) for v in r_grid)
    phi_vals = tuple(2.0 * math.pi * i / float(n_phase_quad) for i in range(n_phase_quad))

    np = _lazy_numpy() if use_numpy else None
    if precomputed_preps is not None:
        preps = tuple(precomputed_preps)
    else:
        preps = tuple(
            prepare_detector_whitening(
                det,
                t_ref_geocenter_s=primary.t_ref_geocenter_s,
                use_joint_conditioning=use_joint_conditioning,
                use_numpy=(np is not None),
            )
            for det in detectors
        )

    dim = 2 * k_cnt
    w_templates: list[Any] = []
    if np is not None:
        gram = np.zeros((dim, dim), dtype=np.float64)
        for pr in preps:
            det = pr.detector
            n_d = len(det.strain_post)
            times = det.t_start_s + np.arange(n_d, dtype=np.float64) / det.sample_rate_hz
            X = np.zeros((n_d, dim), dtype=np.float64)
            for k in range(1, k_cnt + 1):
                t_start_k = primary.t_ref_geocenter_s + det.time_delay_s + k * t_echo_s
                X[:, 2 * (k - 1)] = synthesize_ringdown_strain(
                    times,
                    primary.mass_msun,
                    primary.spin_chi,
                    primary.modes,
                    primary.amplitudes,
                    f_plus=det.f_plus,
                    f_cross=det.f_cross,
                    t_start_s=t_start_k,
                    polarization_mode=primary.polarization_mode,
                    inclination_rad=primary.inclination_rad,
                    cal_amp_offset=det.cal_amp_offset,
                    cal_phase_rad=det.cal_phase_rad,
                    cal_time_s=det.cal_time_s,
                    use_numpy=True,
                )
                X[:, 2 * (k - 1) + 1] = synthesize_ringdown_strain(
                    times,
                    primary.mass_msun,
                    primary.spin_chi,
                    primary.modes,
                    primary.amplitudes,
                    f_plus=det.f_plus,
                    f_cross=det.f_cross,
                    t_start_s=t_start_k,
                    polarization_mode=primary.polarization_mode,
                    inclination_rad=primary.inclination_rad,
                    cal_amp_offset=det.cal_amp_offset,
                    cal_phase_rad=det.cal_phase_rad + 0.5 * math.pi,
                    cal_time_s=det.cal_time_s,
                    use_numpy=True,
                )
            W = pr.inv_chol @ X
            w_templates.append(W)
            gram += W.T @ W
        gram = 0.5 * (gram + gram.T)
    else:
        gram_py = [[0.0] * dim for _ in range(dim)]
        for pr in preps:
            det = pr.detector
            n_d = len(det.strain_post)
            times_py = [det.t_start_s + i / det.sample_rate_hz for i in range(n_d)]
            cols: list[list[float]] = []
            for k in range(1, k_cnt + 1):
                t_start_k = primary.t_ref_geocenter_s + det.time_delay_s + k * t_echo_s
                c0 = synthesize_ringdown_strain(
                    times_py,
                    primary.mass_msun,
                    primary.spin_chi,
                    primary.modes,
                    primary.amplitudes,
                    f_plus=det.f_plus,
                    f_cross=det.f_cross,
                    t_start_s=t_start_k,
                    polarization_mode=primary.polarization_mode,
                    inclination_rad=primary.inclination_rad,
                    cal_amp_offset=det.cal_amp_offset,
                    cal_phase_rad=det.cal_phase_rad,
                    cal_time_s=det.cal_time_s,
                    use_numpy=False,
                )
                c1 = synthesize_ringdown_strain(
                    times_py,
                    primary.mass_msun,
                    primary.spin_chi,
                    primary.modes,
                    primary.amplitudes,
                    f_plus=det.f_plus,
                    f_cross=det.f_cross,
                    t_start_s=t_start_k,
                    polarization_mode=primary.polarization_mode,
                    inclination_rad=primary.inclination_rad,
                    cal_amp_offset=det.cal_amp_offset,
                    cal_phase_rad=det.cal_phase_rad + 0.5 * math.pi,
                    cal_time_s=det.cal_time_s,
                    use_numpy=False,
                )
                cols.append(c0)
                cols.append(c1)
            X_py = [[cols[j][i] for j in range(dim)] for i in range(n_d)]
            W_py = _py_solve_lower_mat(pr.conditioned.chol_eff, X_py)
            w_templates.append(W_py)
            g_d = _py_mat_t_mat(W_py, W_py)
            for a in range(dim):
                for b in range(dim):
                    gram_py[a][b] += g_d[a][b]
        gram = [[0.5 * (gram_py[a][b] + gram_py[b][a]) for b in range(dim)] for a in range(dim)]

    V, quad = _build_echo_weight_tensor(r_vals, phi_vals, k_cnt, phase_mode, gram, np is not None)
    return EchoBasisCache(
        primary=primary,
        alpha_step=float(alpha_step),
        t_echo_s=t_echo_s,
        delta_hz=1.0 / t_echo_s,
        n_echoes=k_cnt,
        phase_mode=phase_mode,
        r_grid=r_vals,
        phi_grid=phi_vals,
        gram=gram,
        whitened_templates=tuple(w_templates),
        preps=preps,
        basis_weights=V,
        quad_terms=quad,
        use_numpy=(np is not None),
    )


# ---------------------------------------------------------------------------
# Exact Phase-Marginalized / Profile Likelihood, r_95, and Gamma_min
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EchoLikelihoodResult:
    """Exact echo likelihood curve, Bayes factor, 95% upper bound `r_95`, and `Gamma_min`."""

    t_echo_s: float
    delta_hz: float
    alpha_step: float
    phase_mode: str
    r_grid: tuple[float, ...]
    log_lambda_marg: tuple[float, ...]
    log_lambda_prof: tuple[float, ...]
    log_bf_echo: float
    max_log_lambda_prof: float
    r_map: float
    r_90: float
    r_95: float
    r_95_profile: float
    best_phi_rad: float
    gamma_min_hz: float
    gamma_over_delta_min: float
    caveat: str = ECHO_MODEL_CAVEAT


def _trapezoid_cdf_quantile(r_grid: Sequence[float], log_like: Sequence[float], q: float) -> tuple[float, float]:
    """Compute `(quantile_r, log_mean_like)` for uniform prior on `[r_grid[0], r_grid[-1]]`."""
    n = len(r_grid)
    m_max = max(log_like)
    vals = [math.exp(v - m_max) for v in log_like]
    cum = [0.0] * n
    for i in range(n - 1):
        dr = r_grid[i + 1] - r_grid[i]
        cum[i + 1] = cum[i] + 0.5 * (vals[i] + vals[i + 1]) * dr
    total = cum[-1]
    span = r_grid[-1] - r_grid[0]
    if total <= 0.0 or span <= 0.0:
        return (float(r_grid[-1]) * q, 0.0)
    log_bf = m_max + math.log(total / span)
    target = q * total
    for i in range(n - 1):
        if cum[i + 1] >= target:
            seg = cum[i + 1] - cum[i]
            frac = (target - cum[i]) / seg if seg > 0.0 else 0.0
            r_q = r_grid[i] + frac * (r_grid[i + 1] - r_grid[i])
            return (float(r_q), float(log_bf))
    return (float(r_grid[-1]), float(log_bf))


def _profile_r95_from_curve(r_grid: Sequence[float], log_prof: Sequence[float]) -> float:
    """One-sided 95% profile likelihood upper limit where `log L(r)` drops by `1.353` (chi2_1 90%/2)."""
    # For one-sided 95% CL, Delta(-2 log L) = z_{0.95}^2 = 1.6448536^2 = 2.70554 -> Delta log L = 1.35277
    thresh = max(log_prof) - 1.3527717
    best_idx = max(range(len(log_prof)), key=lambda i: log_prof[i])
    for i in range(best_idx, len(log_prof) - 1):
        if log_prof[i] >= thresh and log_prof[i + 1] < thresh:
            dl = log_prof[i] - log_prof[i + 1]
            frac = (log_prof[i] - thresh) / dl if dl > 0.0 else 0.0
            return float(r_grid[i] + frac * (r_grid[i + 1] - r_grid[i]))
    return float(r_grid[-1])


def _score_from_sufficient_stats(
    c_vec: Any,
    cache: EchoBasisCache,
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Compute `(log_lambda_marg, log_lambda_prof, best_phi_rad)` from sufficient statistic `c`."""
    n_r = len(cache.r_grid)
    n_p = len(cache.phi_grid)
    log_np = math.log(float(n_p))

    if cache.phase_mode == "independent":
        # Marginalize each echo k's phase independently using its 2x2 Gram block
        r_grid = cache.r_grid
        phi_grid = cache.phi_grid
        k_cnt = cache.n_echoes
        log_marg_list = [0.0] * n_r
        log_prof_list = [0.0] * n_r
        best_phi = 0.0
        for ir, rv in enumerate(r_grid):
            tot_m = 0.0
            tot_p = 0.0
            for k in range(1, k_cnt + 1):
                rk = rv ** k
                c0 = float(c_vec[2 * (k - 1)])
                c1 = float(c_vec[2 * (k - 1) + 1])
                g00 = float(cache.gram[2 * (k - 1)][2 * (k - 1)])
                g01 = float(cache.gram[2 * (k - 1)][2 * (k - 1) + 1])
                g11 = float(cache.gram[2 * (k - 1) + 1][2 * (k - 1) + 1])
                vals_phi = []
                for pv in phi_grid:
                    vc = rk * math.cos(pv)
                    vs = rk * math.sin(pv)
                    ll = vc * c0 + vs * c1 - 0.5 * (g00 * vc * vc + 2.0 * g01 * vc * vs + g11 * vs * vs)
                    vals_phi.append(ll)
                tot_m += _py_logsumexp(vals_phi) - log_np
                tot_p += max(vals_phi)
            log_marg_list[ir] = tot_m
            log_prof_list[ir] = tot_p
        return (tuple(log_marg_list), tuple(log_prof_list), best_phi)

    if cache.use_numpy:
        np = _lazy_numpy()
        assert np is not None
        c_arr = np.asarray(c_vec, dtype=np.float64)
        # (N_r, N_phi, 2K) @ (2K,) -> (N_r, N_phi)
        ll_mat = np.einsum("rpk,k->rp", cache.basis_weights, c_arr) - cache.quad_terms
        row_max = np.max(ll_mat, axis=1)
        log_marg = row_max + np.log(np.sum(np.exp(ll_mat - row_max[:, None]), axis=1)) - log_np
        best_flat = int(np.argmax(ll_mat))
        _, best_ip = divmod(best_flat, n_p)
        return (
            tuple(float(v) for v in log_marg),
            tuple(float(v) for v in row_max),
            float(cache.phi_grid[best_ip]),
        )

    log_marg_py: list[float] = []
    log_prof_py: list[float] = []
    best_ll = -math.inf
    best_phi_py = 0.0
    dim = 2 * cache.n_echoes
    c_list = [float(v) for v in c_vec]
    for ir in range(n_r):
        vals = []
        v_row = cache.basis_weights[ir]
        q_row = cache.quad_terms[ir]
        for ip in range(n_p):
            vec = v_row[ip]
            ll = sum(vec[j] * c_list[j] for j in range(dim)) - q_row[ip]
            vals.append(ll)
            if ll > best_ll:
                best_ll = ll
                best_phi_py = cache.phi_grid[ip]
        log_marg_py.append(_py_logsumexp(vals) - log_np)
        log_prof_py.append(max(vals))
    return (tuple(log_marg_py), tuple(log_prof_py), float(best_phi_py))


def _project_whitened_data_to_echo_stats(
    whitened_data_per_det: Sequence[Any],
    cache: EchoBasisCache,
) -> Any:
    dim = 2 * cache.n_echoes
    if cache.use_numpy:
        np = _lazy_numpy()
        assert np is not None
        c_vec = np.zeros(dim, dtype=np.float64)
        for w_d, wt_d in zip(whitened_data_per_det, cache.whitened_templates):
            c_vec += wt_d.T @ w_d
        return c_vec
    c_py = [0.0] * dim
    for w_d, wt_d in zip(whitened_data_per_det, cache.whitened_templates):
        proj = _py_mat_t_vec(wt_d, w_d)
        for i in range(dim):
            c_py[i] += proj[i]
    return c_py


def evaluate_echo_from_stats(c_vec: Any, cache: EchoBasisCache) -> EchoLikelihoodResult:
    """Compute full `EchoLikelihoodResult` directly from echo sufficient statistics `c_vec`."""
    log_marg, log_prof, best_phi = _score_from_sufficient_stats(c_vec, cache)
    r_90, _ = _trapezoid_cdf_quantile(cache.r_grid, log_marg, 0.90)
    r_95, log_bf = _trapezoid_cdf_quantile(cache.r_grid, log_marg, 0.95)
    r_95_prof = _profile_r95_from_curve(cache.r_grid, log_prof)
    best_ir = max(range(len(log_marg)), key=lambda i: log_marg[i])
    r_95_clamped = min(max(r_95, 1e-12), 1.0 - 1e-12)
    gamma_min = line_width_lower_bound_hz(r_95_clamped, cache.t_echo_s)
    gamma_ratio = line_width_over_spacing_lower_bound(r_95_clamped)
    return EchoLikelihoodResult(
        t_echo_s=cache.t_echo_s,
        delta_hz=cache.delta_hz,
        alpha_step=cache.alpha_step,
        phase_mode=cache.phase_mode,
        r_grid=cache.r_grid,
        log_lambda_marg=log_marg,
        log_lambda_prof=log_prof,
        log_bf_echo=float(log_bf),
        max_log_lambda_prof=float(max(log_prof)),
        r_map=float(cache.r_grid[best_ir]),
        r_90=float(r_90),
        r_95=float(r_95),
        r_95_profile=float(r_95_prof),
        best_phi_rad=float(best_phi),
        gamma_min_hz=float(gamma_min),
        gamma_over_delta_min=float(gamma_ratio),
    )


def evaluate_echo_likelihood(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    alpha_step: float = ALPHA_1BIT,
    n_echoes: int | None = None,
    phase_mode: str = "bounce",
    r_grid: Sequence[float] | None = None,
    n_r: int = 160,
    r_max: float = 1.0,
    n_phase_quad: int = 64,
    basis_cache: EchoBasisCache | None = None,
    precomputed_preps: Sequence[Any] | None = None,
    use_numpy: bool = True,
) -> EchoLikelihoodResult:
    """Evaluate exact echo likelihood, `log BF_echo`, `r_95`, and `Gamma_min` on multi-detector data."""
    cache = (
        basis_cache
        if basis_cache is not None
        else precompute_echo_basis(
            detectors,
            primary,
            alpha_step=alpha_step,
            n_echoes=n_echoes,
            phase_mode=phase_mode,
            r_grid=r_grid,
            n_r=n_r,
            r_max=r_max,
            n_phase_quad=n_phase_quad,
            use_numpy=use_numpy,
            precomputed_preps=precomputed_preps,
        )
    )
    if basis_cache is not None:
        # Whiten supplied detector strains with the cached Cholesky factors
        w_list: list[Any] = []
        if cache.use_numpy:
            np = _lazy_numpy()
            assert np is not None
            for det, pr in zip(detectors, cache.preps):
                y_arr = np.asarray(det.strain_post, dtype=np.float64)
                if pr.conditioned.conditioned:
                    y_arr = y_arr - pr.conditioned.mu_cond
                w_list.append(pr.inv_chol @ y_arr)
        else:
            for det, pr in zip(detectors, cache.preps):
                y_list = [float(v) for v in det.strain_post]
                if pr.conditioned.conditioned:
                    y_list = [y_list[i] - float(pr.conditioned.mu_cond[i]) for i in range(len(y_list))]
                w_list.append(_py_solve_lower_vec(pr.conditioned.chol_eff, y_list))
    else:
        w_list = [pr.whitened_data for pr in cache.preps]

    c_vec = _project_whitened_data_to_echo_stats(w_list, cache)
    return evaluate_echo_from_stats(c_vec, cache)


def evaluate_echo_marginalized_over_remnant(
    detectors: Sequence[DetectorData],
    remnant_samples: Sequence[EchoPrimarySpec],
    *,
    alpha_step: float = ALPHA_1BIT,
    phase_mode: str = "bounce",
    n_r: int = 160,
    r_max: float = 1.0,
    n_phase_quad: int = 64,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Marginalize `Lambda_marg(r)` over posterior `(M_f, chi_f, amplitudes)` samples."""
    if not remnant_samples:
        raise ValueError("r9_ring_empty_remnant_samples")
    r_grid = tuple(float(r_max) * i / float(max(1, n_r - 1)) for i in range(max(2, n_r)))
    np_mod = _lazy_numpy() if use_numpy else None
    t_ref0 = remnant_samples[0].t_ref_geocenter_s
    same_t_ref = all(abs(s.t_ref_geocenter_s - t_ref0) < 1e-12 for s in remnant_samples)
    shared_preps = (
        tuple(
            prepare_detector_whitening(
                det,
                t_ref_geocenter_s=t_ref0,
                use_joint_conditioning=False,
                use_numpy=(np_mod is not None),
            )
            for det in detectors
        )
        if same_t_ref
        else None
    )
    per_sample: list[EchoLikelihoodResult] = []
    for spec in remnant_samples:
        per_sample.append(
            evaluate_echo_likelihood(
                detectors,
                spec,
                alpha_step=alpha_step,
                phase_mode=phase_mode,
                r_grid=r_grid,
                n_phase_quad=n_phase_quad,
                precomputed_preps=shared_preps,
                use_numpy=use_numpy,
            )
        )
    n_s = len(per_sample)
    log_ns = math.log(float(n_s))
    log_marg_avg = tuple(
        _py_logsumexp([res.log_lambda_marg[ir] for res in per_sample]) - log_ns
        for ir in range(len(r_grid))
    )
    r_95, log_bf = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.95)
    r_90, _ = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.90)
    t_echo_median = sorted(res.t_echo_s for res in per_sample)[n_s // 2]
    r_95_clamped = min(max(r_95, 1e-12), 1.0 - 1e-12)
    gamma_min = line_width_lower_bound_hz(r_95_clamped, t_echo_median)
    return {
        "n_remnant_samples": n_s,
        "alpha_step": float(alpha_step),
        "t_echo_median_s": float(t_echo_median),
        "delta_median_hz": 1.0 / float(t_echo_median),
        "log_bf_echo": float(log_bf),
        "r_90": float(r_90),
        "r_95": float(r_95),
        "gamma_min_hz": float(gamma_min),
        "gamma_over_delta_min": float(line_width_over_spacing_lower_bound(r_95_clamped)),
        "r_grid": list(r_grid),
        "log_lambda_marg": list(log_marg_avg),
        "caveat": ECHO_MODEL_CAVEAT,
    }


def evaluate_echo_all_step_sizes(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    phase_mode: str = "bounce",
    n_r: int = 160,
    r_max: float = 1.0,
    n_phase_quad: int = 64,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Evaluate primary 1-bit step plus extra 3-bit and `8*pi` steps (`RING-PLAN.md §6`)."""
    np_mod = _lazy_numpy() if use_numpy else None
    shared_preps = tuple(
        prepare_detector_whitening(
            det,
            t_ref_geocenter_s=primary.t_ref_geocenter_s,
            use_joint_conditioning=False,
            use_numpy=(np_mod is not None),
        )
        for det in detectors
    )
    out: dict[str, Any] = {}
    for label, alpha in ECHO_AREA_STEPS.items():
        res = evaluate_echo_likelihood(
            detectors,
            primary,
            alpha_step=alpha,
            phase_mode=phase_mode,
            n_r=n_r,
            r_max=r_max,
            n_phase_quad=n_phase_quad,
            precomputed_preps=shared_preps,
            use_numpy=use_numpy,
        )
        out[label] = {
            "is_primary": label == PRIMARY_ECHO_STEP_KEY,
            "alpha_step": alpha,
            "t_echo_s": res.t_echo_s,
            "delta_hz": res.delta_hz,
            "log_bf_echo": res.log_bf_echo,
            "r_95": res.r_95,
            "gamma_min_hz": res.gamma_min_hz,
            "gamma_over_delta_min": res.gamma_over_delta_min,
            "caveat": ECHO_MODEL_CAVEAT,
        }
    return out


# ---------------------------------------------------------------------------
# Fast Batch Scoring, Exact Gaussian Null Calibration, & E1..E3 Runners
# ---------------------------------------------------------------------------


def _batch_log_bf_and_r95_np(
    c_batch: Any,
    cache: EchoBasisCache,
) -> tuple[Any, Any]:
    """Vectorized NumPy evaluation of `(log_bf_echo, r_95)` across `B` sufficient-stat vectors `(2K, B)`."""
    np = _lazy_numpy()
    assert np is not None
    n_r = len(cache.r_grid)
    n_p = len(cache.phi_grid)
    log_np = math.log(float(n_p))
    r_arr = np.asarray(cache.r_grid, dtype=np.float64)
    dr = np.diff(r_arr)  # (n_r - 1,)
    span = float(r_arr[-1] - r_arr[0])

    dim = 2 * cache.n_echoes
    b_tot = c_batch.shape[1]
    v_flat = cache.basis_weights.reshape(n_r * n_p, dim)
    q_flat = cache.quad_terms.reshape(n_r * n_p)

    log_bfs = np.empty(b_tot, dtype=np.float64)
    r95s = np.empty(b_tot, dtype=np.float64)
    chunk = 256
    for start in range(0, b_tot, chunk):
        end = min(b_tot, start + chunk)
        cb = c_batch[:, start:end]  # (dim, bs)
        bs = end - start
        # (n_r*n_p, bs) -> (n_r, n_p, bs)
        ll = (v_flat @ cb - q_flat[:, None]).reshape(n_r, n_p, bs)
        m_p = np.max(ll, axis=1)  # (n_r, bs)
        log_marg = m_p + np.log(np.sum(np.exp(ll - m_p[:, None, :]), axis=1)) - log_np  # (n_r, bs)
        m_r = np.max(log_marg, axis=0)  # (bs,)
        vals = np.exp(log_marg - m_r[None, :])  # (n_r, bs)
        seg = 0.5 * (vals[:-1, :] + vals[1:, :]) * dr[:, None]  # (n_r - 1, bs)
        cum = np.vstack([np.zeros((1, bs), dtype=np.float64), np.cumsum(seg, axis=0)])
        total = cum[-1, :]  # (bs,)
        log_bfs[start:end] = m_r + np.log(np.maximum(total, 1e-300) / span)
        targets = 0.95 * total
        for j in range(bs):
            tgt = float(targets[j])
            col = cum[:, j]
            idx = int(np.searchsorted(col, tgt, side="left"))
            if idx <= 0:
                r95s[start + j] = float(r_arr[0])
            elif idx >= n_r:
                r95s[start + j] = float(r_arr[-1])
            else:
                d_c = float(col[idx] - col[idx - 1])
                frac = (tgt - float(col[idx - 1])) / d_c if d_c > 0.0 else 0.0
                r95s[start + j] = float(r_arr[idx - 1] + frac * (r_arr[idx] - r_arr[idx - 1]))
    return (log_bfs, r95s)


def _gram_sqrt_factor(gram: Any, use_numpy: bool) -> Any:
    """Symmetric square-root factor `S` such that `S @ S^T == G` (handles PSD boundary echoes)."""
    if use_numpy:
        np = _lazy_numpy()
        assert np is not None
        g = np.asarray(gram, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (g + g.T))
        eigvals = np.maximum(eigvals, 0.0)
        return eigvecs * np.sqrt(eigvals)[None, :]
    # Pure-Python regularized Cholesky
    dim = len(gram)
    tr = sum(float(gram[i][i]) for i in range(dim))
    eps = max(1e-30, 1e-12 * tr / max(1, dim))
    reg = [[float(gram[i][j]) + (eps if i == j else 0.0) for j in range(dim)] for i in range(dim)]
    return _py_cholesky(reg)


@dataclass(frozen=True)
class NullCalibration:
    """Exact Gaussian null distribution of `log BF_echo` for empirical/parametric p-values."""

    sorted_null_stats: tuple[float, ...]
    threshold_p05: float
    threshold_p01: float
    n_null_draws: int
    seed: int

    def pvalue(self, stat: float) -> float:
        """Exact right-tail survival probability `P_null(T >= stat)`."""
        arr = self.sorted_null_stats
        n = len(arr)
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] < stat:
                lo = mid + 1
            else:
                hi = mid
        n_ge = n - lo
        return (1.0 + n_ge) / (1.0 + n)


def calibrate_gaussian_null_distribution(
    cache: EchoBasisCache,
    *,
    n_null_draws: int = 4000,
    seed: int = 20270102,
) -> NullCalibration:
    """Simulate exact `c ~ N(0, G)` null realizations in the echo sufficient-statistic subspace."""
    if n_null_draws < 100:
        raise ValueError("r9_ring_too_few_null_draws")
    dim = 2 * cache.n_echoes
    s_mat = _gram_sqrt_factor(cache.gram, cache.use_numpy)
    if cache.use_numpy and cache.phase_mode != "independent":
        np = _lazy_numpy()
        assert np is not None
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal((dim, n_null_draws))
        c_batch = s_mat @ z
        log_bfs, _ = _batch_log_bf_and_r95_np(c_batch, cache)
        sorted_stats = tuple(float(v) for v in np.sort(log_bfs))
    else:
        rng_py = random.Random(int(seed))
        stats: list[float] = []
        for _ in range(n_null_draws):
            z_py = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
            c_py = [sum(float(s_mat[i][j]) * z_py[j] for j in range(dim)) for i in range(dim)]
            res = evaluate_echo_from_stats(c_py, cache)
            stats.append(res.log_bf_echo)
        stats.sort()
        sorted_stats = tuple(stats)

    idx_05 = min(len(sorted_stats) - 1, int(math.floor(0.95 * len(sorted_stats))))
    idx_01 = min(len(sorted_stats) - 1, int(math.floor(0.99 * len(sorted_stats))))
    return NullCalibration(
        sorted_null_stats=sorted_stats,
        threshold_p05=sorted_stats[idx_05],
        threshold_p01=sorted_stats[idx_01],
        n_null_draws=len(sorted_stats),
        seed=int(seed),
    )


def _echo_coeff_vector(
    r_true: float,
    phi_true: float,
    n_echoes: int,
    phase_mode: str,
    use_numpy: bool,
) -> Any:
    """Echo basis coefficient vector `v(r, phi)` of length `2 * n_echoes`."""
    dim = 2 * int(n_echoes)
    if use_numpy:
        np = _lazy_numpy()
        assert np is not None
        v = np.zeros(dim, dtype=np.float64)
        for k in range(1, n_echoes + 1):
            rk = float(r_true) ** k
            ang = (k * float(phi_true)) if phase_mode == "bounce" else float(phi_true)
            v[2 * (k - 1)] = rk * math.cos(ang)
            v[2 * (k - 1) + 1] = rk * math.sin(ang)
        return v
    v_py = [0.0] * dim
    for k in range(1, n_echoes + 1):
        rk = float(r_true) ** k
        ang = (k * float(phi_true)) if phase_mode == "bounce" else float(phi_true)
        v_py[2 * (k - 1)] = rk * math.cos(ang)
        v_py[2 * (k - 1) + 1] = rk * math.sin(ang)
    return v_py


def _signal_stats_for_planted_echo(
    r_true: float,
    phi_true: float,
    cache: EchoBasisCache,
) -> Any:
    """Exact noiseless echo sufficient statistic `c_sig = G @ v(r_true, phi_true)`."""
    dim = 2 * cache.n_echoes
    v = _echo_coeff_vector(r_true, phi_true, cache.n_echoes, cache.phase_mode, cache.use_numpy)
    if cache.use_numpy:
        np = _lazy_numpy()
        assert np is not None
        return np.asarray(cache.gram, dtype=np.float64) @ v
    return [sum(float(cache.gram[i][j]) * v[j] for j in range(dim)) for i in range(dim)]


def _build_remnant_joint_gram(
    caches: Sequence[EchoBasisCache],
) -> tuple[Any, list[tuple[int, int]]]:
    """Exact stacked cross-remnant Gram matrix `G_joint = sum_d M_d^T M_d` across `R` remnant caches."""
    use_np = caches[0].use_numpy
    offsets: list[tuple[int, int]] = []
    pos = 0
    for c in caches:
        d_m = 2 * c.n_echoes
        offsets.append((pos, pos + d_m))
        pos += d_m
    tot_dim = pos
    n_det = len(caches[0].preps)

    if use_np:
        np = _lazy_numpy()
        assert np is not None
        g_joint = np.zeros((tot_dim, tot_dim), dtype=np.float64)
        for d_idx in range(n_det):
            m_d = np.hstack([np.asarray(c.whitened_templates[d_idx], dtype=np.float64) for c in caches])
            g_joint += m_d.T @ m_d
        g_joint = 0.5 * (g_joint + g_joint.T)
        return (g_joint, offsets)

    g_py = [[0.0] * tot_dim for _ in range(tot_dim)]
    for d_idx in range(n_det):
        n_samp = caches[0].preps[d_idx].conditioned.n_post
        m_cols: list[list[float]] = []
        for c in caches:
            wt = c.whitened_templates[d_idx]
            dim_m = 2 * c.n_echoes
            for j in range(dim_m):
                m_cols.append([float(wt[i][j]) for i in range(n_samp)])
        for a in range(tot_dim):
            ca = m_cols[a]
            for b in range(a, tot_dim):
                cb = m_cols[b]
                val = sum(ca[i] * cb[i] for i in range(n_samp))
                g_py[a][b] += val
                if b != a:
                    g_py[b][a] += val
    return (g_py, offsets)


def _batch_remnant_marginalized_log_bf_and_r95_np(
    c_per_remnant: Sequence[Any],
    caches: Sequence[EchoBasisCache],
) -> tuple[Any, Any]:
    """Vectorized NumPy remnant-marginalized `(log_bf_echo, r_95)` across `B` trials and `R` remnants."""
    np = _lazy_numpy()
    assert np is not None
    r_cnt = len(caches)
    r_arr = np.asarray(caches[0].r_grid, dtype=np.float64)
    n_r = len(r_arr)
    dr = np.diff(r_arr)
    span = float(r_arr[-1] - r_arr[0])
    log_rc = math.log(float(r_cnt))
    b_tot = int(c_per_remnant[0].shape[1])

    v_flats = [c.basis_weights.reshape(n_r * len(c.phi_grid), 2 * c.n_echoes) for c in caches]
    q_flats = [c.quad_terms.reshape(n_r * len(c.phi_grid)) for c in caches]
    n_ps = [len(c.phi_grid) for c in caches]
    log_nps = [math.log(float(n_p)) for n_p in n_ps]

    log_bfs = np.empty(b_tot, dtype=np.float64)
    r95s = np.empty(b_tot, dtype=np.float64)
    chunk = 256
    for start in range(0, b_tot, chunk):
        end = min(b_tot, start + chunk)
        bs = end - start
        stack_lm = np.empty((r_cnt, n_r, bs), dtype=np.float64)
        for m_idx in range(r_cnt):
            cb = c_per_remnant[m_idx][:, start:end]
            n_p = n_ps[m_idx]
            ll = (v_flats[m_idx] @ cb - q_flats[m_idx][:, None]).reshape(n_r, n_p, bs)
            m_p = np.max(ll, axis=1)
            stack_lm[m_idx] = m_p + np.log(np.sum(np.exp(ll - m_p[:, None, :]), axis=1)) - log_nps[m_idx]
        m_rem = np.max(stack_lm, axis=0)  # (n_r, bs)
        log_marg = m_rem + np.log(np.sum(np.exp(stack_lm - m_rem[None, :, :]), axis=0)) - log_rc
        m_r = np.max(log_marg, axis=0)
        vals = np.exp(log_marg - m_r[None, :])
        seg = 0.5 * (vals[:-1, :] + vals[1:, :]) * dr[:, None]
        cum = np.vstack([np.zeros((1, bs), dtype=np.float64), np.cumsum(seg, axis=0)])
        total = cum[-1, :]
        log_bfs[start:end] = m_r + np.log(np.maximum(total, 1e-300) / span)
        targets = 0.95 * total
        for j in range(bs):
            tgt = float(targets[j])
            col = cum[:, j]
            idx = int(np.searchsorted(col, tgt, side="left"))
            if idx <= 0:
                r95s[start + j] = float(r_arr[0])
            elif idx >= n_r:
                r95s[start + j] = float(r_arr[-1])
            else:
                d_c = float(col[idx] - col[idx - 1])
                frac = (tgt - float(col[idx - 1])) / d_c if d_c > 0.0 else 0.0
                r95s[start + j] = float(r_arr[idx - 1] + frac * (r_arr[idx] - r_arr[idx - 1]))
    return (log_bfs, r95s)


def _calibrate_remnant_marginalized_gaussian_null(
    caches: Sequence[EchoBasisCache],
    *,
    n_null_draws: int = 4000,
    seed: int = 20270102,
    joint_gram_and_offsets: tuple[Any, list[tuple[int, int]]] | None = None,
) -> NullCalibration:
    """Exact stationary Gaussian null distribution of the remnant-marginalized `log BF_echo` statistic.

    Uses the exact cross-remnant covariance `G_joint = sum_d M_d^T M_d` so correlated projections
    across all `R` remnant templates under `w_d ~ N(0, I)` are reproduced without approximation
    and without any self-CDF tautology on empirical noise stretches.
    """
    if n_null_draws < 100:
        raise ValueError("r9_ring_too_few_null_draws")
    g_joint, offsets = (
        joint_gram_and_offsets if joint_gram_and_offsets is not None else _build_remnant_joint_gram(caches)
    )
    use_np = caches[0].use_numpy and caches[0].phase_mode != "independent"
    s_joint = _gram_sqrt_factor(g_joint, caches[0].use_numpy)
    tot_dim = offsets[-1][1]

    if use_np:
        np = _lazy_numpy()
        assert np is not None
        rng = np.random.default_rng(int(seed))
        c_all = s_joint @ rng.standard_normal((tot_dim, int(n_null_draws)))
        c_per_rem = [c_all[a:b, :] for (a, b) in offsets]
        bf_arr, _ = _batch_remnant_marginalized_log_bf_and_r95_np(c_per_rem, caches)
        sorted_stats = tuple(float(v) for v in np.sort(bf_arr))
    else:
        rng_py = random.Random(int(seed))
        r_grid = caches[0].r_grid
        log_rc = math.log(float(len(caches)))
        eff_draws = min(int(n_null_draws), 250)
        stats: list[float] = []
        for _ in range(eff_draws):
            z_py = [rng_py.gauss(0.0, 1.0) for _ in range(tot_dim)]
            c_all_py = [sum(float(s_joint[i][j]) * z_py[j] for j in range(tot_dim)) for i in range(tot_dim)]
            curves = []
            for c_obj, (a, b) in zip(caches, offsets):
                lm, _, _ = _score_from_sufficient_stats(c_all_py[a:b], c_obj)
                curves.append(lm)
            log_marg_avg = [
                _py_logsumexp([curve[ir] for curve in curves]) - log_rc
                for ir in range(len(r_grid))
            ]
            _, lbf_m = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.95)
            stats.append(float(lbf_m))
        stats.sort()
        sorted_stats = tuple(stats)

    idx_05 = min(len(sorted_stats) - 1, int(math.floor(0.95 * len(sorted_stats))))
    idx_01 = min(len(sorted_stats) - 1, int(math.floor(0.99 * len(sorted_stats))))
    return NullCalibration(
        sorted_null_stats=sorted_stats,
        threshold_p05=sorted_stats[idx_05],
        threshold_p01=sorted_stats[idx_01],
        n_null_draws=len(sorted_stats),
        seed=int(seed),
    )


def _project_noise_stretches_to_remnant_stats(
    noise_stretches: Sequence[Sequence[Sequence[float]]],
    caches: Sequence[EchoBasisCache],
    *,
    n_trials: int,
) -> list[Any]:
    """Whiten real off-source `noise_stretches` and project onto every remnant cache `m in 0..R-1`."""
    n_avail = len(noise_stretches)
    if n_avail == 0:
        raise ValueError("r9_ring_empty_noise_stretches")
    n_det = len(caches[0].preps)
    use_np = caches[0].use_numpy

    if use_np:
        np = _lazy_numpy()
        assert np is not None
        w_by_det: list[Any] = []
        for d_idx, pr in enumerate(caches[0].preps):
            y_mat = np.column_stack(
                [np.asarray(noise_stretches[s % n_avail][d_idx], dtype=np.float64) for s in range(n_trials)]
            )
            w_by_det.append(pr.inv_chol @ y_mat)
        c_per_rem: list[Any] = []
        for c_obj in caches:
            c_m = np.zeros((2 * c_obj.n_echoes, n_trials), dtype=np.float64)
            for d_idx in range(n_det):
                c_m += c_obj.whitened_templates[d_idx].T @ w_by_det[d_idx]
            c_per_rem.append(c_m)
        return c_per_rem

    # Pure-Python fallback: return list of length n_trials, each a list over remnants of c_m vectors
    out_py: list[list[list[float]]] = []
    for s in range(n_trials):
        w_list: list[list[float]] = []
        for d_idx, pr in enumerate(caches[0].preps):
            y_list = [float(v) for v in noise_stretches[s % n_avail][d_idx]]
            w_list.append(_py_solve_lower_vec(pr.conditioned.chol_eff, y_list))
        out_py.append([_project_whitened_data_to_echo_stats(w_list, c_obj) for c_obj in caches])
    return out_py


def run_e1_detection_calibration(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    r_plant: float = 0.6,
    n_trials: int = 200,
    p_threshold: float = DEFAULT_E1_P_THRESHOLD,
    alpha_step: float = ALPHA_1BIT,
    phase_mode: str = "bounce",
    n_r: int = 160,
    n_phase_quad: int = 64,
    n_null_draws: int = 4000,
    seed: int = 20270103,
    use_time_domain_injection: bool = False,
    noise_stretches: Sequence[Sequence[Sequence[float]]] | None = None,
    remnant_samples: Sequence[EchoPrimarySpec] | None = None,
    background_stats_sorted: Sequence[float] | None = None,
    watch: RingWatchEmitter | None = None,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """E1 calibration runner (`RING-PLAN.md §6`): plant `n_trials` echoes at `r=0.6`, count detections.

    Supports optional real off-source `noise_stretches`, pre-peak `remnant_samples` marginalization
    over `t_echo`, and empirical `background_stats_sorted` from E3 for exact on-data p-values.
    When those optional parameters are omitted, preserves the exact stationary Gaussian calibration.
    """
    t0 = time.perf_counter()
    if noise_stretches is not None:
        if len(noise_stretches) == 0:
            raise ValueError("r9_ring_empty_e1_noise_stretches")
        for s_idx, per_det in enumerate(noise_stretches):
            for d_idx, seg in enumerate(per_det):
                assert_stretch_data_clean(seg, context=f"e1_stretch_{s_idx}_det_{d_idx}")

    if remnant_samples is not None or noise_stretches is not None:
        specs = list(remnant_samples) if remnant_samples is not None else [primary]
        if not specs:
            raise ValueError("r9_ring_empty_remnant_samples")
        caches = [
            precompute_echo_basis(
                detectors,
                sp,
                alpha_step=alpha_step,
                phase_mode=phase_mode,
                n_r=n_r,
                n_phase_quad=n_phase_quad,
                use_numpy=use_numpy,
            )
            for sp in specs
        ]
        g_joint, offsets = _build_remnant_joint_gram(caches)
        if background_stats_sorted is not None and len(background_stats_sorted) > 0:
            bg_ref = tuple(float(v) for v in background_stats_sorted)
            idx_05 = min(len(bg_ref) - 1, int(math.floor(0.95 * len(bg_ref))))
            thresh_p05 = float(bg_ref[idx_05])
            pval_fn = lambda st: empirical_pvalue_from_background(st, bg_ref)
        else:
            null_cal = _calibrate_remnant_marginalized_gaussian_null(
                caches,
                n_null_draws=n_null_draws,
                seed=seed,
                joint_gram_and_offsets=(g_joint, offsets),
            )
            thresh_p05 = float(null_cal.threshold_p05)
            pval_fn = null_cal.pvalue

        rng_py = random.Random(int(seed) + 17)
        phis = [rng_py.uniform(0.0, 2.0 * math.pi) for _ in range(n_trials)]
        true_rem_idxs = [rng_py.randrange(len(caches)) for _ in range(n_trials)]

        log_bfs: list[float] = []
        r95s: list[float] = []
        pvals: list[float] = []
        detected = 0

        if caches[0].use_numpy and caches[0].phase_mode != "independent":
            np = _lazy_numpy()
            assert np is not None
            if noise_stretches is not None:
                c_per_rem = _project_noise_stretches_to_remnant_stats(
                    noise_stretches, caches, n_trials=n_trials
                )
            else:
                s_joint = _gram_sqrt_factor(g_joint, True)
                rng_np = np.random.default_rng(int(seed) + 101)
                c_all = s_joint @ rng_np.standard_normal((offsets[-1][1], n_trials))
                c_per_rem = [c_all[a:b, :].copy() for (a, b) in offsets]
            # Add exact planted echo signal at true remnant draw `true_rem_idxs[idx]`
            for idx in range(n_trials):
                tm = true_rem_idxs[idx]
                a_t, b_t = offsets[tm]
                v_sig = _echo_coeff_vector(r_plant, phis[idx], caches[tm].n_echoes, caches[tm].phase_mode, True)
                c_sig_all = g_joint[:, a_t:b_t] @ v_sig
                for m_idx, (am, bm) in enumerate(offsets):
                    c_per_rem[m_idx][:, idx] += c_sig_all[am:bm]
            bf_arr, r95_arr = _batch_remnant_marginalized_log_bf_and_r95_np(c_per_rem, caches)
            for idx in range(n_trials):
                bf_v = float(bf_arr[idx])
                pv = float(pval_fn(bf_v))
                log_bfs.append(bf_v)
                r95s.append(float(r95_arr[idx]))
                pvals.append(pv)
                if pv < p_threshold:
                    detected += 1
        else:
            r_grid = caches[0].r_grid
            log_rc = math.log(float(len(caches)))
            if noise_stretches is not None:
                noise_proj = _project_noise_stretches_to_remnant_stats(
                    noise_stretches, caches, n_trials=n_trials
                )
            else:
                s_joint = _gram_sqrt_factor(g_joint, False)
                tot_dim = offsets[-1][1]
                noise_proj = []
                for _ in range(n_trials):
                    z_py = [rng_py.gauss(0.0, 1.0) for _ in range(tot_dim)]
                    c_all_py = [sum(float(s_joint[i][j]) * z_py[j] for j in range(tot_dim)) for i in range(tot_dim)]
                    noise_proj.append([c_all_py[a:b] for (a, b) in offsets])
            for idx in range(n_trials):
                tm = true_rem_idxs[idx]
                a_t, b_t = offsets[tm]
                v_sig = _echo_coeff_vector(r_plant, phis[idx], caches[tm].n_echoes, caches[tm].phase_mode, False)
                curves = []
                for m_idx, (c_obj, (am, bm)) in enumerate(zip(caches, offsets)):
                    c_noise_m = noise_proj[idx][m_idx]
                    c_tot_m = [
                        float(c_noise_m[i]) + sum(float(g_joint[am + i][a_t + j]) * v_sig[j] for j in range(b_t - a_t))
                        for i in range(bm - am)
                    ]
                    lm, _, _ = _score_from_sufficient_stats(c_tot_m, c_obj)
                    curves.append(lm)
                log_marg_avg = [
                    _py_logsumexp([curve[ir] for curve in curves]) - log_rc for ir in range(len(r_grid))
                ]
                r95_v, bf_v = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.95)
                pv = float(pval_fn(float(bf_v)))
                log_bfs.append(float(bf_v))
                r95s.append(float(r95_v))
                pvals.append(pv)
                if pv < p_threshold:
                    detected += 1

        sorted_bf = sorted(log_bfs)
        t_med = sorted(c.t_echo_s for c in caches)[len(caches) // 2]
        return {
            "r_plant": float(r_plant),
            "n_trials": int(n_trials),
            "p_threshold": float(p_threshold),
            "n_detected": int(detected),
            "detection_fraction": detected / float(n_trials),
            "median_log_bf": sorted_bf[len(sorted_bf) // 2],
            "median_r95": sorted(r95s)[len(r95s) // 2],
            "threshold_p05": float(thresh_p05),
            "t_echo_s": float(t_med),
            "real_noise_used": noise_stretches is not None,
            "marginalized_over_remnant": remnant_samples is not None,
            "n_remnant_samples": len(caches),
            "elapsed_s": time.perf_counter() - t0,
        }

    cache = precompute_echo_basis(
        detectors,
        primary,
        alpha_step=alpha_step,
        phase_mode=phase_mode,
        n_r=n_r,
        n_phase_quad=n_phase_quad,
        use_numpy=use_numpy,
    )
    null_cal = calibrate_gaussian_null_distribution(cache, n_null_draws=n_null_draws, seed=seed)
    dim = 2 * cache.n_echoes
    s_mat = _gram_sqrt_factor(cache.gram, cache.use_numpy)
    rng_py = random.Random(int(seed) + 17)
    phis = [rng_py.uniform(0.0, 2.0 * math.pi) for _ in range(n_trials)]

    log_bfs: list[float] = []
    r95s: list[float] = []
    pvals: list[float] = []
    detected = 0

    if cache.use_numpy and (not use_time_domain_injection) and cache.phase_mode != "independent":
        np = _lazy_numpy()
        assert np is not None
        rng_np = np.random.default_rng(int(seed) + 101)
        z = rng_np.standard_normal((dim, n_trials))
        c_batch = s_mat @ z
        for idx, phi in enumerate(phis):
            c_batch[:, idx] += _signal_stats_for_planted_echo(r_plant, phi, cache)
        bf_arr, r95_arr = _batch_log_bf_and_r95_np(c_batch, cache)
        for idx in range(n_trials):
            bf_v = float(bf_arr[idx])
            pv = null_cal.pvalue(bf_v)
            log_bfs.append(bf_v)
            r95s.append(float(r95_arr[idx]))
            pvals.append(pv)
            if pv < p_threshold:
                detected += 1
            if watch is not None and ((idx + 1) % 25 == 0 or idx + 1 == n_trials):
                watch.tick(
                    "echo detection check",
                    idx + 1,
                    n_trials,
                    num={"found": detected, "r_plant": r_plant},
                )
    else:
        np = _lazy_numpy() if cache.use_numpy else None
        rng_np = np.random.default_rng(int(seed) + 101) if np is not None else None
        for idx, phi in enumerate(phis):
            if use_time_domain_injection:
                injected_dets: list[DetectorData] = []
                for det, pr in zip(detectors, cache.preps):
                    n_d = len(det.strain_post)
                    if np is not None and rng_np is not None:
                        times = det.t_start_s + np.arange(n_d, dtype=np.float64) / det.sample_rate_hz
                        noise = pr.conditioned.chol_eff @ rng_np.standard_normal(n_d)
                        sig = synthesize_echo_train_strain(
                            times,
                            primary,
                            r_echo=r_plant,
                            phi_echo_rad=phi,
                            alpha_step=alpha_step,
                            n_echoes=cache.n_echoes,
                            phase_mode=phase_mode,
                            f_plus=det.f_plus,
                            f_cross=det.f_cross,
                            time_delay_s=det.time_delay_s,
                            cal_amp_offset=det.cal_amp_offset,
                            cal_phase_rad=det.cal_phase_rad,
                            cal_time_s=det.cal_time_s,
                            use_numpy=True,
                        )
                        injected_dets.append(replace(det, strain_post=(noise + sig).tolist()))
                    else:
                        times_py = [det.t_start_s + i / det.sample_rate_hz for i in range(n_d)]
                        z_n = [rng_py.gauss(0.0, 1.0) for _ in range(n_d)]
                        L = pr.conditioned.chol_eff
                        noise_py = [sum(L[i][j] * z_n[j] for j in range(i + 1)) for i in range(n_d)]
                        sig_py = synthesize_echo_train_strain(
                            times_py,
                            primary,
                            r_echo=r_plant,
                            phi_echo_rad=phi,
                            alpha_step=alpha_step,
                            n_echoes=cache.n_echoes,
                            phase_mode=phase_mode,
                            f_plus=det.f_plus,
                            f_cross=det.f_cross,
                            time_delay_s=det.time_delay_s,
                            cal_amp_offset=det.cal_amp_offset,
                            cal_phase_rad=det.cal_phase_rad,
                            cal_time_s=det.cal_time_s,
                            use_numpy=False,
                        )
                        injected_dets.append(
                            replace(det, strain_post=[noise_py[i] + sig_py[i] for i in range(n_d)])
                        )
                res = evaluate_echo_likelihood(injected_dets, primary, basis_cache=cache)
            else:
                z_py = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
                c_noise = [sum(float(s_mat[i][j]) * z_py[j] for j in range(dim)) for i in range(dim)]
                c_sig = _signal_stats_for_planted_echo(r_plant, phi, cache)
                c_tot = [c_noise[i] + float(c_sig[i]) for i in range(dim)]
                res = evaluate_echo_from_stats(c_tot, cache)
            pv = null_cal.pvalue(res.log_bf_echo)
            log_bfs.append(res.log_bf_echo)
            r95s.append(res.r_95)
            pvals.append(pv)
            if pv < p_threshold:
                detected += 1
            if watch is not None and ((idx + 1) % 25 == 0 or idx + 1 == n_trials):
                watch.tick(
                    "echo detection check",
                    idx + 1,
                    n_trials,
                    num={"found": detected, "r_plant": r_plant},
                )

    if watch is not None:
        med_bf_now = sorted(log_bfs)[len(log_bfs) // 2]
        med_p_now = sorted(pvals)[len(pvals) // 2]
        med_r95_now = sorted(r95s)[len(r95s) // 2]
        r95_c = min(max(med_r95_now, 1e-12), 1.0 - 1e-12)
        watch.echo_state(
            done=n_trials,
            of=n_trials,
            echo_t_ms=cache.t_echo_s * 1000.0,
            noise_hist_points=[[i + 1, log_bfs[i], pvals[i]] for i in range(len(log_bfs))],
            echo_ev_stat=med_bf_now,
            echo_p=med_p_now,
            echo_r95=med_r95_now,
            echo_g_min=line_width_lower_bound_hz(r95_c, cache.t_echo_s),
            part="echo detection check",
            now=True,
        )
        watch.end("done", part="echo detection check", done=n_trials, of=n_trials, num={"found": detected})

    sorted_bf = sorted(log_bfs)
    return {
        "r_plant": float(r_plant),
        "n_trials": int(n_trials),
        "p_threshold": float(p_threshold),
        "n_detected": int(detected),
        "detection_fraction": detected / float(n_trials),
        "median_log_bf": sorted_bf[len(sorted_bf) // 2],
        "median_r95": sorted(r95s)[len(r95s) // 2],
        "threshold_p05": null_cal.threshold_p05,
        "t_echo_s": cache.t_echo_s,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_e2_upper_limit_coverage(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    n_trials: int = 300,
    r_max: float = 1.0,
    alpha_step: float = ALPHA_1BIT,
    phase_mode: str = "bounce",
    n_r: int = 160,
    n_phase_quad: int = 64,
    seed: int = 20270104,
    noise_stretches: Sequence[Sequence[Sequence[float]]] | None = None,
    remnant_samples: Sequence[EchoPrimarySpec] | None = None,
    watch: RingWatchEmitter | None = None,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """E2 calibration runner (`RING-PLAN.md §6`): 300 `r_true ~ Uniform[0, 1]` echoes; check `r_true <= r_95` (>= 274).

    Supports optional real off-source `noise_stretches` and pre-peak `remnant_samples` marginalization
    over `t_echo` (identical statistic to E3/E4).
    """
    t0 = time.perf_counter()
    if noise_stretches is not None:
        if len(noise_stretches) == 0:
            raise ValueError("r9_ring_empty_e2_noise_stretches")
        for s_idx, per_det in enumerate(noise_stretches):
            for d_idx, seg in enumerate(per_det):
                assert_stretch_data_clean(seg, context=f"e2_stretch_{s_idx}_det_{d_idx}")

    if remnant_samples is not None or noise_stretches is not None:
        specs = list(remnant_samples) if remnant_samples is not None else [primary]
        if not specs:
            raise ValueError("r9_ring_empty_remnant_samples")
        caches = [
            precompute_echo_basis(
                detectors,
                sp,
                alpha_step=alpha_step,
                phase_mode=phase_mode,
                n_r=n_r,
                r_max=r_max,
                n_phase_quad=n_phase_quad,
                use_numpy=use_numpy,
            )
            for sp in specs
        ]
        g_joint, offsets = _build_remnant_joint_gram(caches)
        rng_py = random.Random(int(seed))
        r_trues = [rng_py.uniform(0.0, float(r_max)) for _ in range(n_trials)]
        phis = [rng_py.uniform(0.0, 2.0 * math.pi) for _ in range(n_trials)]
        true_rem_idxs = [rng_py.randrange(len(caches)) for _ in range(n_trials)]

        r95_list: list[float] = []
        covered = 0

        if caches[0].use_numpy and caches[0].phase_mode != "independent":
            np = _lazy_numpy()
            assert np is not None
            if noise_stretches is not None:
                c_per_rem = _project_noise_stretches_to_remnant_stats(
                    noise_stretches, caches, n_trials=n_trials
                )
            else:
                s_joint = _gram_sqrt_factor(g_joint, True)
                rng_np = np.random.default_rng(int(seed) + 202)
                c_all = s_joint @ rng_np.standard_normal((offsets[-1][1], n_trials))
                c_per_rem = [c_all[a:b, :].copy() for (a, b) in offsets]
            for idx in range(n_trials):
                tm = true_rem_idxs[idx]
                a_t, b_t = offsets[tm]
                v_sig = _echo_coeff_vector(r_trues[idx], phis[idx], caches[tm].n_echoes, caches[tm].phase_mode, True)
                c_sig_all = g_joint[:, a_t:b_t] @ v_sig
                for m_idx, (am, bm) in enumerate(offsets):
                    c_per_rem[m_idx][:, idx] += c_sig_all[am:bm]
            _, r95_arr = _batch_remnant_marginalized_log_bf_and_r95_np(c_per_rem, caches)
            for idx in range(n_trials):
                r95_v = float(r95_arr[idx])
                r95_list.append(r95_v)
                if r_trues[idx] <= r95_v:
                    covered += 1
        else:
            r_grid = caches[0].r_grid
            log_rc = math.log(float(len(caches)))
            if noise_stretches is not None:
                noise_proj = _project_noise_stretches_to_remnant_stats(
                    noise_stretches, caches, n_trials=n_trials
                )
            else:
                s_joint = _gram_sqrt_factor(g_joint, False)
                tot_dim = offsets[-1][1]
                noise_proj = []
                for _ in range(n_trials):
                    z_py = [rng_py.gauss(0.0, 1.0) for _ in range(tot_dim)]
                    c_all_py = [sum(float(s_joint[i][j]) * z_py[j] for j in range(tot_dim)) for i in range(tot_dim)]
                    noise_proj.append([c_all_py[a:b] for (a, b) in offsets])
            for idx in range(n_trials):
                tm = true_rem_idxs[idx]
                a_t, b_t = offsets[tm]
                v_sig = _echo_coeff_vector(r_trues[idx], phis[idx], caches[tm].n_echoes, caches[tm].phase_mode, False)
                curves = []
                for m_idx, (c_obj, (am, bm)) in enumerate(zip(caches, offsets)):
                    c_noise_m = noise_proj[idx][m_idx]
                    c_tot_m = [
                        float(c_noise_m[i]) + sum(float(g_joint[am + i][a_t + j]) * v_sig[j] for j in range(b_t - a_t))
                        for i in range(bm - am)
                    ]
                    lm, _, _ = _score_from_sufficient_stats(c_tot_m, c_obj)
                    curves.append(lm)
                log_marg_avg = [
                    _py_logsumexp([curve[ir] for curve in curves]) - log_rc for ir in range(len(r_grid))
                ]
                r95_v, _ = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.95)
                r95_list.append(float(r95_v))
                if r_trues[idx] <= float(r95_v):
                    covered += 1

        t_med = sorted(c.t_echo_s for c in caches)[len(caches) // 2]
        return {
            "n_trials": int(n_trials),
            "r_max": float(r_max),
            "n_covered": int(covered),
            "coverage_fraction": covered / float(n_trials),
            "median_r95": sorted(r95_list)[len(r95_list) // 2],
            "t_echo_s": float(t_med),
            "real_noise_used": noise_stretches is not None,
            "marginalized_over_remnant": remnant_samples is not None,
            "n_remnant_samples": len(caches),
            "elapsed_s": time.perf_counter() - t0,
        }

    cache = precompute_echo_basis(
        detectors,
        primary,
        alpha_step=alpha_step,
        phase_mode=phase_mode,
        n_r=n_r,
        r_max=r_max,
        n_phase_quad=n_phase_quad,
        use_numpy=use_numpy,
    )
    dim = 2 * cache.n_echoes
    s_mat = _gram_sqrt_factor(cache.gram, cache.use_numpy)
    rng_py = random.Random(int(seed))
    r_trues = [rng_py.uniform(0.0, float(r_max)) for _ in range(n_trials)]
    phis = [rng_py.uniform(0.0, 2.0 * math.pi) for _ in range(n_trials)]

    r95_list: list[float] = []
    covered = 0

    if cache.use_numpy and cache.phase_mode != "independent":
        np = _lazy_numpy()
        assert np is not None
        rng_np = np.random.default_rng(int(seed) + 202)
        c_batch = s_mat @ rng_np.standard_normal((dim, n_trials))
        for idx in range(n_trials):
            c_batch[:, idx] += _signal_stats_for_planted_echo(r_trues[idx], phis[idx], cache)
        _, r95_arr = _batch_log_bf_and_r95_np(c_batch, cache)
        for idx in range(n_trials):
            r95_v = float(r95_arr[idx])
            r95_list.append(r95_v)
            if r_trues[idx] <= r95_v:
                covered += 1
            if watch is not None and ((idx + 1) % 30 == 0 or idx + 1 == n_trials):
                watch.tick(
                    "echo limit coverage",
                    idx + 1,
                    n_trials,
                    num={"covered": covered, "trials": idx + 1},
                )
    else:
        for idx in range(n_trials):
            z_py = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
            c_noise = [sum(float(s_mat[i][j]) * z_py[j] for j in range(dim)) for i in range(dim)]
            c_sig = _signal_stats_for_planted_echo(r_trues[idx], phis[idx], cache)
            c_tot = [c_noise[i] + float(c_sig[i]) for i in range(dim)]
            res = evaluate_echo_from_stats(c_tot, cache)
            r95_list.append(res.r_95)
            if r_trues[idx] <= res.r_95:
                covered += 1
            if watch is not None and ((idx + 1) % 30 == 0 or idx + 1 == n_trials):
                watch.tick(
                    "echo limit coverage",
                    idx + 1,
                    n_trials,
                    num={"covered": covered, "trials": idx + 1},
                )

    if watch is not None:
        watch.state(
            "echo limit coverage",
            n_trials,
            n_trials,
            num={"covered": covered, "trials": n_trials},
            series={"r_cover": [[r_trues[i], r95_list[i]] for i in range(len(r_trues))]},
            now=True,
        )
        watch.end("done", part="echo limit coverage", done=n_trials, of=n_trials, num={"covered": covered})

    return {
        "n_trials": int(n_trials),
        "r_max": float(r_max),
        "n_covered": int(covered),
        "coverage_fraction": covered / float(n_trials),
        "median_r95": sorted(r95_list)[len(r95_list) // 2],
        "t_echo_s": cache.t_echo_s,
        "elapsed_s": time.perf_counter() - t0,
    }


def assert_non_overlapping_stretches(
    stretch_bounds_s: Sequence[tuple[float, float]],
    *,
    min_gap_s: float = E3_MIN_GAP_S,
) -> None:
    """Fail-closed guard ensuring E3 background noise stretches are non-overlapping with gap `>= min_gap_s` (`0.25 s`)."""
    if not math.isfinite(min_gap_s) or min_gap_s < E3_MIN_GAP_S:
        raise ValueError(
            f"r9_ring_e3_gap_too_small: min_gap_s={min_gap_s} < required {E3_MIN_GAP_S}"
        )
    if not stretch_bounds_s:
        return
    ordered = sorted((float(a), float(b)) for a, b in stretch_bounds_s)
    for idx, (a, b) in enumerate(ordered):
        if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
            raise ValueError(f"r9_ring_invalid_noise_stretch_bounds: idx={idx}, ({a}, {b})")
        if idx > 0 and a < ordered[idx - 1][1]:
            raise ValueError(
                f"r9_ring_overlapping_noise_stretches: stretch {idx} starts at {a} < prev end {ordered[idx - 1][1]}"
            )
        if idx > 0 and (a - ordered[idx - 1][1]) < (min_gap_s - 1e-9):
            raise ValueError(
                f"r9_ring_e3_insufficient_stretch_gap: gap={a - ordered[idx - 1][1]:.6f}s < min_gap_s={min_gap_s}s"
            )


def run_e3_noise_stretch_calibration(
    detectors: Sequence[DetectorData],
    primary: EchoPrimarySpec,
    *,
    noise_stretches: Sequence[Sequence[Sequence[float]]] | None = None,
    stretch_bounds_s: Sequence[tuple[float, float]] | None = None,
    dq_masks: Sequence[Sequence[Sequence[bool]]] | None = None,
    remnant_samples: Sequence[EchoPrimarySpec] | None = None,
    n_stretches: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
    min_gap_s: float = E3_MIN_GAP_S,
    alpha_step: float = ALPHA_1BIT,
    phase_mode: str = "bounce",
    n_r: int = 160,
    n_phase_quad: int = 64,
    n_null_draws: int = 6000,
    seed: int = 20270105,
    watch: RingWatchEmitter | None = None,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """E3 non-overlapping noise stretch calibration (`N >= 2,000`, `min_gap_s >= 0.25 s`, `30..70 per 1,000` with `p < 0.05`).

    - Rejects any stretch violating `min_gap_s >= 0.25 s` or containing NaN/Inf/DQ-gap samples.
    - When `remnant_samples` is provided, runs the EXACT same `t_echo`-marginalized statistic over
      the pre-peak GR remnant `(M_f, chi_f)` posterior on every single noise stretch so look-elsewhere
      is calibrated identically to the on-source echo statistic.
    """
    t0 = time.perf_counter()
    if stretch_bounds_s is not None:
        assert_non_overlapping_stretches(stretch_bounds_s, min_gap_s=min_gap_s)

    if noise_stretches is not None:
        for s_idx, per_det in enumerate(noise_stretches):
            for d_idx, seg in enumerate(per_det):
                dm = dq_masks[s_idx][d_idx] if dq_masks is not None else None
                assert_stretch_data_clean(seg, dq_mask=dm, context=f"e3_stretch_{s_idx}_det_{d_idx}")

    # Remnant-marginalized E3 calibration path: runs exact same marginalized statistic on every stretch
    # and scores every stretch against the calibrated remnant-marginalized Gaussian null (zero self-CDF tautology!).
    if remnant_samples is not None:
        if len(remnant_samples) == 0:
            raise ValueError("r9_ring_empty_remnant_samples")
        caches = [
            precompute_echo_basis(
                detectors,
                spec,
                alpha_step=alpha_step,
                phase_mode=phase_mode,
                n_r=n_r,
                n_phase_quad=n_phase_quad,
                use_numpy=use_numpy,
            )
            for spec in remnant_samples
        ]
        total_stretches = len(noise_stretches) if noise_stretches is not None else int(n_stretches)
        if total_stretches < 1:
            raise ValueError("r9_ring_empty_e3_stretches")

        g_joint, offsets = _build_remnant_joint_gram(caches)
        null_cal_m = _calibrate_remnant_marginalized_gaussian_null(
            caches,
            n_null_draws=max(100, int(n_null_draws)),
            seed=seed,
            joint_gram_and_offsets=(g_joint, offsets),
        )
        np = _lazy_numpy() if caches[0].use_numpy else None
        bg_stats_marg: list[float] = []

        if caches[0].use_numpy and caches[0].phase_mode != "independent" and np is not None:
            if noise_stretches is not None:
                c_per_rem = _project_noise_stretches_to_remnant_stats(
                    noise_stretches, caches, n_trials=total_stretches
                )
            else:
                rng_np = np.random.default_rng(int(seed) + 303)
                w_by_det: list[Any] = []
                for pr in caches[0].preps:
                    n_d = pr.conditioned.n_post
                    y_td = pr.conditioned.chol_eff @ rng_np.standard_normal((n_d, total_stretches))
                    w_by_det.append(pr.inv_chol @ y_td)
                c_per_rem = []
                for c_obj in caches:
                    c_m = np.zeros((2 * c_obj.n_echoes, total_stretches), dtype=np.float64)
                    for d_idx in range(len(caches[0].preps)):
                        c_m += c_obj.whitened_templates[d_idx].T @ w_by_det[d_idx]
                    c_per_rem.append(c_m)
            bf_arr, _ = _batch_remnant_marginalized_log_bf_and_r95_np(c_per_rem, caches)
            bg_stats_marg = [float(v) for v in bf_arr]
        else:
            rng_py = random.Random(int(seed) + 303)
            r_grid = caches[0].r_grid
            log_ns = math.log(float(len(caches)))
            for s_idx in range(total_stretches):
                w_list_s: list[Any] = []
                for d_idx, pr in enumerate(caches[0].preps):
                    n_d = pr.conditioned.n_post
                    if noise_stretches is not None:
                        w_list_s.append(
                            _py_solve_lower_vec(pr.conditioned.chol_eff, [float(v) for v in noise_stretches[s_idx][d_idx]])
                        )
                    else:
                        z_n = [rng_py.gauss(0.0, 1.0) for _ in range(n_d)]
                        L = pr.conditioned.chol_eff
                        y_list = [sum(L[i][j] * z_n[j] for j in range(i + 1)) for i in range(n_d)]
                        w_list_s.append(_py_solve_lower_vec(L, y_list))
                per_rem_curves = []
                for c_obj in caches:
                    cv = _project_whitened_data_to_echo_stats(w_list_s, c_obj)
                    lm, _, _ = _score_from_sufficient_stats(cv, c_obj)
                    per_rem_curves.append(lm)
                log_marg_avg = [
                    _py_logsumexp([curve[ir] for curve in per_rem_curves]) - log_ns
                    for ir in range(len(r_grid))
                ]
                _, lbf_m = _trapezoid_cdf_quantile(r_grid, log_marg_avg, 0.95)
                bg_stats_marg.append(float(lbf_m))

        bg_sorted = sorted(bg_stats_marg)
        n_tot = len(bg_stats_marg)
        bg_pvals_m: list[float] = []
        n_below_m = 0
        for st in bg_stats_marg:
            pv = null_cal_m.pvalue(st)
            bg_pvals_m.append(pv)
            if pv < 0.05:
                n_below_m += 1
        unif_m = test_catalog_pvalue_uniformity(bg_pvals_m)
        t_med = sorted(c.t_echo_s for c in caches)[len(caches) // 2]
        return {
            "n_stretches": int(n_tot),
            "n_remnant_samples": len(caches),
            "marginalized_over_remnant": True,
            "n_below_p05": int(n_below_m),
            "frac_below_p05": n_below_m / float(n_tot),
            "per_1000_below_p05": 1000.0 * n_below_m / float(n_tot),
            "threshold_p05": float(null_cal_m.threshold_p05),
            "background_stats_sorted": bg_sorted,
            "uniformity": unif_m,
            "t_echo_s": float(t_med),
            "elapsed_s": time.perf_counter() - t0,
        }

    cache = precompute_echo_basis(
        detectors,
        primary,
        alpha_step=alpha_step,
        phase_mode=phase_mode,
        n_r=n_r,
        n_phase_quad=n_phase_quad,
        use_numpy=use_numpy,
    )
    null_cal = calibrate_gaussian_null_distribution(cache, n_null_draws=n_null_draws, seed=seed)

    total_stretches = len(noise_stretches) if noise_stretches is not None else int(n_stretches)
    if total_stretches < 1:
        raise ValueError("r9_ring_empty_e3_stretches")

    dim = 2 * cache.n_echoes
    bg_stats: list[float] = []
    bg_pvals: list[float] = []
    n_below_05 = 0

    if cache.use_numpy and cache.phase_mode != "independent":
        np = _lazy_numpy()
        assert np is not None
        c_batch = np.zeros((dim, total_stretches), dtype=np.float64)
        if noise_stretches is not None:
            for d_idx, (pr, wt_d) in enumerate(zip(cache.preps, cache.whitened_templates)):
                # Shape (N_d, total_stretches)
                y_mat = np.column_stack(
                    [np.asarray(noise_stretches[s][d_idx], dtype=np.float64) for s in range(total_stretches)]
                )
                w_mat = pr.inv_chol @ y_mat
                c_batch += wt_d.T @ w_mat
        else:
            # Generate full independent colored time-domain stretches per detector, then whiten & project
            rng_np = np.random.default_rng(int(seed) + 303)
            for pr, wt_d in zip(cache.preps, cache.whitened_templates):
                n_d = pr.conditioned.n_post
                # Synthesize colored time-domain noise Y = L_d Z, then whiten W = inv_chol @ Y
                # (explicit full time-domain round-trip tests the whitening operator end-to-end!)
                z_td = rng_np.standard_normal((n_d, total_stretches))
                y_td = pr.conditioned.chol_eff @ z_td
                w_td = pr.inv_chol @ y_td
                c_batch += wt_d.T @ w_td
        bf_arr, _ = _batch_log_bf_and_r95_np(c_batch, cache)
        for s_idx in range(total_stretches):
            st = float(bf_arr[s_idx])
            pv = null_cal.pvalue(st)
            bg_stats.append(st)
            bg_pvals.append(pv)
            if pv < 0.05:
                n_below_05 += 1
            if watch is not None and ((s_idx + 1) % 200 == 0 or s_idx + 1 == total_stretches):
                watch.tick(
                    "echo noise stretches",
                    s_idx + 1,
                    total_stretches,
                    num={"below_p05": n_below_05},
                )
    else:
        rng_py = random.Random(int(seed) + 303)
        for s_idx in range(total_stretches):
            w_list: list[list[float]] = []
            for d_idx, pr in enumerate(cache.preps):
                n_d = pr.conditioned.n_post
                if noise_stretches is not None:
                    y_list = [float(v) for v in noise_stretches[s_idx][d_idx]]
                else:
                    z_n = [rng_py.gauss(0.0, 1.0) for _ in range(n_d)]
                    L = pr.conditioned.chol_eff
                    y_list = [sum(L[i][j] * z_n[j] for j in range(i + 1)) for i in range(n_d)]
                w_d = _py_solve_lower_vec(pr.conditioned.chol_eff, y_list)
                w_list.append(w_d)
            c_vec = _project_whitened_data_to_echo_stats(w_list, cache)
            res = evaluate_echo_from_stats(c_vec, cache)
            pv = null_cal.pvalue(res.log_bf_echo)
            bg_stats.append(res.log_bf_echo)
            bg_pvals.append(pv)
            if pv < 0.05:
                n_below_05 += 1
            if watch is not None and ((s_idx + 1) % 200 == 0 or s_idx + 1 == total_stretches):
                watch.tick(
                    "echo noise stretches",
                    s_idx + 1,
                    total_stretches,
                    num={"below_p05": n_below_05},
                )

    if watch is not None:
        watch.state(
            "echo noise stretches",
            total_stretches,
            total_stretches,
            num={"below_p05": n_below_05, "stretches": total_stretches},
            now=True,
        )
        watch.end(
            "done",
            part="echo noise stretches",
            done=total_stretches,
            of=total_stretches,
            num={"below_p05": n_below_05},
        )

    bg_sorted = sorted(bg_stats)
    unif = test_catalog_pvalue_uniformity(bg_pvals)
    return {
        "n_stretches": int(total_stretches),
        "n_below_p05": int(n_below_05),
        "frac_below_p05": n_below_05 / float(total_stretches),
        "per_1000_below_p05": 1000.0 * n_below_05 / float(total_stretches),
        "background_stats_sorted": bg_sorted,
        "uniformity": unif,
        "t_echo_s": cache.t_echo_s,
        "elapsed_s": time.perf_counter() - t0,
    }


def empirical_pvalue_from_background(
    event_log_bf: float,
    background_stats_sorted: Sequence[float],
) -> float:
    """Exact Phipson-Smyth empirical p-value `(1 + #{b : T_b >= T_event}) / (N_bg + 1)`."""
    n = len(background_stats_sorted)
    if n == 0:
        raise ValueError("r9_ring_empty_background_stats")
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if background_stats_sorted[mid] < event_log_bf:
            lo = mid + 1
        else:
            hi = mid
    n_ge = n - lo
    return (1.0 + n_ge) / (1.0 + n)


# ---------------------------------------------------------------------------
# Whole-Catalog p-Value Uniformity Tests (KS, Exact Fisher, Anderson-Darling)
# ---------------------------------------------------------------------------


def _ks_survival(d_stat: float, n: int) -> float:
    """Stephens-corrected Kolmogorov-Smirnov survival probability `P(D_n >= d_stat)`."""
    if d_stat <= 0.0:
        return 1.0
    if d_stat >= 1.0:
        return 0.0
    sq_n = math.sqrt(float(n))
    lam = (sq_n + 0.12 + 0.11 / sq_n) * d_stat
    if lam <= 0.0:
        return 1.0
    s = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        s += term if (k % 2 == 1) else -term
        if term < 1e-16:
            break
    return max(0.0, min(1.0, 2.0 * s))


def _chi2_even_df_survival(chi2_val: float, m_half_df: int) -> float:
    """Exact survival function `P(Chi^2_{2M} >= x) = exp(-x/2) * sum_{k=0}^{M-1} (x/2)^k / k!`."""
    if chi2_val <= 0.0:
        return 1.0
    x = 0.5 * chi2_val
    # Compute in log-space to avoid overflow for large x or M
    log_terms: list[float] = []
    log_x = math.log(x)
    log_fact = 0.0
    for k in range(m_half_df):
        if k > 0:
            log_fact += math.log(float(k))
        log_terms.append(-x + k * log_x - log_fact)
    m_max = max(log_terms)
    if m_max < -700.0:
        return 0.0
    val = math.exp(m_max) * sum(math.exp(lt - m_max) for lt in log_terms)
    return max(0.0, min(1.0, val))


def _anderson_darling_uniform_pvalue(a2: float, n: int) -> float:
    """Marsaglia & Marsaglia (2004) asymptotic/finite-sample p-value for Uniform(0,1) A^2."""
    # Finite-sample adjustment to asymptotic distribution (Marsaglia & Marsaglia 2004)
    if a2 <= 0.0:
        return 1.0
    if a2 < 2.0:
        cdf_inf = (
            (1.0 / math.sqrt(a2))
            * math.exp(-1.2337141 / a2)
            * (
                2.00012
                + (
                    0.247105
                    - (0.0649821 - (0.0347962 - (0.011672 - 0.00168691 * a2) * a2) * a2) * a2
                )
                * a2
            )
        )
    else:
        cdf_inf = math.exp(
            -math.exp(
                1.0776
                - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * a2) * a2) * a2) * a2)
                * a2
            )
        )
    # Small-sample correction errfix(n, x) from Marsaglia & Marsaglia (2004)
    x = max(0.0, min(1.0, cdf_inf))
    if n >= 1:
        c = 0.01265 + 0.1757 / float(n)
        if x < c:
            t = x / c
            t = math.sqrt(t) * (1.0 - t) * (49.0 * t - 102.0)
            x += t * (0.0037 / (n * n) + 0.00078 / n + 0.00006) / float(n)
        elif x < 0.8:
            t = (x - c) / (0.8 - c)
            t = -0.00022633 + (6.54034 - (14.6538 - (14.458 - (8.259 - 1.91864 * t) * t) * t) * t) * t
            x += t * (0.04213 + 0.01365 / n) / float(n)
        else:
            t = (x - 0.8) / 0.2
            t = -130.2137 + (745.2337 - (1705.091 - (1950.646 - (1116.360 - 255.7844 * t) * t) * t) * t) * t
            x += t / float(n)
    return max(0.0, min(1.0, 1.0 - x))


def test_catalog_pvalue_uniformity(p_values: Sequence[float]) -> dict[str, Any]:
    """Whole-catalog uniformity suite across event p-values (KS, Fisher, Anderson-Darling)."""
    m = len(p_values)
    if m == 0:
        raise ValueError("r9_ring_empty_pvalues")
    u = sorted(float(v) for v in p_values)
    if any((not math.isfinite(v)) or v < 0.0 or v > 1.0 for v in u):
        raise ValueError("r9_ring_invalid_pvalue_range")

    # 1. Kolmogorov-Smirnov
    d_plus = max((i + 1) / float(m) - u[i] for i in range(m))
    d_minus = max(u[i] - i / float(m) for i in range(m))
    ks_stat = max(0.0, d_plus, d_minus)
    ks_p = _ks_survival(ks_stat, m)

    # 2. Exact Fisher combined test
    fisher_stat = -2.0 * sum(math.log(max(v, 1e-300)) for v in u)
    fisher_p = _chi2_even_df_survival(fisher_stat, m)

    # 3. Anderson-Darling
    u_clamped = [min(1.0 - 1e-15, max(1e-15, v)) for v in u]
    ad_sum = sum(
        (2 * i + 1) * (math.log(u_clamped[i]) + math.log(1.0 - u_clamped[m - 1 - i]))
        for i in range(m)
    )
    ad_stat = -float(m) - ad_sum / float(m)
    ad_p = _anderson_darling_uniform_pvalue(ad_stat, m)

    n_below_05 = sum(1 for v in u if v < 0.05)
    return {
        "n_events": m,
        "n_below_p05": n_below_05,
        "expected_below_p05": 0.05 * m,
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_p,
        "fisher_statistic": fisher_stat,
        "fisher_df": 2 * m,
        "fisher_pvalue": fisher_p,
        "anderson_darling_statistic": ad_stat,
        "anderson_darling_pvalue": ad_p,
    }
