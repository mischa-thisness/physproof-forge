"""Exact linear-amplitude time-domain post-peak ringdown grid and area-growth engine.

Pure Python standard-library core with lazy optional NumPy acceleration.
Designed for CPU execution across all public mergers without requiring a GPU:
- Linear time-domain damped-sinusoid model for 1-tone `(2,2,0)` or 2-tone
  `(2,2,0)+(2,2,1)` ringdown across `D >= 1` detectors with continuous arrival
  time delays `dt_d`, antenna patterns `(F_+^d, F_x^d)`, and per-detector
  Trap 4 calibration perturbations `(delta_A_d, delta_phi_d, delta_t_d)`.
- Exact Cholesky whitening against each detector's stationary Toeplitz noise
  autocovariance `C_post`, PLUS exact Trap 1 pre+post joint Gaussian
  conditioning:
      mu_{post|pre} = C_{post,pre} C_{pre}^{-1} r_pre
      C_{post|pre}  = C_{post} - C_{post,pre} C_{pre}^{-1} C_{pre,post}
- Exact analytic Gaussian marginalization over linear mode amplitudes returning
  `log Z(M_f, chi_f)`, `log BF(M_f, chi_f)`, MAP amplitudes, and SNR.
- Posterior over final horizon area `A_after` and growth ratio
  `g = (A_after - A_before) / (A_pred - A_before)` under both primary uniform
  spin prior `[0, 0.99]` and secondary alternative spin prior (e.g. Beta(2,2)),
  plus exact multi-event hierarchical combination (all, without GW250114,
  without GW250207).
- Trap 3 cut-time & tone-count selector (`|bias(A_after)| < 0.2 * sigma_stat`)
  and R4 planted-mistake hooks (shift cut +5 ms, flip 1 detector sign, swap
  inter-detector delay, contaminate PSD with signal).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any, Callable, Sequence

from campaigns.r9_ring.qnm import (
    kerr_area_geom_msun2,
    kerr_area_km2,
    kerr_mass_from_area_geom,
    kerr_mass_from_area_km2,
    kerr_qnm_dimensionless_array,
    kerr_qnm_physical,
    G_MSUN_OVER_C3_S,
)

SUPPORTED_POLARIZATION_MODES: frozenset[str] = frozenset({"elliptical", "circular"})
SUPPORTED_AMPLITUDE_PRIORS: frozenset[str] = frozenset({"zellner_g", "fixed_gaussian"})
SUPPORTED_NYQUIST_POLICIES: frozenset[str] = frozenset({"raise", "mask"})
SUPPORTED_SPIN_PRIORS: frozenset[str] = frozenset({"uniform", "beta_2_2", "beta_4_2", "isotropic_3d", "trunc_norm_068"})
SUPPORTED_AREA_UNITS: frozenset[str] = frozenset({"geom_msun2", "km2"})
DEFAULT_MAX_QNM_NYQUIST_FRAC: float = 0.85
DEFAULT_ZELLNER_SNR_SIGMA: float = 10.0
R4_MISTAKE_KINDS: frozenset[str] = frozenset(
    {
        "shift_cut_minus_5ms",
        "shift_cut_plus_5ms",
        "flip_detector_sign",
        "swap_detector_delay",
        "contaminate_psd_local_4s_mean",
        "contaminate_psd_with_signal",
    }
)


def _lazy_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Pure-Python linear algebra fallbacks (SPD Cholesky, solves, logsumexp)
# ---------------------------------------------------------------------------


def _py_logsumexp(vals: Sequence[float]) -> float:
    if not vals:
        raise ValueError("r9_ring_empty_logsumexp")
    m = max(vals)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _py_cholesky(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L[i]
        mat_i = mat[i]
        for j in range(i):
            row_j = L[j]
            s = mat_i[j] - sum(row_i[k] * row_j[k] for k in range(j))
            row_i[j] = s / row_j[j]
        diag = mat_i[i] - sum(row_i[k] * row_i[k] for k in range(i))
        if not math.isfinite(diag) or diag <= 0.0:
            raise ValueError(
                f"r9_ring_non_spd_covariance: cholesky failed at pivot {i} (diag={diag})"
            )
        row_i[i] = math.sqrt(diag)
    return L


def _py_solve_lower_vec(L: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(L)
    x = [0.0] * n
    for i in range(n):
        row = L[i]
        s = float(b[i]) - sum(row[k] * x[k] for k in range(i))
        x[i] = s / row[i]
    return x


def _py_solve_upper_t_vec(L: list[list[float]], y: Sequence[float]) -> list[float]:
    """Solve `L^T x = y` where `L` is lower triangular."""
    n = len(L)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = float(y[i]) - sum(L[k][i] * x[k] for k in range(i + 1, n))
        x[i] = s / L[i][i]
    return x


def _py_solve_lower_mat(L: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Solve `L X = B` where `B` is `n x m`."""
    n = len(L)
    m = len(B[0]) if B else 0
    X = [[0.0] * m for _ in range(n)]
    for i in range(n):
        row_l = L[i]
        row_b = B[i]
        row_x = X[i]
        diag = row_l[i]
        for j in range(m):
            s = row_b[j] - sum(row_l[k] * X[k][j] for k in range(i))
            row_x[j] = s / diag
    return X


def _py_mat_t_vec(A: list[list[float]], v: Sequence[float]) -> list[float]:
    n = len(A)
    m = len(A[0]) if n else 0
    return [sum(A[i][j] * float(v[i]) for i in range(n)) for j in range(m)]


def _py_mat_t_mat(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n = len(A)
    m1 = len(A[0]) if n else 0
    m2 = len(B[0]) if n else 0
    out = [[0.0] * m2 for _ in range(m1)]
    for j in range(m1):
        for k in range(m2):
            out[j][k] = sum(A[i][j] * B[i][k] for i in range(n))
    return out


def _py_symmetric_eigh(mat: Sequence[Sequence[float]], *, max_sweeps: int = 80) -> tuple[list[float], list[list[float]]]:
    """Exact pure-Python Jacobi eigendecomposition for small symmetric matrices (`p <= 16`).

    Returns `(eigenvalues, eigenvectors)` where column `k` of `eigenvectors` (`[v[i][k] for i]`)
    is the unit eigenvector for `eigenvalues[k]`, sorted ascending.
    """
    n = len(mat)
    if n == 0:
        return ([], [])
    A = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(n)] for i in range(n)]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return ([A[0][0]], V)

    scale = max(abs(A[i][j]) for i in range(n) for j in range(n))
    if scale == 0.0:
        return ([0.0] * n, V)
    tol = 1e-15 * scale

    for _ in range(max_sweeps):
        max_off = 0.0
        p_idx, q_idx = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(A[i][j])
                if v > max_off:
                    max_off = v
                    p_idx, q_idx = i, j
        if max_off <= tol:
            break
        app = A[p_idx][p_idx]
        aqq = A[q_idx][q_idx]
        apq = A[p_idx][q_idx]
        if abs(apq) <= 1e-300:
            continue
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        A[p_idx][p_idx] = app - t * apq
        A[q_idx][q_idx] = aqq + t * apq
        A[p_idx][q_idx] = 0.0
        A[q_idx][p_idx] = 0.0
        for r in range(n):
            if r == p_idx or r == q_idx:
                continue
            arp = A[r][p_idx]
            arq = A[r][q_idx]
            A[r][p_idx] = A[p_idx][r] = c * arp - s * arq
            A[r][q_idx] = A[q_idx][r] = s * arp + c * arq
        for r in range(n):
            vrp = V[r][p_idx]
            vrq = V[r][q_idx]
            V[r][p_idx] = c * vrp - s * vrq
            V[r][q_idx] = s * vrp + c * vrq

    order = sorted(range(n), key=lambda i: A[i][i])
    evals = [A[i][i] for i in order]
    evecs = [[V[row][col] for col in order] for row in range(n)]
    return (evals, evecs)


def compute_excised_gap_samples(
    t_pre_end_s: float,
    t_post_start_s: float,
    sample_rate_hz: float,
    *,
    t_peak_s: float | None = None,
    min_post_delay_s: float = 0.0,
) -> int:
    """Compute and fail-closed validate Trap-1 excised merger gap sample count between `t_pre_end` and `t_post_start`.

    Enforces `t_pre_end_s <= t_peak_s` (when `t_peak_s` is provided),
    `t_post_start_s >= t_peak_s + min_post_delay_s`, and `t_post_start_s > t_pre_end_s`
    so the merger peak is strictly excised (avoiding the zero-gap boundary precision blowup).
    """
    if not (
        math.isfinite(t_pre_end_s)
        and math.isfinite(t_post_start_s)
        and math.isfinite(sample_rate_hz)
        and sample_rate_hz > 0.0
        and math.isfinite(min_post_delay_s)
        and min_post_delay_s >= 0.0
    ):
        raise ValueError("r9_ring_invalid_excised_gap_params")
    if t_peak_s is not None:
        if not math.isfinite(t_peak_s):
            raise ValueError("r9_ring_nonfinite_t_peak")
        if t_pre_end_s > t_peak_s + 1e-12:
            raise ValueError(
                f"r9_ring_pre_end_after_peak: t_pre_end_s={t_pre_end_s} > t_peak_s={t_peak_s}"
            )
        if t_post_start_s < t_peak_s + min_post_delay_s - 1e-12:
            raise ValueError(
                f"r9_ring_post_start_too_early: t_post_start_s={t_post_start_s} < t_peak + {min_post_delay_s}"
            )
    dt = 1.0 / float(sample_rate_hz)
    span_s = float(t_post_start_s) - float(t_pre_end_s)
    if span_s < dt - 1e-12:
        raise ValueError(
            f"r9_ring_non_separated_pre_post_cut: t_post_start_s={t_post_start_s} <= t_pre_end_s={t_pre_end_s}"
        )
    # Number of strictly excised samples strictly between the last pre sample and first post sample
    steps = int(round(span_s * float(sample_rate_hz)))
    return max(0, steps - 1)


def assert_grid_below_nyquist(
    mass_grid_msun: Sequence[float],
    spin_grid: Sequence[float],
    sample_rate_hz: float,
    *,
    modes: Sequence[tuple[int, int, int]] = ((2, 2, 0),),
    max_nyquist_frac: float = DEFAULT_MAX_QNM_NYQUIST_FRAC,
    policy: str = "raise",
) -> list[list[bool]]:
    """Fail-closed Nyquist anti-aliasing guard: verify `f_mode(M_f, chi_f) <= max_nyquist_frac * f_Nyquist`.

    With `policy="raise"` (default), raises `ValueError("r9_ring_nyquist_aliasing_violation: ...")`
    if any `(M_f, chi_f)` grid node exceeds `max_nyquist_frac * (sample_rate_hz / 2)`.
    With `policy="mask"`, returns a 2D boolean mask `(n_m x n_c)` marking valid nodes and fails
    closed if zero nodes remain valid.
    """
    if policy not in SUPPORTED_NYQUIST_POLICIES:
        raise ValueError(f"r9_ring_invalid_nyquist_policy: {policy!r}")
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"r9_ring_invalid_sample_rate: {sample_rate_hz}")
    if not math.isfinite(max_nyquist_frac) or not (0.0 < max_nyquist_frac < 1.0):
        raise ValueError(f"r9_ring_invalid_max_nyquist_frac: {max_nyquist_frac}")

    f_nyq = 0.5 * float(sample_rate_hz)
    f_limit = float(max_nyquist_frac) * f_nyq
    n_m = len(mass_grid_msun)
    n_c = len(spin_grid)
    mask: list[list[bool]] = [[True] * n_c for _ in range(n_m)]
    worst: tuple[float, float, float, tuple[int, int, int]] | None = None
    valid_count = 0

    for im, m_val in enumerate(mass_grid_msun):
        for ic, c_val in enumerate(spin_grid):
            cell_ok = True
            for (l, m, nv) in modes:
                qp = kerr_qnm_physical(float(m_val), float(c_val), l=l, m=m, n=nv)
                if qp.freq_hz > f_limit:
                    cell_ok = False
                    if worst is None or qp.freq_hz > worst[0]:
                        worst = (qp.freq_hz, float(m_val), float(c_val), (l, m, nv))
            mask[im][ic] = cell_ok
            if cell_ok:
                valid_count += 1

    if worst is not None and policy == "raise":
        f_bad, m_bad, c_bad, mode_bad = worst
        raise ValueError(
            f"r9_ring_nyquist_aliasing_violation: mode {mode_bad} at (M_f={m_bad:.3f} M_sun, chi_f={c_bad:.3f}) "
            f"has f_qnm={f_bad:.1f} Hz > {max_nyquist_frac:.2f} * f_Nyquist={f_limit:.1f} Hz "
            f"(fs={sample_rate_hz:.1f} Hz; use 16,384 Hz strain for low-mass events)"
        )
    if valid_count == 0:
        raise ValueError(
            f"r9_ring_nyquist_all_masked: every grid node exceeds {max_nyquist_frac:.2f} * f_Nyquist={f_limit:.1f} Hz"
        )
    return mask


# ---------------------------------------------------------------------------
# Stationary Toeplitz Covariance & Trap 1 Pre+Post Conditioning
# ---------------------------------------------------------------------------


def estimate_acf_from_timeseries(
    series: Sequence[float],
    max_lag: int,
    *,
    demean: bool = True,
    ridge_rel: float = 1e-12,
    use_numpy: bool = True,
) -> list[float]:
    """Estimate a guaranteed positive-definite stationary autocovariance `rho[0..max_lag]`.

    Uses the biased autocovariance estimator `sum_{t=0}^{N-1-k} x_t x_{t+k} / N`, which is
    guaranteed positive semi-definite by Bochner's theorem, plus an optional tiny relative
    ridge on lag 0 (`ridge_rel * rho[0]`) for numerical Cholesky safety.
    """
    n = len(series)
    if n < 2:
        raise ValueError(f"r9_ring_short_timeseries: len={n} < 2")
    if max_lag < 0 or max_lag >= n:
        raise ValueError(f"r9_ring_invalid_max_lag: max_lag={max_lag} outside [0, {n - 1}]")
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        x = np.asarray(series, dtype=np.float64)
        if demean:
            x = x - float(np.mean(x))
        # Exact biased ACF via zero-padded real FFT in O(N log N)
        n_fft = 1 << (2 * n - 1).bit_length()
        fx = np.fft.rfft(x, n=n_fft)
        acf_full = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: max_lag + 1] / float(n)
        if ridge_rel > 0.0 and acf_full[0] > 0.0:
            acf_full[0] *= 1.0 + ridge_rel
        return [float(v) for v in acf_full]

    vals = [float(v) for v in series]
    if demean:
        mu = sum(vals) / float(n)
        vals = [v - mu for v in vals]
    acf: list[float] = []
    inv_n = 1.0 / float(n)
    for lag in range(max_lag + 1):
        s = sum(vals[i] * vals[i + lag] for i in range(n - lag)) * inv_n
        acf.append(s)
    if ridge_rel > 0.0 and acf[0] > 0.0:
        acf[0] *= 1.0 + ridge_rel
    return acf


def toeplitz_covariance(acf: Sequence[float], n: int, *, use_numpy: bool = True) -> Any:
    """Build symmetric `n x n` Toeplitz covariance matrix `C[i, j] = acf[|i - j|]`."""
    if n <= 0:
        raise ValueError(f"r9_ring_invalid_size: n={n} must be positive")
    if len(acf) < n:
        raise ValueError(f"r9_ring_short_acf: len(acf)={len(acf)} < n={n}")
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        a = np.asarray(acf, dtype=np.float64)
        idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        return a[idx]
    a_list = [float(v) for v in acf]
    return [[a_list[abs(i - j)] for j in range(n)] for i in range(n)]


def cross_toeplitz_covariance(
    acf: Sequence[float],
    n_post: int,
    n_pre: int,
    *,
    gap_samples: int = 0,
    use_numpy: bool = True,
) -> Any:
    """Build `n_post x n_pre` cross-covariance `C_{post, pre}[a, b] = acf[n_pre + gap + a - b]`."""
    if n_post <= 0 or n_pre <= 0 or gap_samples < 0:
        raise ValueError("r9_ring_invalid_cross_cov_dims")
    max_needed = n_pre + gap_samples + n_post - 1
    if len(acf) <= max_needed:
        raise ValueError(
            f"r9_ring_short_acf_for_conditioning: len(acf)={len(acf)} <= needed lag {max_needed}"
        )
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        a = np.asarray(acf, dtype=np.float64)
        lags = (n_pre + gap_samples) + np.arange(n_post)[:, None] - np.arange(n_pre)[None, :]
        return a[lags]
    a_list = [float(v) for v in acf]
    base = n_pre + gap_samples
    return [[a_list[base + i - j] for j in range(n_pre)] for i in range(n_post)]


@dataclass(frozen=True)
class ConditionedNoise:
    """Result of Trap 1 Gaussian conditioning of post-merger noise on pre-merger residual."""

    y_eff: Any
    mu_cond: Any
    cov_eff: Any
    chol_eff: Any
    logdet_eff: float
    conditioned: bool
    n_pre: int
    n_post: int
    gap_samples: int


def condition_post_on_pre(
    strain_post: Sequence[float],
    acf: Sequence[float],
    residual_pre: Sequence[float] | None,
    *,
    gap_samples: int = 0,
    use_joint_conditioning: bool = True,
    use_numpy: bool = True,
) -> ConditionedNoise:
    """Compute exact conditional mean `mu_{post|pre}` and covariance `C_{post|pre}` (Trap 1).

    When `residual_pre` is `None` or `use_joint_conditioning` is `False`, returns the
    unconditioned `y_eff = strain_post` and `cov_eff = C_post`.
    """
    n_post = len(strain_post)
    if n_post <= 0:
        raise ValueError("r9_ring_empty_post_strain")
    np = _lazy_numpy() if use_numpy else None

    if not use_joint_conditioning or residual_pre is None or len(residual_pre) == 0:
        c_post = toeplitz_covariance(acf, n_post, use_numpy=(np is not None))
        if np is not None:
            y_arr = np.asarray(strain_post, dtype=np.float64)
            chol = np.linalg.cholesky(c_post)
            logdet = float(2.0 * np.sum(np.log(np.diag(chol))))
            return ConditionedNoise(
                y_eff=y_arr,
                mu_cond=np.zeros(n_post, dtype=np.float64),
                cov_eff=c_post,
                chol_eff=chol,
                logdet_eff=logdet,
                conditioned=False,
                n_pre=0,
                n_post=n_post,
                gap_samples=gap_samples,
            )
        chol_py = _py_cholesky(c_post)
        logdet_py = 2.0 * sum(math.log(chol_py[i][i]) for i in range(n_post))
        return ConditionedNoise(
            y_eff=[float(v) for v in strain_post],
            mu_cond=[0.0] * n_post,
            cov_eff=c_post,
            chol_eff=chol_py,
            logdet_eff=logdet_py,
            conditioned=False,
            n_pre=0,
            n_post=n_post,
            gap_samples=gap_samples,
        )

    n_pre = len(residual_pre)
    c_post = toeplitz_covariance(acf, n_post, use_numpy=(np is not None))
    c_pre = toeplitz_covariance(acf, n_pre, use_numpy=(np is not None))
    c_post_pre = cross_toeplitz_covariance(
        acf, n_post, n_pre, gap_samples=gap_samples, use_numpy=(np is not None)
    )

    if np is not None:
        y_arr = np.asarray(strain_post, dtype=np.float64)
        r_arr = np.asarray(residual_pre, dtype=np.float64)
        chol_pre = np.linalg.cholesky(c_pre)
        # Solve L_pre * Z = C_{pre, post} and L_pre * u = r_pre
        z_mat = np.linalg.solve(chol_pre, c_post_pre.T)
        u_vec = np.linalg.solve(chol_pre, r_arr)
        mu_cond = z_mat.T @ u_vec
        cov_cond = c_post - z_mat.T @ z_mat
        cov_cond = 0.5 * (cov_cond + cov_cond.T)
        chol_cond = np.linalg.cholesky(cov_cond)
        logdet = float(2.0 * np.sum(np.log(np.diag(chol_cond))))
        return ConditionedNoise(
            y_eff=y_arr - mu_cond,
            mu_cond=mu_cond,
            cov_eff=cov_cond,
            chol_eff=chol_cond,
            logdet_eff=logdet,
            conditioned=True,
            n_pre=n_pre,
            n_post=n_post,
            gap_samples=gap_samples,
        )

    # Pure-Python path
    chol_pre_py = _py_cholesky(c_pre)
    c_pre_post_py = [[c_post_pre[i][j] for i in range(n_post)] for j in range(n_pre)]
    z_py = _py_solve_lower_mat(chol_pre_py, c_pre_post_py)
    u_py = _py_solve_lower_vec(chol_pre_py, residual_pre)
    mu_cond_py = _py_mat_t_vec(z_py, u_py)
    ztz = _py_mat_t_mat(z_py, z_py)
    cov_cond_py = [
        [0.5 * ((c_post[i][j] - ztz[i][j]) + (c_post[j][i] - ztz[j][i])) for j in range(n_post)]
        for i in range(n_post)
    ]
    chol_cond_py = _py_cholesky(cov_cond_py)
    logdet_py = 2.0 * sum(math.log(chol_cond_py[i][i]) for i in range(n_post))
    y_eff_py = [float(strain_post[i]) - mu_cond_py[i] for i in range(n_post)]
    return ConditionedNoise(
        y_eff=y_eff_py,
        mu_cond=mu_cond_py,
        cov_eff=cov_cond_py,
        chol_eff=chol_cond_py,
        logdet_eff=logdet_py,
        conditioned=True,
        n_pre=n_pre,
        n_post=n_post,
        gap_samples=gap_samples,
    )


# ---------------------------------------------------------------------------
# Detector, Configuration & Forward Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectorData:
    """Single-detector time-domain ringdown data, antenna projection, and noise covariance."""

    name: str
    sample_rate_hz: float
    t_start_s: float
    strain_post: Sequence[float]
    acf: Sequence[float]
    f_plus: float = 1.0
    f_cross: float = 0.0
    time_delay_s: float = 0.0
    cal_amp_offset: float = 0.0
    cal_phase_rad: float = 0.0
    cal_time_s: float = 0.0
    residual_pre: Sequence[float] | None = None
    pre_to_post_gap_samples: int = 0


@dataclass(frozen=True)
class RingdownGridConfig:
    """Configuration for exact linear-amplitude post-peak `(M_f, chi_f)` grid evaluation."""

    mass_grid_msun: Sequence[float]
    spin_grid: Sequence[float]
    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0),)
    polarization_mode: str = "elliptical"
    inclination_rad: float = 0.0
    amplitude_prior_mode: str = "zellner_g"
    zellner_snr_sigma: float = DEFAULT_ZELLNER_SNR_SIGMA
    amplitude_prior_sigma: float | Sequence[float] = 1e-20
    max_qnm_nyquist_frac: float = DEFAULT_MAX_QNM_NYQUIST_FRAC
    nyquist_policy: str = "raise"
    use_joint_conditioning: bool = True
    t_ref_geocenter_s: float = 0.0
    use_numpy: bool = True


@dataclass(frozen=True)
class PreparedDetector:
    """Pre-whitened detector state reused across all `(M_f, chi_f)` grid evaluations."""

    detector: DetectorData
    conditioned: ConditionedNoise
    whitened_data: Any
    inv_chol: Any
    log_l0: float
    tau_s: Any


@dataclass(frozen=True)
class LinearMarginalResult:
    """Exact analytic Gaussian marginalization result for one `(M_f, chi_f)` point."""

    log_z: float
    log_bf: float
    map_amplitudes: tuple[float, ...]
    map_snr: float
    ml_snr: float
    occam_log_factor: float


@dataclass(frozen=True)
class RingdownGridResult:
    """Full 2D `(M_f, chi_f)` post-peak marginal likelihood grid and summary."""

    mass_grid_msun: tuple[float, ...]
    spin_grid: tuple[float, ...]
    modes: tuple[tuple[int, int, int], ...]
    polarization_mode: str
    log_z_grid: Any
    log_bf_grid: Any
    snr_grid: Any
    log_l0: float
    best_mass_msun: float
    best_spin: float
    best_log_bf: float
    best_snr: float
    best_map_amplitudes: tuple[float, ...]
    conditioning_used: bool
    elapsed_s: float


def _params_per_mode(polarization_mode: str) -> int:
    if polarization_mode not in SUPPORTED_POLARIZATION_MODES:
        raise ValueError(
            f"r9_ring_invalid_polarization_mode: {polarization_mode!r} not in {sorted(SUPPORTED_POLARIZATION_MODES)}"
        )
    return 4 if polarization_mode == "elliptical" else 2


def _normalize_prior_sigmas(
    amplitude_prior_sigma: float | Sequence[float],
    n_params: int,
) -> tuple[float, ...]:
    if isinstance(amplitude_prior_sigma, (int, float)):
        s = float(amplitude_prior_sigma)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"r9_ring_invalid_prior_sigma: {s} must be finite > 0")
        return tuple([s] * n_params)
    vals = [float(v) for v in amplitude_prior_sigma]
    if len(vals) != n_params:
        raise ValueError(
            f"r9_ring_prior_sigma_len_mismatch: got {len(vals)}, expected {n_params}"
        )
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError("r9_ring_invalid_prior_sigma: all entries must be finite > 0")
    return tuple(vals)


def _effective_circular_antenna(f_plus: float, f_cross: float, inclination_rad: float) -> tuple[float, float]:
    """Return `(fc, fs)` where `h_d = fc * h_+ + fs * h_x` for a circular mode at inclination `iota`."""
    ci = math.cos(inclination_rad)
    fc = 0.5 * (1.0 + ci * ci) * f_plus
    fs = ci * f_cross
    return (fc, fs)


def synthesize_ringdown_strain(
    times_s: Sequence[float],
    mass_msun: float,
    spin_chi: float,
    modes: Sequence[tuple[int, int, int]],
    amplitudes: Sequence[float],
    *,
    f_plus: float = 1.0,
    f_cross: float = 0.0,
    t_start_s: float = 0.0,
    polarization_mode: str = "elliptical",
    inclination_rad: float = 0.0,
    cal_amp_offset: float = 0.0,
    cal_phase_rad: float = 0.0,
    cal_time_s: float = 0.0,
    use_numpy: bool = True,
) -> Any:
    """Synthesize exact linear-amplitude multi-tone damped-sinusoid strain for one detector.

    Amplitude layout per mode `k`:
    - `polarization_mode == "elliptical"`: `(A_{+,c,k}, A_{+,s,k}, A_{x,c,k}, A_{x,s,k})`
    - `polarization_mode == "circular"`: `(A_{c,k}, A_{s,k})` with inclination projection
      `F_c = 0.5*(1+cos^2 iota)*F_+`, `F_s = cos(iota)*F_x`.
    Samples with `tau = t - t_start_s + cal_time_s < 0` are zero (causal onset).
    """
    ppm = _params_per_mode(polarization_mode)
    n_modes = len(modes)
    if len(amplitudes) != n_modes * ppm:
        raise ValueError(
            f"r9_ring_amplitude_count_mismatch: got {len(amplitudes)}, expected {n_modes * ppm}"
        )
    amp_scale = 1.0 + float(cal_amp_offset)
    phi_cal = float(cal_phase_rad)
    fc, fs = _effective_circular_antenna(f_plus, f_cross, inclination_rad)
    np = _lazy_numpy() if use_numpy else None

    if np is not None:
        t_arr = np.asarray(times_s, dtype=np.float64)
        tau = t_arr - float(t_start_s) + float(cal_time_s)
        mask = tau >= 0.0
        tau_pos = np.where(mask, tau, 0.0)
        h = np.zeros_like(t_arr)
        for idx, (l, m, n) in enumerate(modes):
            qp = kerr_qnm_physical(mass_msun, spin_chi, l=l, m=m, n=n)
            env = np.where(mask, np.exp(-qp.gamma_s_inv * tau_pos), 0.0)
            phase = qp.omega_rad_s * tau_pos + phi_cal
            c_ph = np.cos(phase)
            s_ph = np.sin(phase)
            base = idx * ppm
            if polarization_mode == "elliptical":
                apc, aps, axc, axs = amplitudes[base : base + 4]
                h += amp_scale * env * (
                    f_plus * (apc * c_ph + aps * s_ph) + f_cross * (axc * c_ph + axs * s_ph)
                )
            else:
                ac, as_ = amplitudes[base : base + 2]
                # h_+ = ac cos + as sin, h_x = ac sin - as cos
                h += amp_scale * env * (
                    ac * (fc * c_ph + fs * s_ph) + as_ * (fc * s_ph - fs * c_ph)
                )
        return h

    out = [0.0] * len(times_s)
    phys_modes = [kerr_qnm_physical(mass_msun, spin_chi, l=l, m=m, n=n) for (l, m, n) in modes]
    for i, t_val in enumerate(times_s):
        tau = float(t_val) - float(t_start_s) + float(cal_time_s)
        if tau < 0.0:
            continue
        acc = 0.0
        for idx, qp in enumerate(phys_modes):
            env = math.exp(-qp.gamma_s_inv * tau)
            phase = qp.omega_rad_s * tau + phi_cal
            c_ph = math.cos(phase)
            s_ph = math.sin(phase)
            base = idx * ppm
            if polarization_mode == "elliptical":
                apc, aps, axc, axs = amplitudes[base : base + 4]
                acc += amp_scale * env * (
                    f_plus * (apc * c_ph + aps * s_ph) + f_cross * (axc * c_ph + axs * s_ph)
                )
            else:
                ac, as_ = amplitudes[base : base + 2]
                acc += amp_scale * env * (
                    ac * (fc * c_ph + fs * s_ph) + as_ * (fc * s_ph - fs * c_ph)
                )
        out[i] = acc
    return out


def prepare_detector_whitening(
    det: DetectorData,
    *,
    t_ref_geocenter_s: float = 0.0,
    use_joint_conditioning: bool = True,
    use_numpy: bool = True,
) -> PreparedDetector:
    """Precompute Cholesky factor, inverse Cholesky, whitened data, and null log-likelihood."""
    if det.sample_rate_hz <= 0.0 or not math.isfinite(det.sample_rate_hz):
        raise ValueError(f"r9_ring_invalid_sample_rate: {det.sample_rate_hz}")
    cond = condition_post_on_pre(
        det.strain_post,
        det.acf,
        det.residual_pre,
        gap_samples=det.pre_to_post_gap_samples,
        use_joint_conditioning=use_joint_conditioning,
        use_numpy=use_numpy,
    )
    n_post = cond.n_post
    dt = 1.0 / det.sample_rate_hz
    t_arrival = float(t_ref_geocenter_s) + float(det.time_delay_s)
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        w = np.linalg.solve(cond.chol_eff, cond.y_eff)
        inv_chol = np.linalg.solve(cond.chol_eff, np.eye(n_post, dtype=np.float64))
        w_norm2 = float(np.dot(w, w))
        log_l0 = -0.5 * (w_norm2 + cond.logdet_eff + n_post * math.log(2.0 * math.pi))
        tau = (det.t_start_s + np.arange(n_post, dtype=np.float64) * dt) - t_arrival + det.cal_time_s
        return PreparedDetector(
            detector=det,
            conditioned=cond,
            whitened_data=w,
            inv_chol=inv_chol,
            log_l0=log_l0,
            tau_s=tau,
        )

    w_py = _py_solve_lower_vec(cond.chol_eff, cond.y_eff)
    w_norm2_py = sum(v * v for v in w_py)
    log_l0_py = -0.5 * (w_norm2_py + cond.logdet_eff + n_post * math.log(2.0 * math.pi))
    tau_py = [(det.t_start_s + i * dt) - t_arrival + det.cal_time_s for i in range(n_post)]
    return PreparedDetector(
        detector=det,
        conditioned=cond,
        whitened_data=w_py,
        inv_chol=None,
        log_l0=log_l0_py,
        tau_s=tau_py,
    )


def marginalize_linear_amplitudes_zellner(
    gram: Any,
    rhs: Any,
    *,
    snr_sigma: float = DEFAULT_ZELLNER_SNR_SIGMA,
    log_l0: float = 0.0,
    eig_rel_tol: float = 1e-10,
    use_numpy: bool = True,
) -> LinearMarginalResult:
    """Exact whitened-SNR scale-invariant Zellner g-prior marginalization `theta ~ N(0, sigma_SNR^2 F^+)`.

    Because the prior covariance is proportional to `F^+` on the active rank-`r` column space of the
    whitened Fisher/Gram matrix `F`, the Occam determinant `-0.5 * r * ln(1 + sigma_SNR^2)` is
    STRICTLY CONSTANT across every `(M_f, chi_f)` grid node, eliminating the negative-`g` / small-`M_f`
    Occam drift that fixed strain-amplitude priors suffer on weak/noise events.
    """
    sig_snr = float(snr_sigma)
    if not math.isfinite(sig_snr) or sig_snr <= 0.0:
        raise ValueError(f"r9_ring_invalid_zellner_snr_sigma: {snr_sigma}")
    g_z = sig_snr * sig_snr
    shrink = g_z / (1.0 + g_z)
    log_1_plus_gz = math.log(1.0 + g_z)

    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        g_mat = np.asarray(gram, dtype=np.float64)
        g_sym = 0.5 * (g_mat + g_mat.T)
        b_vec = np.asarray(rhs, dtype=np.float64)
        p = len(b_vec)
        evals, evecs = np.linalg.eigh(g_sym)
        max_ev = float(np.max(evals)) if p > 0 else 0.0
        if max_ev <= 0.0:
            return LinearMarginalResult(
                log_z=float(log_l0),
                log_bf=0.0,
                map_amplitudes=tuple([0.0] * p),
                map_snr=0.0,
                ml_snr=0.0,
                occam_log_factor=0.0,
            )
        active = evals > (eig_rel_tol * max_ev)
        r_active = int(np.sum(active))
        q_act = evecs[:, active]
        l_act = evals[active]
        proj = q_act.T @ b_vec
        inv_l = 1.0 / l_act
        quad_ml = float(np.sum((proj * proj) * inv_l))
        theta_map = shrink * (q_act @ (proj * inv_l))
        occam = -0.5 * float(r_active) * log_1_plus_gz
        log_bf = 0.5 * shrink * quad_ml + occam
        snr_val = math.sqrt(max(0.0, quad_ml))
        return LinearMarginalResult(
            log_z=float(log_l0 + log_bf),
            log_bf=float(log_bf),
            map_amplitudes=tuple(float(v) for v in theta_map),
            map_snr=snr_val,
            ml_snr=snr_val,
            occam_log_factor=float(occam),
        )

    p = len(rhs)
    evals_py, evecs_py = _py_symmetric_eigh(gram)
    max_ev = max(evals_py) if evals_py else 0.0
    if max_ev <= 0.0:
        return LinearMarginalResult(
            log_z=float(log_l0),
            log_bf=0.0,
            map_amplitudes=tuple([0.0] * p),
            map_snr=0.0,
            ml_snr=0.0,
            occam_log_factor=0.0,
        )
    thresh = eig_rel_tol * max_ev
    active_cols = [k for k, ev in enumerate(evals_py) if ev > thresh]
    r_active = len(active_cols)
    quad_ml = 0.0
    theta_py = [0.0] * p
    for k in active_cols:
        ev = evals_py[k]
        proj_k = sum(evecs_py[i][k] * float(rhs[i]) for i in range(p))
        quad_ml += (proj_k * proj_k) / ev
        coeff = shrink * proj_k / ev
        for i in range(p):
            theta_py[i] += coeff * evecs_py[i][k]
    occam = -0.5 * float(r_active) * log_1_plus_gz
    log_bf = 0.5 * shrink * quad_ml + occam
    snr_val = math.sqrt(max(0.0, quad_ml))
    return LinearMarginalResult(
        log_z=float(log_l0 + log_bf),
        log_bf=float(log_bf),
        map_amplitudes=tuple(theta_py),
        map_snr=snr_val,
        ml_snr=snr_val,
        occam_log_factor=float(occam),
    )


def marginalize_linear_amplitudes(
    gram: Any,
    rhs: Any,
    prior_sigmas: Sequence[float],
    *,
    log_l0: float = 0.0,
    use_numpy: bool = True,
) -> LinearMarginalResult:
    """Exact analytic Gaussian marginalization over linear mode amplitudes `theta ~ N(0, diag(sigma^2))`.

    Returns exact marginal `log Z`, `log BF = log Z - log L_0`, MAP amplitudes, and SNRs.
    """
    p = len(prior_sigmas)
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        g_mat = np.asarray(gram, dtype=np.float64)
        b_vec = np.asarray(rhs, dtype=np.float64)
        sig = np.asarray(prior_sigmas, dtype=np.float64)
        inv_var = 1.0 / (sig * sig)
        prec = g_mat + np.diag(inv_var)
        prec = 0.5 * (prec + prec.T)
        chol_p = np.linalg.cholesky(prec)
        logdet_p = float(2.0 * np.sum(np.log(np.diag(chol_p))))
        logdet_sig = float(2.0 * np.sum(np.log(sig)))
        # Solve prec * theta_map = b_vec via chol_p
        z = np.linalg.solve(chol_p, b_vec)
        quad = float(np.dot(z, z))
        theta_map = np.linalg.solve(chol_p.T, z)
        occam = -0.5 * (logdet_p + logdet_sig)
        log_bf = 0.5 * quad + occam
        # MAP whitened template norm sqrt(theta^T F theta) and matched-filter SNR
        h_norm2 = float(theta_map @ g_mat @ theta_map)
        map_snr = float(np.dot(b_vec, theta_map) / math.sqrt(h_norm2)) if h_norm2 > 0.0 else 0.0
        # ML SNR using tiny Tikhonov guard for singular single-detector elliptical Gram
        g_reg = g_mat + np.eye(p, dtype=np.float64) * max(1e-30, 1e-12 * float(np.trace(g_mat)) / max(1, p))
        try:
            ml_theta = np.linalg.solve(g_reg, b_vec)
            ml_snr2 = max(0.0, float(np.dot(b_vec, ml_theta)))
        except np.linalg.LinAlgError:
            ml_snr2 = max(0.0, quad)
        return LinearMarginalResult(
            log_z=float(log_l0 + log_bf),
            log_bf=float(log_bf),
            map_amplitudes=tuple(float(v) for v in theta_map),
            map_snr=map_snr,
            ml_snr=math.sqrt(ml_snr2),
            occam_log_factor=float(occam),
        )

    # Pure-Python path
    prec_py = [
        [float(gram[i][j]) + (1.0 / (prior_sigmas[i] * prior_sigmas[i]) if i == j else 0.0) for j in range(p)]
        for i in range(p)
    ]
    prec_py = [[0.5 * (prec_py[i][j] + prec_py[j][i]) for j in range(p)] for i in range(p)]
    chol_py = _py_cholesky(prec_py)
    logdet_p = 2.0 * sum(math.log(chol_py[i][i]) for i in range(p))
    logdet_sig = 2.0 * sum(math.log(s) for s in prior_sigmas)
    z_py = _py_solve_lower_vec(chol_py, rhs)
    quad = sum(v * v for v in z_py)
    theta_py = _py_solve_upper_t_vec(chol_py, z_py)
    occam = -0.5 * (logdet_p + logdet_sig)
    log_bf = 0.5 * quad + occam
    # h_norm2 = theta^T gram theta
    g_theta = [sum(float(gram[i][j]) * theta_py[j] for j in range(p)) for i in range(p)]
    h_norm2 = sum(theta_py[i] * g_theta[i] for i in range(p))
    b_dot_t = sum(float(rhs[i]) * theta_py[i] for i in range(p))
    map_snr = (b_dot_t / math.sqrt(h_norm2)) if h_norm2 > 0.0 else 0.0
    trace_g = sum(float(gram[i][i]) for i in range(p))
    eps = max(1e-30, 1e-12 * trace_g / max(1, p))
    g_reg = [[float(gram[i][j]) + (eps if i == j else 0.0) for j in range(p)] for i in range(p)]
    try:
        cg = _py_cholesky(g_reg)
        zg = _py_solve_lower_vec(cg, rhs)
        ml_snr2 = max(0.0, sum(v * v for v in zg))
    except ValueError:
        ml_snr2 = max(0.0, quad)
    return LinearMarginalResult(
        log_z=float(log_l0 + log_bf),
        log_bf=float(log_bf),
        map_amplitudes=tuple(float(v) for v in theta_py),
        map_snr=map_snr,
        ml_snr=math.sqrt(ml_snr2),
        occam_log_factor=float(occam),
    )


def _design_matrix_py(
    prep: PreparedDetector,
    mass_msun: float,
    spin_chi: float,
    modes: Sequence[tuple[int, int, int]],
    polarization_mode: str,
    inclination_rad: float,
) -> list[list[float]]:
    det = prep.detector
    ppm = _params_per_mode(polarization_mode)
    p = len(modes) * ppm
    n = len(prep.tau_s)
    amp_scale = 1.0 + det.cal_amp_offset
    phi_cal = det.cal_phase_rad
    fc, fs = _effective_circular_antenna(det.f_plus, det.f_cross, inclination_rad)
    phys = [kerr_qnm_physical(mass_msun, spin_chi, l=l, m=m, n=nv) for (l, m, nv) in modes]
    X = [[0.0] * p for _ in range(n)]
    for i, tau in enumerate(prep.tau_s):
        if tau < 0.0:
            continue
        row = X[i]
        for idx, qp in enumerate(phys):
            env = amp_scale * math.exp(-qp.gamma_s_inv * tau)
            ph = qp.omega_rad_s * tau + phi_cal
            c_ph = math.cos(ph)
            s_ph = math.sin(ph)
            base = idx * ppm
            if polarization_mode == "elliptical":
                row[base] = env * det.f_plus * c_ph
                row[base + 1] = env * det.f_plus * s_ph
                row[base + 2] = env * det.f_cross * c_ph
                row[base + 3] = env * det.f_cross * s_ph
            else:
                row[base] = env * (fc * c_ph + fs * s_ph)
                row[base + 1] = env * (fc * s_ph - fs * c_ph)
    return X


def evaluate_ringdown_grid(
    detectors: Sequence[DetectorData],
    config: RingdownGridConfig,
) -> RingdownGridResult:
    """Evaluate exact amplitude-marginalized `log Z(M_f, chi_f)` across the 2D `(M_f, chi_f)` grid.

    Uses batched BLAS matrix whitening (`inv_chol @ X_batch`) when NumPy is available
    for sub-second evaluation on CPU, with an exact pure-Python fallback for bare stdlib.
    """
    t0 = time.perf_counter()
    if not detectors:
        raise ValueError("r9_ring_no_detectors")
    if not config.modes:
        raise ValueError("r9_ring_no_modes")
    masses = tuple(float(m) for m in config.mass_grid_msun)
    spins = tuple(float(c) for c in config.spin_grid)
    if not masses or not spins:
        raise ValueError("r9_ring_empty_grid")
    if config.amplitude_prior_mode not in SUPPORTED_AMPLITUDE_PRIORS:
        raise ValueError(
            f"r9_ring_invalid_amplitude_prior_mode: {config.amplitude_prior_mode!r} not in {sorted(SUPPORTED_AMPLITUDE_PRIORS)}"
        )
    ppm = _params_per_mode(config.polarization_mode)
    n_modes = len(config.modes)
    p = n_modes * ppm
    prior_sigmas = (
        _normalize_prior_sigmas(config.amplitude_prior_sigma, p)
        if config.amplitude_prior_mode == "fixed_gaussian"
        else ()
    )
    if config.amplitude_prior_mode == "zellner_g":
        if not math.isfinite(float(config.zellner_snr_sigma)) or float(config.zellner_snr_sigma) <= 0.0:
            raise ValueError(f"r9_ring_invalid_zellner_snr_sigma: {config.zellner_snr_sigma}")

    min_fs = min(float(det.sample_rate_hz) for det in detectors)
    nyquist_mask = assert_grid_below_nyquist(
        masses,
        spins,
        min_fs,
        modes=config.modes,
        max_nyquist_frac=config.max_qnm_nyquist_frac,
        policy=config.nyquist_policy,
    )

    np = _lazy_numpy() if config.use_numpy else None
    preps = [
        prepare_detector_whitening(
            det,
            t_ref_geocenter_s=config.t_ref_geocenter_s,
            use_joint_conditioning=config.use_joint_conditioning,
            use_numpy=(np is not None),
        )
        for det in detectors
    ]
    log_l0 = sum(pr.log_l0 for pr in preps)
    conditioning_used = any(pr.conditioned.conditioned for pr in preps)

    n_m = len(masses)
    n_c = len(spins)

    if np is not None:
        m_arr = np.asarray(masses, dtype=np.float64)
        c_arr = np.asarray(spins, dtype=np.float64)
        n_pts = n_m * n_c

        # Precompute dimensionless QNM arrays over spin_grid for each mode
        mode_m_omega = []
        mode_m_gamma = []
        for (l, m, nv) in config.modes:
            mw, mg = kerr_qnm_dimensionless_array(c_arr, l=l, m=m, n=nv, use_numpy=True)
            mode_m_omega.append(mw)
            mode_m_gamma.append(mg)

        # Broadcast physical omega [n_pts] and gamma [n_pts] per mode
        inv_tm = 1.0 / (m_arr[:, None] * G_MSUN_OVER_C3_S)  # (n_m, 1)
        omegas = [(inv_tm * mw[None, :]).reshape(n_pts) for mw in mode_m_omega]
        gammas = [(inv_tm * mg[None, :]).reshape(n_pts) for mg in mode_m_gamma]

        # Accumulate Gram (n_pts, p, p) and rhs (n_pts, p) in cache-friendly chunks
        gram_all = np.zeros((n_pts, p, p), dtype=np.float64)
        rhs_all = np.zeros((n_pts, p), dtype=np.float64)
        chunk_size = 256

        for pr in preps:
            det = pr.detector
            tau = pr.tau_s  # (N_d,)
            mask = (tau >= 0.0).astype(np.float64)  # (N_d,)
            tau_pos = np.where(tau >= 0.0, tau, 0.0)
            amp_scale = 1.0 + det.cal_amp_offset
            phi_cal = det.cal_phase_rad
            fc, fs = _effective_circular_antenna(det.f_plus, det.f_cross, config.inclination_rad)
            n_d = len(tau)
            u_mat = pr.inv_chol  # (N_d, N_d)
            w_vec = pr.whitened_data  # (N_d,)

            for start in range(0, n_pts, chunk_size):
                end = min(n_pts, start + chunk_size)
                bs = end - start
                x_chunk = np.empty((n_d, bs, p), dtype=np.float64)
                for idx in range(n_modes):
                    om = omegas[idx][start:end][None, :]  # (1, bs)
                    gm = gammas[idx][start:end][None, :]  # (1, bs)
                    env = (amp_scale * mask[:, None]) * np.exp(-tau_pos[:, None] * gm)
                    ph = tau_pos[:, None] * om + phi_cal
                    c_ph = np.cos(ph)
                    s_ph = np.sin(ph)
                    base = idx * ppm
                    if config.polarization_mode == "elliptical":
                        x_chunk[:, :, base] = env * (det.f_plus * c_ph)
                        x_chunk[:, :, base + 1] = env * (det.f_plus * s_ph)
                        x_chunk[:, :, base + 2] = env * (det.f_cross * c_ph)
                        x_chunk[:, :, base + 3] = env * (det.f_cross * s_ph)
                    else:
                        x_chunk[:, :, base] = env * (fc * c_ph + fs * s_ph)
                        x_chunk[:, :, base + 1] = env * (fc * s_ph - fs * c_ph)

                # Whiten entire chunk with one BLAS dgemm: (N_d, N_d) @ (N_d, bs*p)
                w_chunk = (u_mat @ x_chunk.reshape(n_d, bs * p)).reshape(n_d, bs, p)
                gram_all[start:end] += np.einsum("nbi,nbj->bij", w_chunk, w_chunk)
                rhs_all[start:end] += np.einsum("n,nbi->bi", w_vec, w_chunk)

        # Exact vectorized analytic marginalization across all n_pts grid points
        if config.amplitude_prior_mode == "zellner_g":
            g_z = float(config.zellner_snr_sigma) ** 2
            shrink = g_z / (1.0 + g_z)
            log_1_plus_gz = math.log(1.0 + g_z)
            g_sym = 0.5 * (gram_all + np.swapaxes(gram_all, -1, -2))
            evals, evecs = np.linalg.eigh(g_sym)  # (n_pts, p), (n_pts, p, p)
            max_ev = np.max(evals, axis=-1, keepdims=True)
            active = (max_ev > 0.0) & (evals > (1e-10 * np.maximum(max_ev, 1e-300)))
            safe_inv = np.where(active, 1.0 / np.where(active, evals, 1.0), 0.0)
            proj = np.einsum("bik,bi->bk", evecs, rhs_all)
            quad_ml = np.sum((proj * proj) * safe_inv, axis=-1)
            r_active = np.sum(active, axis=-1).astype(np.float64)
            occam_all = -0.5 * r_active * log_1_plus_gz
            log_bf_flat = 0.5 * shrink * quad_ml + occam_all
            log_z_flat = log_l0 + log_bf_flat
            theta_all = shrink * np.einsum("bik,bk->bi", evecs, proj * safe_inv)
            snr_flat = np.sqrt(np.maximum(0.0, quad_ml))
        else:
            sig = np.asarray(prior_sigmas, dtype=np.float64)
            inv_var = 1.0 / (sig * sig)
            logdet_sig = float(2.0 * np.sum(np.log(sig)))
            prec_all = gram_all + np.diag(inv_var)[None, :, :]
            prec_all = 0.5 * (prec_all + np.swapaxes(prec_all, -1, -2))
            chol_all = np.linalg.cholesky(prec_all)  # (n_pts, p, p)
            diag_c = np.diagonal(chol_all, axis1=-2, axis2=-1)
            logdet_p = 2.0 * np.sum(np.log(diag_c), axis=-1)  # (n_pts,)
            z_all = np.linalg.solve(chol_all, rhs_all[:, :, None])[:, :, 0]  # (n_pts, p)
            quad_all = np.sum(z_all * z_all, axis=-1)
            occam_all = -0.5 * (logdet_p + logdet_sig)
            log_bf_flat = 0.5 * quad_all + occam_all
            log_z_flat = log_l0 + log_bf_flat

            # Compute MAP amplitudes and MAP SNR at every grid point
            theta_all = np.linalg.solve(np.swapaxes(chol_all, -1, -2), z_all[:, :, None])[:, :, 0]
            h_norm2_all = np.einsum("bi,bij,bj->b", theta_all, gram_all, theta_all)
            b_dot_t_all = np.einsum("bi,bi->b", rhs_all, theta_all)
            snr_flat = np.where(h_norm2_all > 0.0, b_dot_t_all / np.sqrt(np.maximum(h_norm2_all, 1e-300)), 0.0)

        nyq_flat = np.asarray(nyquist_mask, dtype=bool).reshape(n_pts)
        log_bf_flat = np.where(nyq_flat, log_bf_flat, -np.inf)
        log_z_flat = np.where(nyq_flat, log_z_flat, -np.inf)
        snr_flat = np.where(nyq_flat, snr_flat, 0.0)

        best_idx = int(np.argmax(log_bf_flat))
        best_im, best_ic = divmod(best_idx, n_c)
        return RingdownGridResult(
            mass_grid_msun=masses,
            spin_grid=spins,
            modes=tuple(config.modes),
            polarization_mode=config.polarization_mode,
            log_z_grid=log_z_flat.reshape(n_m, n_c),
            log_bf_grid=log_bf_flat.reshape(n_m, n_c),
            snr_grid=snr_flat.reshape(n_m, n_c),
            log_l0=float(log_l0),
            best_mass_msun=masses[best_im],
            best_spin=spins[best_ic],
            best_log_bf=float(log_bf_flat[best_idx]),
            best_snr=float(snr_flat[best_idx]),
            best_map_amplitudes=tuple(float(v) for v in theta_all[best_idx]),
            conditioning_used=conditioning_used,
            elapsed_s=time.perf_counter() - t0,
        )

    # Pure-Python stdlib path
    log_z_grid = [[0.0] * n_c for _ in range(n_m)]
    log_bf_grid = [[0.0] * n_c for _ in range(n_m)]
    snr_grid = [[0.0] * n_c for _ in range(n_m)]
    best_log_bf = -math.inf
    best_mass = masses[0]
    best_spin = spins[0]
    best_snr = 0.0
    best_map: tuple[float, ...] = tuple([0.0] * p)

    for im, mass_val in enumerate(masses):
        for ic, spin_val in enumerate(spins):
            if not nyquist_mask[im][ic]:
                log_z_grid[im][ic] = -math.inf
                log_bf_grid[im][ic] = -math.inf
                snr_grid[im][ic] = 0.0
                continue
            gram = [[0.0] * p for _ in range(p)]
            rhs = [0.0] * p
            for pr in preps:
                X = _design_matrix_py(
                    pr, mass_val, spin_val, config.modes, config.polarization_mode, config.inclination_rad
                )
                W = _py_solve_lower_mat(pr.conditioned.chol_eff, X)
                g_d = _py_mat_t_mat(W, W)
                b_d = _py_mat_t_vec(W, pr.whitened_data)
                for a in range(p):
                    rhs[a] += b_d[a]
                    for b in range(p):
                        gram[a][b] += g_d[a][b]
            if config.amplitude_prior_mode == "zellner_g":
                marg = marginalize_linear_amplitudes_zellner(
                    gram, rhs, snr_sigma=config.zellner_snr_sigma, log_l0=log_l0, use_numpy=False
                )
            else:
                marg = marginalize_linear_amplitudes(gram, rhs, prior_sigmas, log_l0=log_l0, use_numpy=False)
            log_z_grid[im][ic] = marg.log_z
            log_bf_grid[im][ic] = marg.log_bf
            snr_grid[im][ic] = marg.map_snr
            if marg.log_bf > best_log_bf:
                best_log_bf = marg.log_bf
                best_mass = mass_val
                best_spin = spin_val
                best_snr = marg.map_snr
                best_map = marg.map_amplitudes

    return RingdownGridResult(
        mass_grid_msun=masses,
        spin_grid=spins,
        modes=tuple(config.modes),
        polarization_mode=config.polarization_mode,
        log_z_grid=log_z_grid,
        log_bf_grid=log_bf_grid,
        snr_grid=snr_grid,
        log_l0=float(log_l0),
        best_mass_msun=best_mass,
        best_spin=best_spin,
        best_log_bf=float(best_log_bf),
        best_snr=float(best_snr),
        best_map_amplitudes=best_map,
        conditioning_used=conditioning_used,
        elapsed_s=time.perf_counter() - t0,
    )


def evaluate_grid_with_calibration_marginalization(
    detectors: Sequence[DetectorData],
    config: RingdownGridConfig,
    cal_draws: Sequence[Sequence[tuple[float, float, float]]],
) -> RingdownGridResult:
    """Trap 4 calibration marginalization via exact log-mean-exp over per-detector draws.

    `cal_draws` is a sequence of `N_cal` realizations; each realization has `len(detectors)`
    tuples `(delta_amp, delta_phase_rad, delta_time_s)`.
    """
    t0 = time.perf_counter()
    if not cal_draws:
        raise ValueError("r9_ring_empty_cal_draws")
    n_det = len(detectors)
    sub_results: list[RingdownGridResult] = []
    for draw in cal_draws:
        if len(draw) != n_det:
            raise ValueError(f"r9_ring_cal_draw_len_mismatch: got {len(draw)}, expected {n_det}")
        perturbed = [
            replace(
                det,
                cal_amp_offset=det.cal_amp_offset + float(da),
                cal_phase_rad=det.cal_phase_rad + float(dp),
                cal_time_s=det.cal_time_s + float(dt),
            )
            for det, (da, dp, dt) in zip(detectors, draw)
        ]
        sub_results.append(evaluate_ringdown_grid(perturbed, config))

    n_cal = len(sub_results)
    log_n = math.log(float(n_cal))
    n_m = len(sub_results[0].mass_grid_msun)
    n_c = len(sub_results[0].spin_grid)
    np = _lazy_numpy() if config.use_numpy else None

    if np is not None:
        stack_z = np.stack([np.asarray(r.log_z_grid, dtype=np.float64) for r in sub_results], axis=0)
        m_max = np.max(stack_z, axis=0)
        finite_mask = np.isfinite(m_max)
        safe_m = np.where(finite_mask, m_max, 0.0)
        shifted = np.where(np.isfinite(stack_z), stack_z - safe_m[None, :, :], -np.inf)
        sum_exp = np.sum(np.exp(shifted), axis=0)
        log_z_marg = np.where(finite_mask, safe_m + np.log(np.maximum(1e-300, sum_exp)) - log_n, -np.inf)
        log_l0 = sub_results[0].log_l0
        log_bf_marg = np.where(finite_mask, log_z_marg - log_l0, -np.inf)
        snr_mean = np.mean(np.stack([np.asarray(r.snr_grid, dtype=np.float64) for r in sub_results], axis=0), axis=0)
        best_flat = int(np.argmax(log_bf_marg))
        best_im, best_ic = divmod(best_flat, n_c)
        return RingdownGridResult(
            mass_grid_msun=sub_results[0].mass_grid_msun,
            spin_grid=sub_results[0].spin_grid,
            modes=sub_results[0].modes,
            polarization_mode=sub_results[0].polarization_mode,
            log_z_grid=log_z_marg,
            log_bf_grid=log_bf_marg,
            snr_grid=snr_mean,
            log_l0=log_l0,
            best_mass_msun=sub_results[0].mass_grid_msun[best_im],
            best_spin=sub_results[0].spin_grid[best_ic],
            best_log_bf=float(log_bf_marg[best_im, best_ic]),
            best_snr=float(snr_mean[best_im, best_ic]),
            best_map_amplitudes=sub_results[0].best_map_amplitudes,
            conditioning_used=sub_results[0].conditioning_used,
            elapsed_s=time.perf_counter() - t0,
        )

    log_l0 = sub_results[0].log_l0
    log_z_marg_py = [[0.0] * n_c for _ in range(n_m)]
    log_bf_marg_py = [[0.0] * n_c for _ in range(n_m)]
    snr_mean_py = [[0.0] * n_c for _ in range(n_m)]
    best_bf = -math.inf
    best_im = 0
    best_ic = 0
    for im in range(n_m):
        for ic in range(n_c):
            lz = _py_logsumexp([float(r.log_z_grid[im][ic]) for r in sub_results]) - log_n
            log_z_marg_py[im][ic] = lz
            lbf = lz - log_l0
            log_bf_marg_py[im][ic] = lbf
            snr_mean_py[im][ic] = sum(float(r.snr_grid[im][ic]) for r in sub_results) / float(n_cal)
            if lbf > best_bf:
                best_bf = lbf
                best_im, best_ic = im, ic
    return RingdownGridResult(
        mass_grid_msun=sub_results[0].mass_grid_msun,
        spin_grid=sub_results[0].spin_grid,
        modes=sub_results[0].modes,
        polarization_mode=sub_results[0].polarization_mode,
        log_z_grid=log_z_marg_py,
        log_bf_grid=log_bf_marg_py,
        snr_grid=snr_mean_py,
        log_l0=log_l0,
        best_mass_msun=sub_results[0].mass_grid_msun[best_im],
        best_spin=sub_results[0].spin_grid[best_ic],
        best_log_bf=float(best_bf),
        best_snr=float(snr_mean_py[best_im][best_ic]),
        best_map_amplitudes=sub_results[0].best_map_amplitudes,
        conditioning_used=sub_results[0].conditioning_used,
        elapsed_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Spin Priors, Area Posterior, Growth Ratio g, and Hierarchical Combination
# ---------------------------------------------------------------------------


def _trapezoidal_weights(grid: Sequence[float]) -> list[float]:
    n = len(grid)
    if n == 1:
        return [1.0]
    w = [0.0] * n
    w[0] = 0.5 * (grid[1] - grid[0])
    w[-1] = 0.5 * (grid[-1] - grid[-2])
    for i in range(1, n - 1):
        w[i] = 0.5 * (grid[i + 1] - grid[i - 1])
    if any(v <= 0.0 for v in w):
        raise ValueError("r9_ring_non_increasing_grid")
    return w


def spin_prior_weights(
    spin_grid: Sequence[float],
    *,
    prior_name: str = "uniform",
    chi_max: float | None = None,
    custom_fn: Callable[[float], float] | None = None,
) -> list[float]:
    """Normalized quadrature prior weights over `spin_grid` (summing to 1.0)."""
    spins = [float(c) for c in spin_grid]
    c_max = float(chi_max) if chi_max is not None else max(spins[-1], 0.99)
    if c_max <= 0.0:
        raise ValueError("r9_ring_invalid_chi_max")
    trap = _trapezoidal_weights(spins)

    if custom_fn is not None:
        dens = [max(0.0, float(custom_fn(c))) for c in spins]
    else:
        if prior_name not in SUPPORTED_SPIN_PRIORS:
            raise ValueError(
                f"r9_ring_unknown_spin_prior: {prior_name!r} not in {sorted(SUPPORTED_SPIN_PRIORS)}"
            )
        dens = []
        for c in spins:
            u = max(0.0, min(1.0, c / c_max))
            if prior_name == "uniform":
                dens.append(1.0)
            elif prior_name == "beta_2_2":
                # Beta(2, 2) density proportional to u * (1 - u) (regularized slightly at exact endpoints)
                dens.append(max(1e-12, u * (1.0 - u)))
            elif prior_name == "beta_4_2":
                dens.append(max(1e-12, (u ** 3) * (1.0 - u)))
            elif prior_name == "isotropic_3d":
                dens.append(max(1e-12, u * u))
            elif prior_name == "trunc_norm_068":
                # Secondary sensitivity prior: TruncatedNormal(mu=0.68, sigma=0.15) on [0, 0.99]
                z = (c - 0.68) / 0.15
                dens.append(max(1e-12, math.exp(-0.5 * z * z)))
    raw = [d * t for d, t in zip(dens, trap)]
    total = sum(raw)
    if total <= 0.0:
        raise ValueError("r9_ring_degenerate_spin_prior")
    return [v / total for v in raw]


def _weighted_quantiles(values: Sequence[float], weights: Sequence[float], qs: Sequence[float]) -> list[float]:
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        raise ValueError("r9_ring_zero_weight_posterior")
    cdf: list[float] = []
    xs: list[float] = []
    acc = 0.0
    for val, w in pairs:
        acc += w / total
        xs.append(float(val))
        cdf.append(acc)
    cdf[-1] = 1.0
    out: list[float] = []
    for q in qs:
        if q <= cdf[0]:
            out.append(xs[0])
            continue
        if q >= 1.0:
            out.append(xs[-1])
            continue
        lo, hi = 0, len(cdf) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < q:
                lo = mid
            else:
                hi = mid
        dc = cdf[hi] - cdf[lo]
        frac = (q - cdf[lo]) / dc if dc > 0.0 else 0.0
        out.append(xs[lo] + frac * (xs[hi] - xs[lo]))
    return out


def compute_area_posterior(
    grid_result: RingdownGridResult,
    *,
    spin_prior: str = "uniform",
    units: str = "geom_msun2",
    flat_in_area: bool = False,
    custom_spin_prior: Callable[[float], float] | None = None,
) -> dict[str, Any]:
    """Compute exact posterior summary over post-peak horizon area `A_after` from a 2D grid."""
    if units not in SUPPORTED_AREA_UNITS:
        raise ValueError(f"r9_ring_invalid_area_units: {units!r}")
    masses = grid_result.mass_grid_msun
    spins = grid_result.spin_grid
    w_m = _trapezoidal_weights(masses)
    w_c = spin_prior_weights(spins, prior_name=spin_prior, custom_fn=custom_spin_prior)
    area_fn = kerr_area_geom_msun2 if units == "geom_msun2" else kerr_area_km2

    areas: list[float] = []
    log_weights: list[float] = []
    for im, m_val in enumerate(masses):
        for ic, c_val in enumerate(spins):
            a_val = area_fn(m_val, c_val)
            lbf = float(grid_result.log_bf_grid[im][ic])
            # Optional Jacobian |dM/dA| = 1 / (2 * A / M) = M / (2 A) when uniform in area
            jac = (m_val / (2.0 * a_val)) if flat_in_area else 1.0
            lw = lbf + math.log(max(1e-300, w_m[im] * w_c[ic] * jac))
            areas.append(a_val)
            log_weights.append(lw)

    lse = _py_logsumexp(log_weights)
    weights = [math.exp(lw - lse) for lw in log_weights]
    mean_a = sum(a * w for a, w in zip(areas, weights))
    var_a = sum(((a - mean_a) ** 2) * w for a, w in zip(areas, weights))
    q05, q50, q95 = _weighted_quantiles(areas, weights, (0.05, 0.50, 0.95))
    return {
        "units": units,
        "spin_prior": spin_prior,
        "area_median": q50,
        "area_mean": mean_a,
        "area_std": math.sqrt(max(0.0, var_a)),
        "area_ci90": [q05, q95],
    }


def _interp_log_bf_vs_mass(
    masses: Sequence[float],
    log_bf_col: Sequence[float],
    target_mass: float,
) -> float:
    """Linear interpolation of `log BF(M, chi)` along `M`; returns `-inf` outside grid support."""
    if target_mass < masses[0] or target_mass > masses[-1]:
        return -math.inf
    if target_mass == masses[0]:
        return float(log_bf_col[0])
    if target_mass == masses[-1]:
        return float(log_bf_col[-1])
    lo, hi = 0, len(masses) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if masses[mid] <= target_mass:
            lo = mid
        else:
            hi = mid
    frac = (target_mass - masses[lo]) / (masses[hi] - masses[lo])
    return float(log_bf_col[lo]) * (1.0 - frac) + float(log_bf_col[hi]) * frac


def compute_area_likelihood_curve(
    grid_result: RingdownGridResult,
    area_values: Sequence[float],
    *,
    spin_prior: str = "uniform",
    units: str = "geom_msun2",
    custom_spin_prior: Callable[[float], float] | None = None,
) -> list[float]:
    """Compute exact `log L_after(A) = log int BF(M(A, chi), chi) p(chi) dchi` on `area_values`.

    Because `L_after(A)` is a normalized likelihood ratio (marginalized over nuisance spin
    `chi` and linear amplitudes), an uninformative pure-noise event yields a flat curve
    `log L_after(A) == const`, enabling unbiased hierarchical multiplication across events.
    """
    if units not in SUPPORTED_AREA_UNITS:
        raise ValueError(f"r9_ring_invalid_area_units: {units!r}")
    masses = grid_result.mass_grid_msun
    spins = grid_result.spin_grid
    w_c = spin_prior_weights(spins, prior_name=spin_prior, custom_fn=custom_spin_prior)
    log_wc = [math.log(max(1e-300, w)) for w in w_c]
    inv_mass_fn = kerr_mass_from_area_geom if units == "geom_msun2" else kerr_mass_from_area_km2
    n_c = len(spins)
    # Extract columns once for fast repeated 1D interpolation
    cols = [[float(grid_result.log_bf_grid[im][ic]) for im in range(len(masses))] for ic in range(n_c)]

    out: list[float] = []
    for a_val in area_values:
        af = float(a_val)
        if not math.isfinite(af) or af <= 0.0:
            out.append(-math.inf)
            continue
        terms: list[float] = []
        covered_weight = 0.0
        for ic, c_val in enumerate(spins):
            m_req = inv_mass_fn(af, c_val)
            lbf = _interp_log_bf_vs_mass(masses, cols[ic], m_req)
            if math.isfinite(lbf):
                terms.append(lbf + log_wc[ic])
                covered_weight += w_c[ic]
        if terms and covered_weight > 0.0:
            # Renormalize conditionally over covered spin prior mass so constant log_bf yields
            # an identically flat L_after(A) without edge-taper bias across stacked weak events.
            out.append(_py_logsumexp(terms) - math.log(covered_weight))
        else:
            out.append(-math.inf)
    return out


@dataclass(frozen=True)
class GrowthRatioResult:
    """Single-event area-growth ratio `g` likelihood and posterior summary."""

    event_name: str
    g_grid: tuple[float, ...]
    log_likelihood_g: tuple[float, ...]
    posterior_g: tuple[float, ...]
    g_median: float
    g_mean: float
    g_std: float
    g_ci90: tuple[float, float]
    p_g_gt_0: float
    spin_prior: str
    units: str
    secondary_prior: dict[str, Any] | None = None


def _summarize_g_from_log_like(
    g_grid: Sequence[float],
    log_like_g: Sequence[float],
) -> tuple[tuple[float, ...], float, float, float, tuple[float, float], float]:
    dg = _trapezoidal_weights(g_grid)
    finite_idx = [i for i, v in enumerate(log_like_g) if math.isfinite(v)]
    if not finite_idx:
        raise ValueError("r9_ring_zero_support_in_g_grid: no finite likelihood values on g_grid")
    log_w = [
        (log_like_g[i] + math.log(dg[i])) if math.isfinite(log_like_g[i]) else -math.inf
        for i in range(len(g_grid))
    ]
    lse = _py_logsumexp([v for v in log_w if math.isfinite(v)])
    cell_prob = [math.exp(v - lse) if math.isfinite(v) else 0.0 for v in log_w]
    post_density = tuple(p / w for p, w in zip(cell_prob, dg))

    mean_g = sum(g * p for g, p in zip(g_grid, cell_prob))
    var_g = sum(((g - mean_g) ** 2) * p for g, p in zip(g_grid, cell_prob))
    q05, q50, q95 = _weighted_quantiles(g_grid, cell_prob, (0.05, 0.50, 0.95))

    # Exact trapezoidal probability P(g > 0) including linear split across any straddling interval
    p_gt_0 = 0.0
    for i in range(len(g_grid) - 1):
        g0, g1 = float(g_grid[i]), float(g_grid[i + 1])
        d0, d1 = post_density[i], post_density[i + 1]
        if g0 >= 0.0:
            p_gt_0 += 0.5 * (d0 + d1) * (g1 - g0)
        elif g1 > 0.0:
            # Linear interpolation of density at g = 0
            frac = (0.0 - g0) / (g1 - g0)
            d_zero = d0 + frac * (d1 - d0)
            p_gt_0 += 0.5 * (d_zero + d1) * g1
    p_gt_0 = max(0.0, min(1.0, p_gt_0))
    return (post_density, q50, mean_g, math.sqrt(max(0.0, var_g)), (q05, q95), p_gt_0)


def compute_growth_ratio_g_posterior(
    grid_result: RingdownGridResult,
    pre_samples_area_before: Sequence[float],
    pre_samples_area_pred: Sequence[float],
    *,
    event_name: str = "synthetic",
    g_grid: Sequence[float] | None = None,
    spin_prior: str = "uniform",
    secondary_spin_prior: str | None = "beta_2_2",
    units: str = "geom_msun2",
    n_area_lookup: int = 240,
    use_numpy: bool = True,
) -> GrowthRatioResult:
    """Compute exact single-event likelihood `L(g)` and posterior over `g = (A_after - A_before)/(A_pred - A_before)`.

    Evaluates `L_e(g) = (1/S) sum_s L_after(A_before_s + g * (A_pred_s - A_before_s))`
    via dense exact interpolation of `L_after(A)`, plus optional side-by-side secondary
    spin-prior sensitivity (`RING-PLAN.md §4`).
    """
    n_s = len(pre_samples_area_before)
    if n_s == 0 or len(pre_samples_area_pred) != n_s:
        raise ValueError("r9_ring_invalid_pre_samples: area_before and area_pred must match and be non-empty")
    ab = [float(v) for v in pre_samples_area_before]
    ap = [float(v) for v in pre_samples_area_pred]
    da = [p_v - b_v for b_v, p_v in zip(ab, ap)]
    if any((not math.isfinite(d)) or d <= 0.0 for d in da):
        raise ValueError("r9_ring_nonpositive_predicted_area_growth_in_pre_samples")

    if g_grid is None:
        g_vals = tuple(-1.5 + 4.5 * i / 300.0 for i in range(301))  # [-1.5, 3.0], step 0.015
    else:
        g_vals = tuple(float(v) for v in g_grid)

    area_fn = kerr_area_geom_msun2 if units == "geom_msun2" else kerr_area_km2
    a_min_grid = area_fn(grid_result.mass_grid_msun[0], grid_result.spin_grid[-1])
    a_max_grid = area_fn(grid_result.mass_grid_msun[-1], grid_result.spin_grid[0])
    a_lookup = [
        a_min_grid + (a_max_grid - a_min_grid) * i / float(max(2, n_area_lookup - 1))
        for i in range(max(2, n_area_lookup))
    ]

    def _eval_for_prior(sp_name: str) -> tuple[tuple[float, ...], tuple[float, ...], float, float, float, tuple[float, float], float]:
        log_la_curve = compute_area_likelihood_curve(
            grid_result, a_lookup, spin_prior=sp_name, units=units
        )
        np = _lazy_numpy() if use_numpy else None
        log_n_s = math.log(float(n_s))
        if np is not None:
            ab_np = np.asarray(ab, dtype=np.float64)
            da_np = np.asarray(da, dtype=np.float64)
            g_np = np.asarray(g_vals, dtype=np.float64)
            al_np = np.asarray(a_lookup, dtype=np.float64)
            ll_np = np.asarray(log_la_curve, dtype=np.float64)
            # Filter finite points in lookup for clean interpolation
            valid_mask = np.isfinite(ll_np)
            al_v = al_np[valid_mask]
            ll_v = ll_np[valid_mask]
            if len(al_v) < 2:
                raise ValueError("r9_ring_degenerate_area_likelihood_curve")
            a_mat = ab_np[None, :] + g_np[:, None] * da_np[None, :]  # (N_g, S)
            in_bounds = (a_mat >= al_v[0]) & (a_mat <= al_v[-1])
            interp_vals = np.interp(np.clip(a_mat, al_v[0], al_v[-1]), al_v, ll_v)
            interp_vals = np.where(in_bounds, interp_vals, -np.inf)
            row_max = np.max(interp_vals, axis=1)
            log_like_g_list: list[float] = []
            for r_idx in range(len(g_vals)):
                rm = float(row_max[r_idx])
                if not math.isfinite(rm):
                    log_like_g_list.append(-math.inf)
                else:
                    s_exp = float(np.sum(np.exp(interp_vals[r_idx] - rm)))
                    log_like_g_list.append(rm + math.log(s_exp) - log_n_s)
        else:
            valid_pairs = [(a, l) for a, l in zip(a_lookup, log_la_curve) if math.isfinite(l)]
            al_v_py = [p[0] for p in valid_pairs]
            ll_v_py = [p[1] for p in valid_pairs]
            if len(al_v_py) < 2:
                raise ValueError("r9_ring_degenerate_area_likelihood_curve")
            log_like_g_list = []
            for gv in g_vals:
                terms: list[float] = []
                for b_v, d_v in zip(ab, da):
                    a_req = b_v + gv * d_v
                    lv = _interp_log_bf_vs_mass(al_v_py, ll_v_py, a_req)
                    if math.isfinite(lv):
                        terms.append(lv)
                log_like_g_list.append((_py_logsumexp(terms) - log_n_s) if terms else -math.inf)

        post, med, mean_v, std_v, ci90, p_gt = _summarize_g_from_log_like(g_vals, log_like_g_list)
        return (tuple(log_like_g_list), post, med, mean_v, std_v, ci90, p_gt)

    ll_g, post_g, med_g, mean_g, std_g, ci90_g, p_gt_0 = _eval_for_prior(spin_prior)
    sec_info: dict[str, Any] | None = None
    if secondary_spin_prior is not None:
        _, _, s_med, s_mean, s_std, s_ci90, s_pgt = _eval_for_prior(secondary_spin_prior)
        sec_info = {
            "spin_prior": secondary_spin_prior,
            "g_median": s_med,
            "g_mean": s_mean,
            "g_std": s_std,
            "g_ci90": [s_ci90[0], s_ci90[1]],
            "p_g_gt_0": s_pgt,
        }

    return GrowthRatioResult(
        event_name=event_name,
        g_grid=g_vals,
        log_likelihood_g=ll_g,
        posterior_g=post_g,
        g_median=med_g,
        g_mean=mean_g,
        g_std=std_g,
        g_ci90=ci90_g,
        p_g_gt_0=p_gt_0,
        spin_prior=spin_prior,
        units=units,
        secondary_prior=sec_info,
    )


def combine_hierarchical_g(
    event_results: Sequence[GrowthRatioResult],
    *,
    exclude_events: Sequence[str] = (),
    g_prior_log_fn: Callable[[float], float] | None = None,
) -> dict[str, Any]:
    """Exact R6 hierarchical combiner: `p(g | {d_i}) propto p_pop(g) * prod_i L_i(g)`.

    Sums pure per-event marginal log-likelihoods `log L_i(g)` and applies ONE single population
    hyperprior `p_pop(g)` (flat by default), NEVER multiplying per-event posteriors/priors across events.
    """
    excl = set(exclude_events)
    included = [ev for ev in event_results if ev.event_name not in excl]
    if not included:
        raise ValueError("r9_ring_no_events_after_exclusion")
    g_grid = included[0].g_grid
    for ev in included[1:]:
        if len(ev.g_grid) != len(g_grid) or any(abs(a - b) > 1e-12 for a, b in zip(ev.g_grid, g_grid)):
            raise ValueError(f"r9_ring_mismatched_g_grid_for_event: {ev.event_name}")
    prior_log = [0.0 if g_prior_log_fn is None else float(g_prior_log_fn(gv)) for gv in g_grid]
    comb_ll = [sum(ev.log_likelihood_g[i] for ev in included) for i in range(len(g_grid))]
    comb_log_post = [comb_ll[i] + prior_log[i] for i in range(len(g_grid))]
    post, med, mean_v, std_v, ci90, p_gt_0 = _summarize_g_from_log_like(g_grid, comb_log_post)
    return {
        "n_events": len(included),
        "included_events": [ev.event_name for ev in included],
        "excluded_events": sorted(excl),
        "g_median": med,
        "g_mean": mean_v,
        "g_std": std_v,
        "g_ci90": [ci90[0], ci90[1]],
        "p_g_gt_0": p_gt_0,
        "log_likelihood_g": comb_ll,
        "posterior_g": list(post),
        "single_population_hyperprior_applied": True,
    }


def compute_schur_coupled_g_posterior(
    detectors: Sequence[DetectorData],
    config: RingdownGridConfig,
    pre_samples_area_before: Sequence[float],
    pre_samples_area_pred: Sequence[float],
    pre_samples_residuals: Sequence[Mapping[str, Sequence[float]]],
    *,
    event_name: str = "synthetic",
    g_grid: Sequence[float] | None = None,
    spin_prior: str = "uniform",
    secondary_spin_prior: str | None = "trunc_norm_068",
    units: str = "geom_msun2",
) -> GrowthRatioResult:
    """Exact nested R6 + Trap-1 Schur-complement hierarchical likelihood per event:

      L_i(g) = (1/S) sum_s int p(d_post,i | d_pre,i, theta_pre^(s), M_f(A_after^(s)(g), chi_f), chi_f) p(chi_f) d chi_f

    Each pre-merger draw `s` conditions `d_post` on its own pre-merger residual `r_pre^(s) = d_pre - h_pre(theta_pre^(s))`
    via the exact Schur complement `tilde_d_post^(s) = d_post - Sigma_21 Sigma_11^{-1} r_pre^(s)` and `Sigma_{22|1}`.
    """
    n_s = len(pre_samples_area_before)
    if n_s == 0 or len(pre_samples_area_pred) != n_s or len(pre_samples_residuals) != n_s:
        raise ValueError("r9_ring_schur_sample_length_mismatch")
    ab = [float(v) for v in pre_samples_area_before]
    ap = [float(v) for v in pre_samples_area_pred]
    da = [p_v - b_v for b_v, p_v in zip(ab, ap)]
    if any((not math.isfinite(d)) or d <= 0.0 for d in da):
        raise ValueError("r9_ring_nonpositive_predicted_area_growth_in_pre_samples")

    if g_grid is None:
        g_vals = tuple(-1.5 + 4.5 * i / 300.0 for i in range(301))
    else:
        g_vals = tuple(float(v) for v in g_grid)

    cfg_joint = replace(config, use_joint_conditioning=True)
    per_sample_grids: list[RingdownGridResult] = []
    for s_idx in range(n_s):
        res_map = pre_samples_residuals[s_idx]
        dets_s = [
            replace(det, residual_pre=res_map.get(det.name, det.residual_pre))
            for det in detectors
        ]
        per_sample_grids.append(evaluate_ringdown_grid(dets_s, cfg_joint))

    log_ns = math.log(float(n_s))

    def _eval_nested(sp_name: str) -> tuple[tuple[float, ...], tuple[float, ...], float, float, float, tuple[float, float], float]:
        log_like_g_list: list[float] = []
        for gv in g_vals:
            terms: list[float] = []
            for s_idx in range(n_s):
                a_req = ab[s_idx] + gv * da[s_idx]
                if a_req <= 0.0:
                    continue
                lv = compute_area_likelihood_curve(
                    per_sample_grids[s_idx], [a_req], spin_prior=sp_name, units=units
                )[0]
                if math.isfinite(lv):
                    terms.append(lv)
            log_like_g_list.append((_py_logsumexp(terms) - log_ns) if terms else -math.inf)
        post, med, mean_v, std_v, ci90, p_gt = _summarize_g_from_log_like(g_vals, log_like_g_list)
        return (tuple(log_like_g_list), post, med, mean_v, std_v, ci90, p_gt)

    ll_g, post_g, med_g, mean_g, std_g, ci90_g, p_gt_0 = _eval_nested(spin_prior)
    sec_info: dict[str, Any] | None = None
    if secondary_spin_prior is not None:
        _, _, s_med, s_mean, s_std, s_ci90, s_pgt = _eval_nested(secondary_spin_prior)
        sec_info = {
            "spin_prior": secondary_spin_prior,
            "g_median": s_med,
            "g_mean": s_mean,
            "g_std": s_std,
            "g_ci90": [s_ci90[0], s_ci90[1]],
            "p_g_gt_0": s_pgt,
        }
    return GrowthRatioResult(
        event_name=event_name,
        g_grid=g_vals,
        log_likelihood_g=ll_g,
        posterior_g=post_g,
        g_median=med_g,
        g_mean=mean_g,
        g_std=std_g,
        g_ci90=ci90_g,
        p_g_gt_0=p_gt_0,
        spin_prior=spin_prior,
        units=units,
        secondary_prior=sec_info,
    )


def summarize_catalog_g(event_results: Sequence[GrowthRatioResult]) -> dict[str, Any]:
    """Produce mandatory `RING-PLAN.md §6` hierarchical summaries (all, without GW250114, without GW250207, sensitivity rows)."""
    names = {ev.event_name for ev in event_results}
    out: dict[str, Any] = {"all": combine_hierarchical_g(event_results)}
    if "GW250114" in names and len(names) > 1:
        out["without_GW250114"] = combine_hierarchical_g(event_results, exclude_events=("GW250114",))
    if "GW250207" in names and len(names) > 1:
        out["without_GW250207"] = combine_hierarchical_g(event_results, exclude_events=("GW250207",))
    if {"GW250114", "GW250207"}.issubset(names) and len(names) > 2:
        out["without_GW250114_and_GW250207"] = combine_hierarchical_g(
            event_results, exclude_events=("GW250114", "GW250207")
        )
    if "GW240621" in names and len(names) > 1:
        out["without_GW240621"] = combine_hierarchical_g(event_results, exclude_events=("GW240621",))
    return out


# ---------------------------------------------------------------------------
# Trap 3 Cut-Time & Tone-Count Selection + R4 Planted-Mistake Hooks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlantedCutEval:
    """Single planted-signal evaluation at one candidate `(t_cut_M, n_tones)` setting."""

    case_id: str
    t_cut_M: float
    n_tones: int
    area_true: float
    area_est: float
    area_sigma_stat: float


def select_cut_time_and_tones(
    evals: Sequence[PlantedCutEval],
    *,
    max_bias_over_sigma: float = 0.2,
) -> dict[str, Any]:
    """Trap 3 cut-time & tone-count selection rule (`RING-PLAN.md §4`).

    Selects the earliest `t_cut_M` at which `|area_est - area_true| < max_bias_over_sigma * area_sigma_stat`
    holds across EVERY planted case (tie-breaking at equal earliest `t_cut_M` in favor of fewer tones).
    """
    if not evals:
        raise ValueError("r9_ring_empty_planted_cut_evals")
    if max_bias_over_sigma <= 0.0:
        raise ValueError("r9_ring_invalid_bias_threshold")

    grouped: dict[tuple[float, int], list[PlantedCutEval]] = {}
    for ev in evals:
        if ev.area_sigma_stat <= 0.0 or not math.isfinite(ev.area_sigma_stat):
            raise ValueError(f"r9_ring_invalid_sigma_stat: {ev}")
        grouped.setdefault((float(ev.t_cut_M), int(ev.n_tones)), []).append(ev)

    candidates: list[dict[str, Any]] = []
    for (t_cut, n_tones), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        ratios = [abs(r.area_est - r.area_true) / r.area_sigma_stat for r in rows]
        max_ratio = max(ratios)
        all_within = all(ratio < max_bias_over_sigma for ratio in ratios)
        candidates.append(
            {
                "t_cut_M": t_cut,
                "n_tones": n_tones,
                "n_cases": len(rows),
                "max_abs_bias_over_sigma": max_ratio,
                "meets_rule": all_within,
            }
        )

    qualifying = [c for c in candidates if c["meets_rule"]]
    selected = qualifying[0] if qualifying else None
    return {
        "max_bias_over_sigma": max_bias_over_sigma,
        "selected": selected,
        "candidates": candidates,
    }


def apply_r4_planted_mistake(
    detectors: Sequence[DetectorData],
    config: RingdownGridConfig,
    mistake_kind: str,
    *,
    shift_s: float = 0.005,
    detector_index: int | None = None,
    signal_for_psd_contamination: Sequence[Sequence[float]] | None = None,
    merger_prefix_by_detector: Sequence[Sequence[float]] | None = None,
    use_numpy: bool = True,
) -> tuple[list[DetectorData], RingdownGridConfig, dict[str, Any]]:
    """Inject one of the four pre-registered R4 planted mistakes to verify controls break R1 or R2.

    Supported `mistake_kind`:
    - `"shift_cut_minus_5ms"`: shifts post-peak start `-shift_s` (`-5 ms`) earlier into the nonlinear merger
      (prepending `merger_prefix_by_detector` samples when supplied, or shifting `t_ref_geocenter_s` early).
    - `"shift_cut_plus_5ms"`: shifts post-peak start `+shift_s` (`+5 ms`) later (used on R1 benchmark).
    - `"flip_detector_sign"`: negates strain (`-h`) on `L1` (or `detector_index` if explicitly passed).
    - `"swap_detector_delay"`: swaps inter-detector arrival delay (`dt -> -dt`) between detectors 0 and 1.
    - `"contaminate_psd_local_4s_mean"` / `"contaminate_psd_with_signal"`: replaces each detector's off-source
      ACF with one estimated from a local 4 s analysis-window mean PSD containing the merger signal (Trap 5 fault).
    """
    if mistake_kind not in R4_MISTAKE_KINDS:
        raise ValueError(f"r9_ring_unknown_r4_mistake: {mistake_kind!r} not in {sorted(R4_MISTAKE_KINDS)}")
    dets = list(detectors)
    if not dets:
        raise ValueError("r9_ring_no_detectors")

    if mistake_kind == "shift_cut_minus_5ms":
        new_dets: list[DetectorData] = []
        for idx, det in enumerate(dets):
            shift_samples = int(round(shift_s * det.sample_rate_hz))
            if shift_samples <= 0 or shift_samples >= len(det.strain_post) - 4:
                raise ValueError(
                    f"r9_ring_r4_shift_out_of_range: shift_samples={shift_samples} for N={len(det.strain_post)}"
                )
            if merger_prefix_by_detector is not None and idx < len(merger_prefix_by_detector):
                prefix = list(merger_prefix_by_detector[idx])[-shift_samples:]
            else:
                prefix = [0.0] * shift_samples
            dt_shift = len(prefix) / det.sample_rate_hz
            new_strain = prefix + list(det.strain_post[: max(4, len(det.strain_post) - len(prefix))])
            new_dets.append(
                replace(
                    det,
                    t_start_s=det.t_start_s - dt_shift,
                    strain_post=new_strain,
                    pre_to_post_gap_samples=max(0, det.pre_to_post_gap_samples - len(prefix)),
                )
            )
        new_cfg = replace(config, t_ref_geocenter_s=config.t_ref_geocenter_s - shift_s)
        return (new_dets, new_cfg, {"mistake_kind": mistake_kind, "shift_s": -shift_s})

    if mistake_kind == "shift_cut_plus_5ms":
        new_dets = []
        for det in dets:
            shift_samples = int(round(shift_s * det.sample_rate_hz))
            if shift_samples <= 0 or shift_samples >= len(det.strain_post) - 4:
                raise ValueError(
                    f"r9_ring_r4_shift_out_of_range: shift_samples={shift_samples} for N={len(det.strain_post)}"
                )
            new_dets.append(
                replace(
                    det,
                    t_start_s=det.t_start_s + shift_samples / det.sample_rate_hz,
                    strain_post=list(det.strain_post[shift_samples:]),
                    pre_to_post_gap_samples=det.pre_to_post_gap_samples + shift_samples,
                )
            )
        new_cfg = replace(config, t_ref_geocenter_s=config.t_ref_geocenter_s + shift_s)
        return (new_dets, new_cfg, {"mistake_kind": mistake_kind, "shift_s": shift_s})

    if mistake_kind == "flip_detector_sign":
        if detector_index is not None:
            idx = detector_index if 0 <= detector_index < len(dets) else 0
        else:
            l1_indices = [i for i, d in enumerate(dets) if d.name.strip().upper() == "L1"]
            idx = l1_indices[0] if l1_indices else (1 if len(dets) >= 2 else 0)
        det = dets[idx]
        dets[idx] = replace(
            det,
            strain_post=[-float(v) for v in det.strain_post],
        )
        return (dets, config, {"mistake_kind": mistake_kind, "flipped_detector": det.name, "index": idx})

    if mistake_kind == "swap_detector_delay":
        if len(dets) < 2:
            raise ValueError("r9_ring_r4_swap_delay_requires_two_detectors")
        d0, d1 = dets[0], dets[1]
        dets[0] = replace(d0, time_delay_s=d1.time_delay_s)
        dets[1] = replace(d1, time_delay_s=d0.time_delay_s)
        return (
            dets,
            config,
            {
                "mistake_kind": mistake_kind,
                "swapped": [d0.name, d1.name],
                "old_delays_s": [d0.time_delay_s, d1.time_delay_s],
                "new_delays_s": [d1.time_delay_s, d0.time_delay_s],
            },
        )

    # mistake_kind in ("contaminate_psd_local_4s_mean", "contaminate_psd_with_signal")
    new_dets = []
    for i, det in enumerate(dets):
        max_lag = len(det.acf) - 1
        if signal_for_psd_contamination is not None and i < len(signal_for_psd_contamination):
            contaminated_series = list(signal_for_psd_contamination[i])
            if len(contaminated_series) <= max_lag:
                raise ValueError("r9_ring_r4_contaminated_series_too_short")
            bad_acf = estimate_acf_from_timeseries(contaminated_series, max_lag, use_numpy=use_numpy)
        else:
            # Local analysis-window mean PSD contamination: inject on-source signal power directly into ACF
            sig_acf = estimate_acf_from_timeseries(
                det.strain_post, min(max_lag, len(det.strain_post) - 1), demean=False, use_numpy=use_numpy
            )
            bad_acf = [
                float(det.acf[k]) + (float(sig_acf[k]) if k < len(sig_acf) else 0.0)
                for k in range(len(det.acf))
            ]
        new_dets.append(replace(det, acf=bad_acf))
    return (new_dets, config, {"mistake_kind": mistake_kind, "estimator": "local_4s_mean_psd_on_source"})


# ---------------------------------------------------------------------------
# Deterministic Data-Driven t_peak Estimator, Tapered-Gap R3 Synthesis & R2 SBC
# ---------------------------------------------------------------------------


def _analytic_envelope_sq(series: Sequence[float], *, use_numpy: bool = True) -> list[float]:
    """Compute squared analytic-signal envelope `|x(t) + i H[x](t)|^2` via discrete Hilbert transform."""
    n = len(series)
    if n == 0:
        return []
    np = _lazy_numpy() if use_numpy else None
    if np is not None:
        x = np.asarray(series, dtype=np.float64)
        xf = np.fft.fft(x)
        h = np.zeros(n, dtype=np.float64)
        h[0] = 1.0
        if n % 2 == 0:
            h[n // 2] = 1.0
            h[1 : n // 2] = 2.0
        else:
            h[1 : (n + 1) // 2] = 2.0
        xa = np.fft.ifft(xf * h)
        return [float(v) for v in (np.real(xa) ** 2 + np.imag(xa) ** 2)]

    # Pure-stdlib exact DFT Hilbert transform
    vals = [float(v) for v in series]
    two_pi_over_n = 2.0 * math.pi / float(n)
    spec = []
    for k in range(n):
        re_s = 0.0
        im_s = 0.0
        step = two_pi_over_n * k
        for j, xv in enumerate(vals):
            ang = step * j
            re_s += xv * math.cos(ang)
            im_s -= xv * math.sin(ang)
        if k == 0 or (n % 2 == 0 and k == n // 2):
            w = 1.0
        elif k < (n + 1) // 2:
            w = 2.0
        else:
            w = 0.0
        spec.append((re_s * w, im_s * w))
    out: list[float] = []
    inv_n = 1.0 / float(n)
    for j in range(n):
        re_a = 0.0
        im_a = 0.0
        step = two_pi_over_n * j
        for k, (sr, si) in enumerate(spec):
            ang = step * k
            c, s = math.cos(ang), math.sin(ang)
            re_a += sr * c - si * s
            im_a += sr * s + si * c
        re_a *= inv_n
        im_a *= inv_n
        out.append(re_a * re_a + im_a * im_a)
    return out


def estimate_t_peak_deterministic(
    whitened_strain_by_det: Sequence[Sequence[float]],
    times_by_det: Sequence[Sequence[float]],
    *,
    t_catalog_s: float,
    time_delays_s: Sequence[float] | None = None,
    search_half_width_s: float = 0.05,
    smooth_sigma_s: float = 0.001,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Pre-registered deterministic data-driven `t_peak` estimator (used identically on R1/R2/R3 and boxes).

    Computes the multi-detector coherent-envelope energy `E(t_geo) = sum_d |z_d(t_geo + dt_d)|^2`
    from whitened strains, smooths with a fixed Gaussian kernel (`sigma_t = 1.0 ms`), and takes
    the exact argmax inside `[t_catalog_s - search_half_width_s, t_catalog_s + search_half_width_s]`.
    Zero oracle peak times are used.
    """
    n_det = len(whitened_strain_by_det)
    if n_det == 0 or len(times_by_det) != n_det:
        raise ValueError("r9_ring_invalid_t_peak_inputs")
    delays = [0.0] * n_det if time_delays_s is None else [float(v) for v in time_delays_s]
    if len(delays) != n_det:
        raise ValueError("r9_ring_t_peak_delay_len_mismatch")
    if not (math.isfinite(t_catalog_s) and search_half_width_s > 0.0 and smooth_sigma_s >= 0.0):
        raise ValueError("r9_ring_invalid_t_peak_window")

    # Reference geocenter time grid from detector 0 shifted by -delays[0]
    t0_geo = [float(t) - delays[0] for t in times_by_det[0]]
    if len(t0_geo) < 4:
        raise ValueError("r9_ring_short_t_peak_series")
    dt = (t0_geo[-1] - t0_geo[0]) / float(len(t0_geo) - 1)
    if dt <= 0.0:
        raise ValueError("r9_ring_non_increasing_t_peak_times")

    env_sum = [0.0] * len(t0_geo)
    for d_idx in range(n_det):
        env_d = _analytic_envelope_sq(whitened_strain_by_det[d_idx], use_numpy=use_numpy)
        td_geo = [float(t) - delays[d_idx] for t in times_by_det[d_idx]]
        if d_idx == 0:
            for i in range(len(t0_geo)):
                env_sum[i] += env_d[i]
        else:
            # Linear interpolation onto geocenter time grid t0_geo
            j = 0
            n_d = len(td_geo)
            for i, tg in enumerate(t0_geo):
                if tg <= td_geo[0]:
                    env_sum[i] += env_d[0]
                elif tg >= td_geo[-1]:
                    env_sum[i] += env_d[-1]
                else:
                    while j + 1 < n_d and td_geo[j + 1] < tg:
                        j += 1
                    span = td_geo[j + 1] - td_geo[j]
                    frac = (tg - td_geo[j]) / span if span > 0.0 else 0.0
                    env_sum[i] += env_d[j] * (1.0 - frac) + env_d[j + 1] * frac

    # Fixed Gaussian smoothing kernel (sigma_t = smooth_sigma_s)
    if smooth_sigma_s > 0.0:
        rad = max(1, int(math.ceil(3.0 * smooth_sigma_s / dt)))
        kern = [math.exp(-0.5 * ((k * dt) / smooth_sigma_s) ** 2) for k in range(-rad, rad + 1)]
        ksum = sum(kern)
        kern = [v / ksum for v in kern]
        n_g = len(env_sum)
        smoothed = [0.0] * n_g
        for i in range(n_g):
            acc = 0.0
            for off, kv in enumerate(kern):
                idx = min(n_g - 1, max(0, i + off - rad))
                acc += kv * env_sum[idx]
            smoothed[i] = acc
    else:
        smoothed = env_sum

    lo_t = float(t_catalog_s) - float(search_half_width_s)
    hi_t = float(t_catalog_s) + float(search_half_width_s)
    cand_indices = [i for i, t in enumerate(t0_geo) if lo_t <= t <= hi_t]
    if not cand_indices:
        raise ValueError(f"r9_ring_t_peak_empty_search_window: [{lo_t}, {hi_t}]")
    best_i = max(cand_indices, key=lambda i: smoothed[i])
    return {
        "t_peak_geo_s": float(t0_geo[best_i]),
        "peak_envelope_energy": float(smoothed[best_i]),
        "search_window_s": [lo_t, hi_t],
        "smooth_sigma_s": float(smooth_sigma_s),
        "n_detectors": n_det,
        "deterministic_no_oracle": True,
    }


def synthesize_tapered_gap_signal(
    times_s: Sequence[float],
    h_pre: Sequence[float],
    h_post: Sequence[float],
    *,
    t_pre_end_s: float,
    t_post_start_s: float,
) -> list[float]:
    """Smoothly join a pre-merger waveform (`t <= t_pre_end`) and post-peak ringdown (`t >= t_post_start`)
    using a `C^1` raised-cosine taper strictly inside the excised merger gap `(t_pre_end, t_post_start)`.

    Used for both R2 true prior-drawn SBC (varying `g_true`) and R3 null-growth (`g = 0`) controls.
    """
    n = len(times_s)
    if len(h_pre) != n or len(h_post) != n or n == 0:
        raise ValueError("r9_ring_tapered_gap_length_mismatch")
    if not (math.isfinite(t_pre_end_s) and math.isfinite(t_post_start_s)) or t_post_start_s <= t_pre_end_s:
        raise ValueError(
            f"r9_ring_invalid_taper_gap: t_post_start_s={t_post_start_s} <= t_pre_end_s={t_pre_end_s}"
        )
    gap = t_post_start_s - t_pre_end_s
    out: list[float] = []
    for t_val, vp, vr in zip(times_s, h_pre, h_post):
        tf = float(t_val)
        if tf <= t_pre_end_s:
            out.append(float(vp))
        elif tf >= t_post_start_s:
            out.append(float(vr))
        else:
            u = (tf - t_pre_end_s) / gap
            w_post = 0.5 * (1.0 - math.cos(math.pi * u))
            out.append((1.0 - w_post) * float(vp) + w_post * float(vr))
    return out


def scale_ringdown_amplitudes_to_snr(
    detectors_template: Sequence[DetectorData],
    mass_msun: float,
    spin_chi: float,
    modes: Sequence[tuple[int, int, int]],
    base_amplitudes: Sequence[float],
    target_snr: float,
    *,
    polarization_mode: str = "circular",
    inclination_rad: float = 0.0,
    t_ref_geocenter_s: float = 0.0,
    use_numpy: bool = True,
) -> tuple[float, ...]:
    """Rescale ringdown amplitudes to exact whitened network SNR `target_snr` (for SNR-matched R3 `g=0` controls)."""
    if not math.isfinite(target_snr) or target_snr <= 0.0:
        raise ValueError(f"r9_ring_invalid_target_snr: {target_snr}")
    np = _lazy_numpy() if use_numpy else None
    snr2 = 0.0
    for det in detectors_template:
        pr = prepare_detector_whitening(
            det,
            t_ref_geocenter_s=t_ref_geocenter_s,
            use_joint_conditioning=False,
            use_numpy=(np is not None),
        )
        n_d = len(det.strain_post)
        times = [det.t_start_s + i / det.sample_rate_hz for i in range(n_d)]
        h_d = synthesize_ringdown_strain(
            times,
            mass_msun,
            spin_chi,
            modes,
            base_amplitudes,
            f_plus=det.f_plus,
            f_cross=det.f_cross,
            t_start_s=t_ref_geocenter_s + det.time_delay_s,
            polarization_mode=polarization_mode,
            inclination_rad=inclination_rad,
            cal_amp_offset=det.cal_amp_offset,
            cal_phase_rad=det.cal_phase_rad,
            cal_time_s=det.cal_time_s,
            use_numpy=(np is not None),
        )
        if np is not None:
            w_h = pr.inv_chol @ np.asarray(h_d, dtype=np.float64)
            snr2 += float(np.dot(w_h, w_h))
        else:
            w_h_py = _py_solve_lower_vec(pr.conditioned.chol_eff, h_d)
            snr2 += sum(v * v for v in w_h_py)
    cur_snr = math.sqrt(max(0.0, snr2))
    if cur_snr <= 0.0:
        raise ValueError("r9_ring_zero_template_snr")
    scale = float(target_snr) / cur_snr
    return tuple(float(a) * scale for a in base_amplitudes)
