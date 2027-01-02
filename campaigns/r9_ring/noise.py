"""Noise PSD/ACF estimation, Trap-5 event exclusion, Trap-1 joint block-Toeplitz covariance, and E3 stretch slicing.

Pure Python >= 3.10 standard library core with optional lazy NumPy fast path when available.
All tests pass with zero third-party dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

DEFAULT_GUARD_PRE_S = 16.0
DEFAULT_GUARD_POST_S = 16.0
MIN_GUARD_PRE_S = 2.0
MIN_GUARD_POST_S = 2.0
E3_MIN_NON_OVERLAPPING_STRETCHES = 1000


@dataclass(frozen=True)
class NoiseStretch:
    """One strictly bounded noise stretch on a detector GPS clock."""

    stretch_index: int
    start_s: float
    end_s: float
    detector: str = ""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError:
        return None


def assert_noise_window_excludes_event(
    segment_start_s: float,
    segment_end_s: float,
    *,
    t_merger_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    veto_intervals: Sequence[tuple[float, float]] = (),
) -> None:
    """Fail-closed Trap 5 guard: refuse any noise segment overlapping `[t_merger - guard_pre, t_merger + guard_post]`.

    Also refuses non-finite timestamps, inverted segment bounds, guard margins below
    `(MIN_GUARD_PRE_S, MIN_GUARD_POST_S)`, and any overlap with explicit catalog veto intervals.
    """
    vals = (segment_start_s, segment_end_s, t_merger_s, guard_pre_s, guard_post_s)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals):
        raise ValueError("ring_trap5_nonfinite_time: all timestamps and guards must be finite numbers")
    if segment_start_s >= segment_end_s:
        raise ValueError(
            f"ring_trap5_invalid_segment: start={segment_start_s} >= end={segment_end_s}"
        )
    if guard_pre_s < MIN_GUARD_PRE_S or guard_post_s < MIN_GUARD_POST_S:
        raise ValueError(
            f"ring_trap5_guard_too_small: guard_pre={guard_pre_s} (min {MIN_GUARD_PRE_S}), "
            f"guard_post={guard_post_s} (min {MIN_GUARD_POST_S})"
        )

    excl_lo = t_merger_s - guard_pre_s
    excl_hi = t_merger_s + guard_post_s
    # Strict disjointness: reject both interior overlap and exact boundary touching of the exclusion zone
    if not (segment_end_s < excl_lo or segment_start_s > excl_hi):
        raise ValueError(
            f"ring_trap5_event_in_noise_window: segment [{segment_start_s}, {segment_end_s}] "
            f"overlaps merger exclusion zone [{excl_lo}, {excl_hi}] around t_merger={t_merger_s}"
        )

    for v_lo, v_hi in veto_intervals:
        if not (math.isfinite(v_lo) and math.isfinite(v_hi)) or v_lo >= v_hi:
            raise ValueError(f"ring_trap5_invalid_veto_interval: ({v_lo}, {v_hi})")
        if not (segment_end_s <= v_lo or segment_start_s >= v_hi):
            raise ValueError(
                f"ring_trap5_veto_overlap: segment [{segment_start_s}, {segment_end_s}] "
                f"overlaps catalog veto [{v_lo}, {v_hi}]"
            )


def slice_non_overlapping_noise_stretches(
    *,
    data_start_s: float,
    data_end_s: float,
    t_merger_s: float,
    stretch_duration_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    min_gap_s: float = 0.0,
    veto_intervals: Sequence[tuple[float, float]] = (),
    detector: str = "",
    min_stretches: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
) -> list[NoiseStretch]:
    """Slice a detector stretch into strictly non-overlapping clean noise stretches (E3).

    Fails closed if fewer than `min_stretches` valid non-overlapping stretches fit outside
    the Trap-5 merger exclusion zone and any catalog veto intervals.
    """
    if not (math.isfinite(data_start_s) and math.isfinite(data_end_s)) or data_start_s >= data_end_s:
        raise ValueError(f"ring_noise_invalid_data_range: [{data_start_s}, {data_end_s}]")
    if not math.isfinite(stretch_duration_s) or stretch_duration_s <= 0.0:
        raise ValueError(f"ring_noise_invalid_stretch_duration: {stretch_duration_s}")
    if not math.isfinite(min_gap_s) or min_gap_s < 0.0:
        raise ValueError(f"ring_noise_invalid_min_gap: {min_gap_s}")
    if guard_pre_s < MIN_GUARD_PRE_S or guard_post_s < MIN_GUARD_POST_S:
        raise ValueError(
            f"ring_trap5_guard_too_small: guard_pre={guard_pre_s}, guard_post={guard_post_s}"
        )

    # Collect and merge all forbidden intervals (merger exclusion padded slightly for strict `<`/`>`, plus vetoes)
    eps = 1e-9
    forbidden: list[tuple[float, float]] = [
        (t_merger_s - guard_pre_s - eps, t_merger_s + guard_post_s + eps)
    ]
    for v_lo, v_hi in veto_intervals:
        if not (math.isfinite(v_lo) and math.isfinite(v_hi)) or v_lo >= v_hi:
            raise ValueError(f"ring_trap5_invalid_veto_interval: ({v_lo}, {v_hi})")
        forbidden.append((float(v_lo), float(v_hi)))
    forbidden.sort()

    merged: list[tuple[float, float]] = []
    for lo, hi in forbidden:
        if not merged or lo > merged[-1][1]:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))

    # Build allowed sub-intervals inside [data_start_s, data_end_s]
    allowed: list[tuple[float, float]] = []
    cur = float(data_start_s)
    for lo, hi in merged:
        if hi <= cur:
            continue
        if lo >= data_end_s:
            break
        if lo > cur:
            allowed.append((cur, min(lo, data_end_s)))
        cur = max(cur, hi)
    if cur < data_end_s:
        allowed.append((cur, float(data_end_s)))

    stretches: list[NoiseStretch] = []
    step = stretch_duration_s + min_gap_s
    idx = 0
    for a_lo, a_hi in allowed:
        t = a_lo
        while t + stretch_duration_s <= a_hi + 1e-12:
            end_t = t + stretch_duration_s
            if end_t > a_hi:
                break
            stretches.append(
                NoiseStretch(stretch_index=idx, start_s=t, end_s=end_t, detector=detector)
            )
            idx += 1
            t += step

    assert_stretches_non_overlapping(
        stretches,
        t_merger_s=t_merger_s,
        guard_pre_s=guard_pre_s,
        guard_post_s=guard_post_s,
        veto_intervals=veto_intervals,
        min_count=min_stretches,
    )
    return stretches


def assert_stretches_non_overlapping(
    stretches: Sequence[NoiseStretch],
    *,
    t_merger_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    veto_intervals: Sequence[tuple[float, float]] = (),
    min_count: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
) -> dict[str, Any]:
    """Fail-closed E3 guard: assert `>= min_count` stretches, zero overlaps, zero Trap-5 contamination."""
    if len(stretches) < min_count:
        raise ValueError(
            f"ring_e3_insufficient_stretches: got {len(stretches)} < required min_count={min_count}"
        )

    for st in stretches:
        assert_noise_window_excludes_event(
            st.start_s,
            st.end_s,
            t_merger_s=t_merger_s,
            guard_pre_s=guard_pre_s,
            guard_post_s=guard_post_s,
            veto_intervals=veto_intervals,
        )

    ordered = sorted(stretches, key=lambda s: (s.start_s, s.end_s))
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev.end_s > nxt.start_s + 1e-12:
            raise ValueError(
                f"ring_e3_overlapping_noise_stretches: [{prev.start_s}, {prev.end_s}] "
                f"overlaps [{nxt.start_s}, {nxt.end_s}]"
            )

    return {
        "count": len(ordered),
        "non_overlapping_verified": True,
        "trap5_verified": True,
        "min_duration_s": min(s.duration_s for s in ordered),
        "max_duration_s": max(s.duration_s for s in ordered),
    }


def _hann_window(n: int) -> list[float]:
    if n <= 1:
        return [1.0] * max(0, n)
    return [0.5 * (1.0 - math.cos(2.0 * math.pi * k / (n - 1))) for k in range(n)]


def _rfft_power_stdlib(segment: Sequence[float]) -> list[float]:
    """Pure-stdlib one-sided real DFT squared magnitude `|X[k]|^2` for `k = 0..N//2`."""
    n = len(segment)
    n_bins = n // 2 + 1
    out: list[float] = []
    two_pi_over_n = 2.0 * math.pi / float(n)
    for k in range(n_bins):
        re_sum = 0.0
        im_sum = 0.0
        ang_step = two_pi_over_n * k
        for j, x in enumerate(segment):
            ang = ang_step * j
            re_sum += x * math.cos(ang)
            im_sum -= x * math.sin(ang)
        out.append(re_sum * re_sum + im_sum * im_sum)
    return out


def estimate_welch_psd(
    segments: Sequence[tuple[float, float, Sequence[float]]],
    *,
    sample_rate_hz: float,
    t_merger_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    veto_intervals: Sequence[tuple[float, float]] = (),
    use_median: bool = True,
    use_numpy: bool = True,
) -> tuple[list[float], list[float]]:
    """Estimate one-sided Welch PSD `(freqs_hz, psd)` across Trap-5-validated noise segments.

    Each element of `segments` is `(seg_start_s, seg_end_s, samples)` of identical length `N >= 4`.
    Enforces `assert_noise_window_excludes_event` fail-closed on EVERY segment before computing PSD.
    """
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"ring_noise_invalid_sample_rate: {sample_rate_hz}")
    if len(segments) == 0:
        raise ValueError("ring_noise_empty_segments: at least one noise segment is required")

    seg_len: int | None = None
    for s_start, s_end, samples in segments:
        assert_noise_window_excludes_event(
            s_start,
            s_end,
            t_merger_s=t_merger_s,
            guard_pre_s=guard_pre_s,
            guard_post_s=guard_post_s,
            veto_intervals=veto_intervals,
        )
        n = len(samples)
        if n < 4:
            raise ValueError(f"ring_noise_segment_too_short: len={n} < 4")
        if seg_len is None:
            seg_len = n
        elif n != seg_len:
            raise ValueError(f"ring_noise_mismatched_segment_length: {n} != {seg_len}")
        if any(not math.isfinite(float(x)) for x in samples):
            raise ValueError("ring_noise_nonfinite_sample: NaN or Inf found in noise segment")

    assert seg_len is not None
    n_bins = seg_len // 2 + 1
    freqs = [k * sample_rate_hz / float(seg_len) for k in range(n_bins)]

    np = _try_import_numpy() if use_numpy else None
    if np is not None:
        win = np.hanning(seg_len)
        win_power = float(np.sum(win * win))
        arr = np.asarray([list(s[2]) for s in segments], dtype=np.float64)
        arr = arr - np.mean(arr, axis=1, keepdims=True)
        spec = np.fft.rfft(arr * win[None, :], axis=1)
        p_mat = (np.abs(spec) ** 2) / (sample_rate_hz * win_power)
        if use_median:
            # Bias correction factor ln(2) for exponential periodogram median vs mean
            agg = np.median(p_mat, axis=0) / math.log(2.0)
        else:
            agg = np.mean(p_mat, axis=0)
        if seg_len % 2 == 0:
            agg[1:-1] *= 2.0
        else:
            agg[1:] *= 2.0
        return freqs, [float(v) for v in agg]

    # Pure-stdlib exact path
    win_py = _hann_window(seg_len)
    win_power_py = sum(w * w for w in win_py)
    scale = 1.0 / (sample_rate_hz * win_power_py)
    per_seg: list[list[float]] = []
    for _, _, samples in segments:
        vals = [float(x) for x in samples]
        mu = sum(vals) / float(seg_len)
        windowed = [(v - mu) * w for v, w in zip(vals, win_py)]
        p = [v * scale for v in _rfft_power_stdlib(windowed)]
        per_seg.append(p)

    psd: list[float] = []
    for k in range(n_bins):
        col = sorted(p[k] for p in per_seg)
        if use_median:
            m = len(col)
            med = col[m // 2] if m % 2 == 1 else 0.5 * (col[m // 2 - 1] + col[m // 2])
            val = med / math.log(2.0)
        else:
            val = sum(col) / float(len(col))
        if k > 0 and (seg_len % 2 == 1 or k < n_bins - 1):
            val *= 2.0
        psd.append(val)
    return freqs, psd


def psd_to_acf(
    psd_one_sided: Sequence[float],
    *,
    sample_rate_hz: float,
    max_lag: int | None = None,
) -> list[float]:
    """Convert a one-sided PSD `S_n(f_k)` (`k = 0..N//2`) to time-domain autocovariance `ACF[0..max_lag]` via Wiener-Khinchin."""
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"ring_noise_invalid_sample_rate: {sample_rate_hz}")
    n_bins = len(psd_one_sided)
    if n_bins < 3:
        raise ValueError(f"ring_noise_psd_too_short: len={n_bins} < 3")
    vals = [float(v) for v in psd_one_sided]
    if any((not math.isfinite(v)) or v < 0.0 for v in vals):
        raise ValueError("ring_noise_invalid_psd_values: PSD entries must be finite non-negative")

    n_full = 2 * (n_bins - 1)
    df = sample_rate_hz / float(n_full)
    # Two-sided discrete spectrum S_2(f) = 0.5 * S_1(f) for interior bins, S_1(f) at DC & Nyquist
    # ACF[lag] = df * (S_1[0] + (-1)^lag S_1[N/2] + sum_{k=1}^{N/2 - 1} S_1[k] cos(2 pi k lag / N))
    # wait: exact Wiener-Khinchin for one-sided S_1(f) = 2 S_2(f):
    #   R[m] = int_0^{fs/2} S_1(f) cos(2 pi f m / fs) df
    #        ~= df * (0.5 * S_1[0] + 0.5 * S_1[N/2] * (-1)^m + sum_{k=1}^{N/2-1} S_1[k] cos(2 pi k m / N))
    # Wait: check Parseval for white noise S_1(f) = 2 sigma^2 / fs -> int_0^{fs/2} S_1 df = sigma^2!
    # With df = fs/N, trapezoidal weights (0.5 at 0 and N/2, 1 at interior) sum to (N/2) * (fs/N) = fs/2 -> R[0] = sigma^2 exact!
    lags = n_bins if max_lag is None else int(max_lag)
    if lags <= 0 or lags > n_full:
        raise ValueError(f"ring_noise_invalid_max_lag: {lags}")
    acf: list[float] = []
    two_pi_over_n = 2.0 * math.pi / float(n_full)
    for m in range(lags):
        total = 0.5 * vals[0] + (0.5 * vals[-1] if m % 2 == 0 else -0.5 * vals[-1])
        for k in range(1, n_bins - 1):
            total += vals[k] * math.cos(two_pi_over_n * k * m)
        acf.append(df * total)
    if acf[0] <= 0.0:
        raise ValueError(f"ring_noise_nonpositive_variance: acf[0]={acf[0]}")
    return acf


def estimate_acf_from_segments(
    segments: Sequence[tuple[float, float, Sequence[float]]],
    *,
    max_lag: int,
    t_merger_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    veto_intervals: Sequence[tuple[float, float]] = (),
) -> list[float]:
    """Direct biased time-domain autocovariance estimator across Trap-5-validated noise segments.

    Biased normalization `(1 / N)` guarantees positive semi-definiteness of the resulting
    Toeplitz covariance matrix for stationary zero-mean segments.
    """
    if len(segments) == 0:
        raise ValueError("ring_noise_empty_segments: at least one noise segment is required")
    if max_lag < 1:
        raise ValueError(f"ring_noise_invalid_max_lag: {max_lag}")

    accum = [0.0] * max_lag
    for s_start, s_end, samples in segments:
        assert_noise_window_excludes_event(
            s_start,
            s_end,
            t_merger_s=t_merger_s,
            guard_pre_s=guard_pre_s,
            guard_post_s=guard_post_s,
            veto_intervals=veto_intervals,
        )
        vals = [float(x) for x in samples]
        n = len(vals)
        if n < max_lag:
            raise ValueError(f"ring_noise_segment_shorter_than_lag: len={n} < max_lag={max_lag}")
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("ring_noise_nonfinite_sample: NaN or Inf found in noise segment")
        mu = sum(vals) / float(n)
        centered = [v - mu for v in vals]
        inv_n = 1.0 / float(n)
        for lag in range(max_lag):
            s = 0.0
            for i in range(n - lag):
                s += centered[i] * centered[i + lag]
            accum[lag] += s * inv_n

    k = float(len(segments))
    acf = [v / k for v in accum]
    if acf[0] <= 0.0:
        raise ValueError(f"ring_noise_nonpositive_variance: acf[0]={acf[0]}")
    return acf


def build_joint_toeplitz_covariance(
    acf: Sequence[float],
    pre_indices: Sequence[int],
    post_indices: Sequence[int],
    *,
    jitter: float = 0.0,
) -> list[list[float]]:
    """Build exact joint pre+post block-Toeplitz covariance matrix `Sigma_joint` (Trap 1).

    `pre_indices` and `post_indices` are integer sample offsets on the SAME detector clock,
    strictly ordered with `max(pre_indices) < min(post_indices)`.
    The entry `(i, j)` is `acf[|idx[i] - idx[j]|]` (or `0.0` if `|lag| >= len(acf)`),
    retaining the full pre/post cross-covariance off-diagonal block `Sigma_{pre,post}`.
    """
    if len(acf) == 0 or not math.isfinite(float(acf[0])) or float(acf[0]) <= 0.0:
        raise ValueError("ring_trap1_invalid_acf: acf[0] must be finite positive")
    if any(not math.isfinite(float(v)) for v in acf):
        raise ValueError("ring_trap1_invalid_acf: all ACF values must be finite")
    if len(pre_indices) == 0 or len(post_indices) == 0:
        raise ValueError("ring_trap1_empty_window: both pre_indices and post_indices must be non-empty")
    if any(a >= b for a, b in zip(pre_indices, pre_indices[1:])):
        raise ValueError("ring_trap1_unsorted_pre_indices: pre_indices must be strictly increasing")
    if any(a >= b for a, b in zip(post_indices, post_indices[1:])):
        raise ValueError("ring_trap1_unsorted_post_indices: post_indices must be strictly increasing")
    if pre_indices[-1] >= post_indices[0]:
        raise ValueError(
            f"ring_trap1_overlapping_halves: max(pre)={pre_indices[-1]} >= min(post)={post_indices[0]}"
        )
    if not math.isfinite(jitter) or jitter < 0.0:
        raise ValueError(f"ring_trap1_invalid_jitter: {jitter}")

    all_idx = list(pre_indices) + list(post_indices)
    n = len(all_idx)
    max_lag = len(acf)
    acf_f = [float(v) for v in acf]
    cov: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ti = all_idx[i]
        cov[i][i] = acf_f[0] + jitter
        for j in range(i + 1, n):
            lag = abs(ti - all_idx[j])
            val = acf_f[lag] if lag < max_lag else 0.0
            cov[i][j] = val
            cov[j][i] = val
    return cov


def check_cross_block_coupling(
    cov: Sequence[Sequence[float]],
    n_pre: int,
) -> dict[str, float]:
    """Measure Frobenius norm of `Sigma_{pre,post}` relative to diagonal blocks (Trap 1 diagnostic)."""
    n = len(cov)
    if n < 2 or n_pre <= 0 or n_pre >= n:
        raise ValueError(f"ring_trap1_invalid_split: n={n}, n_pre={n_pre}")
    if any(len(row) != n for row in cov):
        raise ValueError("ring_trap1_non_square_covariance")

    frob_pre_sq = 0.0
    frob_post_sq = 0.0
    frob_cross_sq = 0.0
    max_abs_cross = 0.0
    for i in range(n):
        for j in range(n):
            v = float(cov[i][j])
            if not math.isfinite(v):
                raise ValueError("ring_trap1_nonfinite_covariance")
            if i < n_pre and j < n_pre:
                frob_pre_sq += v * v
            elif i >= n_pre and j >= n_pre:
                frob_post_sq += v * v
            elif i < n_pre and j >= n_pre:
                frob_cross_sq += v * v
                if abs(v) > max_abs_cross:
                    max_abs_cross = abs(v)

    denom = math.sqrt(max(1e-30, math.sqrt(frob_pre_sq) * math.sqrt(frob_post_sq)))
    cross_frob = math.sqrt(frob_cross_sq)
    return {
        "frob_pre": math.sqrt(frob_pre_sq),
        "frob_post": math.sqrt(frob_post_sq),
        "frob_cross": cross_frob,
        "cross_to_diag_ratio": cross_frob / denom if denom > 0.0 else 0.0,
        "max_abs_cross": max_abs_cross,
    }


def joint_covariance_cholesky(cov: Sequence[Sequence[float]]) -> list[list[float]]:
    """Pure-stdlib lower-triangular Cholesky factor `L` (`cov = L L^T`), failing closed if not SPD."""
    n = len(cov)
    if n == 0 or any(len(row) != n for row in cov):
        raise ValueError("ring_trap1_non_square_covariance")
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            if abs(float(cov[i][j]) - float(cov[j][i])) > 1e-10 * max(1.0, abs(float(cov[i][j]))):
                raise ValueError(f"ring_trap1_asymmetric_covariance at ({i},{j})")
            s = sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                diag = float(cov[i][i]) - s
                if not math.isfinite(diag) or diag <= 0.0:
                    raise ValueError(f"ring_trap1_not_positive_definite: pivot[{i}]={diag}")
                chol[i][j] = math.sqrt(diag)
            else:
                chol[i][j] = (float(cov[i][j]) - s) / chol[j][j]
    return chol


def whiten_and_loglike_joint(
    residual: Sequence[float],
    chol_lower: Sequence[Sequence[float]],
) -> tuple[list[float], float]:
    """Compute whitened residual `w = L^{-1} r` and Gaussian log-likelihood `-0.5 * ||w||^2 - sum(log L_ii) - (N/2) log(2 pi)`."""
    n = len(residual)
    if n == 0 or len(chol_lower) != n:
        raise ValueError(f"ring_trap1_dimension_mismatch: len(residual)={n}, len(chol)={len(chol_lower)}")
    w = [0.0] * n
    logdet_half = 0.0
    for i in range(n):
        lii = float(chol_lower[i][i])
        if not math.isfinite(lii) or lii <= 0.0:
            raise ValueError(f"ring_trap1_invalid_cholesky_diag: L[{i},{i}]={lii}")
        logdet_half += math.log(lii)
        s = sum(float(chol_lower[i][k]) * w[k] for k in range(i))
        val = float(residual[i])
        if not math.isfinite(val):
            raise ValueError("ring_trap1_nonfinite_residual")
        w[i] = (val - s) / lii
    quad = sum(x * x for x in w)
    loglike = -0.5 * quad - logdet_half - 0.5 * n * math.log(2.0 * math.pi)
    return w, loglike
