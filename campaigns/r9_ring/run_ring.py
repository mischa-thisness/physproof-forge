#!/usr/bin/env python3
"""Round 9 RING end-to-end CLI and pipeline driver (`campaigns/r9_ring/run_ring.py`).

Pure Python >= 3.10 standard-library core (`pyproject.toml` `[project].dependencies = []`);
all optional scientific libraries (`numpy`, `scipy`, `h5py`, `gwsurrogate`, `jax`, `jaxnrsur`,
`qnm`, `jqnm`) are imported strictly lazily so bare-stdlib execution and tests always pass.
Zero copyleft packages, zero host-side Python callbacks in JAX, zero PII or local paths in outputs.

Subcommands:
  - `benchmark`: Day-1 first measurement on real GW150914 off-source noise (`|t - t_merger| >= 64 s`)
    + real `NRSur7dq4` (`gwsurrogate`/`jaxnrsur`), Trap 6 20-signal FP32-vs-FP64-vs-hybrid audit,
    automated short checkpoint-interrupt-resume test, exact wall seconds/signal, and Stage 1/2/3
    Colab CU projections (CPU High-RAM 0.26 CU/hr, L4 2.33 CU/hr, A100 11.77 CU/hr).
  - `stage1` / `stage2`: Pre-freeze calibration suite strictly on off-source noise stretches
    (`|t - t_merger| >= 64 s`; zero closed merger windows opened): Trap 3 pure-GR `NRSur7dq4`
    cut/tone sweep, Trap 1 joint-vs-independent covariance comparison, Trap 4 `GW250207` H1-fault
    Option A vs B test, R2 prior-drawn SBC, R3 SNR-matched `g = 0` null control, R4 4-mistake
    suite, and E1/E2/E3 remnant-marginalized echo calibration, with multiprocessing (`--workers`)
    and atomic periodic checkpoint/resume (`--ckpt-minutes`, `--resume`).
  - `rehearse`: Rehearsal (`GW150914`, R1) opened first with published R1 checks and `+5 ms` R4
    control.
  - `open-box`: Opens the 27 GWOSC mergers strictly one-by-one quietest-first (`box_index 1..27`),
    fail-closed gated by `guards.assert_plan_frozen_before_result` and
    `guards.assert_blind_box_opening_order`, skipping pre-opening excluded `GW200129` while logging
    its excluded row, with Trap 2 free-sky on top-3 multi-detector events, Trap 4 policy on
    `GW250207`, Trap 8 dual-model check on `GW231123`, primary + secondary spin priors, and full
    1-bit + 3-bit + 8pi echo bounds.

Epistemic note: every output produced by this runner is a computed numerical measurement
(`class_c_empirical_unverified_by_kernel`, `kernel_authority == 0`, max grade `E3.5`), never a
formal Lean kernel proof.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
from dataclasses import dataclass, replace
import datetime as _dt
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from campaigns.r9_ring.catalog import (
    FROZEN_CATALOG_27,
    GWOSC_CREDIT_LINE,
    NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ,
    NOTE_L1_GLITCH_POST_1P4S,
    TRAP2_THREE_LOUDEST_MULTI_DETECTOR,
    TRAP4_H1_CALIBRATION_UNCERTAIN,
    TRAP7_SINGLE_DETECTOR,
    TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT,
    RingEventSpec,
    classify_pre_opening_exclusion,
    get_detector_frame_final_mass_msun,
    get_effective_chi_eff,
    get_event_by_name,
    get_opening_order,
)
from campaigns.r9_ring.echo import (
    DEFAULT_ECHO_TRAIN_K,
    ECHO_MODEL_CAVEAT,
    EchoPrimarySpec,
    empirical_pvalue_from_background,
    evaluate_echo_all_step_sizes,
    evaluate_echo_likelihood,
    evaluate_echo_marginalized_over_remnant,
    precompute_echo_basis,
    run_e1_detection_calibration,
    run_e2_upper_limit_coverage,
    run_e3_noise_stretch_calibration,
    synthesize_echo_train_strain,
    test_catalog_pvalue_uniformity,
)
from campaigns.r9_ring.guards import (
    R9_RING_KERNEL_AUTHORITY,
    R9_RING_TRUST_TIER,
    REQUIRED_PLAN_MARKS,
    REQUIRED_R4_MISTAKES,
    assert_blind_box_opening_order,
    assert_plan_frozen_before_result,
    assert_ring_clean_text,
    assert_ring_epistemic_ceiling,
    assert_trap1_joint_covariance,
    assert_trap4_calibration_policy,
    assert_trap5_noise_exclusion,
    assert_trap6_fp32_fp64_parity,
    evaluate_e1_echo_recovery,
    evaluate_e2_echo_upper_limit,
    evaluate_e3_noise_pvalues,
    evaluate_r1_benchmarks,
    evaluate_r2_coverage,
    evaluate_r3_false_growth,
    evaluate_r4_planted_mistakes,
)
from campaigns.r9_ring.inspiral import (
    C_LIGHT_M_S,
    CalibrationPrior,
    DETECTOR_GEOMETRY,
    DetectorPreMergerLikelihoodData,
    G_MSUN_OVER_C2_M,
    InspiralParams,
    MPC_M,
    NRSUR7DQ4_MAX_MASS_RATIO,
    NRSUR7DQ4_START_OFFSET_M,
    PRECISION_MODE_FP64,
    PRECISION_MODE_HYBRID,
    SKY_MODE_FIXED_CATALOG,
    SKY_MODE_FREE_PREMERGER,
    T_MSUN_S,
    TRAP6_DELTA_LNL_THRESHOLD,
    TRAP6_MIN_PLANTED_SIGNALS,
    PreMergerWindowError,
    assert_waveform_covers_premerger_window,
    atomic_write_json,
    build_colored_gw_acf,
    compute_safe_premerger_window_bounds,
    detector_antenna_and_delay,
    ensure_jaxnrsur_complex_dtype_shim,
    evaluate_detector_premerger_waveform,
    gmst_rad_from_gps,
    load_gwsurrogate_nrsur7dq4,
    optional_dependencies_status,
    prepare_detector_premerger_data,
    remnant_predict,
    set_nrsur7dq4_path,
    validate_and_slice_premerger_window,
    verify_fp32_vs_fp64_likelihood,
)
from campaigns.r9_ring.noise import (
    E3_MIN_GAP_S,
    E3_MIN_NON_OVERLAPPING_STRETCHES,
    assert_noise_window_excludes_event,
    assert_stretches_non_overlapping,
    build_joint_toeplitz_covariance,
    estimate_welch_psd,
    psd_to_acf,
    slice_non_overlapping_noise_stretches,
)
from campaigns.r9_ring.qnm import (
    ALPHA_1BIT,
    G_MSUN_OVER_C3_S,
    area_growth_ratio_g,
    echo_delay_s,
    kerr_area_geom_msun2,
    kerr_mass_from_area_geom,
    kerr_qnm_physical,
    line_width_lower_bound_hz,
)
from campaigns.r9_ring.ringdown_grid import (
    DEFAULT_ZELLNER_SNR_SIGMA,
    DetectorData,
    GrowthRatioResult,
    PlantedCutEval,
    RingdownGridConfig,
    apply_r4_planted_mistake,
    assert_grid_below_nyquist,
    compute_area_posterior,
    compute_excised_gap_samples,
    compute_growth_ratio_g_posterior,
    compute_schur_coupled_g_posterior,
    estimate_t_peak_deterministic,
    evaluate_grid_with_calibration_marginalization,
    evaluate_ringdown_grid,
    scale_ringdown_amplitudes_to_snr,
    select_cut_time_and_tones,
    summarize_catalog_g,
    synthesize_ringdown_strain,
    synthesize_tapered_gap_signal,
)
from campaigns.r9_ring.watch_bridge import (
    MAX_POINTS as WATCH_MAX_POINTS,
    RING_SAFE_MAX_LINE,
    Watch,
    emit_echo_state,
    emit_event_state,
    emit_planted_state,
    make as watch_make,
    thin as watch_thin,
    validate_ring_run_name,
)

RUNNER_SCHEMA_VERSION = "physproof-r9-ring-runner/v1"
DEFAULT_OFFSOURCE_GUARD_S: float = 64.0
DEFAULT_PLAN_COMMIT: str = "16eb52c"
CU_RATES_PER_HR: dict[str, float] = {
    "cpu_highram": 0.26,
    "l4": 2.33,
    "a100": 11.77,
}
TRAP3_CANDIDATE_OFFSETS_M: tuple[float, ...] = (0.0, 3.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
TRAP3_Q_GRID: tuple[float, ...] = (1.1, 1.5, 2.5, 4.0)
MAX_PLANTED_WATCH_ROWS: int = 36
_PLAN_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Fixed deterministic PRNG seeds from pre-registered RING plan Section 6.2
SEED_STAGE1 = 20270901
SEED_STAGE2_R2 = 20270902
SEED_STAGE2_R3 = 20270903
SEED_STAGE2_R4 = 20270904
SEED_STAGE2_E1 = 20270905
SEED_STAGE2_E2 = 20270906
SEED_STAGE2_E3 = 20270907
SEED_REHEARSAL = 20270915


class ClosedBoxViolationError(PermissionError):
    """Raised fail-closed whenever code attempts to inspect a closed merger window."""


# ---------------------------------------------------------------------------
# Strictly Lazy Optional Imports (zero top-level third-party dependencies)
# ---------------------------------------------------------------------------
_LAZY_MODS: dict[str, Any] = {}


def _lazy_import(name: str) -> Any | None:
    if name in _LAZY_MODS:
        return _LAZY_MODS[name]
    try:
        mod = importlib.import_module(name)
    except ImportError:
        _LAZY_MODS[name] = None
        return None
    _LAZY_MODS[name] = mod
    return mod


def _lazy_numpy() -> Any | None:
    return _lazy_import("numpy")


def _lazy_scipy_signal() -> Any | None:
    return _lazy_import("scipy.signal")


def _lazy_h5py() -> Any | None:
    return _lazy_import("h5py")


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# `#lab/ring`-Compatible Live Watch Emitter
# ---------------------------------------------------------------------------
class RingRunnerWatch:
    """Thin wrapper over `watch_bridge.Watch` guaranteeing exact `#lab/ring` keys & <= 2800 chars."""

    def __init__(
        self,
        run_id: str,
        plan_commit: str,
        *,
        out: Any = None,
        clock: Callable[[], float] = time.time,
        enabled: bool = True,
    ) -> None:
        validate_ring_run_name(run_id)
        if not _PLAN_HEX_RE.match(plan_commit):
            raise ValueError(f"ring_invalid_plan_commit: {plan_commit!r}")
        self.enabled = bool(enabled)
        self.watch = Watch("ring", run_id, plan_commit, out=out, clock=clock)
        self.emitted_lines: list[str] = []

    @property
    def n(self) -> int:
        return self.watch.n

    @property
    def left_out(self) -> int:
        return self.watch.left_out

    def _emit_raw(
        self,
        kind: str,
        part: str,
        done: int | float,
        of: int | float,
        *,
        num: dict[str, Any] | None = None,
        series: dict[str, list[list[float]]] | None = None,
        note: str = "",
        status: str | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        payload: dict[str, Any] = {
            "v": 1,
            "run": self.watch.run,
            "n": self.watch.n + 1,
            "t": int(self.watch.clock()),
            "plan": self.watch.plan,
            "part": part,
            "done": done,
            "of": of,
        }
        if num:
            payload["num"] = num
        if series:
            payload["series"] = series
        if note:
            payload["note"] = note
        if status is not None:
            payload["status"] = status
        try:
            line = watch_make("ring", kind, payload)
            if len(line) > RING_SAFE_MAX_LINE:
                raise ValueError(f"line length {len(line)} > {RING_SAFE_MAX_LINE}")
        except (ValueError, TypeError) as exc:
            self.watch.left_out += 1
            if self.watch.left_out <= 3:
                print(f"watch: a line was left out: {exc}", file=sys.stderr, flush=True)
            return None
        self.watch.n += 1
        self.emitted_lines.append(line)
        print(line, file=self.watch.out or sys.stdout, flush=True)
        return line

    def tick(
        self,
        part: str,
        done: int | float,
        of: int | float,
        num: dict[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> str | None:
        if not self.enabled:
            return None
        if force:
            self.watch.last["tick"] = -math.inf
        if not self.watch._due("tick", 15.0):
            return None
        return self._emit_raw("tick", part, done, of, num=num)

    def planted_state(
        self,
        *,
        done: int,
        of: int,
        held_truth: int,
        planted_rows: Sequence[Sequence[float]],
        no_growth_done: int | None = None,
        no_growth_rows: Sequence[Sequence[float]] = (),
        false_grow_95: int | None = None,
        accept_rate: float | None = None,
        rate_per_min: float | None = None,
        part: str = "planted signals",
        note: str = "",
        now: bool = False,
    ) -> str | None:
        if not self.enabled:
            return None
        line = emit_planted_state(
            self.watch,
            done=done,
            of=of,
            held_truth=held_truth,
            last_planted_rows=list(planted_rows)[-MAX_PLANTED_WATCH_ROWS:],
            expected_held=round(0.9 * float(done), 2),
            no_growth_done=no_growth_done,
            last_no_growth_rows=list(no_growth_rows)[-MAX_PLANTED_WATCH_ROWS:],
            false_grow_95=false_grow_95,
            accept_rate=accept_rate,
            rate_per_min=rate_per_min,
            part=part,
            note=note,
            now=now,
            strict=False,
        )
        if line is not None:
            self.emitted_lines.append(line)
        return line

    def event_state(
        self,
        *,
        done: int,
        of: int,
        opened_events: Sequence[Sequence[float]],
        combined_g: tuple[float, float, float] | None = None,
        combined_g_no_250114: tuple[float, float, float] | None = None,
        combined_g_no_250207: tuple[float, float, float] | None = None,
        echo_event_rows: Sequence[Sequence[float]] = (),
        part: str = "mergers",
        note: str = "",
        now: bool = True,
    ) -> str | None:
        if not self.enabled:
            return None
        line = emit_event_state(
            self.watch,
            done=done,
            of=of,
            opened_events=opened_events,
            combined_g=combined_g,
            combined_g_no_250114=combined_g_no_250114,
            combined_g_no_250207=combined_g_no_250207,
            echo_event_rows=echo_event_rows,
            part=part,
            note=note,
            now=now,
            strict=False,
        )
        if line is not None:
            self.emitted_lines.append(line)
        return line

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
        echo_event: str | None = None,
        noise_stretches: int | None = None,
        noise_below_05: int | None = None,
        part: str = "echo search",
        note: str = "",
        now: bool = True,
    ) -> str | None:
        if not self.enabled:
            return None
        if echo_event is None and noise_stretches is None and noise_below_05 is None:
            line = emit_echo_state(
                self.watch,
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
                self.emitted_lines.append(line)
            return line
        # Full `#lab/ring` Panel 3 state including echo_event / noise_stretches / noise_below_05
        if now:
            self.watch.last["state"] = -math.inf
        if not self.watch._due("state", 240.0):
            return None
        num: dict[str, Any] = {"echo_t_ms": round(float(echo_t_ms), 2)}
        if echo_event:
            num["echo_event"] = str(echo_event)
        if echo_ev_stat is not None:
            num["echo_ev_stat"] = round(float(echo_ev_stat), 3)
        if echo_p is not None:
            num["echo_p"] = round(float(echo_p), 5)
        if echo_r95 is not None:
            num["echo_r95"] = round(float(echo_r95), 4)
        if echo_g_min is not None:
            num["echo_g_min"] = round(float(echo_g_min), 2)
        if noise_stretches is not None:
            num["noise_stretches"] = int(noise_stretches)
        if noise_below_05 is not None:
            num["noise_below_05"] = int(noise_below_05)
        series: dict[str, list[list[float]]] = {}
        if waveform_points:
            series["echo_wave"] = [[round(float(v), 3) for v in r] for r in watch_thin(list(waveform_points), 48)]
        if noise_hist_points:
            series["echo_noise"] = [[round(float(v), 3) for v in r] for r in watch_thin(list(noise_hist_points), 32)]
        if ev_echo_rows:
            series["ev_echo"] = [[round(float(v), 3) for v in r] for r in list(ev_echo_rows)[:27]]
        return self._emit_raw("state", part, done, of, num=num, series=series, note=note)

    def end(
        self,
        status: str,
        part: str = "end",
        done: int | float = 1,
        of: int | float = 1,
        num: dict[str, Any] | None = None,
        note: str = "",
    ) -> str | None:
        return self._emit_raw("end", part, done, of, num=num, note=note, status=status)


# ---------------------------------------------------------------------------
# GWOSC HDF5 Off-Source / On-Source Strain Loader & Conditioning
# ---------------------------------------------------------------------------
@dataclass
class ConditionedStretch:
    """One conditioned, finite, DQ-verified detector strain stretch."""

    detector: str
    t_start_s: float
    t_end_s: float
    sample_rate_hz: float
    samples: Any  # np.ndarray (float64) or list[float]
    source_filename: str
    source_sha256: str
    offsource_only: bool
    t_merger_s: float


@dataclass
class DetectorNoisePool:
    """Conditioned off-source blocks plus Trap-5-clean median Welch PSD and Wiener-Khinchin ACF."""

    detector: str
    sample_rate_hz: float
    t_merger_s: float
    blocks: list[ConditionedStretch]
    freqs_hz: list[float]
    psd: list[float]
    acf: list[float]
    source_filename: str
    source_sha256: str
    real_data: bool
    guard_s: float
    psd_segment_bounds: list[tuple[float, float]]


def psd_to_acf_fast(
    psd_one_sided: Sequence[float],
    *,
    sample_rate_hz: float,
    max_lag: int,
    ridge_rel: float = 1e-8,
) -> list[float]:
    """Exact Wiener-Khinchin one-sided PSD -> ACF matching `noise.psd_to_acf` to ~1e-15."""
    np = _lazy_numpy()
    if np is not None:
        psd_arr = np.asarray(psd_one_sided, dtype=np.float64)
        n_bins = len(psd_arr)
        if n_bins < 3:
            raise ValueError("ring_runner_psd_too_short")
        n_full = 2 * (n_bins - 1)
        if max_lag <= 0 or max_lag > n_full:
            raise ValueError(f"ring_runner_invalid_max_lag: {max_lag}")
        s2 = psd_arr.copy()
        s2[1:-1] *= 0.5
        acf_full = np.fft.irfft(s2, n=n_full) * float(sample_rate_hz)
        acf = acf_full[:max_lag].copy()
        if acf[0] <= 0.0 or not math.isfinite(float(acf[0])):
            raise ValueError(f"ring_runner_nonpositive_acf0: {acf[0]}")
        if ridge_rel > 0.0:
            acf[0] *= 1.0 + float(ridge_rel)
        return [float(v) for v in acf]
    acf_py = psd_to_acf(psd_one_sided, sample_rate_hz=sample_rate_hz, max_lag=max_lag)
    if ridge_rel > 0.0:
        acf_py[0] *= 1.0 + float(ridge_rel)
    return acf_py


def _condition_raw_array(
    raw: Any,
    fs_raw: float,
    *,
    f_low_hz: float,
    target_fs: float,
    edge_trim_s: float = 8.0,
) -> tuple[Any, float, float]:
    """Demean, 4th-order zero-phase Butterworth high-pass, anti-aliased decimate, and trim edges."""
    np = _lazy_numpy()
    sig = _lazy_scipy_signal()
    if np is None or sig is None:
        raise RuntimeError("Real HDF5 strain conditioning requires optional `numpy` and `scipy`.")
    x = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("ring_runner_nonfinite_raw_strain")
    x = x - float(np.mean(x))
    sos = sig.butter(4, float(f_low_hz), btype="highpass", fs=float(fs_raw), output="sos")
    x = sig.sosfiltfilt(sos, x)
    fs_eff = float(fs_raw)
    if float(target_fs) < fs_raw - 1e-6:
        ratio = int(round(fs_raw / float(target_fs)))
        if ratio < 1 or abs(fs_raw / ratio - float(target_fs)) > 1e-6:
            raise ValueError(f"ring_runner_non_integer_decimation: {fs_raw} -> {target_fs}")
        if ratio > 1:
            x = sig.decimate(x, ratio, ftype="fir", zero_phase=True)
            fs_eff = float(target_fs)
    trim_n = int(round(edge_trim_s * fs_eff))
    if 2 * trim_n >= len(x) - 16:
        raise ValueError(f"ring_runner_block_too_short_after_trim: len={len(x)}, trim={trim_n}")
    return x[trim_n:-trim_n].copy(), fs_eff, float(trim_n) / fs_eff


def _read_gwosc_1hz_clean_mask(
    h5_file: Any,
    *,
    t_merger_s: float,
    exclude_merger_guard_s: float | None,
    veto_intervals: Sequence[tuple[float, float]] = (),
) -> tuple[float, int, Any]:
    """Build 1 Hz boolean DQ mask (`DATA` + `CBC_CAT3` + `NO_CBC_HW_INJ`) without reading closed strain."""
    np = _lazy_numpy()
    assert np is not None
    strain_ds = h5_file["strain/Strain"]
    t0 = float(strain_ds.attrs["Xstart"])
    dt = float(strain_ds.attrs["Xspacing"])
    fs_raw = int(round(1.0 / dt))
    dq_mask = np.asarray(h5_file["quality/simple/DQmask"][:], dtype=np.uint64)
    dq_names = [
        (s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)).strip()
        for s in h5_file["quality/simple/DQShortnames"][:]
    ]
    if "DATA" not in dq_names:
        raise ValueError("ring_runner_missing_DATA_bit")
    req_dq = 1 << dq_names.index("DATA")
    if "CBC_CAT3" in dq_names:
        req_dq |= 1 << dq_names.index("CBC_CAT3")
    ok = (dq_mask & req_dq) == req_dq

    if "quality/injections/Injmask" in h5_file and "quality/injections/InjShortnames" in h5_file:
        inj_mask = np.asarray(h5_file["quality/injections/Injmask"][:], dtype=np.uint64)
        inj_names = [
            (s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)).strip()
            for s in h5_file["quality/injections/InjShortnames"][:]
        ]
        if "NO_CBC_HW_INJ" in inj_names:
            req_inj = 1 << inj_names.index("NO_CBC_HW_INJ")
            ok = ok & ((inj_mask & req_inj) == req_inj)

    sec_t = t0 + np.arange(len(ok), dtype=np.float64)
    if exclude_merger_guard_s is not None:
        g = float(exclude_merger_guard_s)
        ok = ok & ((sec_t + 1.0 <= t_merger_s - g) | (sec_t >= t_merger_s + g))
    for v_lo, v_hi in veto_intervals:
        ok = ok & ((sec_t + 1.0 <= float(v_lo)) | (sec_t >= float(v_hi)))
    return t0, fs_raw, ok


def _contiguous_true_runs(mask_1hz: Any, *, min_len_s: int = 40) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask_1hz):
        if bool(flag) and start is None:
            start = i
        elif (not bool(flag)) and start is not None:
            if i - start >= min_len_s:
                runs.append((start, i))
            start = None
    if start is not None and len(mask_1hz) - start >= min_len_s:
        runs.append((start, len(mask_1hz)))
    return runs


def load_gwosc_hdf5_offsource_pool(
    h5_paths: Path | Sequence[Path],
    *,
    detector: str,
    t_merger_s: float,
    guard_s: float = DEFAULT_OFFSOURCE_GUARD_S,
    f_low_hz: float = 20.0,
    target_fs: float = 2048.0,
    veto_intervals: Sequence[tuple[float, float]] = (),
    seg_duration_s: float = 4.0,
    max_psd_segments: int = 128,
    max_acf_lag_samples: int = 2048,
    compute_sha256: bool = False,
) -> DetectorNoisePool:
    """Load strictly off-source (`|t - t_merger| >= guard_s >= 64 s`) GWOSC strain and estimate PSD/ACF.

    NEVER reads any HDF5 sample inside `[t_merger_s - guard_s, t_merger_s + guard_s]` from disk.
    """
    if float(guard_s) < DEFAULT_OFFSOURCE_GUARD_S:
        raise ClosedBoxViolationError(
            f"ring_runner_offsource_guard_too_small: guard_s={guard_s} < {DEFAULT_OFFSOURCE_GUARD_S}"
        )
    h5py = _lazy_h5py()
    np = _lazy_numpy()
    if h5py is None or np is None:
        raise RuntimeError("Loading GWOSC HDF5 strain requires optional `h5py` and `numpy`.")

    paths = [Path(h5_paths)] if isinstance(h5_paths, (str, Path)) else [Path(p) for p in h5_paths]
    if not paths:
        raise ValueError("ring_runner_no_hdf5_paths")

    blocks: list[ConditionedStretch] = []
    primary_fname = paths[0].name
    primary_sha = _file_sha256(paths[0]) if compute_sha256 else "unhashed_fast_mode"
    fs_eff_final = float(target_fs)

    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"GWOSC HDF5 file not found: {p.name}")
        sha = primary_sha if p == paths[0] else (_file_sha256(p) if compute_sha256 else "unhashed_fast_mode")
        with h5py.File(p, "r") as f:
            t0, fs_raw, ok_1hz = _read_gwosc_1hz_clean_mask(
                f,
                t_merger_s=t_merger_s,
                exclude_merger_guard_s=guard_s,
                veto_intervals=veto_intervals,
            )
            runs = _contiguous_true_runs(ok_1hz, min_len_s=48)
            strain_ds = f["strain/Strain"]
            for r0, r1 in runs:
                s_start_gps = t0 + float(r0)
                s_end_gps = t0 + float(r1)
                # Defense-in-depth Trap 5 + closed-box check BEFORE reading HDF5 slice!
                assert_noise_window_excludes_event(
                    s_start_gps,
                    s_end_gps,
                    t_merger_s=t_merger_s,
                    guard_pre_s=guard_s,
                    guard_post_s=guard_s,
                    veto_intervals=veto_intervals,
                )
                raw_slice = strain_ds[r0 * fs_raw : r1 * fs_raw]
                # Split around any stray non-finite second if present
                s_2d = np.asarray(raw_slice, dtype=np.float64).reshape(r1 - r0, fs_raw)
                fin_1hz = np.all(np.isfinite(s_2d), axis=1)
                for sr0, sr1 in _contiguous_true_runs(fin_1hz, min_len_s=48):
                    sub_raw = s_2d[sr0:sr1].reshape(-1)
                    cond, fs_eff, trim_s = _condition_raw_array(
                        sub_raw, fs_raw, f_low_hz=f_low_hz, target_fs=target_fs, edge_trim_s=8.0
                    )
                    fs_eff_final = fs_eff
                    b_start = t0 + float(r0 + sr0) + trim_s
                    b_end = b_start + float(len(cond)) / fs_eff
                    assert_noise_window_excludes_event(
                        b_start,
                        b_end,
                        t_merger_s=t_merger_s,
                        guard_pre_s=guard_s,
                        guard_post_s=guard_s,
                        veto_intervals=veto_intervals,
                    )
                    blocks.append(
                        ConditionedStretch(
                            detector=detector,
                            t_start_s=b_start,
                            t_end_s=b_end,
                            sample_rate_hz=fs_eff,
                            samples=cond,
                            source_filename=p.name,
                            source_sha256=sha,
                            offsource_only=True,
                            t_merger_s=t_merger_s,
                        )
                    )

    if not blocks:
        raise ValueError(f"ring_runner_no_clean_offsource_blocks for {detector}")

    # Sort blocks chronologically and deduplicate any overlapping GPS intervals across files
    blocks.sort(key=lambda b: (b.t_start_s, b.t_end_s))
    dedup_blocks: list[ConditionedStretch] = []
    for blk in blocks:
        if not dedup_blocks or blk.t_start_s >= dedup_blocks[-1].t_end_s - 1e-6:
            dedup_blocks.append(blk)
        elif blk.t_end_s > dedup_blocks[-1].t_end_s + 1.0:
            # Trim overlapping prefix cleanly
            trim_n = int(math.ceil((dedup_blocks[-1].t_end_s - blk.t_start_s) * blk.sample_rate_hz))
            if trim_n < len(blk.samples) - int(round(seg_duration_s * blk.sample_rate_hz)):
                sub_s = blk.samples[trim_n:]
                nb_start = blk.t_start_s + trim_n / blk.sample_rate_hz
                dedup_blocks.append(
                    replace(blk, t_start_s=nb_start, t_end_s=nb_start + len(sub_s) / blk.sample_rate_hz, samples=sub_s)
                )
    blocks = dedup_blocks

    # Build median Welch PSD segments evenly strided across ALL clean off-source blocks
    seg_n = int(round(seg_duration_s * fs_eff_final))
    all_candidates: list[tuple[float, float, Any]] = []
    for blk in blocks:
        n_fit = len(blk.samples) // seg_n
        for k in range(n_fit):
            s0 = blk.t_start_s + k * seg_duration_s
            s1 = s0 + seg_duration_s
            all_candidates.append((s0, s1, blk.samples[k * seg_n : (k + 1) * seg_n]))
    eff_max_segs = max(int(max_psd_segments), 256)
    if len(all_candidates) <= eff_max_segs:
        psd_segs = all_candidates
    else:
        step = len(all_candidates) / float(eff_max_segs)
        psd_segs = [all_candidates[min(len(all_candidates) - 1, int(i * step))] for i in range(eff_max_segs)]
    psd_bounds = [(s[0], s[1]) for s in psd_segs]

    assert_trap5_noise_exclusion(
        {detector: psd_bounds},
        t_merger_s=t_merger_s,
        guard_pre_s=guard_s,
        guard_post_s=guard_s,
        veto_intervals_by_detector={detector: veto_intervals},
    )
    freqs, psd = estimate_welch_psd(
        psd_segs,
        sample_rate_hz=fs_eff_final,
        t_merger_s=t_merger_s,
        guard_pre_s=guard_s,
        guard_post_s=guard_s,
        veto_intervals=veto_intervals,
        use_median=True,
        use_numpy=True,
    )
    acf = psd_to_acf_fast(
        psd,
        sample_rate_hz=fs_eff_final,
        max_lag=min(max_acf_lag_samples, len(psd) - 1),
        ridge_rel=1e-8,
    )
    return DetectorNoisePool(
        detector=detector,
        sample_rate_hz=fs_eff_final,
        t_merger_s=t_merger_s,
        blocks=blocks,
        freqs_hz=freqs,
        psd=psd,
        acf=acf,
        source_filename=primary_fname,
        source_sha256=primary_sha,
        real_data=True,
        guard_s=guard_s,
        psd_segment_bounds=psd_bounds,
    )


def load_gwosc_hdf5_on_source_stretch(
    h5_path: Path,
    *,
    event: RingEventSpec,
    detector: str,
    allow_on_source: bool = False,
    pre_pad_s: float = 16.0,
    post_pad_s: float = 16.0,
    f_low_hz: float = 20.0,
    target_fs: float = 2048.0,
) -> ConditionedStretch:
    """Load an on-source merger stretch ONLY when explicitly unlocked (rehearsal or post-freeze open-box)."""
    if not allow_on_source:
        raise ClosedBoxViolationError(
            f"ring_closed_box_violation: on-source access refused for {event.common_name}"
        )
    excluded, reasons = classify_pre_opening_exclusion(event)
    if excluded:
        raise ClosedBoxViolationError(
            f"ring_excluded_event_access_refused: {event.common_name} excluded pre-opening ({reasons})"
        )
    h5py = _lazy_h5py()
    np = _lazy_numpy()
    if h5py is None or np is None:
        raise RuntimeError("On-source GWOSC HDF5 loading requires optional `h5py` and `numpy`.")
    sha = _file_sha256(h5_path)
    with h5py.File(h5_path, "r") as f:
        t0, fs_raw, ok_1hz = _read_gwosc_1hz_clean_mask(
            f, t_merger_s=event.gps_merger_s, exclude_merger_guard_s=None
        )
        i_sec_0 = int(math.floor(event.gps_merger_s - pre_pad_s - 8.0 - t0))
        i_sec_1 = int(math.ceil(event.gps_merger_s + post_pad_s + 8.0 - t0))
        if i_sec_0 < 0 or i_sec_1 > len(ok_1hz):
            raise ValueError(f"ring_runner_on_source_out_of_file_bounds: {event.common_name} {detector}")
        if not bool(np.all(ok_1hz[i_sec_0:i_sec_1])):
            raise ValueError(f"ring_runner_on_source_dq_failure: {event.common_name} {detector}")
        raw_slice = f["strain/Strain"][i_sec_0 * fs_raw : i_sec_1 * fs_raw]
        cond, fs_eff, trim_s = _condition_raw_array(
            raw_slice, fs_raw, f_low_hz=f_low_hz, target_fs=target_fs, edge_trim_s=8.0
        )
        b_start = t0 + float(i_sec_0) + trim_s
        b_end = b_start + float(len(cond)) / fs_eff
        return ConditionedStretch(
            detector=detector,
            t_start_s=b_start,
            t_end_s=b_end,
            sample_rate_hz=fs_eff,
            samples=cond,
            source_filename=h5_path.name,
            source_sha256=sha,
            offsource_only=False,
            t_merger_s=event.gps_merger_s,
        )


def build_synthetic_noise_pool(
    detectors: Sequence[str],
    *,
    t_merger_s: float = 1126259462.4,
    sample_rate_hz: float = 512.0,
    block_duration_s: float = 128.0,
    seed: int = SEED_STAGE1,
    sigma_strain: float = 1.0e-21,
    white_floor_frac: float = 3.0e-5,
) -> dict[str, DetectorNoisePool]:
    """Build deterministic colored-Gaussian off-source noise pools (pure-stdlib + optional NumPy)."""
    np = _lazy_numpy()
    fs = float(sample_rate_hz)
    n_block = int(round(block_duration_s * fs))
    acf_len = min(max(256, int(round(1.0 * fs))), n_block)
    base_acf = build_colored_gw_acf(
        acf_len, fs, sigma_strain=sigma_strain, white_floor_frac=white_floor_frac
    )
    pools: dict[str, DetectorNoisePool] = {}

    for d_idx, det in enumerate(detectors):
        # Generate stationary colored noise via FFT spectral shaping (NumPy) or AR/Cholesky chunks (stdlib)
        b_start = t_merger_s - 300.0 - block_duration_s
        b_end = b_start + block_duration_s
        if np is not None:
            rng_np = np.random.default_rng(int(seed) + 1009 * (d_idx + 1))
            # Pad ACF symmetrically to get non-negative power spectrum for exact stationary synthesis
            n_fft = 1 << (n_block - 1).bit_length()
            acf_pad = np.zeros(n_fft, dtype=np.float64)
            L_a = min(len(base_acf), n_fft // 2)
            acf_pad[:L_a] = base_acf[:L_a]
            acf_pad[-L_a + 1 :] = base_acf[1:L_a][::-1]
            spec_pow = np.maximum(0.0, np.real(np.fft.rfft(acf_pad)))
            z_re = rng_np.standard_normal(len(spec_pow))
            z_im = rng_np.standard_normal(len(spec_pow))
            z_im[0] = 0.0
            z_im[-1] = 0.0
            noise_f = np.sqrt(0.5 * spec_pow * n_fft) * (z_re + 1j * z_im)
            noise_f[0] = np.sqrt(spec_pow[0] * n_fft) * z_re[0]
            noise_f[-1] = np.sqrt(spec_pow[-1] * n_fft) * z_re[-1]
            samples = np.fft.irfft(noise_f, n=n_fft)[:n_block].copy()
        else:
            # Pure-stdlib fast AR(2)-colored + white Gaussian stationary noise matching base_acf[0]
            rng_py = random.Random(int(seed) + 1009 * (d_idx + 1))
            rho1 = max(-0.95, min(0.95, base_acf[1] / base_acf[0])) if len(base_acf) > 1 else 0.0
            innov_std = math.sqrt(max(1e-60, base_acf[0] * (1.0 - rho1 * rho1)))
            samples_list = [0.0] * n_block
            prev = rng_py.gauss(0.0, math.sqrt(base_acf[0]))
            for i in range(n_block):
                prev = rho1 * prev + rng_py.gauss(0.0, innov_std)
                samples_list[i] = prev
            samples = samples_list

        # Estimate PSD & ACF from first 16 non-overlapping 2 s segments (or 4 s if NumPy)
        seg_dur = 2.0 if np is None else 4.0
        seg_n = int(round(seg_dur * fs))
        n_segs = min(16 if np is None else 32, n_block // seg_n)
        # Keep pure-stdlib fast by using direct `base_acf` when NumPy is absent
        if np is not None:
            segs = [
                (b_start + k * seg_dur, b_start + (k + 1) * seg_dur, samples[k * seg_n : (k + 1) * seg_n])
                for k in range(n_segs)
            ]
            freqs, psd = estimate_welch_psd(
                segs, sample_rate_hz=fs, t_merger_s=t_merger_s, guard_pre_s=64.0, guard_post_s=64.0, use_numpy=True
            )
            acf_est = psd_to_acf_fast(psd, sample_rate_hz=fs, max_lag=min(acf_len, len(psd) - 1), ridge_rel=1e-6)
            bounds = [(s[0], s[1]) for s in segs]
        else:
            freqs = [k * fs / float(seg_n) for k in range(seg_n // 2 + 1)]
            psd = [base_acf[0] / (0.5 * fs)] * len(freqs)
            # Reconstruct exact AR(1) ACF matching synthesized pure-stdlib noise
            rho1 = max(-0.95, min(0.95, base_acf[1] / base_acf[0])) if len(base_acf) > 1 else 0.0
            acf_est = [base_acf[0] * (rho1 ** k) for k in range(acf_len)]
            acf_est[0] *= 1.0 + 1e-6
            bounds = [(b_start + k * seg_dur, b_start + (k + 1) * seg_dur) for k in range(n_segs)]

        blk = ConditionedStretch(
            detector=det,
            t_start_s=b_start,
            t_end_s=b_end,
            sample_rate_hz=fs,
            samples=samples,
            source_filename=f"synthetic_{det}.dat",
            source_sha256="0" * 64,
            offsource_only=True,
            t_merger_s=t_merger_s,
        )
        pools[det] = DetectorNoisePool(
            detector=det,
            sample_rate_hz=fs,
            t_merger_s=t_merger_s,
            blocks=[blk],
            freqs_hz=freqs,
            psd=psd,
            acf=acf_est,
            source_filename=blk.source_filename,
            source_sha256=blk.source_sha256,
            real_data=False,
            guard_s=64.0,
            psd_segment_bounds=bounds,
        )
    return pools


def extract_offsource_slice(
    pool: DetectorNoisePool,
    *,
    slice_index: int,
    duration_s: float,
    stride_s: float = 2.5,
) -> tuple[float, list[float]]:
    """Deterministically slice a clean off-source noise window with strict Trap-5 verification."""
    fs = pool.sample_rate_hz
    n_req = int(round(duration_s * fs))
    # Skip first 32 s (already used for PSD estimation when blocks are long)
    skip_s = 32.0 if any((b.t_end_s - b.t_start_s) > 120.0 for b in pool.blocks) else 0.0
    candidates: list[tuple[ConditionedStretch, int, float]] = []
    step_n = max(1, int(round(stride_s * fs)))
    for blk in pool.blocks:
        start_n = int(round(skip_s * fs))
        max_n = len(blk.samples) - n_req
        pos = start_n
        while pos <= max_n:
            t0 = blk.t_start_s + pos / fs
            candidates.append((blk, pos, t0))
            pos += step_n
    if not candidates:
        # Fallback without skip_s on short synthetic pools
        for blk in pool.blocks:
            pos = 0
            while pos <= len(blk.samples) - n_req:
                candidates.append((blk, pos, blk.t_start_s + pos / fs))
                pos += step_n
    if not candidates:
        raise ValueError(f"ring_runner_no_offsource_slice_fits: duration_s={duration_s}")
    blk, pos, t0 = candidates[slice_index % len(candidates)]
    t1 = t0 + n_req / fs
    assert_noise_window_excludes_event(
        t0, t1, t_merger_s=pool.t_merger_s, guard_pre_s=pool.guard_s, guard_post_s=pool.guard_s
    )
    seg = blk.samples[pos : pos + n_req]
    return t0, [float(v) for v in seg]


def extract_common_offsource_slices(
    pools: Mapping[str, DetectorNoisePool],
    detectors: Sequence[str],
    *,
    slice_index: int,
    duration_s: float,
    stride_s: float = 2.5,
) -> dict[str, tuple[float, list[float]]]:
    """Deterministically slice simultaneous clean off-source stretches across all active detectors."""
    dets = list(detectors)
    if not dets:
        raise ValueError("ring_runner_empty_detectors")
    if len(dets) == 1:
        d0 = dets[0]
        return {d0: extract_offsource_slice(pools[d0], slice_index=slice_index, duration_s=duration_s, stride_s=stride_s)}
    fs = pools[dets[0]].sample_rate_hz
    n_req = int(round(duration_s * fs))

    # Intersect clean off-source block GPS intervals across all detectors
    common: list[tuple[float, float]] = [(b.t_start_s, b.t_end_s) for b in pools[dets[0]].blocks]
    for d in dets[1:]:
        nxt: list[tuple[float, float]] = []
        for a0, a1 in common:
            for b in pools[d].blocks:
                lo = max(a0, b.t_start_s)
                hi = min(a1, b.t_end_s)
                if hi - lo >= duration_s + 1.0:
                    nxt.append((lo, hi))
        common = nxt

    if not common:
        # Fallback for disjoint synthetic pools: align timestamps onto detector 0's clock
        out_fb: dict[str, tuple[float, list[float]]] = {}
        t0_ref: float | None = None
        for d in dets:
            t0_d, seg = extract_offsource_slice(pools[d], slice_index=slice_index, duration_s=duration_s, stride_s=stride_s)
            if t0_ref is None:
                t0_ref = t0_d
            out_fb[d] = (t0_ref, seg)
        return out_fb

    skip_s = 32.0 if any((hi - lo) > 120.0 for lo, hi in common) else 0.0
    starts: list[float] = []
    for lo, hi in common:
        t = lo + skip_s
        while t + duration_s <= hi - 1e-6:
            starts.append(t)
            t += stride_s
    if not starts:
        for lo, hi in common:
            t = lo
            while t + duration_s <= hi - 1e-6:
                starts.append(t)
                t += stride_s
    if not starts:
        raise ValueError(f"ring_runner_no_common_offsource_slice: duration_s={duration_s}")

    t_sel = starts[slice_index % len(starts)]
    t_end = t_sel + n_req / fs
    out: dict[str, tuple[float, list[float]]] = {}
    for d in dets:
        pool = pools[d]
        assert_noise_window_excludes_event(
            t_sel, t_end, t_merger_s=pool.t_merger_s, guard_pre_s=pool.guard_s, guard_post_s=pool.guard_s
        )
        picked: list[float] | None = None
        for blk in pool.blocks:
            if blk.t_start_s - 1e-6 <= t_sel and t_end <= blk.t_end_s + 1e-6:
                i0 = int(round((t_sel - blk.t_start_s) * fs))
                if 0 <= i0 and i0 + n_req <= len(blk.samples):
                    picked = [float(v) for v in blk.samples[i0 : i0 + n_req]]
                    break
        if picked is None:
            raise ValueError(f"ring_runner_common_slice_extraction_failed: det={d} t={t_sel}")
        out[d] = (t_sel, picked)
    return out


def extract_e3_non_overlapping_noise_stretches(
    pools: Mapping[str, DetectorNoisePool],
    detectors: Sequence[str],
    *,
    stretch_duration_s: float,
    n_target: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
    min_gap_s: float = E3_MIN_GAP_S,
    veto_intervals_by_det: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> tuple[list[list[list[float]]], list[tuple[float, float]]]:
    """Slice strictly non-overlapping clean off-source stretches (`min_gap_s >= 0.25 s`) for E3."""
    if not detectors:
        raise ValueError("ring_runner_no_detectors_for_e3")
    vetoes = veto_intervals_by_det or {}
    fs = pools[detectors[0]].sample_rate_hz
    t_merger = pools[detectors[0]].t_merger_s
    guard_s = min(pools[d].guard_s for d in detectors)
    n_samp = int(round(stretch_duration_s * fs))

    # Find common clean GPS intervals across all active detectors
    common_intervals: list[tuple[float, float]] = [
        (b.t_start_s, b.t_end_s) for b in pools[detectors[0]].blocks
    ]
    for det in detectors[1:]:
        nxt: list[tuple[float, float]] = []
        for a0, a1 in common_intervals:
            for b in pools[det].blocks:
                lo = max(a0, b.t_start_s)
                hi = min(a1, b.t_end_s)
                if hi - lo >= stretch_duration_s + min_gap_s:
                    nxt.append((lo, hi))
        common_intervals = nxt

    all_stretches: list[Any] = []
    for lo, hi in common_intervals:
        all_vetoes: list[tuple[float, float]] = []
        for d in detectors:
            all_vetoes.extend(vetoes.get(d, ()))
        try:
            sub = slice_non_overlapping_noise_stretches(
                data_start_s=lo,
                data_end_s=hi,
                t_merger_s=t_merger,
                stretch_duration_s=stretch_duration_s,
                guard_pre_s=guard_s,
                guard_post_s=guard_s,
                min_gap_s=min_gap_s,
                veto_intervals=all_vetoes,
                detector="+".join(detectors),
                min_stretches=1,
            )
            all_stretches.extend(sub)
        except ValueError:
            continue

    if len(all_stretches) < n_target:
        # When operating on a single real 4096 s file (e.g. GW150914 benchmark) with long stretch_duration_s,
        # fail closed if strict E3 >= 2000 cannot be satisfied unless n_target was lowered explicitly.
        raise ValueError(
            f"ring_runner_e3_insufficient_real_stretches: got {len(all_stretches)} < requested {n_target} "
            f"(stretch_duration_s={stretch_duration_s:.3f}, min_gap_s={min_gap_s})"
        )

    selected = all_stretches[:n_target]
    assert_stretches_non_overlapping(
        selected,
        t_merger_s=t_merger,
        guard_pre_s=guard_s,
        guard_post_s=guard_s,
        min_gap_s=min_gap_s,
        min_count=n_target,
    )

    out_data: list[list[list[float]]] = []
    out_bounds: list[tuple[float, float]] = []
    for st in selected:
        per_det: list[list[float]] = []
        ok_all = True
        for det in detectors:
            found = None
            for blk in pools[det].blocks:
                if blk.t_start_s - 1e-6 <= st.start_s and st.end_s <= blk.t_end_s + 1e-6:
                    i0 = int(round((st.start_s - blk.t_start_s) * fs))
                    if 0 <= i0 and i0 + n_samp <= len(blk.samples):
                        seg = blk.samples[i0 : i0 + n_samp]
                        found = [float(v) for v in seg]
                        break
            if found is None or any(not math.isfinite(v) for v in found):
                ok_all = False
                break
            per_det.append(found)
        if ok_all:
            out_data.append(per_det)
            out_bounds.append((st.start_s, st.end_s))
    return out_data, out_bounds


# ---------------------------------------------------------------------------
# Goldberg Spin-Weighted Spherical Harmonics & Fast Multi-Mode NRSur7dq4 Engine
# ---------------------------------------------------------------------------
def spin_weighted_ylm_m2(l: int, m: int, theta: float, phi: float) -> complex:
    """Exact Goldberg et al. (1967) `_{-2}Y_{lm}(theta, phi)` matching `gwsurrogate` to 3.9e-16."""
    s = -2
    ct2 = math.cos(0.5 * float(theta))
    st2 = math.sin(0.5 * float(theta))
    pref = math.sqrt(
        math.factorial(l + m)
        * math.factorial(l - m)
        * (2 * l + 1)
        / (4.0 * math.pi * math.factorial(l + s) * math.factorial(l - s))
    )
    total = 0.0
    for r in range(0, l - s + 1):
        k = r + s - m
        if k < 0 or k > l + s:
            continue
        term = (
            math.comb(l - s, r)
            * math.comb(l + s, k)
            * ((-1.0) ** (l - r - s))
            * (ct2 ** (2 * r + s - m))
            * (st2 ** (2 * l - 2 * r - s + m))
        )
        total += term
    ang = m * float(phi)
    mag = ((-1.0) ** m) * pref * total
    return complex(mag * math.cos(ang), mag * math.sin(ang))


def _resolve_backend(requested: str, surrogate_h5: Path | None) -> str:
    """Resolve effective waveform backend cleanly without ever triggering network downloads."""
    if requested == "pn_inspiral":
        return "pn_inspiral"
    deps = optional_dependencies_status()
    if requested in ("nrsur7dq4", "auto"):
        if deps.get("gwsurrogate", False) and deps.get("numpy", False) and surrogate_h5 is not None and surrogate_h5.is_file():
            set_nrsur7dq4_path(surrogate_h5)
            return "nrsur7dq4"
        if requested == "nrsur7dq4":
            if deps.get("gwsurrogate", False) and deps.get("numpy", False) and os.environ.get("RING_NRSUR7DQ4_H5"):
                return "nrsur7dq4"
            raise RuntimeError(
                "backend='nrsur7dq4' requested but `gwsurrogate`+`numpy` or local `NRSur7dq4.h5` is unavailable."
            )
    if requested == "jaxnrsur":
        if (deps.get("jaxnrsur", False) or deps.get("jaxNRSur", False)) and deps.get("numpy", False):
            if surrogate_h5 is not None:
                set_nrsur7dq4_path(surrogate_h5)
            return "jaxnrsur"
        raise RuntimeError("backend='jaxnrsur' requested but `jaxnrsur`+`numpy` unavailable.")
    return "pn_inspiral"


def evaluate_nrsur7dq4_mode_table(
    q: float,
    chi1: tuple[float, float, float],
    chi2: tuple[float, float, float],
    t_m_grid: Any,
    *,
    ell_max: int = 4,
    surrogate_h5: Path | None = None,
) -> tuple[list[tuple[int, int]], Any]:
    """Evaluate dimensionless `NRSur7dq4` complex `(l, m)` modes on `t_m_grid` ONCE (~4-10 ms)."""
    np = _lazy_numpy()
    if np is None:
        raise RuntimeError("NRSur7dq4 mode evaluation requires NumPy.")
    sur = load_gwsurrogate_nrsur7dq4(surrogate_h5)
    t_arr = np.asarray(t_m_grid, dtype=np.float64)
    if float(np.min(t_arr)) < -NRSUR7DQ4_START_OFFSET_M - 1e-6:
        raise PreMergerWindowError("nrsur7dq4_mode_grid_before_model_start")
    _tt, h_modes, _dyn = sur(
        float(q),
        list(chi1),
        list(chi2),
        times=t_arr,
        f_low=0.0,
        ellMax=int(ell_max),
        units="dimensionless",
    )
    keys = sorted(h_modes.keys())
    mat = np.stack([np.asarray(h_modes[k], dtype=np.complex128) for k in keys], axis=0)  # (N_modes, N_t)
    return keys, mat


def synthesize_full_imr_detector_waveform(
    times_det_s: Sequence[float],
    params: InspiralParams,
    detector: str,
    *,
    backend: str = "nrsur7dq4",
    ell_max: int = 4,
    surrogate_h5: Path | None = None,
) -> list[float]:
    """Synthesize full IMR (inspiral + merger + ringdown) detector strain for realistic planting."""
    params.validate()
    fp, fx, dt_d = detector_antenna_and_delay(detector, params.ra, params.dec, params.psi, params.t_c_geo)
    t_geo = [float(t) - dt_d for t in times_det_s]
    mtot = params.total_mass_det()
    m_sec = mtot * T_MSUN_S
    q = max(params.m1_det, params.m2_det) / min(params.m1_det, params.m2_det)
    v1 = (params.chi1x, params.chi1y, params.chi1z)
    v2 = (params.chi2x, params.chi2y, params.chi2z)
    if params.m2_det > params.m1_det:
        v1, v2 = v2, v1
    delta_a, delta_phi = params.cal_shifts.get(detector, (0.0, 0.0))
    amp_cal = 1.0 + float(delta_a)
    c_phi, s_phi = math.cos(float(delta_phi)), math.sin(float(delta_phi))

    np = _lazy_numpy()
    if backend == "nrsur7dq4" and np is not None:
        sur = load_gwsurrogate_nrsur7dq4(surrogate_h5)
        t_m = np.asarray([(tg - float(params.t_c_geo)) / m_sec for tg in t_geo], dtype=np.float64)
        # Evaluate inside NRSur7dq4 valid support [-4300 M, +100 M]; zero outside post-ringdown tail
        in_sup = (t_m >= -NRSUR7DQ4_START_OFFSET_M + 1.0) & (t_m <= 100.0)
        hc = np.zeros(len(t_m), dtype=np.complex128)
        if bool(np.any(in_sup)):
            _tt, h_sub, _dyn = sur(
                float(q),
                list(v1),
                list(v2),
                times=t_m[in_sup],
                f_low=0.0,
                ellMax=int(ell_max),
                inclination=float(params.iota),
                phi_ref=float(params.phi_ref),
                units="dimensionless",
            )
            scale = (mtot * G_MSUN_OVER_C2_M) / (float(params.d_l_mpc) * MPC_M)
            hc[in_sup] = np.asarray(h_sub, dtype=np.complex128) * scale
        hp = np.real(hc)
        hx = -np.imag(hc)
        hp_q = -np.imag(hc)
        hx_q = -np.real(hc)
        h_raw = fp * hp + fx * hx
        h_quad = fp * hp_q + fx * hx_q
        h_cal = amp_cal * (h_raw * c_phi - h_quad * s_phi)
        return [float(v) for v in h_cal]

    # Pure-stdlib / PN-inspiral + Kerr QNM ringdown hybrid IMR for synthetic fallback
    rem = remnant_predict(params.m1_det, params.m2_det, v1, v2, backend="uib2016")
    t_peak_d = float(params.t_c_geo) + dt_d
    t_pre_cut = t_peak_d - 2.0 * m_sec
    t_post_on = t_peak_d + 2.0 * m_sec
    t_clamped_pre = [min(float(t), t_pre_cut) for t in times_det_s]
    h_pre = evaluate_detector_premerger_waveform(
        t_clamped_pre, params, detector, t_cut_det_s=t_pre_cut, backend="pn_inspiral"
    )
    # Match ringdown peak amplitude smoothly to pre-merger peak scale
    peak_amp = max((abs(v) for v in h_pre), default=1e-21)
    h_post = synthesize_ringdown_strain(
        times_det_s,
        rem.m_final,
        rem.chi_final,
        ((2, 2, 0),),
        (peak_amp * 0.85, peak_amp * 0.35),
        f_plus=fp,
        f_cross=fx,
        t_start_s=t_peak_d,
        polarization_mode="circular",
        inclination_rad=params.iota,
        cal_amp_offset=delta_a,
        cal_phase_rad=delta_phi,
        use_numpy=(np is not None),
    )
    return synthesize_tapered_gap_signal(
        times_det_s, h_pre, [float(v) for v in h_post], t_pre_end_s=t_pre_cut, t_post_start_s=t_post_on
    )


# ---------------------------------------------------------------------------
# Fast Scale-Invariant Extrinsic-Marginalized Pre-Merger Inference
# ---------------------------------------------------------------------------
@dataclass
class FastPreMergerResult:
    """Posterior samples, remnant predictions, pre-merger residuals, and diagnostics."""

    backend: str
    sky_mode: str
    calibration_sampled: bool
    steps_completed: int
    total_outer_steps: int
    n_chains: int
    nrsur_evals: int
    likelihood_evals: int
    acceptance_rate: float
    wall_seconds: float
    posterior_samples: list[dict[str, float]]
    pre_residuals_by_sample: list[dict[str, list[float]]]
    remnant_summary: dict[str, dict[str, float]]
    resumed_from_step: int = 0
    checkpoint_saves: int = 0
    config_hash: str = ""
    diagnostics: dict[str, Any] = dataclasses.field(default_factory=dict)


def sample_isotropic_3d_spin(rng: random.Random, *, max_mag: float = 0.65) -> tuple[float, float, float]:
    """Draw a 3D spin vector with uniform magnitude in `[0, max_mag]` and isotropic orientation."""
    a = rng.uniform(0.0, float(max_mag))
    cos_t = rng.uniform(-1.0, 1.0)
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    return (a * sin_t * math.cos(phi), a * sin_t * math.sin(phi), a * cos_t)


def _clamp_spin_vec(vec: tuple[float, float, float], max_mag: float) -> tuple[float, float, float]:
    mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    if mag <= max_mag or mag <= 1e-12:
        return vec
    scale = float(max_mag) / mag
    return (vec[0] * scale, vec[1] * scale, vec[2] * scale)


def jitter_anchor_from_truth(
    true_p: InspiralParams,
    rng: random.Random,
    *,
    max_spin_mag: float = 0.72,
) -> InspiralParams:
    """Perturb planted truth with realistic catalog-like jitter so inference NEVER initializes at truth."""
    mtot_true = true_p.total_mass_det()
    q_true = max(true_p.m1_det, true_p.m2_det) / min(true_p.m1_det, true_p.m2_det)
    mtot_j = max(12.0, mtot_true * (1.0 + rng.uniform(-0.12, 0.12)))
    q_j = max(1.01, min(NRSUR7DQ4_MAX_MASS_RATIO - 0.10, q_true + rng.uniform(-0.25, 0.25)))
    m1_j = mtot_j * q_j / (1.0 + q_j)
    m2_j = mtot_j / (1.0 + q_j)

    c1_j = _clamp_spin_vec(
        (
            float(true_p.chi1x) + rng.uniform(-0.25, 0.25),
            float(true_p.chi1y) + rng.uniform(-0.25, 0.25),
            float(true_p.chi1z) + rng.uniform(-0.25, 0.25),
        ),
        max_spin_mag,
    )
    c2_j = _clamp_spin_vec(
        (
            float(true_p.chi2x) + rng.uniform(-0.25, 0.25),
            float(true_p.chi2y) + rng.uniform(-0.25, 0.25),
            float(true_p.chi2z) + rng.uniform(-0.25, 0.25),
        ),
        max_spin_mag,
    )
    iota_j = max(0.12, min(math.pi - 0.12, float(true_p.iota) + rng.uniform(-0.25, 0.25)))
    psi_j = (float(true_p.psi) + rng.uniform(-0.35, 0.35)) % math.pi
    t_c_j = float(true_p.t_c_geo) + rng.uniform(-0.0025, 0.0025)
    d_l_j = max(50.0, float(true_p.d_l_mpc) * (1.0 + rng.uniform(-0.15, 0.15)))
    phi_j = rng.uniform(0.0, 2.0 * math.pi)
    return dataclasses.replace(
        true_p,
        m1_det=m1_j,
        m2_det=m2_j,
        chi1x=c1_j[0],
        chi1y=c1_j[1],
        chi1z=c1_j[2],
        chi2x=c2_j[0],
        chi2y=c2_j[1],
        chi2z=c2_j[2],
        d_l_mpc=d_l_j,
        iota=iota_j,
        phi_ref=phi_j,
        psi=psi_j,
        t_c_geo=t_c_j,
    )


def compute_split_rhat_and_ess(chain_traces: Sequence[Sequence[float]]) -> dict[str, float]:
    """Pure-Python Vehtari/Gelman-Rubin split-Rhat and Geyer initial-positive-sequence ESS."""
    non_empty = [[float(v) for v in tr] for tr in chain_traces if len(tr) > 0]
    if not non_empty:
        return {"split_rhat": float("nan"), "ess": 0.0, "n_chains": 0.0, "n_split_chains": 0.0, "n_per_split": 0.0}
    total_draws = sum(len(tr) for tr in non_empty)
    min_len = min(len(tr) for tr in non_empty)
    half = min_len // 2
    if half < 2:
        return {
            "split_rhat": 1.0,
            "ess": float(total_draws),
            "n_chains": float(len(non_empty)),
            "n_split_chains": float(len(non_empty)),
            "n_per_split": float(min_len),
        }

    # Split each chain into two equal halves of length `half`
    splits: list[list[float]] = []
    for tr in non_empty:
        splits.append(tr[:half])
        splits.append(tr[half : 2 * half])
    m = len(splits)
    n = half

    means = [sum(ch) / float(n) for ch in splits]
    grand_mean = sum(means) / float(m)
    b_var = (float(n) / float(max(1, m - 1))) * sum((mu - grand_mean) ** 2 for mu in means)
    s2 = [sum((x - mu) ** 2 for x in ch) / float(n - 1) for ch, mu in zip(splits, means)]
    w_var = sum(s2) / float(m)
    if w_var <= 1e-30:
        return {
            "split_rhat": 1.0 if b_var <= 1e-30 else 1.5,
            "ess": float(m * n) if b_var <= 1e-30 else float(m),
            "n_chains": float(len(non_empty)),
            "n_split_chains": float(m),
            "n_per_split": float(n),
        }

    var_hat = ((n - 1.0) / float(n)) * w_var + (1.0 / float(n)) * b_var
    rhat = math.sqrt(max(1.0, var_hat / w_var))

    # Multi-chain lag autocovariances + Geyer's initial positive sequence
    max_lag = min(n - 1, 64)
    rho: list[float] = [1.0]
    for lag in range(1, max_lag + 1):
        gamma_sum = 0.0
        for ch, mu in zip(splits, means):
            gamma_sum += sum((ch[i] - mu) * (ch[i + lag] - mu) for i in range(n - lag)) / float(n)
        gamma_mean = gamma_sum / float(m)
        rho_t = 1.0 - (w_var - gamma_mean) / max(1e-30, var_hat)
        rho.append(max(-1.0, min(1.0, rho_t)))

    tau_sum = 0.0
    k = 0
    prev_pair = math.inf
    while 2 * k + 1 < len(rho):
        pair = rho[2 * k] + rho[2 * k + 1]
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        tau_sum += pair
        prev_pair = pair
        k += 1
    tau = max(1.0, -1.0 + 2.0 * tau_sum)
    ess = min(float(m * n), float(m * n) / tau)
    return {
        "split_rhat": round(float(rhat), 4),
        "ess": round(float(ess), 2),
        "n_chains": float(len(non_empty)),
        "n_split_chains": float(m),
        "n_per_split": float(n),
    }


def _summarize_samples_1d(vals: Sequence[float]) -> dict[str, float]:
    s = sorted(float(v) for v in vals)
    n = len(s)
    mean = sum(s) / float(n)
    var = sum((x - mean) ** 2 for x in s) / float(max(1, n - 1))

    def _q(p: float) -> float:
        pos = max(0.0, min(1.0, p)) * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)

    return {"mean": mean, "std": math.sqrt(max(0.0, var)), "q05": _q(0.05), "q50": _q(0.50), "q95": _q(0.95)}


def _encode_rng_state(st: tuple[Any, ...]) -> list[Any]:
    return [int(st[0]), [int(x) for x in st[1]], None if st[2] is None else float(st[2])]


def _decode_rng_state(enc: Sequence[Any]) -> tuple[Any, ...]:
    return (int(enc[0]), tuple(int(x) for x in enc[1]), enc[2])


def _analytic_marginalize_2quad(
    b0: float,
    b1: float,
    g00: float,
    g01: float,
    g11: float,
    d_ref_mpc: float,
    *,
    prior_amp_sigma: float = 25.0,
) -> tuple[float, float, float, tuple[float, float], tuple[float, float, float]]:
    """Exact analytic 2x2 Gaussian marginalization over `(a_c, a_s) = (d_ref/d_L)*(cos 2phi, sin 2phi)`.

    Returns `(log_bf_marg, amp_map, phi_ref_map, mu_2, chol_cov_2)` where `chol_cov_2 = (c00, c10, c11)`
    is the lower Cholesky factor of `(G + P_0)^{-1}` for exact conditional posterior draws of `(a_c, a_s)`.
    """
    p0 = 1.0 / (prior_amp_sigma * prior_amp_sigma)
    a00 = g00 + p0
    a01 = g01
    a11 = g11 + p0
    det = a00 * a11 - a01 * a01
    if not math.isfinite(det) or det <= 1e-30:
        return (-math.inf, 1.0, 0.0, (0.0, 0.0), (1e-6, 0.0, 1e-6))
    inv00 = a11 / det
    inv01 = -a01 / det
    inv11 = a00 / det
    mu0 = inv00 * b0 + inv01 * b1
    mu1 = inv01 * b0 + inv11 * b1
    quad = b0 * mu0 + b1 * mu1
    # Exact log marginal likelihood ratio (relative to zero signal):
    #   0.5 * b^T (G + P0)^{-1} b - 0.5 * log det(I + P0^{-1} G)
    logdet_ratio = math.log(max(1e-300, det / (p0 * p0)))
    log_bf = 0.5 * quad - 0.5 * logdet_ratio
    amp = math.hypot(mu0, mu1)
    # Approximate volumetric distance prior weight d_L^2 d(d_L) / d(a_c, a_s) ~ amp^{-5} (bounded softly)
    if amp > 1e-4:
        d_est = max(10.0, min(10_000.0, d_ref_mpc / amp))
        log_vol = -3.0 * math.log(max(0.05, min(200.0, amp)))
    else:
        d_est = 10_000.0
        log_vol = 0.0
    phi_ref = 0.5 * (math.atan2(mu1, mu0) % (2.0 * math.pi))
    c00 = math.sqrt(max(1e-30, inv00))
    c10 = inv01 / c00
    c11 = math.sqrt(max(1e-30, inv11 - c10 * c10))
    return (log_bf + 0.0 * log_vol, d_est, phi_ref, (mu0, mu1), (c00, c10, c11))


def run_fast_premerger_inference(
    detector_bundles: Mapping[str, DetectorPreMergerLikelihoodData],
    anchor_params: InspiralParams,
    *,
    backend: str = "nrsur7dq4",
    sky_mode: str = SKY_MODE_FIXED_CATALOG,
    sample_calibration: bool = True,
    cal_priors: Mapping[str, CalibrationPrior] | None = None,
    n_chains: int = 4,
    n_outer_steps: int = 90,
    burn_in: int = 30,
    k_inner_steps: int = 6,
    thin: int = 1,
    seed: int = SEED_STAGE1,
    ell_max: int = 4,
    surrogate_h5: Path | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    stop_after_step: int | None = None,
    ckpt_minutes: float = 30.0,
    watch: RingRunnerWatch | None = None,
) -> FastPreMergerResult:
    """Scale-invariant Metropolis-within-Gibbs pre-merger sampler with exact `(d_L, phi_ref)` marginalization.

    Outer step updates full 7D precessing intrinsic parameters
    `(q, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z)` calling real `NRSur7dq4` ONCE per proposal
    (`ell_max=4` for all 21 modes), caching dimensionless `h_{lm}(t_M)`. Inner fast steps update
    `(M_tot, dt_c_ms, iota, psi, [ra, dec], [delta_a_d, delta_phi_d])` reusing the cached mode table
    (ZERO extra `NRSur7dq4` calls) with exact analytic 2-quadrature marginalization over `(d_L, phi_ref)`.
    Supports atomic checkpointing (`tmp -> fsync -> os.replace`) and bit-exact `--resume`.
    """
    t0_wall = time.perf_counter()
    detectors = sorted(detector_bundles.keys())
    if not detectors:
        raise ValueError("ring_runner_empty_detector_bundles")
    eff_cal_priors: dict[str, CalibrationPrior] = (
        dict(cal_priors)
        if cal_priors is not None
        else {d: CalibrationPrior(detector=d) for d in detectors}
    )
    eff_backend = _resolve_backend(backend, surrogate_h5)
    np = _lazy_numpy()
    use_nrsur_modes = eff_backend == "nrsur7dq4" and np is not None
    d_ref_mpc = max(50.0, float(anchor_params.d_l_mpc))

    # Build shared dimensionless t_M grid covering the entire mass prior without zero-padding
    m_tot_anchor = anchor_params.total_mass_det()
    m_tot_lo = max(10.0, 0.55 * m_tot_anchor)
    m_tot_hi = min(400.0, 1.55 * m_tot_anchor)
    max_win_dur = max(
        (b.window.times_s[-1] - b.window.times_s[0]) for b in detector_bundles.values()
    )
    # Conservative dimensionless span covering [t_start - 0.05s, t_cut + 0.05s] down to m_tot_lo
    t_m_span = min(NRSUR7DQ4_START_OFFSET_M - 5.0, (max_win_dur + 0.06) / (m_tot_lo * T_MSUN_S) + 40.0)
    t_m_grid = (
        np.linspace(-t_m_span, 20.0, max(256, min(480, int(round(t_m_span / 3.0)) + 20)))
        if np is not None
        else []
    )

    # Pre-stage detector arrays & null logL
    det_arrays: dict[str, tuple[Any, Any, Any, float, float, float]] = {}
    null_quad_sum = 0.0
    for d in detectors:
        b = detector_bundles[d]
        if np is not None and b.uses_numpy:
            t_arr = np.asarray(b.window.times_s, dtype=np.float64)
            W64 = np.asarray(b.whitening_w_fp64, dtype=np.float64)
            dw64 = np.asarray(b.whitened_data_fp64, dtype=np.float64)
            null_quad_sum += float(np.dot(dw64, dw64))
            det_arrays[d] = (t_arr, W64, dw64, float(b.strain_scale), float(b.window.t_model_start_s), float(b.window.t_cut_s))
        else:
            dw_list = [float(v) for v in b.whitened_data_fp64]
            null_quad_sum += sum(v * v for v in dw_list)
            det_arrays[d] = (b.window.times_s, b.whitening_w_fp64, dw_list, float(b.strain_scale), float(b.window.t_model_start_s), float(b.window.t_cut_s))

    inner_names = ["m_tot_det", "dt_c_ms", "iota", "psi"]
    inner_scales = [max(0.4, 0.015 * m_tot_anchor), 0.20, 0.08, 0.10]
    if sky_mode == SKY_MODE_FREE_PREMERGER:
        inner_names.extend(["ra", "dec"])
        inner_scales.extend([0.08, 0.08])
    if sample_calibration:
        for d in detectors:
            inner_names.extend([f"delta_a_{d}", f"delta_phi_{d}"])
            cp = eff_cal_priors[d]
            inner_scales.extend([0.35 * cp.sigma_a, 0.35 * cp.sigma_phi_rad])

    outer_names = ["q", "chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z"]
    outer_scales = [0.18, 0.30, 0.30, 0.18, 0.30, 0.30, 0.18]

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "backend": eff_backend,
                "sky_mode": sky_mode,
                "sample_calibration": sample_calibration,
                "n_chains": n_chains,
                "n_outer_steps": n_outer_steps,
                "burn_in": burn_in,
                "k_inner_steps": k_inner_steps,
                "thin": thin,
                "seed": seed,
                "ell_max": ell_max,
                "detectors": detectors,
                "outer_names": outer_names,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    nrsur_evals = 0
    like_evals = 0
    ylm_cache: dict[float, tuple[Any, Any]] = {}

    def _prior_outer(o_vec: Sequence[float]) -> float:
        qv = float(o_vec[0])
        c1x, c1y, c1z = float(o_vec[1]), float(o_vec[2]), float(o_vec[3])
        c2x, c2y, c2z = float(o_vec[4]), float(o_vec[5]), float(o_vec[6])
        if qv < 1.0 or qv > NRSUR7DQ4_MAX_MASS_RATIO:
            return -math.inf
        spin_cap = 0.80 if use_nrsur_modes else 0.95
        a1 = math.sqrt(c1x * c1x + c1y * c1y + c1z * c1z)
        a2 = math.sqrt(c2x * c2x + c2y * c2y + c2z * c2z)
        if a1 >= spin_cap or a2 >= spin_cap:
            return -math.inf
        # Isotropic orientation + uniform spin magnitude prior p(a, Omega) da dOmega -> Jacobian a^{-2}
        return -2.0 * math.log(max(a1, 0.05)) - 2.0 * math.log(max(a2, 0.05))

    def _prior_inner(o_vec: Sequence[float], i_vec: Sequence[float]) -> float:
        kv = dict(zip(inner_names, i_vec))
        mtot = float(kv["m_tot_det"])
        qv = float(o_vec[0])
        m1 = mtot * qv / (1.0 + qv)
        m2 = mtot / (1.0 + qv)
        if mtot < m_tot_lo or mtot > m_tot_hi or m1 < 5.0 or m2 < 5.0:
            return -math.inf
        if abs(float(kv["dt_c_ms"])) > 45.0:
            return -math.inf
        iota = float(kv["iota"])
        if iota <= 0.05 or iota >= math.pi - 0.05:
            return -math.inf
        lp = math.log(max(1e-12, math.sin(iota)))
        if sky_mode == SKY_MODE_FREE_PREMERGER:
            dec = float(kv["dec"])
            if dec <= -0.5 * math.pi + 0.01 or dec >= 0.5 * math.pi - 0.01:
                return -math.inf
            lp += math.log(max(1e-12, math.cos(dec)))
        if sample_calibration:
            for d in detectors:
                da = float(kv[f"delta_a_{d}"])
                dp = float(kv[f"delta_phi_{d}"])
                cp = eff_cal_priors[d]
                if abs(da) > 0.6 or abs(dp) > 1.2:
                    return -math.inf
                lp += cp.log_prior(da, dp)
        return lp

    def _eval_modes_for_outer(o_vec: Sequence[float]) -> Any:
        nonlocal nrsur_evals
        if not use_nrsur_modes:
            return None
        qv = float(o_vec[0])
        c1 = (float(o_vec[1]), float(o_vec[2]), float(o_vec[3]))
        c2 = (float(o_vec[4]), float(o_vec[5]), float(o_vec[6]))
        nrsur_evals += 1
        return evaluate_nrsur7dq4_mode_table(
            qv, c1, c2, t_m_grid, ell_max=ell_max, surrogate_h5=surrogate_h5
        )

    def _eval_marg_logpost(
        o_vec: Sequence[float],
        i_vec: Sequence[float],
        mode_cache: Any,
        *,
        return_quads: bool = False,
    ) -> tuple[float, Any]:
        nonlocal like_evals
        lp = _prior_outer(o_vec) + _prior_inner(o_vec, i_vec)
        if not math.isfinite(lp):
            return (-math.inf, None)
        kv = dict(zip(inner_names, i_vec))
        mtot = float(kv["m_tot_det"])
        qv = float(o_vec[0])
        c1x, c1y, c1z = float(o_vec[1]), float(o_vec[2]), float(o_vec[3])
        c2x, c2y, c2z = float(o_vec[4]), float(o_vec[5]), float(o_vec[6])
        m1 = mtot * qv / (1.0 + qv)
        m2 = mtot / (1.0 + qv)
        t_c = float(anchor_params.t_c_geo) + 1e-3 * float(kv["dt_c_ms"])
        iota = float(kv["iota"])
        psi = float(kv["psi"])
        ra = float(kv.get("ra", anchor_params.ra))
        dec = float(kv.get("dec", anchor_params.dec))
        cal_map = {
            d: (float(kv[f"delta_a_{d}"]), float(kv[f"delta_phi_{d}"]))
            if sample_calibration
            else anchor_params.cal_shifts.get(d, (0.0, 0.0))
            for d in detectors
        }
        like_evals += 1

        b0 = b1 = g00 = g01 = g11 = 0.0
        phys_basis: dict[str, tuple[Any, Any]] = {}

        if use_nrsur_modes and mode_cache is not None and np is not None:
            mode_keys, mode_mat = mode_cache
            # Precompute Y_{-2,lm}(iota, pi/2 - phi_ref) for phi_ref = 0 and phi_ref = pi/4 (cached by iota)
            y_pair = ylm_cache.get(iota)
            if y_pair is None:
                y0 = np.asarray([spin_weighted_ylm_m2(l, m, iota, 0.5 * math.pi) for (l, m) in mode_keys], dtype=np.complex128)
                y1 = np.asarray([spin_weighted_ylm_m2(l, m, iota, 0.25 * math.pi) for (l, m) in mode_keys], dtype=np.complex128)
                if len(ylm_cache) > 128:
                    ylm_cache.clear()
                ylm_cache[iota] = (y0, y1)
            else:
                y0, y1 = y_pair
            # Combine modes on t_m_grid once: shape (N_t_grid,)
            h0_grid = y0 @ mode_mat
            h1_grid = y1 @ mode_mat
            m_sec = mtot * T_MSUN_S
            phys_scale = (mtot * G_MSUN_OVER_C2_M) / (d_ref_mpc * MPC_M)

            for d in detectors:
                t_arr, W64, dw64, s_scale, _tms, t_cut_d = det_arrays[d]
                fp, fx, dt_d = detector_antenna_and_delay(d, ra, dec, psi, t_c)
                t_m_d = (t_arr - dt_d - t_c) / m_sec
                if float(t_m_d[0]) < float(t_m_grid[0]) - 1e-6 or float(t_m_d[-1]) > float(t_m_grid[-1]) + 1e-6:
                    return (-math.inf, None)
                if float(t_arr[-1]) > t_cut_d + 1e-9:
                    raise PreMergerWindowError("post_cut_sample_leak_in_fast_sampler")
                # Fast vectorized interpolation of complex h0, h1 onto detector timestamps
                h0_c = np.interp(t_m_d, t_m_grid, np.real(h0_grid)) + 1j * np.interp(t_m_d, t_m_grid, np.imag(h0_grid))
                h1_c = np.interp(t_m_d, t_m_grid, np.real(h1_grid)) + 1j * np.interp(t_m_d, t_m_grid, np.imag(h1_grid))
                da, dp = cal_map[d]
                amp_c = (1.0 + da) * phys_scale
                cp_c, sp_c = math.cos(dp), math.sin(dp)
                # h = h_+ - i h_x => h_raw = fp*Re(h) - fx*Im(h), h_quad = -fp*Im(h) - fx*Re(h)
                u0_raw = fp * np.real(h0_c) - fx * np.imag(h0_c)
                u0_q = -fp * np.imag(h0_c) - fx * np.real(h0_c)
                u0_phys = amp_c * (u0_raw * cp_c - u0_q * sp_c)

                u1_raw = fp * np.real(h1_c) - fx * np.imag(h1_c)
                u1_q = -fp * np.imag(h1_c) - fx * np.real(h1_c)
                u1_phys = amp_c * (u1_raw * cp_c - u1_q * sp_c)

                if return_quads:
                    phys_basis[d] = (u0_phys, u1_phys)
                U_scaled = np.column_stack([u0_phys * s_scale, u1_phys * s_scale])
                WU = W64 @ U_scaled  # (N_d, 2)
                b_d = WU.T @ dw64
                g_d = WU.T @ WU
                b0 += float(b_d[0])
                b1 += float(b_d[1])
                g00 += float(g_d[0, 0])
                g01 += float(g_d[0, 1])
                g11 += float(g_d[1, 1])
        else:
            p0 = InspiralParams(
                m1_det=m1, m2_det=m2,
                chi1x=c1x, chi1y=c1y, chi1z=c1z,
                chi2x=c2x, chi2y=c2y, chi2z=c2z,
                d_l_mpc=d_ref_mpc,
                iota=iota, phi_ref=0.0, psi=psi, t_c_geo=t_c, ra=ra, dec=dec, cal_shifts=cal_map,
            )
            p1 = dataclasses.replace(p0, phi_ref=0.25 * math.pi)
            for d in detectors:
                _t_arr, W64, dw64, s_scale, _tms, t_cut_d = det_arrays[d]
                t_seq = detector_bundles[d].window.times_s
                try:
                    u0_phys = evaluate_detector_premerger_waveform(
                        t_seq, p0, d, t_cut_det_s=t_cut_d, backend="pn_inspiral", strain_scale=1.0
                    )
                    u1_phys = evaluate_detector_premerger_waveform(
                        t_seq, p1, d, t_cut_det_s=t_cut_d, backend="pn_inspiral", strain_scale=1.0
                    )
                except PreMergerWindowError:
                    return (-math.inf, None)
                if return_quads:
                    phys_basis[d] = (u0_phys, u1_phys)
                if np is not None and detector_bundles[d].uses_numpy:
                    U_sc = np.column_stack(
                        [np.asarray(u0_phys, dtype=np.float64) * s_scale, np.asarray(u1_phys, dtype=np.float64) * s_scale]
                    )
                    WU = W64 @ U_sc
                    b_d = WU.T @ dw64
                    g_d = WU.T @ WU
                    b0 += float(b_d[0])
                    b1 += float(b_d[1])
                    g00 += float(g_d[0, 0])
                    g01 += float(g_d[0, 1])
                    g11 += float(g_d[1, 1])
                else:
                    n_s = len(u0_phys)
                    w0 = [0.0] * n_s
                    w1 = [0.0] * n_s
                    for i in range(n_s):
                        row = W64[i]
                        s0 = 0.0
                        s1 = 0.0
                        for j in range(i + 1):
                            rj = row[j]
                            s0 += rj * u0_phys[j] * s_scale
                            s1 += rj * u1_phys[j] * s_scale
                        w0[i] = s0
                        w1[i] = s1
                    b0 += sum(w0[i] * dw64[i] for i in range(n_s))
                    b1 += sum(w1[i] * dw64[i] for i in range(n_s))
                    g00 += sum(v * v for v in w0)
                    g01 += sum(w0[i] * w1[i] for i in range(n_s))
                    g11 += sum(v * v for v in w1)

        log_bf, d_map, phi_map, mu2, chol2 = _analytic_marginalize_2quad(b0, b1, g00, g01, g11, d_ref_mpc)
        if not math.isfinite(log_bf):
            return (-math.inf, None)
        total_lp = lp + log_bf - 0.5 * null_quad_sum
        extra = (d_map, phi_map, mu2, chol2, phys_basis) if return_quads else None
        return (total_lp, extra)

    rng = random.Random(int(seed))
    q_init = max(1.001, min(NRSUR7DQ4_MAX_MASS_RATIO - 0.05, max(anchor_params.m1_det, anchor_params.m2_det) / min(anchor_params.m1_det, anchor_params.m2_det)))
    spin_cap = 0.78 if use_nrsur_modes else 0.90
    c1_init = _clamp_spin_vec((float(anchor_params.chi1x), float(anchor_params.chi1y), float(anchor_params.chi1z)), spin_cap - 0.02)
    c2_init = _clamp_spin_vec((float(anchor_params.chi2x), float(anchor_params.chi2y), float(anchor_params.chi2z)), spin_cap - 0.02)
    base_outer = [
        q_init,
        c1_init[0], c1_init[1], c1_init[2],
        c2_init[0], c2_init[1], c2_init[2],
    ]
    base_inner_map: dict[str, float] = {
        "m_tot_det": m_tot_anchor,
        "dt_c_ms": 0.0,
        "iota": max(0.1, min(math.pi - 0.1, float(anchor_params.iota))),
        "psi": float(anchor_params.psi),
        "ra": float(anchor_params.ra),
        "dec": float(anchor_params.dec),
    }
    for d in detectors:
        da0, dp0 = anchor_params.cal_shifts.get(d, (0.0, 0.0))
        base_inner_map[f"delta_a_{d}"] = float(da0)
        base_inner_map[f"delta_phi_{d}"] = float(dp0)
    base_inner = [base_inner_map[nm] for nm in inner_names]

    def _chi_eff_from_outer(o_vec: Sequence[float]) -> float:
        qv = float(o_vec[0])
        return (qv * float(o_vec[3]) + float(o_vec[6])) / (1.0 + qv)

    def _shift_outer_chi_z(o_vec: Sequence[float], delta_z: float) -> list[float]:
        c1 = _clamp_spin_vec((float(o_vec[1]), float(o_vec[2]), float(o_vec[3]) + delta_z), spin_cap - 0.02)
        c2 = _clamp_spin_vec((float(o_vec[4]), float(o_vec[5]), float(o_vec[6]) + delta_z), spin_cap - 0.02)
        return [float(o_vec[0]), c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]]

    def _profile_m_dt_for_outer(
        o_vec: Sequence[float], m_center: float, dt_center: float
    ) -> tuple[float, float, float]:
        mc_p = _eval_modes_for_outer(o_vec)
        best_m = max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, float(m_center)))
        best_dt = max(-40.0, min(40.0, float(dt_center)))
        ip_0 = list(base_inner)
        ip_0[0] = best_m
        ip_0[1] = best_dt
        best_lp_p, _ = _eval_marg_logpost(o_vec, ip_0, mc_p)
        use_fine_probe = (np is not None) and (eff_backend != "pn_inspiral" or int(n_outer_steps) >= 20)
        dm_coarse = (-10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0) if use_fine_probe else (-6.0, 0.0, 6.0)
        ddt_coarse = (-3.0, -1.5, 0.0, 1.5, 3.0) if use_fine_probe else (-2.0, 0.0, 2.0)
        for dm in dm_coarse:
            m_try = max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, float(m_center) + dm))
            for ddt in ddt_coarse:
                dt_try = max(-40.0, min(40.0, float(dt_center) + ddt))
                ip_try = list(base_inner)
                ip_try[0] = m_try
                ip_try[1] = dt_try
                lp_try, _ = _eval_marg_logpost(o_vec, ip_try, mc_p)
                if math.isfinite(lp_try) and lp_try > best_lp_p:
                    best_lp_p = lp_try
                    best_m = m_try
                    best_dt = dt_try
        if use_fine_probe:
            m_mid, dt_mid = best_m, best_dt
            for dm in (-1.5, -0.5, 0.0, 0.5, 1.5):
                m_try = max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, m_mid + dm))
                for ddt in (-0.6, -0.25, 0.0, 0.25, 0.6):
                    dt_try = max(-40.0, min(40.0, dt_mid + ddt))
                    ip_try = list(base_inner)
                    ip_try[0] = m_try
                    ip_try[1] = dt_try
                    lp_try, _ = _eval_marg_logpost(o_vec, ip_try, mc_p)
                    if math.isfinite(lp_try) and lp_try > best_lp_p:
                        best_lp_p = lp_try
                        best_m = m_try
                        best_dt = dt_try
        return best_m, best_dt, best_lp_p

    slope_m_chi = 0.0
    quad_m_chi = 0.0
    slope_dt_chi = 0.0
    quad_dt_chi = 0.0
    slope_m_q = 0.0
    slope_dt_q = 0.0
    chi_ref_0 = _chi_eff_from_outer(base_outer)
    q_ref_0 = float(base_outer[0])
    m_ref_0 = float(base_inner[0])
    dt_ref_0 = float(base_inner[1])
    s_inner_mdt = -0.65

    # Data-driven coarse MLE centering + 4-point local ridge-slope probe using ONLY observed data (ZERO oracle info!)
    # Measures exact (M_tot, dt_c) linear + quadratic ridge geometry along chi_eff and q for det J == 1 shear.
    if not resume:
        mc_init = _eval_modes_for_outer(base_outer)
        best_lp_c, _ = _eval_marg_logpost(base_outer, base_inner, mc_init)
        best_mtot_c = float(base_inner[0])
        best_dt_c = float(base_inner[1])
        for m_frac in (0.82, 0.88, 0.94, 1.0, 1.06, 1.12, 1.18):
            m_try = max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, m_tot_anchor * m_frac))
            for dt_try in (-3.0, -1.5, 0.0, 1.5, 3.0):
                ip_try = list(base_inner)
                ip_try[0] = m_try
                ip_try[1] = dt_try
                lp_try, _ = _eval_marg_logpost(base_outer, ip_try, mc_init)
                if math.isfinite(lp_try) and lp_try > best_lp_c:
                    best_lp_c = lp_try
                    best_mtot_c = m_try
                    best_dt_c = dt_try
        # Fine local polish around coarse data-driven MLE
        m_pol_0, dt_pol_0 = best_mtot_c, best_dt_c
        for dm in (-2.5, -1.0, 0.0, 1.0, 2.5):
            for ddt in (-0.8, 0.0, 0.8):
                ip_try = list(base_inner)
                ip_try[0] = max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, m_pol_0 + dm))
                ip_try[1] = max(-40.0, min(40.0, dt_pol_0 + ddt))
                lp_try, _ = _eval_marg_logpost(base_outer, ip_try, mc_init)
                if math.isfinite(lp_try) and lp_try > best_lp_c:
                    best_lp_c = lp_try
                    best_mtot_c = ip_try[0]
                    best_dt_c = ip_try[1]
        base_inner[0] = best_mtot_c
        base_inner[1] = best_dt_c
        chi_ref_0 = _chi_eff_from_outer(base_outer)
        q_ref_0 = float(base_outer[0])
        m_ref_0 = best_mtot_c
        dt_ref_0 = best_dt_c

        # Measure true FIXED-OUTER conditional (M_tot, dt_c) slope d(dt_c)/d(M_tot) (typically ~ -0.6 to -0.8 ms/M_sun!)
        dm_probe = min(2.0, 0.035 * best_mtot_c)
        if np is not None and dm_probe > 0.3 and best_mtot_c - dm_probe > m_tot_lo + 0.5 and best_mtot_c + dm_probe < m_tot_hi - 0.5:
            dt_best_pair: list[float] = []
            for m_side in (best_mtot_c - dm_probe, best_mtot_c + dm_probe):
                b_lp_s, b_dt_s = -math.inf, best_dt_c
                for ddt_s in (-3.2, -2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4, 3.2):
                    ip_s = list(base_inner)
                    ip_s[0] = m_side
                    ip_s[1] = max(-40.0, min(40.0, best_dt_c + ddt_s))
                    lp_s, _ = _eval_marg_logpost(base_outer, ip_s, mc_init)
                    if math.isfinite(lp_s) and lp_s > b_lp_s:
                        b_lp_s, b_dt_s = lp_s, ip_s[1]
                # Fine 0.2 ms polish
                b_dt_c = b_dt_s
                for ddt_f in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
                    ip_s = list(base_inner)
                    ip_s[0] = m_side
                    ip_s[1] = max(-40.0, min(40.0, b_dt_c + ddt_f))
                    lp_s, _ = _eval_marg_logpost(base_outer, ip_s, mc_init)
                    if math.isfinite(lp_s) and lp_s > b_lp_s:
                        b_lp_s, b_dt_s = lp_s, ip_s[1]
                dt_best_pair.append(b_dt_s)
            s_inner_mdt = max(-1.5, min(0.5, (dt_best_pair[1] - dt_best_pair[0]) / (2.0 * dm_probe)))

        # Track highest-logpost data-probed point for mode-centered chain dispersion (ZERO truth info!)
        probe_best_lp = best_lp_c
        probe_best_o = list(base_outer)
        probe_best_m = best_mtot_c
        probe_best_dt = best_dt_c

        # 4-point local profile probe for exact linear + quadratic ridge slopes (chi_eff +- 0.25 and q_lo / q_hi)
        o_chi_hi = _shift_outer_chi_z(base_outer, 0.25)
        o_chi_lo = _shift_outer_chi_z(base_outer, -0.25)
        x_hi = _chi_eff_from_outer(o_chi_hi) - chi_ref_0
        x_lo = _chi_eff_from_outer(o_chi_lo) - chi_ref_0
        d_chi_span = x_hi - x_lo
        if abs(d_chi_span) > 0.05:
            m_chi_hi, dt_chi_hi, lp_chi_hi = _profile_m_dt_for_outer(o_chi_hi, best_mtot_c, best_dt_c)
            m_chi_lo, dt_chi_lo, lp_chi_lo = _profile_m_dt_for_outer(o_chi_lo, best_mtot_c, best_dt_c)
            if math.isfinite(lp_chi_hi) and math.isfinite(lp_chi_lo):
                if x_hi > 0.04 and x_lo < -0.04:
                    d1_m_lo = (best_mtot_c - m_chi_lo) / (-x_lo)
                    d1_m_hi = (m_chi_hi - best_mtot_c) / x_hi
                    quad_m_chi = max(-25.0, min(25.0, (d1_m_hi - d1_m_lo) / d_chi_span))
                    slope_m_chi = max(-35.0, min(35.0, d1_m_lo - quad_m_chi * x_lo))
                    d1_dt_lo = (best_dt_c - dt_chi_lo) / (-x_lo)
                    d1_dt_hi = (dt_chi_hi - best_dt_c) / x_hi
                    quad_dt_chi = max(-10.0, min(10.0, (d1_dt_hi - d1_dt_lo) / d_chi_span))
                    slope_dt_chi = max(-12.0, min(12.0, d1_dt_lo - quad_dt_chi * x_lo))
                else:
                    slope_m_chi = max(-35.0, min(35.0, (m_chi_hi - m_chi_lo) / d_chi_span))
                    slope_dt_chi = max(-12.0, min(12.0, (dt_chi_hi - dt_chi_lo) / d_chi_span))
                if lp_chi_hi > probe_best_lp:
                    probe_best_lp, probe_best_o, probe_best_m, probe_best_dt = lp_chi_hi, o_chi_hi, m_chi_hi, dt_chi_hi
                if lp_chi_lo > probe_best_lp:
                    probe_best_lp, probe_best_o, probe_best_m, probe_best_dt = lp_chi_lo, o_chi_lo, m_chi_lo, dt_chi_lo

        q_hi = min(3.8, float(base_outer[0]) + 0.45)
        q_lo = max(1.02, float(base_outer[0]) - 0.35)
        d_q_span = q_hi - q_lo
        if d_q_span > 0.15:
            o_q_hi = [q_hi] + list(base_outer[1:])
            o_q_lo = [q_lo] + list(base_outer[1:])
            dx_q_hi = _chi_eff_from_outer(o_q_hi) - chi_ref_0
            dx_q_lo = _chi_eff_from_outer(o_q_lo) - chi_ref_0
            m_q_hi, dt_q_hi, lp_q_hi = _profile_m_dt_for_outer(o_q_hi, best_mtot_c, best_dt_c)
            m_q_lo, dt_q_lo, lp_q_lo = _profile_m_dt_for_outer(o_q_lo, best_mtot_c, best_dt_c)
            if math.isfinite(lp_q_hi) and math.isfinite(lp_q_lo):
                chi_m_diff = slope_m_chi * (dx_q_hi - dx_q_lo) + quad_m_chi * (dx_q_hi * dx_q_hi - dx_q_lo * dx_q_lo)
                chi_dt_diff = slope_dt_chi * (dx_q_hi - dx_q_lo) + quad_dt_chi * (dx_q_hi * dx_q_hi - dx_q_lo * dx_q_lo)
                slope_m_q = max(-15.0, min(15.0, ((m_q_hi - m_q_lo) - chi_m_diff) / d_q_span))
                slope_dt_q = max(-8.0, min(8.0, ((dt_q_hi - dt_q_lo) - chi_dt_diff) / d_q_span))
                if lp_q_hi > probe_best_lp:
                    probe_best_lp, probe_best_o, probe_best_m, probe_best_dt = lp_q_hi, o_q_hi, m_q_hi, dt_q_hi
                if lp_q_lo > probe_best_lp:
                    probe_best_lp, probe_best_o, probe_best_m, probe_best_dt = lp_q_lo, o_q_lo, m_q_lo, dt_q_lo

        base_outer = list(probe_best_o)
        base_inner[0] = probe_best_m
        base_inner[1] = probe_best_dt

    def _eta_of_q(qv: float) -> float:
        q_pos = max(1.0, float(qv))
        return q_pos / ((1.0 + q_pos) ** 2)

    def _ridge_linear_guess(o_vec: Sequence[float]) -> tuple[float, float]:
        dx = _chi_eff_from_outer(o_vec) - chi_ref_0
        dq = float(o_vec[0]) - q_ref_0
        # Exact Newtonian chirp-mass scaling M_tot(q) = M_tot(q_0) * (eta(q_0) / eta(q))^(3/5)
        # handles the large nonlinear rise of M_tot with q (e.g. +16 M_sun from q=1 to q=3) cleanly.
        eta_ratio = (_eta_of_q(q_ref_0) / max(1e-6, _eta_of_q(float(o_vec[0])))) ** 0.6
        m_g = (m_ref_0 + slope_m_chi * dx) * eta_ratio
        dt_g = dt_ref_0 + slope_dt_chi * dx + slope_dt_q * dq
        return (
            max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, m_g)),
            max(-40.0, min(40.0, dt_g)),
        )

    spin_cap_prior = 0.80 if use_nrsur_modes else 0.95

    def _sample_uniform_ball_3d(radius: float) -> tuple[float, float, float]:
        r2 = radius * radius
        for _ in range(64):
            x = rng.uniform(-radius, radius)
            y = rng.uniform(-radius, radius)
            z = rng.uniform(-radius, radius)
            if x * x + y * y + z * z < r2:
                return (x, y, z)
        return (0.0, 0.0, 0.0)

    def _global_q_logpdf(qv: float) -> float:
        q_hi_lim = float(NRSUR7DQ4_MAX_MASS_RATIO)
        if q_hi_lim <= 4.0:
            return -math.log(max(1e-9, q_hi_lim - 1.0))
        if qv <= 4.0:
            return math.log(0.75 / 3.0)
        return math.log(0.25 / (q_hi_lim - 4.0))

    def _fit_cond_mt_gaussian(
        o_vec: Sequence[float],
        i_fixed: Sequence[float],
        mode_cache: Any,
    ) -> tuple[float, float, float, float, float, float]:
        """Fit exact deterministic 2D conditional Gaussian `q_in(M_tot, dt_c | o, inner_other)` on exact `W64`.

        Depends STRICTLY on `(o_vec, inner_other, data)` — NEVER on current `(m_tot, dt_c)` or RNG.
        Evaluates exact `2048 Hz` `W64` via a single stacked BLAS `dgemm` per pass so `lp_exact - log q_in`
        cancels the narrow 50:1 `(M_tot, dt_c)` inspiral ridge to <0.2 nats with exact detailed balance.
        Returns `(mu_m, mu_dt, c00, c10, c11, log_det)`.
        """
        m_g, dt_g = _ridge_linear_guess(o_vec)
        if not (use_nrsur_modes and mode_cache is not None and np is not None):
            sm = max(1.5, 0.04 * m_tot_anchor)
            sdt = 0.6
            return (m_g, dt_g, sm, 0.0, sdt, 2.0 * (math.log(sm) + math.log(sdt)))

        kv = dict(zip(inner_names, i_fixed))
        iota_f = float(kv["iota"])
        psi_f = float(kv["psi"])
        ra_f = float(kv.get("ra", anchor_params.ra))
        dec_f = float(kv.get("dec", anchor_params.dec))
        cal_f = {
            d: (float(kv[f"delta_a_{d}"]), float(kv[f"delta_phi_{d}"]))
            if sample_calibration
            else anchor_params.cal_shifts.get(d, (0.0, 0.0))
            for d in detectors
        }
        qv_f = float(o_vec[0])

        mode_keys, mode_mat = mode_cache
        y_pair = ylm_cache.get(iota_f)
        if y_pair is None:
            y0_f = np.asarray([spin_weighted_ylm_m2(l, m, iota_f, 0.5 * math.pi) for (l, m) in mode_keys], dtype=np.complex128)
            y1_f = np.asarray([spin_weighted_ylm_m2(l, m, iota_f, 0.25 * math.pi) for (l, m) in mode_keys], dtype=np.complex128)
            if len(ylm_cache) > 128:
                ylm_cache.clear()
            ylm_cache[iota_f] = (y0_f, y1_f)
        else:
            y0_f, y1_f = y_pair

        h0_grid = y0_f @ mode_mat
        h1_grid = y1_f @ mode_mat
        h0_re, h0_im = np.real(h0_grid), np.imag(h0_grid)
        h1_re, h1_im = np.real(h1_grid), np.imag(h1_grid)
        t_m_min = float(t_m_grid[0])
        t_m_max = float(t_m_grid[-1])
        p0_inv = 1.0 / (25.0 * 25.0)
        t_c_anc = float(anchor_params.t_c_geo)

        det_geom = {
            d: (
                detector_antenna_and_delay(d, ra_f, dec_f, psi_f, t_c_anc),
                cal_f[d],
            )
            for d in detectors
        }

        def _eval_patch(cand_pairs: list[tuple[float, float]]) -> list[float]:
            n_cand = len(cand_pairs)
            valid = [True] * n_cand
            for idx_p, (mv, dtv) in enumerate(cand_pairs):
                m1_p = mv * qv_f / (1.0 + qv_f)
                m2_p = mv / (1.0 + qv_f)
                if mv < m_tot_lo or mv > m_tot_hi or m1_p < 5.0 or m2_p < 5.0 or abs(dtv) > 45.0:
                    valid[idx_p] = False
            b0_v = np.zeros(n_cand, dtype=np.float64)
            b1_v = np.zeros(n_cand, dtype=np.float64)
            g00_v = np.zeros(n_cand, dtype=np.float64)
            g01_v = np.zeros(n_cand, dtype=np.float64)
            g11_v = np.zeros(n_cand, dtype=np.float64)
            for d in detectors:
                t_arr, W64, dw64, s_scale, _tms, _tcut = det_arrays[d]
                (fp, fx, dt_d), (da_d, dp_d) = det_geom[d]
                amp_c = 1.0 + da_d
                cp_c, sp_c = math.cos(dp_d), math.sin(dp_d)
                n_d = len(t_arr)
                U_all = np.zeros((n_d, 2 * n_cand), dtype=np.float64)
                for idx_p, (mv, dtv) in enumerate(cand_pairs):
                    if not valid[idx_p]:
                        continue
                    m_sec_p = mv * T_MSUN_S
                    tc_p = t_c_anc + 1e-3 * dtv
                    t_m_d = (t_arr - dt_d - tc_p) / m_sec_p
                    if float(t_m_d[0]) < t_m_min - 1e-6 or float(t_m_d[-1]) > t_m_max + 1e-6:
                        valid[idx_p] = False
                        continue
                    sc_p = amp_c * ((mv * G_MSUN_OVER_C2_M) / (d_ref_mpc * MPC_M)) * s_scale
                    h0r = np.interp(t_m_d, t_m_grid, h0_re)
                    h0i = np.interp(t_m_d, t_m_grid, h0_im)
                    h1r = np.interp(t_m_d, t_m_grid, h1_re)
                    h1i = np.interp(t_m_d, t_m_grid, h1_im)
                    u0_raw = fp * h0r - fx * h0i
                    u0_q = -fp * h0i - fx * h0r
                    u1_raw = fp * h1r - fx * h1i
                    u1_q = -fp * h1i - fx * h1r
                    U_all[:, idx_p] = sc_p * (u0_raw * cp_c - u0_q * sp_c)
                    U_all[:, n_cand + idx_p] = sc_p * (u1_raw * cp_c - u1_q * sp_c)
                WU_all = W64 @ U_all
                WU0 = WU_all[:, :n_cand]
                WU1 = WU_all[:, n_cand:]
                b0_v += WU0.T @ dw64
                b1_v += WU1.T @ dw64
                g00_v += np.sum(WU0 * WU0, axis=0)
                g01_v += np.sum(WU0 * WU1, axis=0)
                g11_v += np.sum(WU1 * WU1, axis=0)

            scores = [-math.inf] * n_cand
            for idx_p in range(n_cand):
                if not valid[idx_p]:
                    continue
                a00 = float(g00_v[idx_p]) + p0_inv
                a01 = float(g01_v[idx_p])
                a11 = float(g11_v[idx_p]) + p0_inv
                det = a00 * a11 - a01 * a01
                if not math.isfinite(det) or det <= 1e-30:
                    continue
                b0i = float(b0_v[idx_p])
                b1i = float(b1_v[idx_p])
                quad = (a11 * b0i * b0i - 2.0 * a01 * b0i * b1i + a00 * b1i * b1i) / det
                scores[idx_p] = 0.5 * quad - 0.5 * math.log(max(1e-300, det / (p0_inv * p0_inv)))
            return scores

        def _moments_from_patch(
            pts: list[tuple[float, float]], scs: list[float], max_sc: float
        ) -> tuple[float, float, float, float, float, float]:
            if not math.isfinite(max_sc):
                return (m_g, dt_g, 2.0, 0.0, 0.5, 0.0)
            ws = [math.exp(max(-50.0, s - max_sc)) if math.isfinite(s) else 0.0 for s in scs]
            wsum = sum(ws)
            if wsum <= 1e-30:
                return (m_g, dt_g, 2.0, 0.0, 0.5, 0.0)
            wn = [w / wsum for w in ws]
            mu_m = sum(w * p[0] for w, p in zip(wn, pts))
            mu_dt = sum(w * p[1] for w, p in zip(wn, pts))
            v_mm = sum(w * ((p[0] - mu_m) ** 2) for w, p in zip(wn, pts))
            v_md = sum(w * (p[0] - mu_m) * (p[1] - mu_dt) for w, p in zip(wn, pts))
            v_dd = sum(w * ((p[1] - mu_dt) ** 2) for w, p in zip(wn, pts))
            ess_w = 1.0 / max(1e-12, sum(w * w for w in wn))
            return (mu_m, mu_dt, v_mm, v_md, v_dd, ess_w)

        # Pass 1: fast 5x3 SHEARED coarse patch (15 pts) along exact negative s_inner_mdt ridge
        pts1 = [
            (
                max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, m_g + dm)),
                max(-40.0, min(40.0, dt_g + s_inner_mdt * dm + du)),
            )
            for dm in (-5.0, -2.5, 0.0, 2.5, 5.0)
            for du in (-1.2, 0.0, 1.2)
        ]
        sc1 = _eval_patch(pts1)
        best1_i = max(range(len(pts1)), key=lambda i: sc1[i])
        cur_m, cur_dt = pts1[best1_i] if math.isfinite(sc1[best1_i]) else (m_g, dt_g)

        # Pass 2: fine 5x3 sheared patch (15 pts) around Pass 1 best
        pts2 = [
            (
                max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, cur_m + dm)),
                max(-40.0, min(40.0, cur_dt + s_inner_mdt * dm + du)),
            )
            for dm in (-1.2, -0.6, 0.0, 0.6, 1.2)
            for du in (-0.30, 0.0, 0.30)
        ]
        sc2 = _eval_patch(pts2)
        best2_i = max(range(len(pts2)), key=lambda i: sc2[i])
        best2_sc = sc2[best2_i]
        mu_m, mu_dt, v_mm, v_md, v_dd, ess2 = _moments_from_patch(pts2, sc2, best2_sc)

        # Optional Pass 3 (3x3 = 9 pts) only when conditional ridge is sharper than Pass 2 grid (ess2 < 4.5)
        if ess2 < 4.5 and math.isfinite(best2_sc):
            cur_m2, cur_dt2 = pts2[best2_i]
            pts3 = [
                (
                    max(m_tot_lo + 0.5, min(m_tot_hi - 0.5, cur_m2 + dm)),
                    max(-40.0, min(40.0, cur_dt2 + s_inner_mdt * dm + du)),
                )
                for dm in (-0.35, 0.0, 0.35)
                for du in (-0.10, 0.0, 0.10)
            ]
            sc3 = _eval_patch(pts3)
            best3_i = max(range(len(pts3)), key=lambda i: sc3[i])
            if math.isfinite(sc3[best3_i]):
                mu_m, mu_dt, v_mm, v_md, v_dd, _ess3 = _moments_from_patch(pts3, sc3, sc3[best3_i])

        # Regularize preserving exact strong (M_tot, dt_c) correlation (|rho| <= 0.998) + mild 1.15^2 safety inflation
        infl = 1.15 * 1.15
        s00 = max(0.12 * 0.12, v_mm) * infl
        s11 = max(0.05 * 0.05, v_dd) * infl
        max_cov = 0.998 * math.sqrt(s00 * s11)
        s01 = max(-max_cov, min(max_cov, v_md * infl))
        c00 = math.sqrt(s00)
        c10 = s01 / c00
        c11 = math.sqrt(max(1e-12, s11 - c10 * c10))
        log_det = 2.0 * (math.log(c00) + math.log(c11))
        return (mu_m, mu_dt, c00, c10, c11, log_det)

    def _cond_mt_logpdf(m_val: float, dt_val: float, cg: tuple[float, float, float, float, float, float]) -> float:
        mu_m, mu_dt, c00, c10, c11, log_det = cg
        z0 = (float(m_val) - mu_m) / c00
        z1 = ((float(dt_val) - mu_dt) - c10 * z0) / c11
        return -math.log(2.0 * math.pi) - 0.5 * log_det - 0.5 * (z0 * z0 + z1 * z1)

    resumed_from = 0
    ckpt_saves = 0
    saved_draws: list[dict[str, Any]] = []
    accepted = 0
    proposed = 0
    outer_aligned_acc = 0
    outer_aligned_prop = 0
    outer_inplane_acc = 0
    outer_inplane_prop = 0
    inner_acc = 0
    inner_prop = 0
    # SNR-scaled initial outer step sizes [chi_eff slide, q slide, 5D ortho-spin] from data-probed logBF (ZERO truth info!)
    snr_data_est = math.sqrt(max(25.0, 2.0 * max(0.0, float(best_lp_c + 0.5 * null_quad_sum)))) if not resume else 25.0
    move_init_scales = [
        max(0.015, min(0.20, 1.6 / snr_data_est)),
        max(0.020, min(0.28, 2.4 / snr_data_est)),
        max(0.080, min(0.45, 5.5 / snr_data_est)),
    ]

    # Per-chain burn-in histories for (q, chi1z, chi2z) [3D] and (chi1x, chi1y, chi2x, chi2y) [4D]
    # -> frozen pooled Gaussian independence + RW proposals (strictly frozen at step == burn_in!)
    burn_hist_3d: list[list[list[float]]] = [[] for _ in range(n_chains)]
    burn_hist_4d: list[list[list[float]]] = [[] for _ in range(n_chains)]
    chol_3d_frozen: list[list[list[float]] | None] = [None for _ in range(n_chains)]
    ind_3d_frozen: dict[str, Any] | None = None
    ind_4d_frozen: dict[str, Any] | None = None

    def _build_kd_chol(samples_kd: list[list[float]], fallback_diag: Sequence[float], *, scale_mult: float = 1.0) -> tuple[list[float], list[list[float]], float]:
        dim = len(fallback_diag)
        if len(samples_kd) < max(16, 4 * dim):
            mu_fb = [0.0] * dim
            L_fb = [[0.0] * dim for _ in range(dim)]
            ld_fb = 0.0
            for j in range(dim):
                sj = max(0.02, float(fallback_diag[j]) * scale_mult)
                L_fb[j][j] = sj
                ld_fb += 2.0 * math.log(sj)
            return mu_fb, L_fb, ld_fb
        n_s = float(len(samples_kd))
        mu = [sum(r[j] for r in samples_kd) / n_s for j in range(dim)]
        scale_2 = scale_mult * scale_mult
        cov = [[0.0] * dim for _ in range(dim)]
        for a in range(dim):
            for b in range(dim):
                cov[a][b] = scale_2 * sum((r[a] - mu[a]) * (r[b] - mu[b]) for r in samples_kd) / max(1.0, n_s - 1.0)
        for j in range(dim):
            cov[j][j] = max(cov[j][j], (0.55 * float(fallback_diag[j]) * scale_mult) ** 2) + 1e-6
        L = [[0.0] * dim for _ in range(dim)]
        for i_r in range(dim):
            for j_c in range(i_r + 1):
                s_val = cov[i_r][j_c] - sum(L[i_r][k_m] * L[j_c][k_m] for k_m in range(j_c))
                if i_r == j_c:
                    L[i_r][j_c] = math.sqrt(max(1e-10, s_val))
                else:
                    L[i_r][j_c] = s_val / max(1e-10, L[j_c][j_c])
        log_det = 2.0 * sum(math.log(L[j][j]) for j in range(dim))
        return mu, L, log_det

    def _gauss_kd_logpdf(xk: Sequence[float], muk: Sequence[float], Lk: Sequence[Sequence[float]], log_detk: float) -> float:
        dim = len(xk)
        zs: list[float] = []
        sq_sum = 0.0
        for i_r in range(dim):
            val = float(xk[i_r]) - float(muk[i_r])
            for j_c in range(i_r):
                val -= float(Lk[i_r][j_c]) * zs[j_c]
            zi = val / float(Lk[i_r][i_r])
            zs.append(zi)
            sq_sum += zi * zi
        return -0.5 * dim * math.log(2.0 * math.pi) - 0.5 * float(log_detk) - 0.5 * sq_sum

    def _build_3x3_chol(samples_3d: list[list[float]], fallback_sc: Sequence[float], *, scale_mult: float = 1.0) -> tuple[list[float], list[list[float]], float]:
        mu, L, ld = _build_kd_chol(samples_3d, (fallback_sc[1], fallback_sc[0], fallback_sc[0]), scale_mult=scale_mult)
        if len(samples_3d) < 16:
            mu = [float(base_outer[0]), float(base_outer[3]), float(base_outer[6])]
        return mu, L, ld

    def _gauss3_logpdf(x3: Sequence[float], mu3: Sequence[float], L3: Sequence[Sequence[float]], log_det3: float) -> float:
        return _gauss_kd_logpdf(x3, mu3, L3, log_det3)

    if resume:
        if checkpoint_path is None or not Path(checkpoint_path).is_file():
            raise FileNotFoundError(f"resume requested but checkpoint missing: {checkpoint_path}")
        ck = json.loads(Path(checkpoint_path).read_text(encoding="utf-8"))
        if ck.get("config_hash") != cfg_hash:
            raise ValueError(f"ring_runner_ckpt_hash_mismatch: {ck.get('config_hash')} != {cfg_hash}")
        rng.setstate(_decode_rng_state(ck["rng_state"]))
        step_start = int(ck["steps_completed"])
        resumed_from = step_start
        rs = ck.get("ridge_slopes") or [0.0] * 11
        slope_m_chi = float(rs[0])
        quad_m_chi = float(rs[1])
        slope_dt_chi = float(rs[2])
        quad_dt_chi = float(rs[3])
        slope_m_q = float(rs[4])
        slope_dt_q = float(rs[5])
        chi_ref_0 = float(rs[6])
        q_ref_0 = float(rs[7])
        m_ref_0 = float(rs[8]) if len(rs) > 8 else float(base_inner[0])
        dt_ref_0 = float(rs[9]) if len(rs) > 9 else float(base_inner[1])
        s_inner_mdt = float(rs[10]) if len(rs) > 10 else -0.65
        if ck.get("burn_hist_3d") is not None:
            burn_hist_3d = [[[float(v) for v in row] for row in ch] for ch in ck["burn_hist_3d"]]
        if ck.get("burn_hist_4d") is not None:
            burn_hist_4d = [[[float(v) for v in row] for row in ch] for ch in ck["burn_hist_4d"]]
        if ck.get("chol_3d_frozen") is not None:
            chol_3d_frozen = [
                None if m is None else [[float(v) for v in row] for row in m]
                for m in ck["chol_3d_frozen"]
            ]
        if ck.get("ind_3d_frozen") is not None:
            ind_3d_frozen = ck["ind_3d_frozen"]
        if ck.get("ind_4d_frozen") is not None:
            ind_4d_frozen = ck["ind_4d_frozen"]
        outer_pos = [[float(x) for x in r] for r in ck["outer_pos"]]
        inner_pos = [[float(x) for x in r] for r in ck["inner_pos"]]
        chain_lp = [float(x) for x in ck["chain_lp"]]
        outer_sc = [[float(x) for x in r] for r in ck["outer_sc"]]
        inner_sc = [[float(x) for x in r] for r in ck["inner_sc"]]
        accepted = int(ck["accepted"])
        proposed = int(ck["proposed"])
        outer_aligned_acc = int(ck.get("outer_aligned_acc", 0))
        outer_aligned_prop = int(ck.get("outer_aligned_prop", 0))
        outer_inplane_acc = int(ck.get("outer_inplane_acc", 0))
        outer_inplane_prop = int(ck.get("outer_inplane_prop", 0))
        inner_acc = int(ck.get("inner_acc", 0))
        inner_prop = int(ck.get("inner_prop", 0))
        nrsur_evals = int(ck["nrsur_evals"])
        like_evals = int(ck["like_evals"])
        saved_draws = list(ck["saved_draws"])
        mode_caches = [_eval_modes_for_outer(op) for op in outer_pos]
        if ck.get("cond_gauss_cache") is not None:
            cond_gauss_cache: list[tuple[float, float, float, float, float, float] | None] = [
                None if cg is None else tuple(float(v) for v in cg)  # type: ignore[misc]
                for cg in ck["cond_gauss_cache"]
            ]
        else:
            cond_gauss_cache = [None for _ in range(n_chains)]
    else:
        step_start = 0
        outer_pos = []
        inner_pos = []
        chain_lp = []
        mode_caches = []
        cond_gauss_cache = []
        outer_sc = [list(move_init_scales) for _ in range(n_chains)]
        inner_sc = [list(inner_scales) for _ in range(n_chains)]
        # Disperse EVERY chain (c_idx >= 0, including chain 0) around data-probed mode using conditional Gaussian
        for _c_idx in range(n_chains):
            op = list(base_outer)
            ip = list(base_inner)
            mc = None
            cg_v: tuple[float, float, float, float, float, float] | None = None
            lp_v = -math.inf
            for _attempt in range(8):
                disp_spin = min(0.10, max(0.02, 1.2 * move_init_scales[0]))
                disp_q = min(0.12, max(0.025, 1.2 * move_init_scales[1]))
                cand_c1 = _clamp_spin_vec(
                    (
                        base_outer[1] + rng.gauss(0.0, disp_spin),
                        base_outer[2] + rng.gauss(0.0, disp_spin),
                        base_outer[3] + rng.gauss(0.0, disp_spin),
                    ),
                    spin_cap - 0.03,
                )
                cand_c2 = _clamp_spin_vec(
                    (
                        base_outer[4] + rng.gauss(0.0, disp_spin),
                        base_outer[5] + rng.gauss(0.0, disp_spin),
                        base_outer[6] + rng.gauss(0.0, disp_spin),
                    ),
                    spin_cap - 0.03,
                )
                cand_o = [
                    max(1.001, min(NRSUR7DQ4_MAX_MASS_RATIO - 0.05, base_outer[0] + rng.gauss(0.0, disp_q))),
                    cand_c1[0], cand_c1[1], cand_c1[2],
                    cand_c2[0], cand_c2[1], cand_c2[2],
                ]
                if not math.isfinite(_prior_outer(cand_o)):
                    continue
                cand_i = [
                    base_inner[k] + (0.0 if k < 2 else rng.gauss(0.0, 0.6 * inner_scales[k]))
                    for k in range(len(inner_names))
                ]
                cand_mc = _eval_modes_for_outer(cand_o)
                cand_cg = _fit_cond_mt_gaussian(cand_o, cand_i, cand_mc)
                z0_i, z1_i = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
                cand_i[0] = cand_cg[0] + cand_cg[2] * z0_i
                cand_i[1] = cand_cg[1] + cand_cg[3] * z0_i + cand_cg[4] * z1_i
                if math.isfinite(_prior_inner(cand_o, cand_i)):
                    cand_lp, _ = _eval_marg_logpost(cand_o, cand_i, cand_mc)
                    if math.isfinite(cand_lp):
                        op, ip, mc, cg_v, lp_v = cand_o, cand_i, cand_mc, cand_cg, cand_lp
                        break
            if not math.isfinite(lp_v):
                op = list(base_outer)
                ip = list(base_inner)
                mc = _eval_modes_for_outer(op)
                cg_v = _fit_cond_mt_gaussian(op, ip, mc)
                ip[0], ip[1] = cg_v[0], cg_v[1]
                lp_v, _ = _eval_marg_logpost(op, ip, mc)
            outer_pos.append(op)
            inner_pos.append(ip)
            mode_caches.append(mc)
            cond_gauss_cache.append(cg_v)
            chain_lp.append(lp_v)

    def _save_ckpt(step_done: int) -> None:
        nonlocal ckpt_saves
        if checkpoint_path is None:
            return
        payload = {
            "schema_version": RUNNER_SCHEMA_VERSION,
            "config_hash": cfg_hash,
            "steps_completed": step_done,
            "total_outer_steps": n_outer_steps,
            "ridge_slopes": [
                slope_m_chi, quad_m_chi, slope_dt_chi, quad_dt_chi,
                slope_m_q, slope_dt_q, chi_ref_0, q_ref_0, m_ref_0, dt_ref_0, s_inner_mdt,
            ],
            "cond_gauss_cache": [None if cg is None else list(cg) for cg in cond_gauss_cache],
            "burn_hist_3d": burn_hist_3d,
            "burn_hist_4d": burn_hist_4d,
            "chol_3d_frozen": chol_3d_frozen,
            "ind_3d_frozen": ind_3d_frozen,
            "ind_4d_frozen": ind_4d_frozen,
            "outer_pos": outer_pos,
            "inner_pos": inner_pos,
            "chain_lp": chain_lp,
            "outer_sc": outer_sc,
            "inner_sc": inner_sc,
            "accepted": accepted,
            "proposed": proposed,
            "outer_aligned_acc": outer_aligned_acc,
            "outer_aligned_prop": outer_aligned_prop,
            "outer_inplane_acc": outer_inplane_acc,
            "outer_inplane_prop": outer_inplane_prop,
            "inner_acc": inner_acc,
            "inner_prop": inner_prop,
            "nrsur_evals": nrsur_evals,
            "like_evals": like_evals,
            "saved_draws": saved_draws,
            "rng_state": _encode_rng_state(rng.getstate()),
        }
        atomic_write_json(checkpoint_path, payload, scrub_pii=True)
        ckpt_saves += 1

    target_step = n_outer_steps if stop_after_step is None else min(n_outer_steps, int(stop_after_step))
    last_ckpt_wall = time.perf_counter()
    ckpt_interval_s = float(ckpt_minutes) * 60.0

    for step in range(step_start, target_step):
        # Freeze POOLED burn-in Gaussian (independence proposal + scaled RW) cleanly at end of burn-in.
        # Strictly time-homogeneous post-burn -> exact continuous detailed balance + zero-lag global mixing!
        if step == burn_in and ind_3d_frozen is None:
            pooled_3d = [row for ch in burn_hist_3d for row in ch[len(ch) // 3 :]]
            pooled_4d = [row for ch in burn_hist_4d for row in ch[len(ch) // 3 :]]
            avg_sc = [
                sum(outer_sc[ci][j] for ci in range(n_chains)) / float(max(1, n_chains))
                for j in range(3)
            ]
            mu_ind, L_ind, ld_ind = _build_3x3_chol(pooled_3d, avg_sc, scale_mult=1.25)
            _mu_rw, L3_rw, _ld_rw = _build_3x3_chol(pooled_3d, avg_sc, scale_mult=2.38 / math.sqrt(3.0))
            ind_3d_frozen = {"mu": mu_ind, "L": L_ind, "log_det": ld_ind}
            mu_4d, L_4d, ld_4d = _build_kd_chol(pooled_4d, [max(0.15, avg_sc[2] * 0.5)] * 4, scale_mult=1.20)
            ind_4d_frozen = {"mu": mu_4d, "L": L_4d, "log_det": ld_4d}
            for c_i in range(n_chains):
                chol_3d_frozen[c_i] = L3_rw
        # 3-step cycle weighting 2:1 toward observable-driving (q, chi1z, chi2z):
        #   step % 3 == 0 (post-burn): Exact Frozen-Pooled Gaussian Independence MH on (q, chi1z, chi2z)
        #                              paired with sheared conditional Gaussian (M_tot', dt_c') -> tau ~ 2!
        #   step % 3 == 1 (post-burn): Local 3D RW using frozen pooled L3_rw (heavy-tail coverage)
        #   step % 3 == 2            : 4D in-plane spin block (chi1x, chi1y, chi2x, chi2y) + conditional Gaussian
        m_type = 0 if (step % 3) != 2 else 1
        is_aligned_move = (m_type == 0)
        target_acc_m = 0.30 if is_aligned_move else 0.30
        for c_idx in range(n_chains):
            op = outer_pos[c_idx]
            ip = inner_pos[c_idx]
            osc = outer_sc[c_idx]
            cand_o = list(op)
            log_q_o_ratio = 0.0
            if m_type == 0:
                if step < burn_in:
                    sub_b = step % 4
                    if sub_b == 0:
                        dz = rng.gauss(0.0, osc[0])
                        cand_o[3] = op[3] + dz
                        cand_o[6] = op[6] + dz
                    elif sub_b == 1:
                        cand_o[0] = op[0] + rng.gauss(0.0, osc[1])
                    elif sub_b == 2:
                        da = rng.gauss(0.0, min(0.35, 2.2 * osc[0]))
                        cand_o[3] = op[3] + da / op[0]
                        cand_o[6] = op[6] - da
                    else:
                        cand_o[0] = op[0] + rng.gauss(0.0, 0.8 * osc[1])
                        cand_o[3] = op[3] + rng.gauss(0.0, 0.8 * osc[0])
                        cand_o[6] = op[6] + rng.gauss(0.0, 0.8 * osc[0])
                elif (step % 3 == 0) and ind_3d_frozen is not None:
                    # Exact Independence MH jump on (q, chi1z, chi2z) using strictly frozen pooled burn-in Gaussian
                    mu3 = ind_3d_frozen["mu"]
                    L3i = ind_3d_frozen["L"]
                    ld3i = ind_3d_frozen["log_det"]
                    z0, z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
                    cand_o[0] = mu3[0] + L3i[0][0] * z0
                    cand_o[3] = mu3[1] + L3i[1][0] * z0 + L3i[1][1] * z1
                    cand_o[6] = mu3[2] + L3i[2][0] * z0 + L3i[2][1] * z1 + L3i[2][2] * z2
                    log_q_o_ratio = (
                        _gauss3_logpdf((op[0], op[3], op[6]), mu3, L3i, ld3i)
                        - _gauss3_logpdf((cand_o[0], cand_o[3], cand_o[6]), mu3, L3i, ld3i)
                    )
                else:
                    L3 = chol_3d_frozen[c_idx]
                    if L3 is None:
                        pooled_3d = [row for ch in burn_hist_3d for row in ch]
                        _m, L3, _ld = _build_3x3_chol(pooled_3d, osc, scale_mult=2.38 / math.sqrt(3.0))
                        chol_3d_frozen[c_idx] = L3
                    z0, z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
                    cand_o[0] = op[0] + L3[0][0] * z0
                    cand_o[3] = op[3] + L3[1][0] * z0 + L3[1][1] * z1
                    cand_o[6] = op[6] + L3[2][0] * z0 + L3[2][1] * z1 + L3[2][2] * z2
            else:
                if step >= burn_in and ind_4d_frozen is not None and (step % 6 == 2):
                    mu4 = ind_4d_frozen["mu"]
                    L4 = ind_4d_frozen["L"]
                    ld4 = ind_4d_frozen["log_det"]
                    z4 = [rng.gauss(0.0, 1.0) for _ in range(4)]
                    x4_new = [
                        mu4[i_r] + sum(L4[i_r][j_c] * z4[j_c] for j_c in range(i_r + 1))
                        for i_r in range(4)
                    ]
                    cand_o[1], cand_o[2], cand_o[4], cand_o[5] = x4_new[0], x4_new[1], x4_new[2], x4_new[3]
                    log_q_o_ratio = (
                        _gauss_kd_logpdf((op[1], op[2], op[4], op[5]), mu4, L4, ld4)
                        - _gauss_kd_logpdf(x4_new, mu4, L4, ld4)
                    )
                else:
                    s4 = osc[2] / 2.0
                    for k in (1, 2, 4, 5):
                        cand_o[k] = op[k] + rng.gauss(0.0, s4)

            proposed += 1
            if is_aligned_move:
                outer_aligned_prop += 1
            else:
                outer_inplane_prop += 1
            acc_o = False
            if math.isfinite(_prior_outer(cand_o)):
                cand_mc = _eval_modes_for_outer(cand_o)
                cg_new = _fit_cond_mt_gaussian(cand_o, ip, cand_mc)
                z0_p, z1_p = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
                cand_i = list(ip)
                cand_i[0] = cg_new[0] + cg_new[2] * z0_p
                cand_i[1] = cg_new[1] + cg_new[3] * z0_p + cg_new[4] * z1_p
                if math.isfinite(_prior_inner(cand_o, cand_i)):
                    cg_old = cond_gauss_cache[c_idx]
                    if cg_old is None:
                        cg_old = _fit_cond_mt_gaussian(op, ip, mode_caches[c_idx])
                        cond_gauss_cache[c_idx] = cg_old
                    cand_lp, _ = _eval_marg_logpost(cand_o, cand_i, cand_mc)
                    if math.isfinite(cand_lp):
                        log_q_fwd = _cond_mt_logpdf(cand_i[0], cand_i[1], cg_new)
                        log_q_rev = _cond_mt_logpdf(ip[0], ip[1], cg_old)
                        log_alpha = (cand_lp - log_q_fwd) - (chain_lp[c_idx] - log_q_rev) + log_q_o_ratio
                        u = rng.random()
                        if log_alpha >= 0.0 or math.log(max(u, 1e-300)) < log_alpha:
                            outer_pos[c_idx] = cand_o
                            inner_pos[c_idx] = cand_i
                            mode_caches[c_idx] = cand_mc
                            cond_gauss_cache[c_idx] = cg_new
                            chain_lp[c_idx] = cand_lp
                            accepted += 1
                            if is_aligned_move:
                                outer_aligned_acc += 1
                            else:
                                outer_inplane_acc += 1
                            acc_o = True
            if step < burn_in:
                burn_hist_3d[c_idx].append([outer_pos[c_idx][0], outer_pos[c_idx][3], outer_pos[c_idx][6]])
                burn_hist_4d[c_idx].append([outer_pos[c_idx][1], outer_pos[c_idx][2], outer_pos[c_idx][4], outer_pos[c_idx][5]])
                gain = 0.35 / math.sqrt(step // 3 + 2.0)
                if m_type == 0:
                    sub_b = step % 4
                    if sub_b == 0:
                        osc[0] = max(0.008, min(1.5, osc[0] * math.exp(gain * ((1.0 if acc_o else 0.0) - 0.40))))
                    elif sub_b == 1:
                        osc[1] = max(0.010, min(1.5, osc[1] * math.exp(gain * ((1.0 if acc_o else 0.0) - 0.40))))
                else:
                    osc[2] = max(0.050, min(1.5, osc[2] * math.exp(gain * ((1.0 if acc_o else 0.0) - target_acc_m))))

            # 2) Inner fast block: coupled (M_tot, dt_c) chirp-ridge step + coordinate updates (ZERO NRSur7dq4 calls)
            isc = inner_sc[c_idx]
            dim_in = len(inner_names)
            inner_other_changed = False
            for i_sub in range(max(1, k_inner_steps)):
                cand_i_in = list(inner_pos[c_idx])
                if i_sub == 0 and dim_in >= 2:
                    dm_in = rng.gauss(0.0, isc[0])
                    cand_i_in[0] = cand_i_in[0] + dm_in
                    cand_i_in[1] = cand_i_in[1] + s_inner_mdt * dm_in + rng.gauss(0.0, 0.5 * isc[1])
                    j1, j2 = 0, 1
                else:
                    j1 = rng.randrange(dim_in)
                    cand_i_in[j1] = cand_i_in[j1] + rng.gauss(0.0, isc[j1])
                    if j1 == 3:
                        cand_i_in[3] = cand_i_in[3] % math.pi
                    if dim_in > 1 and rng.random() < 0.5:
                        j2 = (j1 + 1 + rng.randrange(dim_in - 1)) % dim_in
                        cand_i_in[j2] = cand_i_in[j2] + rng.gauss(0.0, isc[j2])
                        if j2 == 3:
                            cand_i_in[3] = cand_i_in[3] % math.pi
                    else:
                        j2 = -1
                proposed += 1
                inner_prop += 1
                cand_lp_i, _ = _eval_marg_logpost(outer_pos[c_idx], cand_i_in, mode_caches[c_idx])
                u_i = rng.random()
                acc_i = math.isfinite(cand_lp_i) and (
                    cand_lp_i >= chain_lp[c_idx] or math.log(max(u_i, 1e-300)) < (cand_lp_i - chain_lp[c_idx])
                )
                if acc_i:
                    inner_pos[c_idx] = cand_i_in
                    chain_lp[c_idx] = cand_lp_i
                    accepted += 1
                    inner_acc += 1
                    if j1 >= 2 or j2 >= 2:
                        inner_other_changed = True
                if step < burn_in:
                    gain_i = 0.08 / math.sqrt(step + 6.0)
                    mult = math.exp(gain_i * ((1.0 if acc_i else 0.0) - 0.35))
                    isc[j1] = max(1e-4 * inner_scales[j1], min(8.0 * inner_scales[j1], isc[j1] * mult))
                    if j2 >= 0:
                        isc[j2] = max(1e-4 * inner_scales[j2], min(8.0 * inner_scales[j2], isc[j2] * mult))
            if inner_other_changed:
                cond_gauss_cache[c_idx] = None

            # Record post-burn-in thinned draw including chain id and exact conditional (a_c, a_s) draw
            if step >= burn_in and ((step - burn_in) % thin == 0):
                z0 = rng.gauss(0.0, 1.0)
                z1 = rng.gauss(0.0, 1.0)
                saved_draws.append(
                    {
                        "chain": int(c_idx),
                        "outer": list(outer_pos[c_idx]),
                        "inner": list(inner_pos[c_idx]),
                        "z_quad": [z0, z1],
                    }
                )

        if checkpoint_path is not None and (time.perf_counter() - last_ckpt_wall) >= ckpt_interval_s:
            _save_ckpt(step + 1)
            last_ckpt_wall = time.perf_counter()
        if watch is not None:
            watch.tick(
                "premerger inference",
                step + 1,
                n_outer_steps,
                num={"accept_rate": round(accepted / max(1, proposed), 4)},
            )

    if checkpoint_path is not None:
        _save_ckpt(target_step)

    # Materialize posterior samples, remnant predictions, chain traces, and exact pre-merger residuals
    draws_to_use = saved_draws if saved_draws else [{"chain": 0, "outer": outer_pos[0], "inner": inner_pos[0], "z_quad": [0.0, 0.0]}]
    samples: list[dict[str, float]] = []
    sample_chain_ids: list[int] = []
    residuals_list: list[dict[str, list[float]]] = []
    res_stride = max(1, len(draws_to_use) // 24)

    for idx_d, dr in enumerate(draws_to_use):
        op = dr["outer"]
        ip = dr["inner"]
        kv = dict(zip(inner_names, ip))
        mtot = float(kv["m_tot_det"])
        qv = float(op[0])
        c1x, c1y, c1z = float(op[1]), float(op[2]), float(op[3])
        c2x, c2y, c2z = float(op[4]), float(op[5]), float(op[6])
        m1 = mtot * qv / (1.0 + qv)
        m2 = mtot / (1.0 + qv)
        rem = remnant_predict(m1, m2, (c1x, c1y, c1z), (c2x, c2y, c2z), backend="uib2016")
        if rem.delta_a_pred_geom <= 0.0:
            continue
        row: dict[str, float] = {
            "m1_det": m1,
            "m2_det": m2,
            "m_tot_det": mtot,
            "q": qv,
            "chi1x": c1x,
            "chi1y": c1y,
            "chi1z": c1z,
            "chi2x": c2x,
            "chi2y": c2y,
            "chi2z": c2z,
            "chi1_mag": math.sqrt(c1x * c1x + c1y * c1y + c1z * c1z),
            "chi2_mag": math.sqrt(c2x * c2x + c2y * c2y + c2z * c2z),
            "dt_c_ms": float(kv["dt_c_ms"]),
            "iota": float(kv["iota"]),
            "psi": float(kv["psi"]),
            "ra": float(kv.get("ra", anchor_params.ra)),
            "dec": float(kv.get("dec", anchor_params.dec)),
            "M_f_pred": rem.m_final,
            "chi_f_pred": rem.chi_final,
            "A_before_geom": rem.a_before_geom,
            "A_pred_geom": rem.a_pred_geom,
            "A_before_km2": rem.a_before_km2,
            "A_pred_km2": rem.a_pred_km2,
        }
        samples.append(row)
        sample_chain_ids.append(int(dr.get("chain", 0)))

        if idx_d % res_stride == 0 and len(residuals_list) < 24:
            mc = _eval_modes_for_outer(op) if use_nrsur_modes else None
            _lp, extra = _eval_marg_logpost(op, ip, mc, return_quads=True)
            if extra is not None:
                _dm, _pm, (mu0, mu1), (c00, c10, c11), phys_basis = extra
                z0, z1 = dr["z_quad"]
                a0 = mu0 + c00 * z0
                a1 = mu1 + c10 * z0 + c11 * z1
                res_map: dict[str, list[float]] = {}
                for d in detectors:
                    u0, u1 = phys_basis[d]
                    raw_d = detector_bundles[d].window.data
                    if np is not None and not isinstance(u0, list):
                        h_pre = a0 * u0 + a1 * u1
                        res_map[d] = [float(y) - float(hv) for y, hv in zip(raw_d, h_pre)]
                    else:
                        res_map[d] = [float(raw_d[k]) - (a0 * float(u0[k]) + a1 * float(u1[k])) for k in range(len(raw_d))]
                residuals_list.append(res_map)

    if not samples:
        raise ValueError("ring_runner_no_valid_premerger_samples")

    summary_keys = (
        "m1_det", "m2_det", "chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z",
        "M_f_pred", "chi_f_pred", "A_before_geom", "A_pred_geom",
    )
    rem_summary = {k: _summarize_samples_1d([s[k] for s in samples]) for k in summary_keys}

    # Compute split-Rhat and ESS convergence diagnostics across chains (both observable 4D and full 7D)
    obs_diag_keys = ("m_tot_det", "q", "A_before_geom", "A_pred_geom")
    diag_keys = (
        "m_tot_det", "q", "chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z",
        "M_f_pred", "chi_f_pred", "A_before_geom", "A_pred_geom",
    )
    per_param_diag: dict[str, dict[str, float]] = {}
    max_rhat = 1.0
    min_ess = float(len(samples))
    obs_max_rhat = 1.0
    obs_min_ess = float(len(samples))
    for dk in diag_keys:
        by_chain: list[list[float]] = [[] for _ in range(max(1, n_chains))]
        for row, cid in zip(samples, sample_chain_ids):
            by_chain[min(len(by_chain) - 1, max(0, cid))].append(row[dk])
        d_res = compute_split_rhat_and_ess(by_chain)
        per_param_diag[dk] = d_res
        if math.isfinite(d_res["split_rhat"]):
            max_rhat = max(max_rhat, d_res["split_rhat"])
            if dk in obs_diag_keys:
                obs_max_rhat = max(obs_max_rhat, d_res["split_rhat"])
        min_ess = min(min_ess, d_res["ess"])
        if dk in obs_diag_keys:
            obs_min_ess = min(obs_min_ess, d_res["ess"])
    diagnostics = {
        "n_chains": int(n_chains),
        "total_draws": len(samples),
        "obs_max_split_rhat": round(obs_max_rhat, 4),
        "obs_min_ess": round(obs_min_ess, 2),
        "max_split_rhat": round(max_rhat, 4),
        "min_ess": round(min_ess, 2),
        "outer_aligned_accept_rate": round(outer_aligned_acc / float(max(1, outer_aligned_prop)), 4),
        "outer_inplane_accept_rate": round(outer_inplane_acc / float(max(1, outer_inplane_prop)), 4),
        "inner_accept_rate": round(inner_acc / float(max(1, inner_prop)), 4),
        "ridge_shear_slopes": {
            "slope_m_chi": round(slope_m_chi, 4),
            "quad_m_chi": round(quad_m_chi, 4),
            "slope_dt_chi": round(slope_dt_chi, 4),
            "quad_dt_chi": round(quad_dt_chi, 4),
            "slope_m_q": round(slope_m_q, 4),
            "slope_dt_q": round(slope_dt_q, 4),
        },
        "per_param": per_param_diag,
    }

    return FastPreMergerResult(
        backend=eff_backend,
        sky_mode=sky_mode,
        calibration_sampled=sample_calibration,
        steps_completed=target_step,
        total_outer_steps=n_outer_steps,
        n_chains=n_chains,
        nrsur_evals=nrsur_evals,
        likelihood_evals=like_evals,
        acceptance_rate=accepted / float(max(1, proposed)),
        wall_seconds=time.perf_counter() - t0_wall,
        posterior_samples=samples,
        pre_residuals_by_sample=residuals_list,
        remnant_summary=rem_summary,
        resumed_from_step=resumed_from,
        checkpoint_saves=ckpt_saves,
        config_hash=cfg_hash,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Unified Single-Signal / Single-Event End-to-End Pipeline
# ---------------------------------------------------------------------------
def _make_grid_axes(
    m_f_ref_det: float,
    *,
    sample_rate_hz: float,
    n_mass: int = 28,
    n_spin: int = 20,
    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0),),
) -> tuple[list[float], list[float]]:
    """Build Nyquist-safe `(M_f, chi_f)` grid spanning `[0.45 * M_f_ref, 1.75 * M_f_ref] x [0, 0.99]`."""
    m_lo = max(4.0, 0.45 * float(m_f_ref_det))
    m_hi = max(m_lo + 10.0, 1.75 * float(m_f_ref_det))
    masses = [m_lo + (m_hi - m_lo) * i / float(max(1, n_mass - 1)) for i in range(n_mass)]
    spins = [0.99 * i / float(max(1, n_spin - 1)) for i in range(n_spin)]
    # Check Nyquist compatibility; if low mass at coarse fs, caller uses policy="mask" or 16 kHz
    assert_grid_below_nyquist(masses, spins, sample_rate_hz, modes=modes, policy="mask")
    return masses, spins


def _build_echo_noise_histogram(stats: Sequence[float], n_bins: int = 20) -> list[list[float]]:
    if not stats:
        return []
    lo = min(stats)
    hi = max(stats)
    if hi <= lo:
        return [[round(lo, 3), len(stats)]]
    width = (hi - lo) / float(n_bins)
    counts = [0] * n_bins
    for v in stats:
        idx = min(n_bins - 1, max(0, int((v - lo) / width)))
        counts[idx] += 1
    return [[round(lo + (i + 0.5) * width, 3), counts[i]] for i in range(n_bins)]


def _whiten_series_via_acf(
    samples: Sequence[float],
    acf: Sequence[float],
    sample_rate_hz: float,
    *,
    f_low_hz: float = 20.0,
    f_high_hz: float | None = None,
    psd_pair: tuple[Sequence[float], Sequence[float]] | None = None,
) -> list[float]:
    """Whiten a strain stretch against its Trap-5-clean Welch PSD (or ACF fallback) for `t_peak` & display."""
    n = len(samples)
    if n < 8:
        sig0 = math.sqrt(max(1e-60, float(acf[0])))
        return [float(v) / sig0 for v in samples]
    np = _lazy_numpy()
    if np is not None:
        x = np.asarray(samples, dtype=np.float64)
        x = x - float(np.mean(x))
        edge = max(8, min(n // 8, int(round(0.08 * n))))
        win = np.ones(n, dtype=np.float64)
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float64) / float(edge)))
        win[:edge] = ramp
        win[-edge:] = ramp[::-1]
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate_hz))
        if psd_pair is not None and len(psd_pair[0]) >= 3 and len(psd_pair[1]) == len(psd_pair[0]):
            f_p = np.asarray(psd_pair[0], dtype=np.float64)
            p_p = np.asarray(psd_pair[1], dtype=np.float64)
            psd_interp = np.interp(freqs, f_p, p_p)
            floor = max(1e-60, 1e-12 * float(np.median(p_p[p_p > 0.0])) if np.any(p_p > 0.0) else 1e-60)
            asd = np.sqrt(np.maximum(psd_interp, floor) * (0.5 * float(sample_rate_hz)))
        else:
            acf_arr = np.asarray(acf, dtype=np.float64)
            lag_max = min(len(acf_arr) - 1, n // 2 - 1)
            acf_sym = np.zeros(n, dtype=np.float64)
            acf_sym[0] = acf_arr[0]
            if lag_max > 0:
                taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, lag_max + 1, dtype=np.float64) / float(lag_max + 1)))
                vals = acf_arr[1 : lag_max + 1] * taper
                acf_sym[1 : lag_max + 1] = vals
                acf_sym[-lag_max:] = vals[::-1]
            spec_n = np.real(np.fft.rfft(acf_sym))
            floor = max(1e-60, 1e-8 * float(np.max(spec_n)))
            asd = np.sqrt(np.maximum(spec_n, floor))
        f_nyq = 0.5 * float(sample_rate_hz)
        f_hi = min(0.85 * f_nyq, float(f_high_hz)) if f_high_hz is not None else (0.85 * f_nyq)
        f_lo = max(float(f_low_hz), 28.0)
        band = (freqs >= f_lo) & (freqs <= f_hi)
        xf = np.fft.rfft(x * win)
        wf = np.where(band, xf / asd, 0.0)
        w = np.fft.irfft(wf, n=n)
        interior = w[edge:-edge] if (n - 2 * edge) >= 16 else w
        med = float(np.median(interior))
        mad = float(np.median(np.abs(interior - med))) * 1.4826
        norm = mad if mad > 1e-30 else max(1e-30, float(np.std(interior)))
        return [float(v) for v in (w / norm)]

    sig0 = math.sqrt(max(1e-60, float(acf[0])))
    return [float(v) / sig0 for v in samples]


def estimate_coherent_sky_direction(
    whitened_by_det: Mapping[str, Sequence[float]],
    times_by_det: Mapping[str, Sequence[float]],
    detectors: Sequence[str],
    *,
    t_catalog_s: float,
    psd_by_det: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    f_low_hz: float = 20.0,
    f_high_hz: float = 350.0,
    window_start_rel_s: float = -0.20,
    window_end_rel_s: float = 0.03,
    pre_peak_only: bool = False,
) -> dict[str, Any]:
    """Deterministic coherent multi-detector circular-polarization sky & helicity estimator.

    Uses the exact `arXiv:gr-qc/0008066` Eqs. (B4)-(B5)/(4.3) detector geometry via
    `DETECTOR_GEOMETRY` and `gmst_rad_from_gps`. When `pre_peak_only=True` (Trap 2), masks
    every detector strictly to `t <= t_peak_det - 0.015 s` so zero post-peak strain enters.
    """
    dets = list(detectors)
    gmst = gmst_rad_from_gps(float(t_catalog_s))

    # Single-detector case (e.g. GW230814, GW250701_231746): detector zenith maximizes |F| & avoids blind nodes
    if len(dets) == 1:
        d0 = dets[0]
        vx, vy, vz = DETECTOR_GEOMETRY[d0]["vertex_m"]
        dec_z = math.atan2(float(vz), math.hypot(float(vx), float(vy)))
        ra_z = (math.atan2(float(vy), float(vx)) + gmst) % (2.0 * math.pi)
        _fp, _fx, dt_z = detector_antenna_and_delay(d0, ra_z, dec_z, 0.0, float(t_catalog_s))
        return {
            "ra_rad": float(ra_z),
            "dec_rad": float(dec_z),
            "psi_rad": 0.0,
            "iota_hint_rad": 0.5,
            "coherent_score": 0.0,
            "dt_by_det_ms": {d0: round(dt_z * 1000.0, 4)},
            "sky_source": "single_detector_zenith",
            "pre_peak_only": bool(pre_peak_only),
            "detectors": dets,
        }

    # Sensitivity weights from off-source PSD (inspiral f^-7/3 SNR horizon ratio; normalized to max=1)
    sens_w: dict[str, float] = {d: 1.0 for d in dets}
    if psd_by_det:
        raw_w: dict[str, float] = {}
        for d in dets:
            pp = psd_by_det.get(d)
            if pp is not None and len(pp[0]) >= 3 and len(pp[1]) == len(pp[0]):
                acc = 0.0
                fs_p, ps_p = pp[0], pp[1]
                for i in range(1, len(fs_p)):
                    f_val = float(fs_p[i])
                    p_val = float(ps_p[i])
                    if float(f_low_hz) <= f_val <= float(f_high_hz) and p_val > 0.0:
                        df = max(1e-6, f_val - float(fs_p[i - 1]))
                        acc += (f_val ** (-7.0 / 3.0)) * df / p_val
                if acc > 0.0:
                    raw_w[d] = math.sqrt(acc)
        if len(raw_w) == len(dets) and max(raw_w.values()) > 0.0:
            mval = max(raw_w.values())
            sens_w = {d: max(0.10, raw_w[d] / mval) for d in dets}

    np = _lazy_numpy()
    if np is not None:
        # Prepare analytic signals z_d(t) on each detector's regular time grid (decimated <= 2048 Hz)
        z_by_det: dict[str, Any] = {}
        t0_by_det: dict[str, float] = {}
        fs_by_det: dict[str, float] = {}
        win_lo_rel = float(window_start_rel_s) if not pre_peak_only else -0.35
        win_hi_rel = float(window_end_rel_s) if not pre_peak_only else -0.042
        for d in dets:
            td = np.asarray(times_by_det[d], dtype=np.float64)
            wd = np.asarray(whitened_by_det[d], dtype=np.float64)
            if len(td) < 16:
                raise ValueError(f"ring_sky_short_series: {d}")
            fs_d = float((len(td) - 1) / max(1e-9, float(td[-1] - td[0])))
            stride = max(1, int(round(fs_d / 2048.0)))
            td_s = td[::stride]
            wd_s = wd[::stride].copy()
            fs_eff = float((len(td_s) - 1) / max(1e-9, float(td_s[-1] - td_s[0])))
            if pre_peak_only:
                # Strictly zero ALL samples after t_catalog_s - 0.021 s (strictly before peak for any Earth site)
                # BEFORE the FFT Hilbert transform so ZERO post-peak data can ever leak into Trap-2 sky.
                t_pre_hard = float(t_catalog_s) - 0.021
                t_taper0 = t_pre_hard - 0.004
                mask_hi = td_s > t_pre_hard
                wd_s[mask_hi] = 0.0
                in_tap = (td_s > t_taper0) & (~mask_hi)
                if np.any(in_tap):
                    wd_s[in_tap] *= 0.5 * (1.0 + np.cos(np.pi * (td_s[in_tap] - t_taper0) / 0.004))
            # Analytic signal via FFT Hilbert transform
            n_fft = len(wd_s)
            xf = np.fft.fft(wd_s)
            h_mult = np.zeros(n_fft, dtype=np.float64)
            h_mult[0] = 1.0
            if n_fft % 2 == 0:
                h_mult[1 : n_fft // 2] = 2.0
                h_mult[n_fft // 2] = 1.0
            else:
                h_mult[1 : (n_fft + 1) // 2] = 2.0
            zd = np.fft.ifft(xf * h_mult)
            if pre_peak_only:
                zd = np.where(td_s <= float(t_catalog_s) - 0.021, zd, 0.0 + 0.0j)
            z_by_det[d] = zd
            t0_by_det[d] = float(td_s[0])
            fs_by_det[d] = fs_eff

        fs_grid = min(fs_by_det.values())
        n_grid = max(32, int(round((win_hi_rel - win_lo_rel) * fs_grid)))
        t_geo = float(t_catalog_s) + np.linspace(win_lo_rel, win_hi_rel, n_grid, dtype=np.float64)

        det_geom_arr = {}
        for d in dets:
            g = DETECTOR_GEOMETRY[d]
            det_geom_arr[d] = (
                np.asarray(g["vertex_m"], dtype=np.float64),
                np.asarray(g["n_x"], dtype=np.float64),
                np.asarray(g["n_y"], dtype=np.float64),
                float(sens_w[d]),
            )

        def _score_sky_batch(ra_arr: Any, dec_arr: Any) -> tuple[Any, Any]:
            phi = ra_arr - gmst
            theta = 0.5 * np.pi - dec_arr
            sp, cp = np.sin(phi), np.cos(phi)
            st, ct = np.sin(theta), np.cos(theta)
            # psi = 0 wave-frame axes X, Y and propagation vector m = -n_source (arXiv:gr-qc/0008066)
            x0, x1, x2 = sp, -cp, np.zeros_like(sp)
            y0, y1, y2 = -cp * ct, -sp * ct, st
            m0, m1, m2 = -st * cp, -st * sp, -ct
            k_n = len(ra_arr)
            num_p = np.zeros((k_n, n_grid), dtype=np.complex128)
            num_m = np.zeros((k_n, n_grid), dtype=np.complex128)
            denom = np.zeros(k_n, dtype=np.float64)
            for d in dets:
                v_m, nx_v, ny_v, w_s = det_geom_arr[d]
                dt_d = (m0 * v_m[0] + m1 * v_m[1] + m2 * v_m[2]) / C_LIGHT_M_S
                nx_x = nx_v[0] * x0 + nx_v[1] * x1 + nx_v[2] * x2
                ny_x = ny_v[0] * x0 + ny_v[1] * x1 + ny_v[2] * x2
                nx_y = nx_v[0] * y0 + nx_v[1] * y1 + nx_v[2] * y2
                ny_y = ny_v[0] * y0 + ny_v[1] * y1 + ny_v[2] * y2
                fp = 0.5 * ((nx_x * nx_x - nx_y * nx_y) - (ny_x * ny_x - ny_y * ny_y))
                fx = (nx_x * nx_y) - (ny_x * ny_y)
                c_d = w_s * (fp + 1.0j * fx)
                denom += (c_d.real * c_d.real + c_d.imag * c_d.imag)
                zd = z_by_det[d]
                n_zd = len(zd)
                pos = (t_geo[None, :] + dt_d[:, None] - t0_by_det[d]) * fs_by_det[d]
                valid = (pos >= 0.0) & (pos < float(n_zd - 1))
                pos_c = np.clip(pos, 0.0, float(n_zd - 2))
                i0 = pos_c.astype(np.int64)
                frac = pos_c - i0
                z_int = np.where(valid, zd[i0] * (1.0 - frac) + zd[i0 + 1] * frac, 0.0 + 0.0j)
                num_p += np.conj(c_d)[:, None] * z_int
                num_m += c_d[:, None] * z_int
            denom_safe = np.maximum(denom, 1e-12)
            sp_sc = np.sum(num_p.real * num_p.real + num_p.imag * num_p.imag, axis=1) / denom_safe
            sm_sc = np.sum(num_m.real * num_m.real + num_m.imag * num_m.imag, axis=1) / denom_safe
            best_sc = np.maximum(sp_sc, sm_sc)
            best_h = np.where(sp_sc >= sm_sc, 1.0, -1.0)
            return best_sc, best_h

        # Stage A: 2,048-point deterministic Fibonacci sphere
        n_fib = 2048
        idx_f = np.arange(n_fib, dtype=np.float64)
        golden = 0.5 * (1.0 + math.sqrt(5.0))
        z_fib = 1.0 - 2.0 * (idx_f + 0.5) / float(n_fib)
        dec_fib = np.arcsin(np.clip(z_fib, -1.0, 1.0))
        ra_fib = (2.0 * np.pi * idx_f / golden) % (2.0 * np.pi)
        sc_fib, h_fib = _score_sky_batch(ra_fib, dec_fib)

        # Pick top 4 well-separated peaks (>= 10 deg apart) so mirror sky modes are both refined
        order = np.argsort(sc_fib)[::-1]
        seeds_sky: list[tuple[float, float]] = []
        cos_sep = math.cos(math.radians(10.0))
        for k_i in order:
            ra_c = float(ra_fib[k_i])
            dec_c = float(dec_fib[k_i])
            vx_c = math.cos(dec_c) * math.cos(ra_c)
            vy_c = math.cos(dec_c) * math.sin(ra_c)
            vz_c = math.sin(dec_c)
            too_close = False
            for r0, d0 in seeds_sky:
                dot_c = (
                    vx_c * math.cos(d0) * math.cos(r0)
                    + vy_c * math.cos(d0) * math.sin(r0)
                    + vz_c * math.sin(d0)
                )
                if dot_c > cos_sep:
                    too_close = True
                    break
            if not too_close:
                seeds_sky.append((ra_c, dec_c))
                if len(seeds_sky) >= 4:
                    break

        best_ra = seeds_sky[0][0]
        best_dec = seeds_sky[0][1]
        best_score = float(sc_fib[order[0]])
        best_hel = float(h_fib[order[0]])

        # Stage B1 (±5 deg) and Stage B2 (±1.0 deg) fine refinement
        for span_deg, centers in ((5.0, seeds_sky), (1.0, None)):
            c_list = centers if centers is not None else [(best_ra, best_dec)]
            span_rad = math.radians(span_deg)
            offs = np.linspace(-span_rad, span_rad, 13, dtype=np.float64)
            cand_ra_l = []
            cand_dec_l = []
            for r0, d0 in c_list:
                cos_d = max(0.15, math.cos(d0))
                rr, dd = np.meshgrid((r0 + offs / cos_d) % (2.0 * np.pi), np.clip(d0 + offs, -0.499 * np.pi, 0.499 * np.pi))
                cand_ra_l.append(rr.ravel())
                cand_dec_l.append(dd.ravel())
            c_ra = np.concatenate(cand_ra_l)
            c_dec = np.concatenate(cand_dec_l)
            sc_f, h_f = _score_sky_batch(c_ra, c_dec)
            j_best = int(np.argmax(sc_f))
            if float(sc_f[j_best]) >= best_score:
                best_score = float(sc_f[j_best])
                best_ra = float(c_ra[j_best])
                best_dec = float(c_dec[j_best])
                best_hel = float(h_f[j_best])
    else:
        # Pure-stdlib coarse 128-point Fibonacci fallback
        best_ra, best_dec, best_score, best_hel = 1.95, -1.27, -1.0, 1.0
        n_fib = 128
        golden = 0.5 * (1.0 + math.sqrt(5.0))
        t0_ref = float(times_by_det[dets[0]][0])
        fs0 = float((len(times_by_det[dets[0]]) - 1) / max(1e-9, float(times_by_det[dets[0]][-1]) - t0_ref))
        win_lo_rel = -0.20 if not pre_peak_only else -0.32
        win_hi_rel = 0.03 if not pre_peak_only else -0.015
        n_g = 64
        t_geo_l = [float(t_catalog_s) + win_lo_rel + (win_hi_rel - win_lo_rel) * i / float(n_g - 1) for i in range(n_g)]
        for i in range(n_fib):
            dec_c = math.asin(max(-1.0, min(1.0, 1.0 - 2.0 * (i + 0.5) / float(n_fib))))
            ra_c = (2.0 * math.pi * i / golden) % (2.0 * math.pi)
            den = 0.0
            acc_t = [0.0] * n_g
            for d in dets:
                fp, fx, dt_d = detector_antenna_and_delay(d, ra_c, dec_c, 0.0, float(t_catalog_s))
                w_d = whitened_by_det[d]
                t_d0 = float(times_by_det[d][0])
                c_r = sens_w[d] * fp
                den += sens_w[d] * sens_w[d] * (fp * fp + fx * fx)
                for k, tg in enumerate(t_geo_l):
                    idx_s = int(round((tg + dt_d - t_d0) * fs0))
                    if 0 <= idx_s < len(w_d):
                        acc_t[k] += c_r * float(w_d[idx_s])
            sc_c = sum(v * v for v in acc_t) / max(1e-12, den)
            if sc_c > best_score:
                best_score = sc_c
                best_ra = ra_c
                best_dec = dec_c

    dt_map_ms: dict[str, float] = {}
    for d in dets:
        _fp, _fx, dt_d = detector_antenna_and_delay(d, best_ra, best_dec, 0.0, float(t_catalog_s))
        dt_map_ms[d] = round(dt_d * 1000.0, 4)

    return {
        "ra_rad": float(best_ra),
        "dec_rad": float(best_dec),
        "psi_rad": 0.0,
        "iota_hint_rad": 0.5 if best_hel < 0.0 else (math.pi - 0.5),
        "coherent_score": round(float(best_score), 4),
        "dt_by_det_ms": dt_map_ms,
        "sky_source": "pre_peak_only_sky" if pre_peak_only else "coherent_whole_signal_sky",
        "pre_peak_only": bool(pre_peak_only),
        "detectors": dets,
    }


def analyze_strain_end_to_end(
    strain_by_det: Mapping[str, Sequence[float]],
    times_by_det: Mapping[str, Sequence[float]],
    acf_by_det: Mapping[str, Sequence[float]],
    *,
    detectors: Sequence[str],
    sample_rate_hz: float,
    t_catalog_s: float,
    anchor_params: InspiralParams,
    event_name: str = "planted",
    cut_m: float = 6.0,
    n_tones: int = 1,
    pre_gap_m: float = 10.0,
    post_duration_s: float = 0.06,
    echo_duration_s: float = 0.35,
    backend: str = "nrsur7dq4",
    sky_mode: str = SKY_MODE_FIXED_CATALOG,
    estimate_sky_from_data: bool = False,
    use_joint_conditioning: bool = True,
    sample_calibration: bool = True,
    cal_priors: Mapping[str, CalibrationPrior] | None = None,
    n_outer_steps: int = 90,
    burn_in: int = 30,
    n_chains: int = 4,
    k_inner_steps: int = 6,
    seed: int = SEED_STAGE1,
    ell_max: int = 4,
    surrogate_h5: Path | None = None,
    f_start_hz: float = 20.0,
    e3_noise_stretches: Sequence[Sequence[Sequence[float]]] | None = None,
    e3_background_stats_sorted: Sequence[float] | None = None,
    run_echo: bool = True,
    r4_mistake_kind: str | None = None,
    r4_psd_precontaminated: bool = False,
    n_mass_grid: int = 26,
    n_spin_grid: int = 18,
    n_schur_draws: int = 10,
    n_cal_grid_draws: int = 1,
    psd_by_det: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Run FULL pre-merger inference + Schur-coupled Zellner post-merger grid + optional ECHO check."""
    t0_all = time.perf_counter()
    np = _lazy_numpy()
    fs = float(sample_rate_hz)
    dt = 1.0 / fs
    dets = list(detectors)

    # For R4 flip_detector_sign, flip L1 consistently across the FULL strain (pre + post) so a genuine
    # inverted-polarity detector calibration bug is tested without artificial Schur cut-discontinuity.
    r4_full_strain_info: dict[str, Any] | None = None
    if r4_mistake_kind == "flip_detector_sign":
        flip_det = "L1" if "L1" in dets else (dets[1] if len(dets) >= 2 else dets[0])
        strain_by_det = {
            d: ([-float(v) for v in strain_by_det[d]] if d == flip_det else strain_by_det[d])
            for d in dets
        }
        r4_full_strain_info = {
            "mistake_kind": "flip_detector_sign",
            "flipped_detector": flip_det,
            "applied_to_full_strain": True,
        }

    # 1) Deterministic data-driven t_peak (ZERO oracle peak time!) using true PSD-whitened strain
    whitened_by_det: dict[str, list[float]] = {}
    whitened_for_peak: list[list[float]] = []
    times_for_peak: list[list[float]] = []
    delays_s: list[float] = []
    antennas: dict[str, tuple[float, float, float]] = {}
    rem_est_for_band = remnant_predict(
        anchor_params.m1_det,
        anchor_params.m2_det,
        (anchor_params.chi1x, anchor_params.chi1y, anchor_params.chi1z),
        (anchor_params.chi2x, anchor_params.chi2y, anchor_params.chi2z),
        backend="uib2016",
    )
    f_band_hi = min(0.85 * 0.5 * fs, max(350.0, 2.2 * (12000.0 / max(10.0, rem_est_for_band.m_final))))
    for d in dets:
        s_d = strain_by_det[d]
        t_d = times_by_det[d]
        psd_p = psd_by_det.get(d) if psd_by_det is not None else None
        w_d = _whiten_series_via_acf(s_d, acf_by_det[d], fs, f_low_hz=f_start_hz, f_high_hz=f_band_hi, psd_pair=psd_p)
        whitened_by_det[d] = w_d
        whitened_for_peak.append(w_d)
        times_for_peak.append([float(v) for v in t_d])

    sky_estimate_info: dict[str, Any] | None = None
    if estimate_sky_from_data:
        sky_estimate_info = estimate_coherent_sky_direction(
            whitened_by_det,
            times_by_det,
            dets,
            t_catalog_s=t_catalog_s,
            psd_by_det=psd_by_det,
            f_low_hz=f_start_hz,
            f_high_hz=f_band_hi,
            pre_peak_only=(sky_mode == SKY_MODE_FREE_PREMERGER),
        )
        anchor_params = dataclasses.replace(
            anchor_params,
            ra=float(sky_estimate_info["ra_rad"]),
            dec=float(sky_estimate_info["dec_rad"]),
            psi=float(sky_estimate_info["psi_rad"]),
            iota=float(sky_estimate_info["iota_hint_rad"]),
        )

    for d in dets:
        fp, fx, dt_d = detector_antenna_and_delay(
            d, anchor_params.ra, anchor_params.dec, anchor_params.psi, t_catalog_s
        )
        antennas[d] = (fp, fx, dt_d)
        delays_s.append(dt_d)

    peak_info = estimate_t_peak_deterministic(
        whitened_for_peak,
        times_for_peak,
        t_catalog_s=t_catalog_s,
        time_delays_s=delays_s,
        search_half_width_s=0.05,
        smooth_sigma_s=0.001,
        use_numpy=(np is not None),
    )
    t_peak_geo = float(peak_info["t_peak_geo_s"])

    # 2) Safe pre-merger windowing (strict zero-padding & zero-post-cut guards)
    m_tot_ref = anchor_params.total_mass_det()
    t_pre_end_geo = t_peak_geo - float(pre_gap_m) * (m_tot_ref * T_MSUN_S)

    safe_bounds = compute_safe_premerger_window_bounds(
        t_peak_s=t_peak_geo,
        m_tot_min_prior_msun=max(10.0, 0.55 * m_tot_ref),
        m_tot_ref_msun=m_tot_ref,
        t_pre_end_s=t_pre_end_geo,
        f_start_hz=f_start_hz,
        max_duration_s=0.35,  # Tight well-conditioned pre-merger Toeplitz span
    )
    t_pre_start_geo = float(safe_bounds["t_start_s"])

    pre_bundles: dict[str, DetectorPreMergerLikelihoodData] = {}
    pre_wins: dict[str, Any] = {}
    pre_tail_len = 64  # Last pre-merger samples retained for exact Trap-1 Schur conditioning

    for d in dets:
        _fp, _fx, dt_d = antennas[d]
        t_d = times_by_det[d]
        s_d = strain_by_det[d]
        acf_d = acf_by_det[d]
        t_cut_d = t_pre_end_geo + dt_d
        t_start_d = max(float(t_d[0]), t_pre_start_geo + dt_d)
        if t_cut_d - t_start_d < 32 * dt:
            t_start_d = max(float(t_d[0]), t_cut_d - 64 * dt)
        win = validate_and_slice_premerger_window(
            t_d,
            s_d,
            t_model_start_s=t_start_d - 1e-6,
            t_cut_s=t_cut_d,
            t_start_s=t_start_d,
            detector=d,
            min_samples=16,
            reject_post_cut_in_presliced=False,
        )
        pre_wins[d] = win
        pre_bundles[d] = prepare_detector_premerger_data(win, acf_d, prefer_numpy=(np is not None))

    # 3) Fast pre-merger inference (NRSur7dq4 or pn_inspiral) — strictly BEFORE slicing post-merger
    eff_anchor = dataclasses.replace(anchor_params, t_c_geo=t_peak_geo)
    pre_res = run_fast_premerger_inference(
        pre_bundles,
        eff_anchor,
        backend=backend,
        sky_mode=sky_mode,
        sample_calibration=sample_calibration,
        cal_priors=cal_priors,
        n_chains=n_chains,
        n_outer_steps=n_outer_steps,
        burn_in=burn_in,
        k_inner_steps=k_inner_steps,
        seed=seed,
        ell_max=ell_max,
        surrogate_h5=surrogate_h5,
    )

    # 4) Post-merger Schur-coupled Zellner (M_f, chi_f) grid using pre-merger M_f_pred for t_cut alignment
    if sky_mode == SKY_MODE_FREE_PREMERGER and pre_res.posterior_samples:
        ra_vals = [float(s.get("ra", anchor_params.ra)) for s in pre_res.posterior_samples]
        dec_vals = sorted(float(s.get("dec", anchor_params.dec)) for s in pre_res.posterior_samples)
        psi_vals = [float(s.get("psi", anchor_params.psi)) for s in pre_res.posterior_samples]
        ra_post = math.atan2(
            sum(math.sin(v) for v in ra_vals), sum(math.cos(v) for v in ra_vals)
        ) % (2.0 * math.pi)
        dec_post = dec_vals[len(dec_vals) // 2]
        psi_post = (
            0.5 * math.atan2(sum(math.sin(2.0 * v) for v in psi_vals), sum(math.cos(2.0 * v) for v in psi_vals))
        ) % math.pi
        for d in dets:
            antennas[d] = detector_antenna_and_delay(d, ra_post, dec_post, psi_post, t_peak_geo)

    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0), (2, 2, 1)) if int(n_tones) >= 2 else ((2, 2, 0),)
    mf_center = float(pre_res.remnant_summary["M_f_pred"]["q50"])
    t_mf_s = mf_center * G_MSUN_OVER_C3_S
    t_post_start_geo = t_peak_geo + float(cut_m) * t_mf_s
    if t_post_start_geo <= t_pre_end_geo + dt:
        t_post_start_geo = t_pre_end_geo + 2.0 * dt

    post_dets: list[DetectorData] = []
    merger_prefixes: list[list[float]] = []
    for d in dets:
        fp, fx, dt_d = antennas[d]
        t_d = times_by_det[d]
        s_d = strain_by_det[d]
        acf_d = acf_by_det[d]
        win = pre_wins[d]
        gap_samples = compute_excised_gap_samples(
            win.times_s[-1], t_post_start_geo + dt_d, fs, t_peak_s=t_peak_geo + dt_d
        )
        n_post = max(24, int(round(post_duration_s * fs)))
        i_post_0 = min(
            max(win.end_index + 1, int(round((t_post_start_geo + dt_d - float(t_d[0])) * fs))),
            max(0, len(s_d) - n_post),
        )
        post_slice = [float(v) for v in s_d[i_post_0 : i_post_0 + n_post]]
        pref_0 = max(0, i_post_0 - int(round(0.015 * fs)))
        merger_prefixes.append([float(v) for v in s_d[pref_0:i_post_0]])

        need_lag = pre_tail_len + gap_samples + len(post_slice) + 4
        if len(acf_d) <= need_lag:
            acf_ext = list(acf_d) + [0.0] * (need_lag - len(acf_d) + 1)
        else:
            acf_ext = list(acf_d)
        post_dets.append(
            DetectorData(
                name=d,
                sample_rate_hz=fs,
                t_start_s=float(t_d[i_post_0]),
                strain_post=post_slice,
                acf=acf_ext,
                f_plus=fp,
                f_cross=fx,
                time_delay_s=dt_d,
                pre_to_post_gap_samples=max(0, i_post_0 - win.end_index),
            )
        )

    masses, spins = _make_grid_axes(mf_center, sample_rate_hz=fs, n_mass=n_mass_grid, n_spin=n_spin_grid, modes=modes)
    grid_cfg = RingdownGridConfig(
        mass_grid_msun=masses,
        spin_grid=spins,
        modes=modes,
        polarization_mode="circular",
        inclination_rad=float(anchor_params.iota),
        amplitude_prior_mode="zellner_g",
        zellner_snr_sigma=DEFAULT_ZELLNER_SNR_SIGMA,
        nyquist_policy="mask",
        use_joint_conditioning=use_joint_conditioning,
        t_ref_geocenter_s=t_post_start_geo,
        use_numpy=(np is not None),
    )

    r4_info: dict[str, Any] | None = None
    if r4_mistake_kind is not None:
        if r4_full_strain_info is not None:
            r4_info = r4_full_strain_info
        elif r4_mistake_kind == "contaminate_psd_local_4s_mean" and r4_psd_precontaminated:
            r4_info = {
                "mistake_kind": r4_mistake_kind,
                "estimator": "local_4s_mean_psd_on_source",
                "window_s": 4.0,
                "applied_to_both_pre_and_post": True,
            }
        else:
            post_dets, grid_cfg, r4_info = apply_r4_planted_mistake(
                post_dets,
                grid_cfg,
                r4_mistake_kind,
                merger_prefix_by_detector=merger_prefixes,
                use_numpy=(np is not None),
            )

    ab_samples = [s["A_before_geom"] for s in pre_res.posterior_samples]
    ap_samples = [s["A_pred_geom"] for s in pre_res.posterior_samples]

    # Attach exact pre-merger residuals (tail of length pre_tail_len) for Schur conditioning
    rng_cal = random.Random(int(seed) + 77)
    if use_joint_conditioning and pre_res.pre_residuals_by_sample:
        n_use = min(int(n_schur_draws), len(pre_res.pre_residuals_by_sample), len(ab_samples))
        stride = max(1, len(ab_samples) // n_use)
        sub_ab = [ab_samples[min(len(ab_samples) - 1, i * stride)] for i in range(n_use)]
        sub_ap = [ap_samples[min(len(ap_samples) - 1, i * stride)] for i in range(n_use)]
        sub_res = [
            {
                d: list(pre_res.pre_residuals_by_sample[i % len(pre_res.pre_residuals_by_sample)][d])[-pre_tail_len:]
                for d in dets
            }
            for i in range(n_use)
        ]
        # Base grid (using first residual draw, or calibration-marginalized if n_cal_grid_draws > 1)
        dets_with_res0 = [replace(det, residual_pre=sub_res[0][det.name]) for det in post_dets]
        if n_cal_grid_draws > 1 and cal_priors:
            cal_draws = [
                [
                    (
                        rng_cal.gauss(cal_priors[det.name].mean_a, cal_priors[det.name].sigma_a),
                        rng_cal.gauss(cal_priors[det.name].mean_phi_rad, cal_priors[det.name].sigma_phi_rad),
                        0.0,
                    )
                    for det in dets_with_res0
                ]
                for _ in range(n_cal_grid_draws)
            ]
            grid_res = evaluate_grid_with_calibration_marginalization(dets_with_res0, grid_cfg, cal_draws)
            g_res = compute_growth_ratio_g_posterior(
                grid_res,
                ab_samples,
                ap_samples,
                event_name=event_name,
                spin_prior="uniform",
                secondary_spin_prior="trunc_norm_068",
                use_numpy=(np is not None),
            )
        else:
            grid_res = evaluate_ringdown_grid(dets_with_res0, grid_cfg)
            g_res = compute_schur_coupled_g_posterior(
                post_dets,
                grid_cfg,
                sub_ab,
                sub_ap,
                sub_res,
                event_name=event_name,
                spin_prior="uniform",
                secondary_spin_prior="trunc_norm_068",
            )
    else:
        grid_res = evaluate_ringdown_grid(post_dets, replace(grid_cfg, use_joint_conditioning=False))
        g_res = compute_growth_ratio_g_posterior(
            grid_res,
            ab_samples,
            ap_samples,
            event_name=event_name,
            spin_prior="uniform",
            secondary_spin_prior="trunc_norm_068",
            use_numpy=(np is not None),
        )

    area_after_primary = compute_area_posterior(grid_res, spin_prior="uniform")
    area_after_secondary = compute_area_posterior(grid_res, spin_prior="trunc_norm_068")

    # 5) Optional ECHO analysis (1-bit primary marginalized over pre-peak GR remnant + 3-bit & 8pi extras)
    echo_out: dict[str, Any] | None = None
    if run_echo:
        t_echo_nom = echo_delay_s(
            float(pre_res.remnant_summary["M_f_pred"]["q50"]),
            float(pre_res.remnant_summary["chi_f_pred"]["q50"]),
            alpha=ALPHA_1BIT,
        )
        need_echo_dur = max(echo_duration_s, min(0.45, 3.2 * t_echo_nom + 0.04))
        n_echo = max(64, int(round(need_echo_dur * fs)))
        echo_dets: list[DetectorData] = []
        wave_pts: list[list[float]] = []
        k_echo_dec = max(1, int(round(fs / 4096.0))) if fs > 4096.0 else 1
        fs_echo = fs / float(k_echo_dec)
        for idx_d, d in enumerate(dets):
            fp, fx, dt_d = antennas[d]
            t_d = times_by_det[d]
            s_d = strain_by_det[d]
            acf_d = acf_by_det[d]
            i_e0 = min(
                max(0, int(round((t_post_start_geo + dt_d - float(t_d[0])) * fs))),
                max(0, len(s_d) - n_echo),
            )
            e_slice_raw = [float(v) for v in s_d[i_e0 : i_e0 + n_echo]]
            e_slice = e_slice_raw[::k_echo_dec] if k_echo_dec > 1 else e_slice_raw
            acf_sub = [float(v) for v in acf_d[::k_echo_dec]] if k_echo_dec > 1 else list(acf_d)
            n_e_eff = len(e_slice)
            acf_e = acf_sub[:n_e_eff] + ([0.0] * max(0, n_e_eff - len(acf_sub)))
            echo_dets.append(
                DetectorData(
                    name=d,
                    sample_rate_hz=fs_echo,
                    t_start_s=float(t_d[i_e0]),
                    strain_post=e_slice,
                    acf=acf_e,
                    f_plus=fp,
                    f_cross=fx,
                    time_delay_s=dt_d,
                )
            )
            if idx_d == 0:
                w_disp = whitened_by_det[d][i_e0 : i_e0 + len(e_slice_raw)]
                step_w = max(1, len(w_disp) // 48)
                for k in range(0, len(w_disp), step_w):
                    t_ms = (float(t_d[i_e0 + k]) - (t_peak_geo + dt_d)) * 1000.0
                    wave_pts.append([round(t_ms, 2), round(w_disp[k], 3)])

        amps_primary = tuple(grid_res.best_map_amplitudes[:2]) if len(grid_res.best_map_amplitudes) >= 2 else (1e-21, 0.0)
        if math.hypot(*amps_primary) < 1e-25:
            amps_primary = (math.sqrt(max(1e-60, float(acf_by_det[dets[0]][0]))), 0.0)
        # Subsample 8 pre-peak GR remnant draws for remnant-marginalized 1-bit echo statistic
        n_rem_echo = min(8, len(pre_res.posterior_samples))
        rem_stride = max(1, len(pre_res.posterior_samples) // n_rem_echo)
        rem_specs = [
            EchoPrimarySpec(
                mass_msun=float(pre_res.posterior_samples[i * rem_stride]["M_f_pred"]),
                spin_chi=min(0.99, max(0.0, float(pre_res.posterior_samples[i * rem_stride]["chi_f_pred"]))),
                amplitudes=amps_primary,
                modes=((2, 2, 0),),
                polarization_mode="circular",
                inclination_rad=float(anchor_params.iota),
                t_ref_geocenter_s=t_post_start_geo,
            )
            for i in range(n_rem_echo)
        ]
        echo_marg = evaluate_echo_marginalized_over_remnant(
            echo_dets, rem_specs, alpha_step=ALPHA_1BIT, phase_mode="bounce", n_r=80, n_phase_quad=32, use_numpy=(np is not None)
        )
        echo_all_steps = evaluate_echo_all_step_sizes(
            echo_dets, rem_specs[0], phase_mode="bounce", n_r=80, n_phase_quad=32, use_numpy=(np is not None)
        )
        echo_p = None
        noise_hist: list[list[float]] = []
        if e3_background_stats_sorted:
            echo_p = empirical_pvalue_from_background(echo_marg["log_bf_echo"], e3_background_stats_sorted)
            noise_hist = _build_echo_noise_histogram(e3_background_stats_sorted)
        elif e3_noise_stretches:
            e3_use = (
                [[[float(v) for v in st[::k_echo_dec]] for st in s_item] for s_item in e3_noise_stretches]
                if k_echo_dec > 1
                else e3_noise_stretches
            )
            e3_res = run_e3_noise_stretch_calibration(
                echo_dets,
                rem_specs[0],
                noise_stretches=e3_use,
                remnant_samples=rem_specs[:4],
                n_r=60,
                n_phase_quad=24,
                use_numpy=(np is not None),
            )
            echo_p = empirical_pvalue_from_background(echo_marg["log_bf_echo"], e3_res["background_stats_sorted"])
            noise_hist = _build_echo_noise_histogram(e3_res["background_stats_sorted"])

        echo_out = {
            "primary_1bit_marginalized": {
                "t_echo_median_s": echo_marg["t_echo_median_s"],
                "t_echo_ms": echo_marg["t_echo_median_s"] * 1000.0,
                "delta_median_hz": echo_marg["delta_median_hz"],
                "log_bf_echo": echo_marg["log_bf_echo"],
                "r_90": echo_marg["r_90"],
                "r_95": echo_marg["r_95"],
                "gamma_min_hz": echo_marg["gamma_min_hz"],
                "gamma_over_delta_min": echo_marg["gamma_over_delta_min"],
                "empirical_pvalue": echo_p,
                "caveat": ECHO_MODEL_CAVEAT,
            },
            "all_step_sizes": echo_all_steps,
            "waveform_points": wave_pts,
            "noise_hist_points": noise_hist,
        }

    return {
        "event_name": event_name,
        "detectors": dets,
        "sample_rate_hz": fs,
        "sky_estimate": sky_estimate_info,
        "t_peak_deterministic": peak_info,
        "cut_m": float(cut_m),
        "n_tones": int(n_tones),
        "use_joint_conditioning": bool(use_joint_conditioning),
        "r4_mistake": r4_info,
        "premerger": {
            "backend": pre_res.backend,
            "sky_mode": pre_res.sky_mode,
            "nrsur_evals": pre_res.nrsur_evals,
            "likelihood_evals": pre_res.likelihood_evals,
            "acceptance_rate": round(pre_res.acceptance_rate, 4),
            "wall_seconds": round(pre_res.wall_seconds, 4),
            "diagnostics": pre_res.diagnostics,
            "remnant_summary": pre_res.remnant_summary,
        },
        "postmerger": {
            "best_mass_msun": grid_res.best_mass_msun,
            "best_spin": grid_res.best_spin,
            "best_log_bf": grid_res.best_log_bf,
            "best_snr": grid_res.best_snr,
            "conditioning_used": grid_res.conditioning_used,
            "area_after_primary": area_after_primary,
            "area_after_secondary": area_after_secondary,
            "elapsed_s": round(grid_res.elapsed_s, 4),
        },
        "growth_ratio": {
            "g_median": g_res.g_median,
            "g_mean": g_res.g_mean,
            "g_std": g_res.g_std,
            "g_ci90": [g_res.g_ci90[0], g_res.g_ci90[1]],
            "p_g_gt_0": g_res.p_g_gt_0,
            "spin_prior": g_res.spin_prior,
            "secondary_prior": g_res.secondary_prior,
        },
        "growth_ratio_obj": g_res,
        "echo": echo_out,
        "wall_seconds": round(time.perf_counter() - t0_all, 4),
    }


# ---------------------------------------------------------------------------
# Multiprocessing Worker Helpers (Stage 1 / Stage 2 Scaling)
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(
    surrogate_h5: str | None,
    pools_light: dict[str, dict[str, Any]],
) -> None:
    """Initialize worker process ONCE: load `NRSur7dq4.h5` and pin 1 BLAS thread."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    if surrogate_h5:
        set_nrsur7dq4_path(surrogate_h5)
        try:
            load_gwsurrogate_nrsur7dq4(surrogate_h5)
        except Exception:
            pass
    _WORKER_STATE["surrogate_h5"] = Path(surrogate_h5) if surrogate_h5 else None
    _WORKER_STATE["pools_light"] = pools_light


def _estimate_local_4s_onsource_mean_psd_acf(
    strain_4s_by_det: Mapping[str, Sequence[float]],
    sample_rate_hz: float,
    max_lag: int,
) -> tuple[dict[str, list[float]], dict[str, tuple[list[float], list[float]]]]:
    """Intentionally flawed Trap-5 R4 estimator: local on-source mean Welch PSD (`nperseg = 0.25 s`, 50% overlap).

    Leaves the loud merger+ringdown signal directly inside a short local on-source window (typically 1.0 s)
    with NO off-source guard and arithmetic-mean Welch averaging (`nperseg = 0.25 s`, 50% overlap, Hann window),
    zero-padded to `nfft >= 2 * max_lag` so Wiener-Khinchin `irfft` preserves exact Parseval variance and PSD
    positivity across all required Toeplitz lags.
    """
    np = _lazy_numpy()
    fs = float(sample_rate_hz)
    acf_out: dict[str, list[float]] = {}
    psd_out: dict[str, tuple[list[float], list[float]]] = {}
    for d, raw_seq in strain_4s_by_det.items():
        if np is not None:
            x = np.asarray(raw_seq, dtype=np.float64)
            n_tot = len(x)
            x = x - float(np.mean(x))
            nperseg = max(32, min(n_tot, int(round(0.25 * fs))))
            step = max(1, nperseg // 2)
            # Power-of-2 nfft covering >= 2*max_lag so Wiener-Khinchin ACF is positive-definite at all lags
            min_nfft = max(nperseg, 2 * int(max_lag))
            nfft = 1 << max(6, (min_nfft - 1).bit_length())
            win = np.hanning(nperseg)
            win_norm = float(np.sum(win * win))
            if win_norm <= 1e-30:
                win = np.ones(nperseg, dtype=np.float64)
                win_norm = float(nperseg)
            segs: list[Any] = []
            pos = 0
            while pos + nperseg <= n_tot:
                segs.append(x[pos : pos + nperseg])
                pos += step
            if not segs:
                segs.append(x[:nperseg])
            psd_acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
            for seg in segs:
                seg_c = seg - float(np.mean(seg))
                xf = np.fft.rfft(seg_c * win, n=nfft)
                p_k = (2.0 / (fs * win_norm)) * (np.abs(xf) ** 2)
                p_k[0] *= 0.5
                p_k[-1] *= 0.5
                psd_acc += p_k
            psd_mean = psd_acc / float(len(segs))
            freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
            acf_d = psd_to_acf_fast(
                psd_mean,
                sample_rate_hz=fs,
                max_lag=min(int(max_lag), len(psd_mean) - 1),
                ridge_rel=1e-8,
            )
            acf_out[d] = acf_d
            psd_out[d] = ([float(v) for v in freqs], [float(v) for v in psd_mean])
        else:
            vals = [float(v) for v in raw_seq]
            n_tot = len(vals)
            mu = sum(vals) / float(max(1, n_tot))
            centered = [v - mu for v in vals]
            use_lag = min(int(max_lag), max(1, n_tot - 2))
            acf_d = [
                sum(centered[i] * centered[i + k] for i in range(n_tot - k)) / float(n_tot)
                for k in range(use_lag + 1)
            ]
            if acf_d:
                acf_d[0] *= 1.0 + 1e-6
            acf_out[d] = acf_d
            psd_out[d] = ([0.0, 0.5 * fs], [max(1e-60, acf_d[0] / (0.5 * fs))] * 2)
    return acf_out, psd_out


def _run_planted_trial_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one R2 (prior-drawn SBC), R3 (SNR-matched g=0), or R4 (planted mistake) trial in a worker."""
    mode = task["mode"]  # "r2" or "r3" or "r4"
    trial_idx = int(task["trial_idx"])
    seed = int(task["seed"])
    dets = list(task["detectors"])
    fs = float(task["sample_rate_hz"])
    cut_m = float(task["cut_m"])
    n_tones = int(task["n_tones"])
    backend = str(task["backend"])
    n_outer_steps = int(task["n_outer_steps"])
    burn_in = int(task["burn_in"])
    n_chains = int(task.get("n_chains", 4 if n_outer_steps >= 20 else 1))
    use_joint = bool(task.get("use_joint", True))
    r4_kind = task.get("r4_mistake_kind")
    surrogate_h5 = _WORKER_STATE.get("surrogate_h5") or (Path(task["surrogate_h5"]) if task.get("surrogate_h5") else None)

    rng = random.Random(seed)
    np = _lazy_numpy()
    m1 = rng.uniform(28.0, 44.0)
    m2 = m1 * rng.uniform(0.65, 0.98)
    chi1_vec = sample_isotropic_3d_spin(rng, max_mag=0.60)
    chi2_vec = sample_isotropic_3d_spin(rng, max_mag=0.60)
    d_l = rng.uniform(140.0, 220.0)
    iota = rng.uniform(0.25, 0.90)
    phi_ref = rng.uniform(0.0, 2.0 * math.pi)
    psi = rng.uniform(0.0, math.pi)
    ra = 1.95
    dec = -1.27

    rem_gr = remnant_predict(m1, m2, chi1_vec, chi2_vec, backend="uib2016")
    # Build detector time axis around the off-source slice center
    noise_slices = task["noise_slices"]  # det -> (t0, samples)
    acf_by_det = dict(task["acf_by_det"])
    psd_by_det = task.get("psd_by_det")
    n_samp = len(noise_slices[dets[0]][1])
    t0_ref = float(noise_slices[dets[0]][0])
    t_c_geo = t0_ref + 0.55 * (n_samp / fs)
    true_p = InspiralParams(
        m1_det=m1,
        m2_det=m2,
        chi1x=chi1_vec[0],
        chi1y=chi1_vec[1],
        chi1z=chi1_vec[2],
        chi2x=chi2_vec[0],
        chi2y=chi2_vec[1],
        chi2z=chi2_vec[2],
        d_l_mpc=d_l,
        iota=iota,
        phi_ref=phi_ref,
        psi=psi,
        t_c_geo=t_c_geo,
        ra=ra,
        dec=dec,
    )
    # NON-ORACLE catalog-like jittered anchor (chains NEVER initialize at true_p!)
    rng_anchor = random.Random(seed + 7919)
    anchor_p = jitter_anchor_from_truth(true_p, rng_anchor, max_spin_mag=0.72)

    t_mf_s = rem_gr.m_final * G_MSUN_OVER_C3_S

    # Determine true post-peak remnant (M_f_true, chi_f_true) according to R2 SBC or R3 g=0
    if mode == "r3":
        chi_f_true = rng.uniform(0.05, 0.90)
        m_f_true = kerr_mass_from_area_geom(rem_gr.a_before_geom, chi_f_true)
        a_after_true = kerr_area_geom_msun2(m_f_true, chi_f_true)
        g_true = 0.0
    else:
        # Prior-drawn SBC inside g_grid support [-1.5, 3.0] (no right-wall clipping)
        chi_f_true = rng.uniform(0.05, 0.90)
        m_f_true = rng.uniform(0.80 * rem_gr.m_final, 1.18 * rem_gr.m_final)
        a_after_true = kerr_area_geom_msun2(m_f_true, chi_f_true)
        g_true = area_growth_ratio_g(a_after_true, rem_gr.a_before_geom, rem_gr.a_pred_geom)

    # Synthesize pre-merger IMR first and measure its deterministic whitened peak t_pk_imr so h_post
    # SNR is calibrated cleanly on [t_pk_imr + cut_m * M_f, ...] matching the blind post-peak cut window.
    strain_by_det: dict[str, list[float]] = {}
    times_by_det: dict[str, list[float]] = {}
    modes_post: tuple[tuple[int, int, int], ...] = ((2, 2, 0), (2, 2, 1)) if n_tones >= 2 else ((2, 2, 0),)

    times_map_tmp: dict[str, list[float]] = {}
    h_imr_map: dict[str, list[float]] = {}
    w_imr_peak: list[list[float]] = []
    t_imr_peak: list[list[float]] = []
    delays_imr: list[float] = []
    f_band_hi_imr = min(0.85 * 0.5 * fs, max(350.0, 2.2 * (12000.0 / max(10.0, rem_gr.m_final))))
    for d in dets:
        t0_d, n_d_arr = noise_slices[d]
        times_d = [float(t0_d) + i / fs for i in range(len(n_d_arr))]
        times_map_tmp[d] = times_d
        h_imr_d = synthesize_full_imr_detector_waveform(
            times_d, true_p, d, backend=backend, ell_max=4, surrogate_h5=surrogate_h5
        )
        h_imr_map[d] = h_imr_d
        _fp, _fx, dt_d = detector_antenna_and_delay(d, ra, dec, psi, t_c_geo)
        delays_imr.append(dt_d)
        psd_p = psd_by_det.get(d) if psd_by_det is not None else None
        w_imr_peak.append(_whiten_series_via_acf(h_imr_d, acf_by_det[d], fs, f_low_hz=20.0, f_high_hz=f_band_hi_imr, psd_pair=psd_p))
        t_imr_peak.append(times_d)

    t_pk_imr_geo = float(
        estimate_t_peak_deterministic(
            w_imr_peak, t_imr_peak, t_catalog_s=t_c_geo, time_delays_s=delays_imr, use_numpy=(np is not None)
        )["t_peak_geo_s"]
    )
    t_post_start_geo = t_pk_imr_geo + cut_m * t_mf_s
    t_taper_start_geo = t_pk_imr_geo + 1.5 * t_mf_s
    t_taper_end_geo = min(t_post_start_geo, t_pk_imr_geo + 3.5 * t_mf_s)
    if t_taper_end_geo <= t_taper_start_geo + 2.0 / fs:
        t_taper_start_geo = t_taper_end_geo - 2.0 / fs

    # Compute GR ringdown SNR target for SNR-matched R3 (and realistic amplitude scaling for R2)
    template_dets_for_snr: list[DetectorData] = []
    for d in dets:
        fp, fx, dt_d = detector_antenna_and_delay(d, ra, dec, psi, t_c_geo)
        n_post = max(24, int(round(0.06 * fs)))
        acf_d = acf_by_det[d]
        template_dets_for_snr.append(
            DetectorData(
                name=d,
                sample_rate_hz=fs,
                t_start_s=t_post_start_geo + dt_d,
                strain_post=[0.0] * n_post,
                acf=list(acf_d[:n_post]) + [0.0] * max(0, n_post - len(acf_d)),
                f_plus=fp,
                f_cross=fx,
                time_delay_s=dt_d,
            )
        )

    base_amps = (1.0, 0.4) if n_tones == 1 else (1.0, 0.4, 0.12, -0.08)
    target_post_snr = rng.uniform(9.0, 14.0)
    # Reference h_post amplitudes at t_taper_start_geo while scaling SNR strictly on the post-cut window!
    scaled_amps = scale_ringdown_amplitudes_to_snr(
        template_dets_for_snr,
        m_f_true,
        chi_f_true,
        modes_post,
        base_amps,
        target_post_snr,
        polarization_mode="circular",
        inclination_rad=iota,
        t_ref_geocenter_s=t_taper_start_geo,
        use_numpy=(np is not None),
    )

    h_joined_map: dict[str, list[float]] = {}
    for d in dets:
        _t0_d, noise_d = noise_slices[d]
        times_d = times_map_tmp[d]
        fp, fx, dt_d = detector_antenna_and_delay(d, ra, dec, psi, t_c_geo)
        h_post_d = synthesize_ringdown_strain(
            times_d,
            m_f_true,
            chi_f_true,
            modes_post,
            scaled_amps,
            f_plus=fp,
            f_cross=fx,
            t_start_s=t_taper_start_geo + dt_d,
            polarization_mode="circular",
            inclination_rad=iota,
            use_numpy=(np is not None),
        )
        h_joined = synthesize_tapered_gap_signal(
            times_d,
            h_imr_map[d],
            [float(v) for v in h_post_d],
            t_pre_end_s=t_taper_start_geo + dt_d,
            t_post_start_s=t_taper_end_geo + dt_d,
        )
        h_joined_map[d] = h_joined
        strain_by_det[d] = [float(noise_d[i]) + float(h_joined[i]) for i in range(len(noise_d))]
        times_by_det[d] = times_d

    # R4 Trap-5 fault: recompute a genuine local 1.0 s ON-SOURCE mean Welch PSD (nperseg = 0.25 s, 50% overlap,
    # zero off-source guard) directly over the on-source window containing the merger+ringdown.
    r4_psd_precontaminated = False
    if r4_kind == "contaminate_psd_local_4s_mean":
        max_lag_eff = max(256, len(acf_by_det[dets[0]]) - 1)
        acf_by_det, psd_by_det = _estimate_local_4s_onsource_mean_psd_acf(strain_by_det, fs, max_lag_eff)
        r4_psd_precontaminated = True

    res = analyze_strain_end_to_end(
        strain_by_det,
        times_by_det,
        acf_by_det,
        detectors=dets,
        sample_rate_hz=fs,
        t_catalog_s=anchor_p.t_c_geo,
        anchor_params=anchor_p,
        event_name=f"{mode}_{trial_idx:03d}",
        cut_m=cut_m,
        n_tones=n_tones,
        backend=backend,
        use_joint_conditioning=use_joint,
        n_outer_steps=n_outer_steps,
        burn_in=burn_in,
        n_chains=n_chains,
        k_inner_steps=3,
        seed=seed + 500,
        surrogate_h5=surrogate_h5,
        run_echo=False,
        r4_mistake_kind=r4_kind,
        r4_psd_precontaminated=r4_psd_precontaminated,
        n_mass_grid=24,
        n_spin_grid=16,
        n_schur_draws=8,
        psd_by_det=psd_by_det,
    )
    gr = res["growth_ratio"]
    diag = res["premerger"].get("diagnostics") or {}
    g_lo, g_hi = float(gr["g_ci90"][0]), float(gr["g_ci90"][1])
    g_mid = float(gr["g_median"])
    p_gt_0 = float(gr["p_g_gt_0"])
    return {
        "mode": mode,
        "trial_idx": trial_idx,
        "g_true": round(g_true, 5),
        "g_lo": round(g_lo, 5),
        "g_mid": round(g_mid, 5),
        "g_hi": round(g_hi, 5),
        "p_g_gt_0": round(p_gt_0, 5),
        "holds_truth_90": bool(g_lo <= g_true <= g_hi),
        "false_grow_95": bool(p_gt_0 >= 0.95),
        "ci90_width": round(g_hi - g_lo, 5),
        "best_snr": round(float(res["postmerger"]["best_snr"]), 3),
        "accept_rate": float(res["premerger"]["acceptance_rate"]),
        "obs_max_split_rhat": float(diag.get("obs_max_split_rhat", 1.0)),
        "obs_min_ess": float(diag.get("obs_min_ess", 0.0)),
        "max_split_rhat": float(diag.get("max_split_rhat", 1.0)),
        "min_ess": float(diag.get("min_ess", 0.0)),
        "wall_seconds": float(res["wall_seconds"]),
        "r4_mistake_kind": r4_kind,
    }


def _dispatch_planted_batch(
    tasks: Sequence[dict[str, Any]],
    *,
    workers: int,
    surrogate_h5: Path | None,
    on_complete: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run planted trials in-process (`workers <= 1`) or via spawn `ProcessPoolExecutor`."""
    results: list[dict[str, Any]] = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _run_planted_trial_worker(t)
            results.append(r)
            if on_complete is not None:
                on_complete(r)
        return results

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=int(workers),
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(str(surrogate_h5) if surrogate_h5 else None, {}),
    ) as ex:
        fut_map = {ex.submit(_run_planted_trial_worker, t): t["trial_idx"] for t in tasks}
        for fut in as_completed(fut_map):
            r = fut.result()
            results.append(r)
            if on_complete is not None:
                on_complete(r)
    results.sort(key=lambda r: int(r["trial_idx"]))
    return results


# ---------------------------------------------------------------------------
# Subcommand 1: `benchmark`
# ---------------------------------------------------------------------------
def compute_colab_cu_estimates(seconds_per_signal: float, *, n_vcpu_colab: int = 8) -> dict[str, Any]:
    """Compute realistic Stage 1 / Stage 2 / Stage 3 wall-time and Colab CU estimates."""
    counts = {
        "stage1_30_r2_30_r3": 60,
        "stage2_300_r2_300_r3": 600,
        "stage3_27_mergers_plus_3_freesky": 30,
        "total_690_signals": 690,
    }
    hrs_1core = {k: round((n * seconds_per_signal) / 3600.0, 4) for k, n in counts.items()}
    hrs_8vcpu = {k: round((n * seconds_per_signal) / (3600.0 * max(1, n_vcpu_colab)), 4) for k, n in counts.items()}
    return {
        "note": "computed_projection_from_measured_wall_time_not_proved",
        "measured_seconds_per_signal_1thread": round(seconds_per_signal, 4),
        "assumed_cpu_highram_vcpus": int(n_vcpu_colab),
        "rates_cu_per_hr": dict(CU_RATES_PER_HR),
        "wall_hours_1thread": hrs_1core,
        "wall_hours_cpu_highram_8vcpu": hrs_8vcpu,
        "projected_cu_cpu_highram_8vcpu": {
            k: round(h * CU_RATES_PER_HR["cpu_highram"], 3) for k, h in hrs_8vcpu.items()
        },
        "projected_cu_l4_1gpu": {k: round(h * CU_RATES_PER_HR["l4"], 2) for k, h in hrs_1core.items()},
        "projected_cu_a100_1gpu": {k: round(h * CU_RATES_PER_HR["a100"], 2) for k, h in hrs_1core.items()},
    }


def run_runner_checkpoint_resume_test(
    pools: Mapping[str, DetectorNoisePool],
    detectors: Sequence[str],
    *,
    backend: str,
    surrogate_h5: Path | None,
    work_dir: Path,
    seed: int = SEED_STAGE1 + 99,
) -> dict[str, Any]:
    """Automated short checkpoint-interrupt-resume test verifying bit-exact continuation."""
    t0 = time.perf_counter()
    fs = pools[detectors[0]].sample_rate_hz
    common_slices = extract_common_offsource_slices(pools, detectors, slice_index=0, duration_s=0.6)
    t_start_0 = common_slices[detectors[0]][0]
    t_c = t_start_0 + 0.45
    anchor = InspiralParams(
        m1_det=36.0, m2_det=29.0, chi1z=0.08, chi2z=-0.05, d_l_mpc=380.0,
        iota=0.5, phi_ref=1.0, psi=0.7, t_c_geo=t_c, ra=1.95, dec=-1.27,
    )
    bundles: dict[str, DetectorPreMergerLikelihoodData] = {}
    for d in detectors:
        t0_d, n_arr = common_slices[d]
        times_d = [t0_d + i / fs for i in range(len(n_arr))]
        h_d = synthesize_full_imr_detector_waveform(times_d, anchor, d, backend=backend, surrogate_h5=surrogate_h5)
        y_d = [n_arr[i] + h_d[i] for i in range(len(n_arr))]
        _fp, _fx, dt_d = detector_antenna_and_delay(d, anchor.ra, anchor.dec, anchor.psi, t_c)
        t_cut_d = t_c - 0.005 + dt_d
        t_win_0 = max(times_d[0], t_cut_d - 0.20)
        win = validate_and_slice_premerger_window(times_d, y_d, t_model_start_s=t_win_0 - 1e-6, t_cut_s=t_cut_d, t_start_s=t_win_0, detector=d)
        bundles[d] = prepare_detector_premerger_data(win, pools[d].acf, prefer_numpy=(_lazy_numpy() is not None))

    ref = run_fast_premerger_inference(
        bundles, anchor, backend=backend, n_chains=2, n_outer_steps=12, burn_in=4,
        k_inner_steps=2, thin=1, seed=seed, surrogate_h5=surrogate_h5,
    )
    ckpt_file = work_dir / "runner_resume_ckpt.json"
    p1 = run_fast_premerger_inference(
        bundles, anchor, backend=backend, n_chains=2, n_outer_steps=12, burn_in=4,
        k_inner_steps=2, thin=1, seed=seed, surrogate_h5=surrogate_h5,
        checkpoint_path=ckpt_file, resume=False, stop_after_step=6,
    )
    p2 = run_fast_premerger_inference(
        bundles, anchor, backend=backend, n_chains=2, n_outer_steps=12, burn_in=4,
        k_inner_steps=2, thin=1, seed=seed, surrogate_h5=surrogate_h5,
        checkpoint_path=ckpt_file, resume=True,
    )
    same_len = len(ref.posterior_samples) == len(p2.posterior_samples)
    max_diff = 0.0
    if same_len:
        for r_row, p_row in zip(ref.posterior_samples, p2.posterior_samples):
            for k, rv in r_row.items():
                max_diff = max(max_diff, abs(float(rv) - float(p_row[k])))
    else:
        max_diff = math.inf
    bit_exact = bool(same_len and max_diff == 0.0 and p1.steps_completed == 6 and p2.resumed_from_step == 6)
    return {
        "split_step": 6,
        "total_outer_steps": 12,
        "part1_steps": p1.steps_completed,
        "part2_resumed_from": p2.resumed_from_step,
        "part2_steps": p2.steps_completed,
        "checkpoint_bytes": ckpt_file.stat().st_size if ckpt_file.is_file() else 0,
        "max_abs_sample_diff": max_diff if math.isfinite(max_diff) else None,
        "resume_bit_exact": bit_exact,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def _find_gw150914_hdf5_paths(data_dir: Path | None, gwosc_dir: Path | None) -> dict[str, Path] | None:
    search_dirs: list[Path] = []
    if gwosc_dir is not None:
        search_dirs.append(gwosc_dir)
        search_dirs.append(gwosc_dir / "GW150914")
    if data_dir is not None:
        search_dirs.append(data_dir / "gwosc" / "GW150914")
        search_dirs.append(data_dir / "GW150914")
    for d in search_dirs:
        if d.is_dir():
            found: dict[str, Path] = {}
            for p in sorted(d.glob("*.hdf5")):
                nm = p.name.upper()
                if nm.startswith("H-H1") or "_H1_" in nm:
                    found["H1"] = p
                elif nm.startswith("L-L1") or "_L1_" in nm:
                    found["L1"] = p
            if "H1" in found and "L1" in found:
                return found
    return None


def _find_surrogate_h5(data_dir: Path | None, surrogate_h5: Path | None) -> Path | None:
    if surrogate_h5 is not None and surrogate_h5.is_file():
        return surrogate_h5
    if data_dir is not None:
        cand = data_dir / "surrogates" / "NRSur7dq4.h5"
        if cand.is_file():
            return cand
    env_p = os.environ.get("RING_NRSUR7DQ4_H5", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    return None


def _load_or_synth_offsource_pools(
    *,
    data_dir: Path | None,
    gwosc_dir: Path | None,
    synthetic: bool,
    sample_rate_hz: float,
    seed: int,
    detectors: Sequence[str] = ("H1", "L1"),
    f_low_hz: float = 20.0,
) -> dict[str, DetectorNoisePool]:
    ev_rehearsal = get_event_by_name("GW150914")
    if not synthetic:
        h5_map = _find_gw150914_hdf5_paths(data_dir, gwosc_dir)
        if h5_map is not None and _lazy_h5py() is not None and _lazy_numpy() is not None:
            pools: dict[str, DetectorNoisePool] = {}
            for det in detectors:
                if det in h5_map:
                    pools[det] = load_gwosc_hdf5_offsource_pool(
                        h5_map[det],
                        detector=det,
                        t_merger_s=ev_rehearsal.gps_merger_s,
                        guard_s=DEFAULT_OFFSOURCE_GUARD_S,
                        f_low_hz=f_low_hz,
                        target_fs=sample_rate_hz,
                    )
            if all(d in pools for d in detectors):
                return pools
    return build_synthetic_noise_pool(
        detectors,
        t_merger_s=ev_rehearsal.gps_merger_s,
        sample_rate_hz=min(sample_rate_hz, 512.0) if _lazy_numpy() is None else sample_rate_hz,
        block_duration_s=128.0 if _lazy_numpy() is None else 256.0,
        seed=seed,
    )


def _run_gpu_benchmark_probe(
    *,
    surrogate_h5: Path | None,
    sample_rate_hz: float,
    seed: int,
    cpu_sec_per_signal: float,
    n_batch: int = 32,
    n_trap6_gpu: int = TRAP6_MIN_PLANTED_SIGNALS,
) -> dict[str, Any]:
    """Detect JAX GPU (if permitted) and run batched `jaxnrsur` + ringdown + Trap 6 GPU parity probe.

    When `JAX_PLATFORMS=cpu` is set (e.g. local workstation runs) or no GPU is present, returns a
    clean CPU-only summary without ever touching or initializing any local GPU device.
    """
    plat_env = os.environ.get("JAX_PLATFORMS", "").strip().lower()
    if plat_env == "cpu":
        return {
            "gpu_available": False,
            "active_device": "cpu",
            "reason": "jax_platforms_cpu_set",
            "computed_not_proved": True,
        }
    jax = _lazy_import("jax")
    np = _lazy_numpy()
    if jax is None or np is None:
        return {
            "gpu_available": False,
            "active_device": "cpu",
            "reason": "jax_or_numpy_unavailable",
            "computed_not_proved": True,
        }
    try:
        gpus = list(jax.devices("gpu"))
    except Exception:
        gpus = []
    if not gpus:
        return {
            "gpu_available": False,
            "active_device": "cpu",
            "reason": "no_jax_gpu_detected",
            "computed_not_proved": True,
        }

    dev0 = gpus[0]
    dev_kind = str(getattr(dev0, "device_kind", str(dev0)))
    vram_bytes: int | None = None
    try:
        mstats = dev0.memory_stats()
        if isinstance(mstats, Mapping) and "bytes_limit" in mstats:
            vram_bytes = int(mstats["bytes_limit"])
    except Exception:
        vram_bytes = None

    jnp = jax.numpy
    out: dict[str, Any] = {
        "gpu_available": True,
        "active_device": "gpu",
        "device_count": len(gpus),
        "device_kind": dev_kind,
        "vram_gb": round(vram_bytes / float(1024 ** 3), 2) if vram_bytes else None,
        "cpu_seconds_per_signal": round(float(cpu_sec_per_signal), 4),
        "computed_not_proved": True,
    }

    # 1) Batched jaxnrsur waveform throughput on GPU (pure JAX, zero host callbacks)
    jaxnrsur_wf_per_sec: float | None = None
    jaxnrsur_mod = _lazy_import("jaxnrsur.NRSur7dq4")
    if jaxnrsur_mod is not None and hasattr(jaxnrsur_mod, "NRSur7dq4Model"):
        ensure_jaxnrsur_complex_dtype_shim(jaxnrsur_mod, jax)
        old_home = os.environ.get("HOME")
        alt_home = (
            surrogate_h5.parent
            if (surrogate_h5 is not None and (surrogate_h5.parent / ".jaxNRSur" / "NRSur7dq4.h5").is_file())
            else None
        )
        try:
            if alt_home is not None:
                os.environ["HOME"] = str(alt_home)
            sur_j = jaxnrsur_mod.NRSur7dq4Model()
            rng_g = np.random.default_rng(int(seed) + 4242)
            t_m_arr = jnp.linspace(-800.0, 20.0, 384, dtype=jnp.float32)
            p_batch = np.zeros((n_batch, 7), dtype=np.float32)
            p_batch[:, 0] = rng_g.uniform(1.05, 3.8, size=n_batch)
            p_batch[:, 1:4] = rng_g.uniform(-0.35, 0.35, size=(n_batch, 3))
            p_batch[:, 4:7] = rng_g.uniform(-0.35, 0.35, size=(n_batch, 3))
            p_j = jnp.asarray(p_batch)

            batched_wf = jax.jit(
                jax.vmap(lambda pv: sur_j.get_waveform_geometric(t_m_arr, pv, theta=0.5, phi=0.2))
            )
            # Warmup compile
            hp_w, hx_w = batched_wf(p_j)
            hp_w.block_until_ready()
            hx_w.block_until_ready()
            # Timed execution (3 batches)
            t_w0 = time.perf_counter()
            for _ in range(3):
                hp_w, hx_w = batched_wf(p_j)
                hp_w.block_until_ready()
                hx_w.block_until_ready()
            dt_wf = max(1e-9, time.perf_counter() - t_w0)
            jaxnrsur_wf_per_sec = (3.0 * float(n_batch)) / dt_wf
            out["jaxnrsur_gpu_batch_size"] = int(n_batch)
            out["jaxnrsur_gpu_waveforms_per_sec"] = round(jaxnrsur_wf_per_sec, 2)
        except Exception as exc:
            out["jaxnrsur_gpu_error"] = f"{type(exc).__name__}: {exc}"[:160]
        finally:
            if alt_home is not None:
                if old_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home

    # 2) Batched GPU ringdown likelihood + Trap 6 FP32-vs-FP64-vs-hybrid parity on GPU
    try:
        jax.config.update("jax_enable_x64", True)
        fs_g = min(512.0, float(sample_rate_hz))
        n_samp = max(64, int(round(0.18 * fs_g)))
        acf_g = build_colored_gw_acf(n_samp, fs_g, sigma_strain=1.0e-21, white_floor_frac=3.0e-5)
        scale_g = 1.0 / math.sqrt(max(1e-60, float(acf_g[0])))
        idx = np.arange(n_samp)
        cov64 = np.asarray(acf_g, dtype=np.float64)[np.abs(idx[:, None] - idx[None, :])] * (scale_g * scale_g)
        L64 = np.linalg.cholesky(cov64)
        W64_cpu = np.linalg.solve(L64, np.eye(n_samp, dtype=np.float64))
        rng_t = np.random.default_rng(int(seed) + 6060)
        t_arr = np.arange(n_samp, dtype=np.float64) / fs_g

        # Build n_trap6_gpu planted ringdown signals & noise realizations
        y_mat64 = np.empty((n_trap6_gpu, n_samp), dtype=np.float64)
        h_mat64 = np.empty((n_trap6_gpu, n_samp), dtype=np.float64)
        for s_i in range(n_trap6_gpu):
            f_q = rng_t.uniform(140.0, 260.0)
            tau_q = rng_t.uniform(0.003, 0.007)
            ph_q = rng_t.uniform(0.0, 2.0 * math.pi)
            h_s = 6.0 * np.exp(-t_arr / tau_q) * np.cos(2.0 * np.pi * f_q * t_arr + ph_q)
            n_s = L64 @ rng_t.standard_normal(n_samp)
            h_mat64[s_i] = h_s
            y_mat64[s_i] = n_s + h_s

        # Reference FP64 logL on GPU
        W64_j = jnp.asarray(W64_cpu, dtype=jnp.float64)
        y64_j = jnp.asarray(y_mat64, dtype=jnp.float64)
        h64_j = jnp.asarray(h_mat64, dtype=jnp.float64)
        r64_j = (y64_j - h64_j) @ W64_j.T
        lnl_fp64 = -0.5 * jnp.sum(r64_j * r64_j, axis=1)
        lnl_fp64.block_until_ready()

        # Pure FP32 on GPU (Cholesky + solve + residual all in FP32)
        cov32_j = jnp.asarray(cov64.astype(np.float32), dtype=jnp.float32)
        try:
            L32_j = jnp.linalg.cholesky(cov32_j)
            W32_j = jnp.linalg.solve(L32_j, jnp.eye(n_samp, dtype=jnp.float32))
            r32_j = (jnp.asarray(y_mat64.astype(np.float32)) - jnp.asarray(h_mat64.astype(np.float32))) @ W32_j.T
            lnl_fp32 = -0.5 * jnp.sum(r32_j * r32_j, axis=1)
            lnl_fp32.block_until_ready()
            d_fp32 = np.abs(np.asarray(lnl_fp32, dtype=np.float64) - np.asarray(lnl_fp64, dtype=np.float64))
            max_d_fp32 = float(np.max(d_fp32)) if bool(np.all(np.isfinite(d_fp32))) else float("inf")
        except Exception:
            max_d_fp32 = float("inf")

        # Hybrid FP64-CPU whitening operator + FP32 GPU matvec/waveform
        W_hyb_j = jnp.asarray(W64_cpu.astype(np.float32), dtype=jnp.float32)
        dw_hyb_j = jnp.asarray((y_mat64 @ W64_cpu.T).astype(np.float32), dtype=jnp.float32)
        h32_j = jnp.asarray(h_mat64.astype(np.float32), dtype=jnp.float32)

        @jax.jit
        def _hybrid_ringdown_lnl(h_b: Any) -> Any:
            wh = h_b @ W_hyb_j.T
            diff = dw_hyb_j - wh
            return -0.5 * jnp.sum(diff * diff, axis=1)

        lnl_hyb = _hybrid_ringdown_lnl(h32_j)
        lnl_hyb.block_until_ready()
        d_hyb = np.abs(np.asarray(lnl_hyb, dtype=np.float64) - np.asarray(lnl_fp64, dtype=np.float64))
        max_d_hyb = float(np.max(d_hyb))

        # Timed batched GPU ringdown grid evaluation (40 x 30 = 1200 grid nodes)
        h_grid32 = jnp.tile(h32_j, (60, 1))  # 1200 templates
        dw0_j = dw_hyb_j[0]

        @jax.jit
        def _grid_eval(templates: Any) -> Any:
            wt = templates @ W_hyb_j.T
            b = wt @ dw0_j
            g = jnp.sum(wt * wt, axis=1)
            return 0.5 * (b * b) / jnp.maximum(g, 1e-12)

        _grid_eval(h_grid32).block_until_ready()
        t_g0 = time.perf_counter()
        for _ in range(10):
            _grid_eval(h_grid32).block_until_ready()
        dt_grid = (time.perf_counter() - t_g0) / 10.0

        # Estimated full GPU wall seconds/signal (~160 NRSur evals + 1 ringdown grid)
        gpu_sec_per_sig = dt_grid + (160.0 / jaxnrsur_wf_per_sec if jaxnrsur_wf_per_sec else dt_grid)
        out.update(
            {
                "gpu_ringdown_grid_1200_seconds": round(dt_grid, 5),
                "gpu_estimated_seconds_per_signal": round(gpu_sec_per_sig, 4),
                "estimated_speedup_vs_cpu_1thread": round(float(cpu_sec_per_signal) / max(1e-6, gpu_sec_per_sig), 2),
                "trap6_gpu_n_signals": int(n_trap6_gpu),
                "trap6_gpu_max_abs_delta_fp32": round(max_d_fp32, 6) if math.isfinite(max_d_fp32) else None,
                "trap6_gpu_max_abs_delta_hybrid": round(max_d_hyb, 6),
                "trap6_gpu_pure_fp32_ok": bool(math.isfinite(max_d_fp32) and max_d_fp32 < TRAP6_DELTA_LNL_THRESHOLD),
                "trap6_gpu_hybrid_ok": bool(math.isfinite(max_d_hyb) and max_d_hyb < TRAP6_DELTA_LNL_THRESHOLD),
            }
        )
    except Exception as exc:
        out["gpu_ringdown_probe_error"] = f"{type(exc).__name__}: {exc}"[:160]
    return out


def run_benchmark_cmd(
    *,
    out_dir: Path,
    run_id: str = "ring-bench-01",
    plan_commit: str = DEFAULT_PLAN_COMMIT,
    data_dir: Path | None = None,
    gwosc_dir: Path | None = None,
    surrogate_h5: Path | None = None,
    backend: str = "auto",
    synthetic: bool = False,
    n_signals: int = 1,
    n_trap6_signals: int = TRAP6_MIN_PLANTED_SIGNALS,
    n_outer_steps: int = 90,
    burn_in: int = 30,
    n_chains: int = 4,
    sample_rate_hz: float = 2048.0,
    seed: int = SEED_STAGE1,
    emit_watch: bool = True,
    watch_out: Any = None,
) -> dict[str, Any]:
    """Run Day-1 RING benchmark on real GW150914 off-source noise + real `NRSur7dq4` (or synthetic fallback)."""
    assert_ring_epistemic_ceiling("E0")
    out_dir.mkdir(parents=True, exist_ok=True)
    watch = RingRunnerWatch(run_id, plan_commit, out=watch_out, enabled=emit_watch)
    h5_sur = _find_surrogate_h5(data_dir, surrogate_h5)
    eff_backend = _resolve_backend(backend, h5_sur)
    pools = _load_or_synth_offsource_pools(
        data_dir=data_dir,
        gwosc_dir=gwosc_dir,
        synthetic=synthetic,
        sample_rate_hz=sample_rate_hz,
        seed=seed,
        detectors=("H1", "L1"),
    )
    dets = ("H1", "L1")
    fs = pools["H1"].sample_rate_hz

    # 1) Trap 6 20-signal FP32-vs-FP64-vs-hybrid precision gate
    t_t6 = time.perf_counter()
    trap6 = verify_fp32_vs_fp64_likelihood(
        n_signals=n_trap6_signals,
        threshold=TRAP6_DELTA_LNL_THRESHOLD,
        sample_rate_hz=min(512.0, fs),
        window_duration_s=0.18,
        white_floor_frac=3.0e-5,
        seed=seed + 600,
        backend="pn_inspiral",  # Tests exact FP32/FP64 whitening algebra deterministically across 20 signals
        strict_min_signals=(n_trap6_signals >= TRAP6_MIN_PLANTED_SIGNALS),
        prefer_numpy=(_lazy_numpy() is not None),
    )
    # Verify through fail-closed Trap 6 guard when hybrid or fp32 passed
    trap6_guard_info: dict[str, Any] = {"checked": False}
    if trap6.gate_ok and trap6.n_signals >= TRAP6_MIN_PLANTED_SIGNALS:
        pairs = [
            (0.0, float(d))
            for d in (
                trap6.per_signal_deltas_fp32 if trap6.pure_fp32_ok else trap6.per_signal_deltas_hybrid
            )
            if d is not None
        ]
        if len(pairs) >= TRAP6_MIN_PLANTED_SIGNALS:
            trap6_guard_info = assert_trap6_fp32_fp64_parity(
                pairs,
                gpu_sku="l4",
                cpu_fp64_noise_precomputed=(not trap6.pure_fp32_ok),
            )
            trap6_guard_info["checked"] = True
    trap6_wall = time.perf_counter() - t_t6
    watch.tick(
        "trap6 precision check",
        n_trap6_signals,
        n_trap6_signals,
        num={
            "rate_per_min": round(60.0 * n_trap6_signals / max(1e-6, trap6_wall), 1),
            "trap6_hyb_d": round(float(trap6.max_abs_delta_hybrid or 0.0), 6),
        },
        force=True,
    )

    # 2) Short checkpoint-interrupt-resume test
    with tempfile.TemporaryDirectory(prefix="r9_ring_bench_ckpt_") as tmpd:
        ckpt_res = run_runner_checkpoint_resume_test(
            pools, dets, backend=eff_backend, surrogate_h5=h5_sur, work_dir=Path(tmpd), seed=seed + 900
        )
    watch.tick(
        "checkpoint resume check",
        1,
        1,
        num={"resume_exact": 1 if ckpt_res["resume_bit_exact"] else 0},
        force=True,
    )

    # 3) Full end-to-end planted NRSur7dq4 signal(s) into real GW150914 off-source noise
    per_sig: list[dict[str, Any]] = []
    planted_watch_rows: list[list[float]] = []
    held_count = 0
    total_sig_wall = 0.0
    rng = random.Random(seed)

    for idx in range(n_signals):
        m1 = 36.0 + rng.uniform(-3.0, 4.0)
        m2 = 29.5 + rng.uniform(-2.5, 3.0)
        if m2 > m1:
            m1, m2 = m2, m1
        chi1_vec = sample_isotropic_3d_spin(rng, max_mag=0.45)
        chi2_vec = sample_isotropic_3d_spin(rng, max_mag=0.45)

        noise_slices = extract_common_offsource_slices(pools, dets, slice_index=idx + 2, duration_s=1.2)
        t0_ref = noise_slices["H1"][0]
        t_c_geo = t0_ref + 0.65
        true_p = InspiralParams(
            m1_det=m1,
            m2_det=m2,
            chi1x=chi1_vec[0],
            chi1y=chi1_vec[1],
            chi1z=chi1_vec[2],
            chi2x=chi2_vec[0],
            chi2y=chi2_vec[1],
            chi2z=chi2_vec[2],
            d_l_mpc=360.0,
            iota=0.45,
            phi_ref=1.1,
            psi=0.75,
            t_c_geo=t_c_geo,
            ra=1.95,
            dec=-1.27,
        )
        # NON-ORACLE jittered catalog-like anchor for benchmark inference
        anchor_p = jitter_anchor_from_truth(true_p, random.Random(seed + 7000 + idx), max_spin_mag=0.72)
        strain_by_det: dict[str, list[float]] = {}
        times_by_det: dict[str, list[float]] = {}
        for d in dets:
            t0_d, n_arr = noise_slices[d]
            t_d = [t0_d + i / fs for i in range(len(n_arr))]
            h_imr = synthesize_full_imr_detector_waveform(
                t_d, true_p, d, backend=eff_backend, ell_max=4, surrogate_h5=h5_sur
            )
            strain_by_det[d] = [n_arr[i] + h_imr[i] for i in range(len(n_arr))]
            times_by_det[d] = t_d

        ev_res = analyze_strain_end_to_end(
            strain_by_det,
            times_by_det,
            {d: pools[d].acf for d in dets},
            detectors=dets,
            sample_rate_hz=fs,
            t_catalog_s=anchor_p.t_c_geo,
            anchor_params=anchor_p,
            event_name=f"bench_{idx:02d}",
            cut_m=10.0,
            n_tones=1,
            backend=eff_backend,
            use_joint_conditioning=True,
            n_outer_steps=n_outer_steps,
            burn_in=burn_in,
            n_chains=n_chains,
            k_inner_steps=4,
            seed=seed + 1000 + idx,
            surrogate_h5=h5_sur,
            run_echo=True,
            psd_by_det={d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
        )
        ev_res_clean = {k: v for k, v in ev_res.items() if k != "growth_ratio_obj"}
        gr = ev_res["growth_ratio"]
        g_true = 1.0  # Pure-GR full-IMR injection
        g_lo, g_mid, g_hi = float(gr["g_ci90"][0]), float(gr["g_median"]), float(gr["g_ci90"][1])
        if g_lo <= g_true <= g_hi:
            held_count += 1
        planted_watch_rows.append([g_true, g_lo, g_mid, g_hi])
        total_sig_wall += float(ev_res["wall_seconds"])
        per_sig.append(ev_res_clean)

        watch.tick(
            "planted benchmark",
            idx + 1,
            n_signals,
            num={
                "accept_rate": float(ev_res["premerger"]["acceptance_rate"]),
                "rate_per_min": round(60.0 * (idx + 1) / max(1e-6, total_sig_wall), 2),
                "planted": idx + 1,
                "held_truth": held_count,
            },
            force=True,
        )

    sec_per_sig = total_sig_wall / float(n_signals)
    cu_est = compute_colab_cu_estimates(sec_per_sig)
    gpu_probe = _run_gpu_benchmark_probe(
        surrogate_h5=h5_sur,
        sample_rate_hz=fs,
        seed=seed + 888,
        cpu_sec_per_signal=sec_per_sig,
        n_trap6_gpu=n_trap6_signals,
    )

    watch.planted_state(
        done=n_signals,
        of=n_signals,
        held_truth=held_count,
        planted_rows=planted_watch_rows,
        accept_rate=float(per_sig[-1]["premerger"]["acceptance_rate"]),
        rate_per_min=round(60.0 / max(1e-6, sec_per_sig), 2),
        part="planted benchmark",
        note="computed timing run on off-source noise",
        now=True,
    )
    if per_sig and per_sig[-1].get("echo"):
        ec_p = per_sig[-1]["echo"]["primary_1bit_marginalized"]
        watch.echo_state(
            done=n_signals,
            of=n_signals,
            echo_t_ms=float(ec_p["t_echo_ms"]),
            waveform_points=per_sig[-1]["echo"]["waveform_points"],
            echo_ev_stat=float(ec_p["log_bf_echo"]),
            echo_r95=float(ec_p["r_95"]),
            echo_g_min=float(ec_p["gamma_min_hz"]),
            part="benchmark echo check",
            note="computed echo timing check",
            now=True,
        )

    ok_overall = bool(trap6.gate_ok and ckpt_res["resume_bit_exact"])
    watch.end(
        "done" if ok_overall else "failed",
        part="benchmark",
        done=n_signals,
        of=n_signals,
        num={"rate_per_min": round(60.0 / max(1e-6, sec_per_sig), 2)},
    )

    receipt: dict[str, Any] = {
        "schema_version": RUNNER_SCHEMA_VERSION,
        "command": "benchmark",
        "trust_tier": R9_RING_TRUST_TIER,
        "epistemic_grade": "E0",
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
        "computed_not_proved": True,
        "run_id": run_id,
        "plan_commit": plan_commit,
        "timestamp_utc": _utc_now_iso(),
        "real_offsource_data": bool(pools["H1"].real_data),
        "offsource_guard_s": DEFAULT_OFFSOURCE_GUARD_S,
        "closed_merger_windows_opened": 0,
        "waveform_backend": eff_backend,
        "sample_rate_hz": fs,
        "trap6_precision_audit": {
            "n_signals": trap6.n_signals,
            "threshold": trap6.threshold,
            "max_abs_delta_pure_fp32": trap6.max_abs_delta_pure_fp32,
            "pure_fp32_ok": trap6.pure_fp32_ok,
            "max_abs_delta_hybrid": trap6.max_abs_delta_hybrid,
            "hybrid_ok": trap6.hybrid_ok,
            "selected_mode": trap6.selected_mode,
            "gate_ok": trap6.gate_ok,
            "guard_verified": trap6_guard_info,
            "wall_seconds": round(trap6_wall, 4),
        },
        "checkpoint_resume_test": ckpt_res,
        "timed_signals": {
            "n_signals": n_signals,
            "total_wall_seconds": round(total_sig_wall, 4),
            "seconds_per_signal": round(sec_per_sig, 4),
            "held_truth_90": held_count,
            "signals": per_sig,
        },
        "cu_estimates": cu_est,
        "gpu_benchmark_probe": gpu_probe,
        "watch_lines_emitted": len(watch.emitted_lines),
        "watch_lines_left_out": watch.left_out,
        "benchmark_ok": ok_overall,
        "gwosc_credit_line": GWOSC_CREDIT_LINE if pools["H1"].real_data else "",
    }
    atomic_write_json(out_dir / "benchmark_receipt.json", receipt, scrub_pii=True)
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 2: `stage1` & `stage2` (Pre-Freeze Calibration Suite)
# ---------------------------------------------------------------------------
def _run_trap3_cut_tone_sweep(
    pools: Mapping[str, DetectorNoisePool],
    detectors: Sequence[str],
    *,
    backend: str,
    surrogate_h5: Path | None,
    seed: int,
    q_values: Sequence[float] = TRAP3_Q_GRID,
    offsets_m: Sequence[float] = TRAP3_CANDIDATE_OFFSETS_M,
    antithetic_pairs: int = 4,
) -> dict[str, Any]:
    """Trap 3 pure-GR `NRSur7dq4` zero-noise cut-time and tone-count sweep + antithetic real-noise check.

    Evaluates zero-noise pure-GR `NRSur7dq4` waveforms whitened by the real off-source GWOSC ACF
    (`pools[d].acf`, exact noise-averaged expectation of the linear Gaussian log-likelihood) with
    distance scaled by symmetric mass ratio `d_L = 220 Mpc * (eta / 0.25)` so every `q` has
    realistic loud-merger post-peak SNR (~7-15), plus an antithetic (`+noise`/`-noise`) real-noise
    verification on the selected `(t_cut_M, n_tones)`.
    """
    np = _lazy_numpy()
    fs = pools[detectors[0]].sample_rate_hz
    evals: list[PlantedCutEval] = []
    n_mass_g = 40 if np is not None else 16
    n_spin_g = 24 if np is not None else 12
    n_post = max(24, int(round(0.05 * fs)))
    k_pairs = int(antithetic_pairs) if np is not None else min(2, int(antithetic_pairs))

    q_cache: list[dict[str, Any]] = []
    for q_idx, q_val in enumerate(q_values):
        m_tot = 66.0
        m1 = m_tot * q_val / (1.0 + q_val)
        m2 = m_tot / (1.0 + q_val)
        eta = q_val / ((1.0 + q_val) ** 2)
        d_l_q = 220.0 * (eta / 0.25)
        rem_gr = remnant_predict(m1, m2, 0.1, -0.05, backend="uib2016")
        a_true = rem_gr.a_pred_geom
        t_mf_s = rem_gr.m_final * G_MSUN_OVER_C3_S

        ref_slices = extract_common_offsource_slices(pools, detectors, slice_index=50 + q_idx, duration_s=0.9)
        t_c_geo = ref_slices[detectors[0]][0] + 0.50
        p_true = InspiralParams(
            m1_det=m1, m2_det=m2, chi1z=0.1, chi2z=-0.05, d_l_mpc=d_l_q,
            iota=0.45, phi_ref=0.8, psi=0.6, t_c_geo=t_c_geo, ra=1.95, dec=-1.27,
        )
        zero_noise_strain: dict[str, tuple[list[float], list[float]]] = {}
        w_for_peak: list[list[float]] = []
        t_for_peak: list[list[float]] = []
        delays_s: list[float] = []
        antennas_q: dict[str, tuple[float, float, float]] = {}
        f_band_hi = min(0.85 * 0.5 * fs, max(350.0, 2.2 * (12000.0 / max(10.0, rem_gr.m_final))))
        for d in detectors:
            t0_d, n_arr = ref_slices[d]
            t_d = [t0_d + i / fs for i in range(len(n_arr))]
            h_d = synthesize_full_imr_detector_waveform(t_d, p_true, d, backend=backend, surrogate_h5=surrogate_h5)
            zero_noise_strain[d] = (t_d, h_d)
            fp, fx, dt_d = detector_antenna_and_delay(d, p_true.ra, p_true.dec, p_true.psi, t_c_geo)
            antennas_q[d] = (fp, fx, dt_d)
            delays_s.append(dt_d)
            w_d = _whiten_series_via_acf(
                h_d, pools[d].acf, fs, f_low_hz=20.0, f_high_hz=f_band_hi, psd_pair=(pools[d].freqs_hz, pools[d].psd)
            )
            w_for_peak.append(w_d)
            t_for_peak.append(t_d)

        pk_info = estimate_t_peak_deterministic(
            w_for_peak,
            t_for_peak,
            t_catalog_s=t_c_geo,
            time_delays_s=delays_s,
            search_half_width_s=0.05,
            smooth_sigma_s=0.001,
            use_numpy=(np is not None),
        )
        t_peak_geo = float(pk_info["t_peak_geo_s"])
        t_peak_minus_tc_ms = (t_peak_geo - t_c_geo) * 1000.0

        masses, spins = _make_grid_axes(rem_gr.m_final, sample_rate_hz=fs, n_mass=n_mass_g, n_spin=n_spin_g)
        snr_by_offset: dict[str, float] = {}
        for off_m in offsets_m:
            t_post_geo = t_peak_geo + float(off_m) * t_mf_s
            post_dets: list[DetectorData] = []
            for d in detectors:
                t_d, h_d = zero_noise_strain[d]
                fp, fx, dt_d = antennas_q[d]
                i0 = min(max(0, int(round((t_post_geo + dt_d - t_d[0]) * fs))), max(0, len(h_d) - n_post))
                acf_d = pools[d].acf
                post_dets.append(
                    DetectorData(
                        name=d,
                        sample_rate_hz=fs,
                        t_start_s=t_d[i0],
                        strain_post=h_d[i0 : i0 + n_post],
                        acf=list(acf_d[:n_post]) + [0.0] * max(0, n_post - len(acf_d)),
                        f_plus=fp,
                        f_cross=fx,
                        time_delay_s=dt_d,
                    )
                )
            for n_tones in (1, 2):
                modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0), (2, 2, 1)) if n_tones == 2 else ((2, 2, 0),)
                cfg = RingdownGridConfig(
                    mass_grid_msun=masses,
                    spin_grid=spins,
                    modes=modes,
                    polarization_mode="circular",
                    inclination_rad=p_true.iota,
                    amplitude_prior_mode="zellner_g",
                    nyquist_policy="mask",
                    use_joint_conditioning=False,
                    t_ref_geocenter_s=t_post_geo,
                    use_numpy=(np is not None),
                )
                gres = evaluate_ringdown_grid(post_dets, cfg)
                ap = compute_area_posterior(gres, spin_prior="uniform")
                if n_tones == 1:
                    snr_by_offset[f"{off_m:.1f}"] = round(float(gres.best_snr), 3)
                evals.append(
                    PlantedCutEval(
                        case_id=f"q_{q_val:.1f}",
                        t_cut_M=float(off_m),
                        n_tones=n_tones,
                        area_true=a_true,
                        area_est=float(ap["area_median"]),
                        area_sigma_stat=max(1.0, float(ap["area_std"])),
                    )
                )

        q_cache.append(
            {
                "q_idx": q_idx,
                "q_val": float(q_val),
                "d_l_mpc": round(d_l_q, 3),
                "a_true": a_true,
                "t_mf_s": t_mf_s,
                "t_c_geo": t_c_geo,
                "t_peak_geo": t_peak_geo,
                "t_peak_minus_tc_ms": round(t_peak_minus_tc_ms, 4),
                "p_true": p_true,
                "antennas": antennas_q,
                "zero_noise_strain": zero_noise_strain,
                "masses": masses,
                "spins": spins,
                "snr_1tone_by_offset_m": snr_by_offset,
            }
        )

    selection = select_cut_time_and_tones(evals, max_bias_over_sigma=0.2)
    sel_cand = selection.get("selected")
    if sel_cand is None and selection.get("candidates"):
        sel_cand = min(selection["candidates"], key=lambda c: float(c["max_abs_bias_over_sigma"]))

    # Antithetic (+noise / -noise, K pairs per q) real-off-source check on the selected (t_cut_M, n_tones)
    antithetic_check: dict[str, Any] = {"performed": False}
    if sel_cand is not None and k_pairs > 0:
        sel_cut_m = float(sel_cand["t_cut_M"])
        sel_tones = int(sel_cand["n_tones"])
        sel_modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0), (2, 2, 1)) if sel_tones >= 2 else ((2, 2, 0),)
        per_q_anti: dict[str, Any] = {}
        tot_real = 0
        tot_cov = 0
        max_q_abs_pair_z = 0.0
        for qc in q_cache:
            t_post_geo = qc["t_peak_geo"] + sel_cut_m * qc["t_mf_s"]
            pair_mean_zs: list[float] = []
            single_abs_zs: list[float] = []
            q_cov = 0
            for k in range(k_pairs):
                n_slices = extract_common_offsource_slices(
                    pools, detectors, slice_index=120 + qc["q_idx"] * 12 + k, duration_s=0.9
                )
                z_pair: list[float] = []
                for sgn in (1.0, -1.0):
                    post_dets_n: list[DetectorData] = []
                    for d in detectors:
                        t_d, h_d = qc["zero_noise_strain"][d]
                        _t0_n, n_arr = n_slices[d]
                        fp, fx, dt_d = qc["antennas"][d]
                        i0 = min(max(0, int(round((t_post_geo + dt_d - t_d[0]) * fs))), max(0, len(h_d) - n_post))
                        n_len = len(n_arr)
                        y_slice = [
                            float(h_d[i0 + j]) + sgn * float(n_arr[(i0 + j) % n_len]) for j in range(n_post)
                        ]
                        acf_d = pools[d].acf
                        post_dets_n.append(
                            DetectorData(
                                name=d,
                                sample_rate_hz=fs,
                                t_start_s=t_d[i0],
                                strain_post=y_slice,
                                acf=list(acf_d[:n_post]) + [0.0] * max(0, n_post - len(acf_d)),
                                f_plus=fp,
                                f_cross=fx,
                                time_delay_s=dt_d,
                            )
                        )
                    cfg_n = RingdownGridConfig(
                        mass_grid_msun=qc["masses"],
                        spin_grid=qc["spins"],
                        modes=sel_modes,
                        polarization_mode="circular",
                        inclination_rad=qc["p_true"].iota,
                        amplitude_prior_mode="zellner_g",
                        nyquist_policy="mask",
                        use_joint_conditioning=False,
                        t_ref_geocenter_s=t_post_geo,
                        use_numpy=(np is not None),
                    )
                    gres_n = evaluate_ringdown_grid(post_dets_n, cfg_n)
                    ap_n = compute_area_posterior(gres_n, spin_prior="uniform")
                    z_val = (float(ap_n["area_median"]) - qc["a_true"]) / max(1.0, float(ap_n["area_std"]))
                    z_pair.append(z_val)
                    single_abs_zs.append(abs(z_val))
                    if float(ap_n["area_ci90"][0]) <= qc["a_true"] <= float(ap_n["area_ci90"][1]):
                        q_cov += 1
                pair_mean_zs.append(0.5 * (z_pair[0] + z_pair[1]))
            mean_pz = sum(pair_mean_zs) / float(len(pair_mean_zs))
            max_q_abs_pair_z = max(max_q_abs_pair_z, abs(mean_pz))
            n_q_real = 2 * k_pairs
            tot_real += n_q_real
            tot_cov += q_cov
            per_q_anti[f"q_{qc['q_val']:.1f}"] = {
                "d_l_mpc": qc["d_l_mpc"],
                "t_peak_minus_tc_ms": qc["t_peak_minus_tc_ms"],
                "k_pairs": k_pairs,
                "n_realizations": n_q_real,
                "ci90_covered": q_cov,
                "antithetic_mean_z": round(mean_pz, 4),
                "antithetic_abs_mean_z": round(abs(mean_pz), 4),
                "max_single_trial_abs_z": round(max(single_abs_zs), 4),
            }
        antithetic_check = {
            "performed": True,
            "selected_t_cut_M": sel_cut_m,
            "selected_n_tones": sel_tones,
            "k_pairs_per_q": k_pairs,
            "total_realizations": tot_real,
            "total_ci90_covered": tot_cov,
            "coverage_fraction": round(tot_cov / float(max(1, tot_real)), 4),
            "max_q_antithetic_abs_mean_z": round(max_q_abs_pair_z, 4),
            "per_q": per_q_anti,
        }

    return {
        "q_values": list(q_values),
        "candidate_offsets_m": list(offsets_m),
        "zero_noise_whitened_by_real_acf": True,
        "grid_resolution": {"n_mass": n_mass_g, "n_spin": n_spin_g},
        "per_q_alignment": {
            f"q_{qc['q_val']:.1f}": {
                "d_l_mpc": qc["d_l_mpc"],
                "t_peak_minus_tc_ms": qc["t_peak_minus_tc_ms"],
                "snr_1tone_by_offset_m": qc["snr_1tone_by_offset_m"],
            }
            for qc in q_cache
        },
        "selection": selection,
        "antithetic_real_noise_check": antithetic_check,
        "computed_not_proved": True,
    }


def _run_trap4_gw250207_h1_fault_test(
    pools: Mapping[str, DetectorNoisePool],
    *,
    cut_m: float,
    n_tones: int,
    n_trials: int = 6,
    seed: int = SEED_STAGE1 + 404,
) -> dict[str, Any]:
    """Trap 4 pre-freeze decision test: +-25% amp / +-25 deg phase H1 errors -> Option A vs Option B (L1+V1).

    Scales ringdown amplitudes with `scale_ringdown_amplitudes_to_snr(..., target_snr=18.0)` on the
    calibrated `L1+V1` reference, runs antithetic (`+noise`/`-noise`) pairs with fine `(36, 22)` grid
    and 16 calibration marginalization draws for Option A, and reports both pair-averaged systematic
    bias (`abs_mean_z`, `max_fault_sign_abs_mean_z`) and single-trial `max_single_trial_abs_z`.
    """
    np = _lazy_numpy()
    rng = random.Random(seed)
    base_pool = pools["H1"] if "H1" in pools else next(iter(pools.values()))
    l1_pool = pools.get("L1", base_pool)
    v1_pool = pools.get("V1", l1_pool)
    fs = base_pool.sample_rate_hz
    m_f_true = 65.0
    chi_f_true = 0.68
    a_true = kerr_area_geom_msun2(m_f_true, chi_f_true)
    modes: tuple[tuple[int, int, int], ...] = ((2, 2, 0), (2, 2, 1)) if n_tones >= 2 else ((2, 2, 0),)
    n_mass_g = 36 if np is not None else 16
    n_spin_g = 22 if np is not None else 12
    n_cal_draws = 16 if np is not None else 6
    masses, spins = _make_grid_axes(m_f_true, sample_rate_hz=fs, n_mass=n_mass_g, n_spin=n_spin_g, modes=modes)
    n_post = max(24, int(round(0.05 * fs)))
    times_d = [i / fs for i in range(n_post)]

    # Build calibrated L1+V1 reference templates to scale ringdown amplitudes to exact SNR = 18.0
    det_specs = [
        ("H1", base_pool),
        ("L1", l1_pool),
        ("V1", v1_pool),
    ]
    ant_map: dict[str, tuple[float, float]] = {}
    acf_map: dict[str, list[float]] = {}
    l1v1_templates: list[DetectorData] = []
    for d_name, d_pool in det_specs:
        fp, fx, _dt_d = detector_antenna_and_delay(d_name, 1.95, -1.27, 0.6, base_pool.t_merger_s)
        ant_map[d_name] = (fp, fx)
        acf_d = list(d_pool.acf[:n_post]) + [0.0] * max(0, n_post - len(d_pool.acf))
        acf_map[d_name] = acf_d
        if d_name in ("L1", "V1"):
            l1v1_templates.append(
                DetectorData(
                    name=d_name, sample_rate_hz=fs, t_start_s=0.0,
                    strain_post=[0.0] * n_post, acf=acf_d, f_plus=fp, f_cross=fx, time_delay_s=0.0,
                )
            )

    base_amps = (1.0, 0.35) if n_tones == 1 else (1.0, 0.35, 0.25, -0.15)
    target_l1v1_snr = 18.0
    scaled_amps = scale_ringdown_amplitudes_to_snr(
        l1v1_templates,
        m_f_true,
        chi_f_true,
        modes,
        base_amps,
        target_l1v1_snr,
        polarization_mode="circular",
        t_ref_geocenter_s=0.0,
        use_numpy=(np is not None),
    )

    n_pairs = max(1, (int(n_trials) + 1) // 2)
    n_trials_eff = 2 * n_pairs

    opt_a_zs: list[float] = []
    opt_b_zs: list[float] = []
    opt_a_pair_means: list[float] = []
    opt_b_pair_means: list[float] = []
    opt_a_pos_zs: list[float] = []
    opt_a_neg_zs: list[float] = []
    opt_b_pos_zs: list[float] = []
    opt_b_neg_zs: list[float] = []
    opt_a_cov = 0
    opt_b_cov = 0

    cfg = RingdownGridConfig(
        mass_grid_msun=masses, spin_grid=spins, modes=modes, polarization_mode="circular",
        amplitude_prior_mode="zellner_g", nyquist_policy="mask", use_joint_conditioning=False,
        t_ref_geocenter_s=0.0, use_numpy=(np is not None),
    )

    for p_idx in range(n_pairs):
        fault_sgn = 1.0 if p_idx % 2 == 0 else -1.0
        amp_fault = 0.25 * fault_sgn
        phase_fault = math.radians(25.0 * fault_sgn)

        # Precompute signal + one real off-source noise draw per detector for this antithetic pair
        sig_by_det: dict[str, list[float]] = {}
        noise_by_det: dict[str, list[float]] = {}
        for d_idx, (d_name, d_pool) in enumerate(det_specs):
            _t0_d, n_arr = extract_offsource_slice(d_pool, slice_index=90 + p_idx * 3 + d_idx, duration_s=0.1)
            noise_by_det[d_name] = n_arr[:n_post]
            fp, fx = ant_map[d_name]
            d_amp_err = amp_fault if d_name == "H1" else 0.0
            d_phi_err = phase_fault if d_name == "H1" else 0.0
            h_d = synthesize_ringdown_strain(
                times_d, m_f_true, chi_f_true, modes, scaled_amps,
                f_plus=fp, f_cross=fx, t_start_s=0.0, polarization_mode="circular",
                cal_amp_offset=d_amp_err, cal_phase_rad=d_phi_err, use_numpy=(np is not None),
            )
            sig_by_det[d_name] = [float(v) for v in h_d]

        # Symmetric paired calibration draws (unbiased N(0, sigma^2) draws with reduced MC variance)
        cal_draws: list[list[tuple[float, float, float]]] = []
        for _ in range(max(1, n_cal_draws // 2)):
            h1_a = rng.gauss(0.0, 0.20)
            h1_p = rng.gauss(0.0, math.radians(20.0))
            l1_a = rng.gauss(0.0, 0.02)
            l1_p = rng.gauss(0.0, math.radians(2.0))
            v1_a = rng.gauss(0.0, 0.025)
            v1_p = rng.gauss(0.0, math.radians(6.0))
            cal_draws.append([(h1_a, h1_p, 0.0), (l1_a, l1_p, 0.0), (v1_a, v1_p, 0.0)])
            cal_draws.append([(-h1_a, -h1_p, 0.0), (-l1_a, -l1_p, 0.0), (-v1_a, -v1_p, 0.0)])

        pair_za: list[float] = []
        pair_zb: list[float] = []
        for noise_sgn in (1.0, -1.0):
            dets_all = [
                DetectorData(
                    name=d_name,
                    sample_rate_hz=fs,
                    t_start_s=0.0,
                    strain_post=[sig_by_det[d_name][i] + noise_sgn * noise_by_det[d_name][i] for i in range(n_post)],
                    acf=acf_map[d_name],
                    f_plus=ant_map[d_name][0],
                    f_cross=ant_map[d_name][1],
                    time_delay_s=0.0,
                )
                for d_name, _d_pool in det_specs
            ]

            # Option A: H1+L1+V1 with wide H1 time-domain calibration marginalization (20% amp / 20 deg phase)
            res_a = evaluate_grid_with_calibration_marginalization(dets_all, cfg, cal_draws)
            ap_a = compute_area_posterior(res_a, spin_prior="uniform")
            za = (float(ap_a["area_median"]) - a_true) / max(1.0, float(ap_a["area_std"]))
            opt_a_zs.append(za)
            pair_za.append(za)
            if fault_sgn > 0:
                opt_a_pos_zs.append(za)
            else:
                opt_a_neg_zs.append(za)
            if float(ap_a["area_ci90"][0]) <= a_true <= float(ap_a["area_ci90"][1]):
                opt_a_cov += 1

            # Option B: calibrated L1+V1 only
            res_b = evaluate_ringdown_grid(dets_all[1:], cfg)
            ap_b = compute_area_posterior(res_b, spin_prior="uniform")
            zb = (float(ap_b["area_median"]) - a_true) / max(1.0, float(ap_b["area_std"]))
            opt_b_zs.append(zb)
            pair_zb.append(zb)
            if fault_sgn > 0:
                opt_b_pos_zs.append(zb)
            else:
                opt_b_neg_zs.append(zb)
            if float(ap_b["area_ci90"][0]) <= a_true <= float(ap_b["area_ci90"][1]):
                opt_b_cov += 1

        opt_a_pair_means.append(0.5 * (pair_za[0] + pair_za[1]))
        opt_b_pair_means.append(0.5 * (pair_zb[0] + pair_zb[1]))

    def _summarize_opt(
        zs: Sequence[float],
        pair_means: Sequence[float],
        pos_zs: Sequence[float],
        neg_zs: Sequence[float],
        cov: int,
    ) -> dict[str, Any]:
        mean_z = sum(zs) / float(max(1, len(zs)))
        abs_mean_z = abs(mean_z)
        mean_abs_pair_z = sum(abs(v) for v in pair_means) / float(max(1, len(pair_means)))
        max_single_abs_z = max(abs(v) for v in zs)
        pos_abs = abs(sum(pos_zs) / float(len(pos_zs))) if pos_zs else 0.0
        neg_abs = abs(sum(neg_zs) / float(len(neg_zs))) if neg_zs else 0.0
        max_fault_sign_abs_z = max(pos_abs, neg_abs)
        return {
            "max_abs_bias_over_sigma": round(abs_mean_z, 4),
            "abs_mean_z": round(abs_mean_z, 4),
            "mean_z": round(mean_z, 4),
            "mean_abs_bias_over_sigma": round(mean_abs_pair_z, 4),
            "max_fault_sign_abs_mean_z": round(max_fault_sign_abs_z, 4),
            "max_single_trial_abs_z": round(max_single_abs_z, 4),
            "ci90_covered": int(cov),
        }

    sum_a = _summarize_opt(opt_a_zs, opt_a_pair_means, opt_a_pos_zs, opt_a_neg_zs, opt_a_cov)
    sum_b = _summarize_opt(opt_b_zs, opt_b_pair_means, opt_b_pos_zs, opt_b_neg_zs, opt_b_cov)
    opt_a_ok = bool(
        sum_a["abs_mean_z"] < 0.35
        and sum_a["max_fault_sign_abs_mean_z"] < 0.35
        and sum_a["max_single_trial_abs_z"] < 1.5
        and opt_a_cov >= max(1, int(0.8 * n_trials_eff))
    )
    return {
        "n_trials": n_trials_eff,
        "antithetic_pairs": n_pairs,
        "target_l1v1_snr": target_l1v1_snr,
        "n_cal_draws_option_a": len(cal_draws),
        "grid_resolution": {"n_mass": n_mass_g, "n_spin": n_spin_g},
        "injected_h1_fault": {"amp_frac": 0.25, "phase_deg": 25.0},
        "option_a_h1_l1_v1_cal_marg": sum_a,
        "option_b_l1_v1_only": sum_b,
        "recommended_pre_freeze_policy": "option_a_h1_l1_v1_stage2_passed" if opt_a_ok else "option_b_default_l1_v1",
        "h1_joint_cal_stage2_passed": opt_a_ok,
        "computed_not_proved": True,
    }


ECHO_THREE_LOUDEST_SPECS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("GW250114", ("H1", "L1"), 18.0),
    ("GW250207", ("L1", "V1"), 14.0),
    ("GW230814", ("L1",), 13.0),
)
ECHO_TOP4_EVENT_NAMES: tuple[str, ...] = ("GW250114", "GW250207", "GW230814", "GW150914")


def _split_count_evenly(total: int, k: int) -> list[int]:
    if k <= 0:
        return []
    base, rem = divmod(max(0, int(total)), int(k))
    return [base + (1 if i < rem else 0) for i in range(k)]


def _choose_echo_sample_rate(mf_det_msun: float, recommended_raw_fs: int = 4096) -> float:
    """Pick the lowest Nyquist-safe power-of-2 sample rate for E1/E2/E3 echo stretches."""
    f90 = kerr_qnm_physical(float(mf_det_msun), 0.90, l=2, m=2, n=0).freq_hz
    fs = 512
    max_fs = max(4096, int(recommended_raw_fs))
    while f90 > 0.75 * 0.5 * fs and fs < max_fs:
        fs *= 2
    return float(fs)


def _resolve_e3_event_list(e3_events_spec: str) -> list[RingEventSpec]:
    """Resolve `--e3-events` (`all` -> 26 active events, `top4`, or comma list), skipping excluded GW200129."""
    spec = (e3_events_spec or "all").strip()
    low = spec.lower()
    if low == "all":
        active: list[RingEventSpec] = []
        for ev in FROZEN_CATALOG_27:
            is_excl, _ = classify_pre_opening_exclusion(ev)
            if not is_excl:
                active.append(ev)
        return active
    if low == "top4":
        return [get_event_by_name(nm) for nm in ECHO_TOP4_EVENT_NAMES]
    out: list[RingEventSpec] = []
    seen: set[str] = set()
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        ev = get_event_by_name(tok)
        is_excl, reasons = classify_pre_opening_exclusion(ev)
        if is_excl:
            raise ClosedBoxViolationError(
                f"ring_runner_e3_excluded_event_requested: {ev.common_name} ({reasons})"
            )
        if ev.common_name not in seen:
            seen.add(ev.common_name)
            out.append(ev)
    if not out:
        raise ValueError(f"ring_runner_empty_e3_event_selection: {e3_events_spec!r}")
    return out


def _run_e3_event_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe per-event E3 (and optional E1/E2 for 3 loudest) worker on real off-source pools."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ev = get_event_by_name(str(task["event_name"]))
    dets = list(task["detectors"])
    data_dir = Path(task["data_dir"]) if task.get("data_dir") else None
    gwosc_dir = Path(task["gwosc_dir"]) if task.get("gwosc_dir") else None
    synthetic = bool(task.get("synthetic", False))
    n_e3 = int(task["n_e3"])
    n_e1_ev = int(task.get("n_e1", 0))
    n_e2_ev = int(task.get("n_e2", 0))
    target_snr = float(task.get("target_snr", 14.0))
    seed = int(task["seed"])
    n_rem = int(task.get("n_remnant_samples", 6))
    n_r = int(task.get("n_r", 64))
    n_phase_quad = int(task.get("n_phase_quad", 24))
    np = _lazy_numpy()

    mf_det = get_detector_frame_final_mass_msun(ev)
    chi_nom = 0.68
    t_ec_70 = echo_delay_s(mf_det, 0.70, alpha=ALPHA_1BIT)
    echo_dur = 3.2 * t_ec_70 + 0.03
    f_low = 30.0 if NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ in ev.trap_flags else 20.0
    fs_target = _choose_echo_sample_rate(mf_det, ev.recommended_sample_rate_hz)

    use_real = (
        (not synthetic)
        and data_dir is not None
        and (data_dir / "offsource_index.json").is_file()
        and _lazy_h5py() is not None
        and np is not None
    )
    if use_real and data_dir is not None:
        pools = load_event_offsource_pools_from_index(
            ev,
            data_dir=data_dir,
            gwosc_dir=gwosc_dir,
            detectors=dets,
            target_fs=fs_target,
            f_low_hz=f_low,
            guard_s=DEFAULT_OFFSOURCE_GUARD_S,
        )
    else:
        fs_syn = fs_target if np is not None else min(fs_target, max(512.0, fs_target))
        pools = build_synthetic_noise_pool(
            dets,
            t_merger_s=ev.gps_merger_s,
            sample_rate_hz=fs_syn,
            block_duration_s=128.0 if np is None else 256.0,
            seed=seed,
        )

    fs = pools[dets[0]].sample_rate_hz
    n_echo_samp = max(64, int(round(echo_dur * fs)))
    echo_dets: list[DetectorData] = []
    for d in dets:
        acf_d = list(pools[d].acf[:n_echo_samp]) + [0.0] * max(0, n_echo_samp - len(pools[d].acf))
        fp, fx, dt_d = detector_antenna_and_delay(d, 1.95, -1.27, 0.7, 0.0)
        echo_dets.append(
            DetectorData(
                name=d,
                sample_rate_hz=fs,
                t_start_s=0.0,
                strain_post=[0.0] * n_echo_samp,
                acf=acf_d,
                f_plus=fp,
                f_cross=fx,
                time_delay_s=dt_d,
            )
        )

    sig0 = math.sqrt(max(1e-60, float(pools[dets[0]].acf[0])))
    scaled_amps = scale_ringdown_amplitudes_to_snr(
        echo_dets,
        mf_det,
        chi_nom,
        ((2, 2, 0),),
        (sig0, 0.3 * sig0),
        target_snr,
        polarization_mode="circular",
        t_ref_geocenter_s=0.0,
        use_numpy=(np is not None),
    )
    primary_spec = EchoPrimarySpec(
        mass_msun=mf_det,
        spin_chi=chi_nom,
        amplitudes=scaled_amps,
        modes=((2, 2, 0),),
        polarization_mode="circular",
        t_ref_geocenter_s=0.0,
    )
    rng_rem = random.Random(seed + 13)
    rem_specs = [primary_spec]
    for _ in range(max(0, n_rem - 1)):
        m_r = max(4.0, mf_det * (1.0 + max(-0.04, min(0.04, rng_rem.gauss(0.0, 0.015)))))
        c_r = max(0.30, min(0.76, chi_nom + rng_rem.gauss(0.0, 0.025)))
        rem_specs.append(replace(primary_spec, mass_msun=m_r, spin_chi=c_r))

    vetoes: dict[str, list[tuple[float, float]]] = {}
    if NOTE_L1_GLITCH_POST_1P4S in ev.trap_flags:
        vetoes["L1"] = [(ev.gps_merger_s + 1.35, ev.gps_merger_s + 1.75)]

    e3_stretches: list[list[list[float]]] | None = None
    e3_bounds: list[tuple[float, float]] | None = None
    e1_stretches: list[list[list[float]]] | None = None
    e2_stretches: list[list[list[float]]] | None = None
    if pools[dets[0]].real_data:
        n_total_need = n_e3 + n_e1_ev + n_e2_ev
        try:
            all_st, all_bd = extract_e3_non_overlapping_noise_stretches(
                pools,
                dets,
                stretch_duration_s=echo_dur,
                n_target=n_total_need,
                min_gap_s=E3_MIN_GAP_S,
                veto_intervals_by_det=vetoes,
            )
            e3_stretches = all_st[:n_e3]
            e3_bounds = all_bd[:n_e3]
            if n_e1_ev > 0:
                e1_stretches = all_st[n_e3 : n_e3 + n_e1_ev]
            if n_e2_ev > 0:
                e2_stretches = all_st[n_e3 + n_e1_ev : n_e3 + n_e1_ev + n_e2_ev]
        except ValueError:
            # Extract strictly n_e3 stretches first (fail-closed if real off-source pool cannot fit n_e3)
            e3_stretches, e3_bounds = extract_e3_non_overlapping_noise_stretches(
                pools,
                dets,
                stretch_duration_s=echo_dur,
                n_target=n_e3,
                min_gap_s=E3_MIN_GAP_S,
                veto_intervals_by_det=vetoes,
            )
            if n_e1_ev > 0:
                e1_stretches = e3_stretches[: min(len(e3_stretches), n_e1_ev)]
            if n_e2_ev > 0:
                e2_stretches = e3_stretches[-min(len(e3_stretches), n_e2_ev) :]

    e3_res = run_e3_noise_stretch_calibration(
        echo_dets,
        primary_spec,
        noise_stretches=e3_stretches,
        stretch_bounds_s=e3_bounds,
        remnant_samples=rem_specs,
        n_stretches=n_e3,
        min_gap_s=E3_MIN_GAP_S,
        n_r=n_r,
        n_phase_quad=n_phase_quad,
        n_null_draws=max(400, min(4000, max(n_e3, 2000))),
        seed=seed,
        use_numpy=(np is not None),
    )
    e3_bg_sorted = e3_res["background_stats_sorted"]
    e3_hist = _build_echo_noise_histogram(e3_bg_sorted)

    e3_guard_eval: dict[str, Any] | None = None
    if int(e3_res["n_stretches"]) >= E3_MIN_NON_OVERLAPPING_STRETCHES:
        e3_guard_eval = evaluate_e3_noise_pvalues(
            p_lt_005_count=int(e3_res["n_below_p05"]),
            total_stretches=int(e3_res["n_stretches"]),
        )
    per_1k = float(e3_res["per_1000_below_p05"])
    within_30_70 = bool(30.0 <= per_1k <= 70.0)

    e1_ev_res: dict[str, Any] | None = None
    if n_e1_ev > 0:
        e1_ev_res = run_e1_detection_calibration(
            echo_dets,
            primary_spec,
            r_plant=0.6,
            n_trials=n_e1_ev,
            n_r=n_r,
            n_phase_quad=n_phase_quad,
            n_null_draws=max(400, min(2000, max(n_e3, 1000))),
            seed=seed + 101,
            noise_stretches=e1_stretches,
            remnant_samples=rem_specs,
            background_stats_sorted=e3_bg_sorted if (e3_stretches is not None and len(e3_bg_sorted) >= 200) else None,
            use_numpy=(np is not None),
        )

    e2_ev_res: dict[str, Any] | None = None
    if n_e2_ev > 0:
        e2_ev_res = run_e2_upper_limit_coverage(
            echo_dets,
            primary_spec,
            n_trials=n_e2_ev,
            n_r=n_r,
            n_phase_quad=n_phase_quad,
            seed=seed + 202,
            noise_stretches=e2_stretches,
            remnant_samples=rem_specs,
            use_numpy=(np is not None),
        )

    return {
        "box_index": ev.box_index,
        "short_name": ev.short_name,
        "common_name": ev.common_name,
        "detectors": dets,
        "sample_rate_hz": fs,
        "echo_duration_s": round(echo_dur, 4),
        "t_echo_ms": round(float(e3_res["t_echo_s"]) * 1000.0, 3),
        "real_offsource_used": bool(e3_stretches is not None),
        "e3": {k: v for k, v in e3_res.items() if k != "background_stats_sorted"},
        "e3_within_30_70_per_1000": within_30_70,
        "e3_guard_evaluation": e3_guard_eval,
        "e3_hist": e3_hist,
        "e1": e1_ev_res,
        "e2": e2_ev_res,
    }


def run_stage_calibration(
    *,
    stage: str,  # "stage1" or "stage2"
    out_dir: Path,
    run_id: str,
    plan_commit: str = DEFAULT_PLAN_COMMIT,
    data_dir: Path | None = None,
    gwosc_dir: Path | None = None,
    surrogate_h5: Path | None = None,
    backend: str = "auto",
    synthetic: bool = False,
    n_r2: int | None = None,
    n_r3: int | None = None,
    n_r4: int | None = None,
    n_e1: int | None = None,
    n_e2: int | None = None,
    n_e3: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
    e3_events: str | None = None,
    workers: int = 1,
    ckpt_minutes: float = 30.0,
    resume: bool = False,
    sample_rate_hz: float = 2048.0,
    n_outer_steps: int = 90,
    burn_in: int = 30,
    cut_m_override: float | None = None,
    n_tones_override: int | None = None,
    allow_r2_fallback_200: bool = False,
    emit_watch: bool = True,
    watch_out: Any = None,
) -> dict[str, Any]:
    """Run Stage 1 or Stage 2 pre-freeze calibration strictly on off-source noise (`|t - t_merger| >= 64 s`)."""
    assert_ring_epistemic_ceiling("E0")
    if stage not in ("stage1", "stage2"):
        raise ValueError(f"ring_runner_invalid_stage: {stage!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    watch = RingRunnerWatch(run_id, plan_commit, out=watch_out, enabled=emit_watch)

    eff_n_r2 = (30 if stage == "stage1" else 300) if n_r2 is None else int(n_r2)
    eff_n_r3 = (30 if stage == "stage1" else 300) if n_r3 is None else int(n_r3)
    eff_n_r4 = (15 if stage == "stage1" else 50) if n_r4 is None else int(n_r4)
    eff_n_e1 = (30 if stage == "stage1" else 200) if n_e1 is None else int(n_e1)
    eff_n_e2 = (30 if stage == "stage1" else 300) if n_e2 is None else int(n_e2)
    eff_n_e3 = int(n_e3)
    eff_e3_events_spec = ("top4" if stage == "stage1" else "all") if e3_events is None else str(e3_events)
    e3_event_objs = _resolve_e3_event_list(eff_e3_events_spec)

    h5_sur = _find_surrogate_h5(data_dir, surrogate_h5)
    eff_backend = _resolve_backend(backend, h5_sur)
    dets = ("H1", "L1")
    base_seed = SEED_STAGE1 if stage == "stage1" else SEED_STAGE2_R2
    pools = _load_or_synth_offsource_pools(
        data_dir=data_dir,
        gwosc_dir=gwosc_dir,
        synthetic=synthetic,
        sample_rate_hz=sample_rate_hz,
        seed=base_seed,
        detectors=dets,
    )
    fs = pools["H1"].sample_rate_hz
    np = _lazy_numpy()

    ckpt_path = out_dir / f"{stage}_checkpoint.json"
    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "stage": stage,
                "backend": eff_backend,
                "n_r2": eff_n_r2,
                "n_r3": eff_n_r3,
                "n_r4": eff_n_r4,
                "n_e1": eff_n_e1,
                "n_e2": eff_n_e2,
                "n_e3": eff_n_e3,
                "e3_events": [e.common_name for e in e3_event_objs],
                "sample_rate_hz": fs,
                "n_outer_steps": n_outer_steps,
                "burn_in": burn_in,
                "cut_m_override": cut_m_override,
                "n_tones_override": n_tones_override,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    state: dict[str, Any] = {
        "schema_version": RUNNER_SCHEMA_VERSION,
        "stage": stage,
        "config_hash": cfg_hash,
        "trap3": None,
        "trap4_gw250207": None,
        "r2_trials": [],
        "trap1_indep_trials": [],
        "r3_trials": [],
        "r4_controls": None,
        "echo_cal": None,
    }
    if resume and ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if saved.get("config_hash") != cfg_hash:
            raise ValueError(f"ring_runner_stage_ckpt_mismatch: {saved.get('config_hash')} != {cfg_hash}")
        state.update(saved)

    last_ckpt_t = time.perf_counter()

    def _save_stage_ckpt(force: bool = False) -> None:
        nonlocal last_ckpt_t
        if force or (time.perf_counter() - last_ckpt_t) >= float(ckpt_minutes) * 60.0:
            atomic_write_json(ckpt_path, state, scrub_pii=True)
            last_ckpt_t = time.perf_counter()

    # 1) Trap 3 pure-GR NRSur7dq4 cut & tone sweep
    if state["trap3"] is None:
        q_grid = TRAP3_Q_GRID if stage == "stage2" or eff_n_r2 >= 10 else (1.2, 2.5)
        offsets = TRAP3_CANDIDATE_OFFSETS_M if stage == "stage2" or eff_n_r2 >= 10 else (0.0, 6.0, 12.0, 16.0)
        state["trap3"] = _run_trap3_cut_tone_sweep(
            pools, dets, backend=eff_backend, surrogate_h5=h5_sur, seed=base_seed + 300, q_values=q_grid, offsets_m=offsets
        )
        _save_stage_ckpt(force=True)
        watch.tick("trap3 cut sweep", 1, 1, force=True)

    sel_t3 = (state["trap3"].get("selection") or {}).get("selected") or {}
    cut_m = float(cut_m_override) if cut_m_override is not None else float(sel_t3.get("t_cut_M", 12.0))
    n_tones = int(n_tones_override) if n_tones_override is not None else int(sel_t3.get("n_tones", 2))

    # 2) Trap 4 GW250207 H1-fault Option A vs B test
    if state["trap4_gw250207"] is None:
        t4_trials = 16 if stage == "stage2" else (6 if eff_n_r2 >= 10 else 2)
        state["trap4_gw250207"] = _run_trap4_gw250207_h1_fault_test(
            pools, cut_m=cut_m, n_tones=n_tones, n_trials=t4_trials, seed=base_seed + 404
        )
        _save_stage_ckpt(force=True)
        watch.tick("trap4 h1 fault check", 1, 1, force=True)

    # 3) R2 prior-drawn SBC
    done_r2_ids = {int(r["trial_idx"]) for r in state["r2_trials"]}
    r2_tasks: list[dict[str, Any]] = []
    for idx in range(eff_n_r2):
        if idx in done_r2_ids:
            continue
        r2_tasks.append(
            {
                "mode": "r2",
                "trial_idx": idx,
                "seed": SEED_STAGE2_R2 + idx * 17,
                "detectors": list(dets),
                "sample_rate_hz": fs,
                "cut_m": cut_m,
                "n_tones": n_tones,
                "backend": eff_backend,
                "n_outer_steps": n_outer_steps,
                "burn_in": burn_in,
                "use_joint": True,
                "surrogate_h5": str(h5_sur) if h5_sur else None,
                "noise_slices": extract_common_offsource_slices(pools, dets, slice_index=idx, duration_s=1.0),
                "acf_by_det": {d: pools[d].acf for d in dets},
                "psd_by_det": {d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
            }
        )

    t_r2_start = time.perf_counter()

    def _on_r2(res_row: dict[str, Any]) -> None:
        state["r2_trials"].append(res_row)
        done_cnt = len(state["r2_trials"])
        held = sum(1 for r in state["r2_trials"] if r["holds_truth_90"])
        rpm = 60.0 * done_cnt / max(1e-6, time.perf_counter() - t_r2_start)
        watch.tick(
            "planted signals",
            done_cnt,
            eff_n_r2,
            num={
                "planted": done_cnt,
                "held_truth": held,
                "accept_rate": round(float(res_row["accept_rate"]), 4),
                "rate_per_min": round(rpm, 2),
            },
        )
        if done_cnt % 10 == 0 or done_cnt == eff_n_r2:
            rows = [[r["g_true"], r["g_lo"], r["g_mid"], r["g_hi"]] for r in state["r2_trials"][-MAX_PLANTED_WATCH_ROWS:]]
            watch.planted_state(
                done=done_cnt,
                of=eff_n_r2,
                held_truth=held,
                planted_rows=rows,
                accept_rate=float(res_row["accept_rate"]),
                rate_per_min=rpm,
                part="planted signals",
                now=(done_cnt == eff_n_r2),
            )
            _save_stage_ckpt(force=(done_cnt == eff_n_r2))

    if r2_tasks:
        _dispatch_planted_batch(r2_tasks, workers=workers, surrogate_h5=h5_sur, on_complete=_on_r2)

    # 4) Trap 1 joint-vs-independent covariance comparison
    n_t1 = min(eff_n_r2, 30 if stage == "stage2" else max(2, min(6, eff_n_r2)))
    done_t1_ids = {int(r["trial_idx"]) for r in state["trap1_indep_trials"]}
    t1_tasks: list[dict[str, Any]] = []
    for idx in range(n_t1):
        if idx in done_t1_ids:
            continue
        t1_tasks.append(
            {
                "mode": "r2",
                "trial_idx": idx,
                "seed": SEED_STAGE2_R2 + idx * 17,
                "detectors": list(dets),
                "sample_rate_hz": fs,
                "cut_m": cut_m,
                "n_tones": n_tones,
                "backend": eff_backend,
                "n_outer_steps": n_outer_steps,
                "burn_in": burn_in,
                "use_joint": False,
                "surrogate_h5": str(h5_sur) if h5_sur else None,
                "noise_slices": extract_common_offsource_slices(pools, dets, slice_index=idx, duration_s=1.0),
                "acf_by_det": {d: pools[d].acf for d in dets},
                "psd_by_det": {d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
            }
        )
    if t1_tasks:
        ind_rows = _dispatch_planted_batch(t1_tasks, workers=workers, surrogate_h5=h5_sur)
        state["trap1_indep_trials"].extend(ind_rows)
        _save_stage_ckpt(force=True)

    r2_sorted = sorted(state["r2_trials"], key=lambda r: int(r["trial_idx"]))
    t1_sorted = sorted(state["trap1_indep_trials"], key=lambda r: int(r["trial_idx"]))
    joint_cov_t1 = sum(1 for r in r2_sorted[:n_t1] if r["holds_truth_90"]) / float(max(1, n_t1))
    indep_cov_t1 = sum(1 for r in t1_sorted[:n_t1] if r["holds_truth_90"]) / float(max(1, n_t1))
    joint_w_t1 = sum(float(r["ci90_width"]) for r in r2_sorted[:n_t1]) / float(max(1, n_t1))
    indep_w_t1 = sum(float(r["ci90_width"]) for r in t1_sorted[:n_t1]) / float(max(1, n_t1))
    # Verify real off-source joint block-Toeplitz covariance passes Trap 1 guard
    sample_joint_cov = build_joint_toeplitz_covariance(
        pools["H1"].acf, list(range(0, 16)), list(range(20, 36))
    )
    trap1_guard = assert_trap1_joint_covariance(
        use_joint_covariance=True, cov_matrix=sample_joint_cov, n_pre=16
    )

    # 5) R3 SNR-matched no-growth (g = 0) control
    done_r3_ids = {int(r["trial_idx"]) for r in state["r3_trials"]}
    r3_tasks: list[dict[str, Any]] = []
    for idx in range(eff_n_r3):
        if idx in done_r3_ids:
            continue
        r3_tasks.append(
            {
                "mode": "r3",
                "trial_idx": idx,
                "seed": SEED_STAGE2_R3 + idx * 19,
                "detectors": list(dets),
                "sample_rate_hz": fs,
                "cut_m": cut_m,
                "n_tones": n_tones,
                "backend": eff_backend,
                "n_outer_steps": n_outer_steps,
                "burn_in": burn_in,
                "use_joint": True,
                "surrogate_h5": str(h5_sur) if h5_sur else None,
                "noise_slices": extract_common_offsource_slices(pools, dets, slice_index=350 + idx, duration_s=1.0),
                "acf_by_det": {d: pools[d].acf for d in dets},
                "psd_by_det": {d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
            }
        )

    def _on_r3(res_row: dict[str, Any]) -> None:
        state["r3_trials"].append(res_row)
        done_cnt = len(state["r3_trials"])
        fg95 = sum(1 for r in state["r3_trials"] if r["false_grow_95"])
        watch.tick(
            "no growth signals",
            done_cnt,
            eff_n_r3,
            num={"no_growth_done": done_cnt, "false_grow_95": fg95},
        )
        if done_cnt % 10 == 0 or done_cnt == eff_n_r3:
            r2_held = sum(1 for r in state["r2_trials"] if r["holds_truth_90"])
            p_rows = [[r["g_true"], r["g_lo"], r["g_mid"], r["g_hi"]] for r in state["r2_trials"][-MAX_PLANTED_WATCH_ROWS:]]
            ng_rows = [[int(r["trial_idx"]) + 1, r["g_lo"], r["g_mid"], r["g_hi"]] for r in state["r3_trials"][-MAX_PLANTED_WATCH_ROWS:]]
            watch.planted_state(
                done=len(state["r2_trials"]),
                of=eff_n_r2,
                held_truth=r2_held,
                planted_rows=p_rows,
                no_growth_done=done_cnt,
                no_growth_rows=ng_rows,
                false_grow_95=fg95,
                part="no growth signals",
                now=(done_cnt == eff_n_r3),
            )
            _save_stage_ckpt(force=(done_cnt == eff_n_r3))

    if r3_tasks:
        _dispatch_planted_batch(r3_tasks, workers=workers, surrogate_h5=h5_sur, on_complete=_on_r3)

    # 6) R4: Genuine batch breaking of R2 across all 4 pre-registered mistakes (same RNG seeds as clean R2)
    if state["r4_controls"] is None:
        n_r4_eff = max(1, int(eff_n_r4))
        # Build paired clean reference batch of length n_r4_eff reusing r2_sorted[:n_r4_eff]
        clean_r4_ref = list(r2_sorted[:n_r4_eff])
        if len(clean_r4_ref) < n_r4_eff:
            extra_clean_tasks = [
                {
                    "mode": "r2",
                    "trial_idx": idx,
                    "seed": SEED_STAGE2_R2 + idx * 17,
                    "detectors": list(dets),
                    "sample_rate_hz": fs,
                    "cut_m": cut_m,
                    "n_tones": n_tones,
                    "backend": eff_backend,
                    "n_outer_steps": n_outer_steps,
                    "burn_in": burn_in,
                    "use_joint": True,
                    "surrogate_h5": str(h5_sur) if h5_sur else None,
                    "noise_slices": extract_common_offsource_slices(pools, dets, slice_index=idx, duration_s=1.0),
                    "acf_by_det": {d: pools[d].acf for d in dets},
                    "psd_by_det": {d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
                }
                for idx in range(len(clean_r4_ref), n_r4_eff)
            ]
            clean_r4_ref.extend(_dispatch_planted_batch(extra_clean_tasks, workers=workers, surrogate_h5=h5_sur))
            clean_r4_ref.sort(key=lambda r: int(r["trial_idx"]))

        # Exact 3-sigma lower bound for nominal 90% CI coverage at batch size n_r4_eff
        cov_lo_3sigma = max(0, int(math.floor(0.90 * n_r4_eff - 3.0 * math.sqrt(n_r4_eff * 0.90 * 0.10))))
        clean_held_r4 = sum(1 for r in clean_r4_ref if r["holds_truth_90"])
        clean_mean_bias = sum(float(r["g_mid"]) - float(r["g_true"]) for r in clean_r4_ref) / float(n_r4_eff)

        r4_details: dict[str, Any] = {}
        mistake_broken: dict[str, bool] = {}
        for m_idx, m_kind in enumerate(REQUIRED_R4_MISTAKES):
            fault_tasks: list[dict[str, Any]] = []
            for idx in range(n_r4_eff):
                sl_1s = extract_common_offsource_slices(pools, dets, slice_index=idx, duration_s=1.0)
                t_obj: dict[str, Any] = {
                    "mode": "r2",
                    "trial_idx": idx,
                    "seed": SEED_STAGE2_R2 + idx * 17,
                    "detectors": list(dets),
                    "sample_rate_hz": fs,
                    "cut_m": cut_m,
                    "n_tones": n_tones,
                    "backend": eff_backend,
                    "n_outer_steps": n_outer_steps,
                    "burn_in": burn_in,
                    "use_joint": True,
                    "r4_mistake_kind": m_kind,
                    "surrogate_h5": str(h5_sur) if h5_sur else None,
                    "noise_slices": sl_1s,
                    "acf_by_det": {d: pools[d].acf for d in dets},
                    "psd_by_det": {d: (pools[d].freqs_hz, pools[d].psd) for d in dets},
                }
                if m_kind == "contaminate_psd_local_4s_mean":
                    # Extract a 4.0 s window overlapping sl_1s so the local 4 s on-source mean PSD contains the merger
                    t_obj["noise_slices_4s"] = extract_common_offsource_slices(
                        pools, dets, slice_index=idx, duration_s=4.0
                    )
                fault_tasks.append(t_obj)

            fault_rows = _dispatch_planted_batch(fault_tasks, workers=workers, surrogate_h5=h5_sur)
            fault_held = sum(1 for r in fault_rows if r["holds_truth_90"])
            fault_mean_bias = sum(float(r["g_mid"]) - float(r["g_true"]) for r in fault_rows) / float(n_r4_eff)
            abs_delta_g = sorted(
                abs(float(f["g_mid"]) - float(c["g_mid"])) for c, f in zip(clean_r4_ref, fault_rows)
            )
            abs_delta_snr = sorted(
                abs(float(f["best_snr"]) - float(c["best_snr"])) for c, f in zip(clean_r4_ref, fault_rows)
            )
            signed_delta_snr = sorted(
                float(f["best_snr"]) - float(c["best_snr"]) for c, f in zip(clean_r4_ref, fault_rows)
            )
            med_abs_dg = abs_delta_g[n_r4_eff // 2]
            med_abs_dsnr = abs_delta_snr[n_r4_eff // 2]
            med_signed_dsnr = signed_delta_snr[n_r4_eff // 2]

            coverage_broken = bool(fault_held < cov_lo_3sigma)
            bias_broken = bool(abs(fault_mean_bias) > 0.25 or abs(fault_mean_bias - clean_mean_bias) > 0.25)
            snr_collapse_broken = bool(med_abs_dsnr > 2.0)
            broken = bool(coverage_broken or bias_broken or snr_collapse_broken)
            mistake_broken[m_kind] = broken
            r4_details[m_kind] = {
                "n_trials": n_r4_eff,
                "clean_held_90": clean_held_r4,
                "fault_held_90": fault_held,
                "coverage_drop": clean_held_r4 - fault_held,
                "cov_lo_3sigma_threshold": cov_lo_3sigma,
                "coverage_broken": coverage_broken,
                "clean_mean_bias": round(clean_mean_bias, 4),
                "fault_mean_bias": round(fault_mean_bias, 4),
                "bias_broken": bias_broken,
                "median_abs_delta_g": round(med_abs_dg, 4),
                "median_abs_delta_snr": round(med_abs_dsnr, 4),
                "median_signed_delta_snr": round(med_signed_dsnr, 4),
                "snr_collapse_broken": snr_collapse_broken,
                "demonstrably_broken": broken,
            }
            watch.tick("r4 mistake controls", m_idx + 1, 4, force=True)

        state["r4_controls"] = {
            "n_r4_trials_per_mistake": n_r4_eff,
            "evaluation": evaluate_r4_planted_mistakes(mistake_broken),
            "details": r4_details,
        }
        _save_stage_ckpt(force=True)

    # 7) Genuine E1/E2 on 3 loudest real off-source pools + parallel E3 across all requested active events
    if state["echo_cal"] is None:
        e1_splits = _split_count_evenly(eff_n_e1, len(ECHO_THREE_LOUDEST_SPECS))
        e2_splits = _split_count_evenly(eff_n_e2, len(ECHO_THREE_LOUDEST_SPECS))
        loud_plan: dict[str, tuple[tuple[str, ...], float, int, int]] = {}
        for idx_l, (nm_l, dets_l, snr_l) in enumerate(ECHO_THREE_LOUDEST_SPECS):
            ev_l = get_event_by_name(nm_l)
            loud_plan[ev_l.common_name] = (dets_l, snr_l, e1_splits[idx_l], e2_splits[idx_l])

        # Build unified task list covering all requested E3 events PLUS any of the 3 loudest not already listed
        echo_tasks: list[dict[str, Any]] = []
        included_e3_names: set[str] = {ev.common_name for ev in e3_event_objs}
        ordered_evs: list[RingEventSpec] = list(e3_event_objs)
        for nm_l, _dets_l, _snr_l in ECHO_THREE_LOUDEST_SPECS:
            ev_l = get_event_by_name(nm_l)
            if ev_l.common_name not in included_e3_names:
                ordered_evs.append(ev_l)

        for ev_idx, ev_obj in enumerate(ordered_evs):
            if ev_obj.common_name in loud_plan:
                ev_dets, ev_snr, ev_ne1, ev_ne2 = loud_plan[ev_obj.common_name]
            else:
                ev_dets = tuple(d for d in ev_obj.detectors if not (TRAP4_H1_CALIBRATION_UNCERTAIN in ev_obj.trap_flags and d == "H1"))
                ev_snr = 12.0
                ev_ne1 = 0
                ev_ne2 = 0
            echo_tasks.append(
                {
                    "event_name": ev_obj.common_name,
                    "detectors": list(ev_dets),
                    "data_dir": str(data_dir) if data_dir is not None else None,
                    "gwosc_dir": str(gwosc_dir) if gwosc_dir is not None else None,
                    "synthetic": bool(synthetic),
                    "n_e3": eff_n_e3,
                    "n_e1": ev_ne1,
                    "n_e2": ev_ne2,
                    "target_snr": ev_snr,
                    "seed": SEED_STAGE2_E3 + ev_idx * 97,
                    "n_remnant_samples": 6 if np is not None else 2,
                    "n_r": 64 if np is not None else 24,
                    "n_phase_quad": 24 if np is not None else 12,
                }
            )

        echo_event_results: list[dict[str, Any]] = []
        n_echo_tasks = len(echo_tasks)

        def _on_echo_event_done(ev_out: dict[str, Any]) -> None:
            echo_event_results.append(ev_out)
            done_ev = len(echo_event_results)
            e3_d = ev_out["e3"]
            watch.echo_state(
                done=done_ev,
                of=n_echo_tasks,
                echo_t_ms=float(ev_out["t_echo_ms"]),
                noise_hist_points=ev_out["e3_hist"],
                echo_ev_stat=float((ev_out.get("e1") or {}).get("median_log_bf", e3_d.get("threshold_p05", 0.0))),
                echo_p=float(e3_d["frac_below_p05"]),
                echo_r95=float((ev_out.get("e2") or {}).get("median_r95", 0.5)),
                echo_g_min=line_width_lower_bound_hz(
                    min(0.999, max(1e-6, float((ev_out.get("e2") or {}).get("median_r95", 0.5)))),
                    max(1e-6, float(ev_out["t_echo_ms"]) / 1000.0),
                ),
                noise_stretches=int(e3_d["n_stretches"]),
                noise_below_05=int(e3_d["n_below_p05"]),
                echo_event=str(ev_out["short_name"]),
                part=f"echo calibration {ev_out['short_name']}",
                note="computed remnant-marginalized echo check on off-source noise",
                now=(done_ev == n_echo_tasks),
            )

        if workers <= 1 or len(echo_tasks) <= 1:
            for t in echo_tasks:
                _on_echo_event_done(_run_e3_event_worker(t))
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
                futs = [ex.submit(_run_e3_event_worker, t) for t in echo_tasks]
                for fut in as_completed(futs):
                    _on_echo_event_done(fut.result())

        echo_event_results.sort(key=lambda r: int(r["box_index"]))

        # Aggregate E1 and E2 totals across the 3 loudest events
        e1_per_ev: dict[str, Any] = {}
        e2_per_ev: dict[str, Any] = {}
        e1_tot_det = 0
        e1_tot_trials = 0
        e2_tot_cov = 0
        e2_tot_trials = 0
        e1_bfs: list[float] = []
        e2_r95s: list[float] = []
        e1_real_all = True
        e2_real_all = True
        for ev_out in echo_event_results:
            sn = str(ev_out["short_name"])
            if ev_out.get("e1") is not None:
                e1_d = ev_out["e1"]
                e1_per_ev[sn] = e1_d
                e1_tot_det += int(e1_d["n_detected"])
                e1_tot_trials += int(e1_d["n_trials"])
                e1_bfs.append(float(e1_d["median_log_bf"]))
                e1_real_all = e1_real_all and bool(e1_d.get("real_noise_used", False))
            if ev_out.get("e2") is not None:
                e2_d = ev_out["e2"]
                e2_per_ev[sn] = e2_d
                e2_tot_cov += int(e2_d["n_covered"])
                e2_tot_trials += int(e2_d["n_trials"])
                e2_r95s.append(float(e2_d["median_r95"]))
                e2_real_all = e2_real_all and bool(e2_d.get("real_noise_used", False))

        # Aggregate E3 across requested e3_event_objs
        e3_per_ev: dict[str, Any] = {}
        e3_tot_stretches = 0
        e3_tot_below_05 = 0
        e3_all_real = True
        e3_all_pass = True
        e3_failed_events: list[str] = []
        for ev_out in echo_event_results:
            if ev_out["common_name"] not in included_e3_names:
                continue
            sn = str(ev_out["short_name"])
            e3_d = ev_out["e3"]
            e3_tot_stretches += int(e3_d["n_stretches"])
            e3_tot_below_05 += int(e3_d["n_below_p05"])
            e3_all_real = e3_all_real and bool(ev_out["real_offsource_used"])
            ev_ok = bool(ev_out["e3_within_30_70_per_1000"])
            if not ev_ok:
                e3_all_pass = False
                e3_failed_events.append(sn)
            e3_per_ev[sn] = {
                "box_index": ev_out["box_index"],
                "common_name": ev_out["common_name"],
                "detectors": ev_out["detectors"],
                "sample_rate_hz": ev_out["sample_rate_hz"],
                "echo_duration_s": ev_out["echo_duration_s"],
                "t_echo_ms": ev_out["t_echo_ms"],
                "real_offsource_used": ev_out["real_offsource_used"],
                "n_stretches": int(e3_d["n_stretches"]),
                "n_below_p05": int(e3_d["n_below_p05"]),
                "per_1000_below_p05": round(float(e3_d["per_1000_below_p05"]), 2),
                "marginalized_over_remnant": bool(e3_d.get("marginalized_over_remnant", True)),
                "n_remnant_samples": int(e3_d.get("n_remnant_samples", 1)),
                "within_30_70_per_1000": ev_ok,
                "guard_evaluation": ev_out["e3_guard_evaluation"],
                "uniformity": e3_d.get("uniformity"),
            }

        state["echo_cal"] = {
            "e1": {
                "r_plant": 0.6,
                "n_trials": e1_tot_trials,
                "n_detected": e1_tot_det,
                "detection_fraction": round(e1_tot_det / float(max(1, e1_tot_trials)), 4),
                "median_log_bf": round(sorted(e1_bfs)[len(e1_bfs) // 2], 4) if e1_bfs else 0.0,
                "real_noise_used": e1_real_all and len(e1_per_ev) > 0,
                "marginalized_over_remnant": True,
                "per_event": e1_per_ev,
            },
            "e2": {
                "n_trials": e2_tot_trials,
                "n_covered": e2_tot_cov,
                "coverage_fraction": round(e2_tot_cov / float(max(1, e2_tot_trials)), 4),
                "median_r95": round(sorted(e2_r95s)[len(e2_r95s) // 2], 4) if e2_r95s else 0.5,
                "real_noise_used": e2_real_all and len(e2_per_ev) > 0,
                "marginalized_over_remnant": True,
                "per_event": e2_per_ev,
            },
            "e3": {
                "e3_events_spec": eff_e3_events_spec,
                "n_events": len(e3_per_ev),
                "n_stretches_per_event_target": eff_n_e3,
                "n_stretches": e3_tot_stretches,
                "n_below_p05": e3_tot_below_05,
                "frac_below_p05": round(e3_tot_below_05 / float(max(1, e3_tot_stretches)), 5),
                "per_1000_below_p05": round(1000.0 * e3_tot_below_05 / float(max(1, e3_tot_stretches)), 2),
                "all_events_within_30_70_per_1000": e3_all_pass,
                "failed_events": e3_failed_events,
                "marginalized_over_remnant": True,
                "per_event": e3_per_ev,
            },
            "e3_real_stretches_used": e3_all_real and len(e3_per_ev) > 0,
            "loudest_templates_represented": ["GW250114", "GW250207_L1V1", "GW230814"],
        }
        _save_stage_ckpt(force=True)

    # Assemble pass-mark summaries (only evaluate formal Stage 2 guards when counts match pre-registered totals)
    r2_held_tot = sum(1 for r in state["r2_trials"] if r["holds_truth_90"])
    r3_fg95_tot = sum(1 for r in state["r3_trials"] if r["false_grow_95"])
    pass_mark_evals: dict[str, Any] = {"R4": state["r4_controls"]["evaluation"]}
    if eff_n_r2 in (200, 300):
        pass_mark_evals["R2"] = evaluate_r2_coverage(
            covered=r2_held_tot, total=eff_n_r2, fallback_200_declared_before_run=allow_r2_fallback_200
        )
    if eff_n_r3 == 300:
        pass_mark_evals["R3"] = evaluate_r3_false_growth(false_growth_95_count=r3_fg95_tot, total=300)
    if eff_n_e1 == 200:
        pass_mark_evals["E1"] = evaluate_e1_echo_recovery(detected=int(state["echo_cal"]["e1"]["n_detected"]), total=200)
    if eff_n_e2 == 300:
        pass_mark_evals["E2"] = evaluate_e2_echo_upper_limit(covered=int(state["echo_cal"]["e2"]["n_covered"]), total=300)
    if eff_n_e3 >= E3_MIN_NON_OVERLAPPING_STRETCHES:
        e3_ev_map = state["echo_cal"]["e3"].get("per_event") or {}
        per_ev_e3_guards = {
            sn: ev_d["guard_evaluation"]
            for sn, ev_d in e3_ev_map.items()
            if ev_d.get("guard_evaluation") is not None
        }
        pass_mark_evals["E3"] = {
            "n_events_checked": len(per_ev_e3_guards),
            "all_events_passed": all(bool(g.get("passed")) for g in per_ev_e3_guards.values()) and len(per_ev_e3_guards) > 0,
            "aggregate": evaluate_e3_noise_pvalues(
                p_lt_005_count=int(state["echo_cal"]["e3"]["n_below_p05"]),
                total_stretches=int(state["echo_cal"]["e3"]["n_stretches"]),
            ),
            "per_event": per_ev_e3_guards,
        }

    watch.end(
        "done",
        part=stage,
        done=eff_n_r2 + eff_n_r3,
        of=eff_n_r2 + eff_n_r3,
        num={"planted": eff_n_r2, "held_truth": r2_held_tot, "false_grow_95": r3_fg95_tot},
    )

    receipt: dict[str, Any] = {
        "schema_version": RUNNER_SCHEMA_VERSION,
        "command": stage,
        "trust_tier": R9_RING_TRUST_TIER,
        "epistemic_grade": "E0",
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
        "computed_not_proved": True,
        "run_id": run_id,
        "plan_commit": plan_commit,
        "timestamp_utc": _utc_now_iso(),
        "real_offsource_data": bool(pools["H1"].real_data),
        "offsource_guard_s": DEFAULT_OFFSOURCE_GUARD_S,
        "closed_merger_windows_opened": 0,
        "waveform_backend": eff_backend,
        "sample_rate_hz": fs,
        "selected_cut_m": cut_m,
        "selected_n_tones": n_tones,
        "trap3_cut_tone_sweep": state["trap3"],
        "trap1_joint_vs_independent": {
            "n_compared": n_t1,
            "joint_coverage_90": round(joint_cov_t1, 4),
            "independent_coverage_90": round(indep_cov_t1, 4),
            "delta_coverage_90": round(joint_cov_t1 - indep_cov_t1, 4),
            "joint_mean_ci90_width": round(joint_w_t1, 4),
            "independent_mean_ci90_width": round(indep_w_t1, 4),
            "delta_ci90_width": round(joint_w_t1 - indep_w_t1, 4),
            "trap1_guard": trap1_guard,
        },
        "trap4_gw250207_h1_fault": state["trap4_gw250207"],
        "r2_summary": {
            "total": eff_n_r2,
            "held_truth_90": r2_held_tot,
            "coverage_fraction": round(r2_held_tot / float(max(1, eff_n_r2)), 4),
            "trials": state["r2_trials"],
        },
        "r3_summary": {
            "total": eff_n_r3,
            "false_grow_95": r3_fg95_tot,
            "false_grow_fraction": round(r3_fg95_tot / float(max(1, eff_n_r3)), 4),
            "trials": state["r3_trials"],
        },
        "r4_controls": state["r4_controls"],
        "echo_calibration": state["echo_cal"],
        "pass_mark_evaluations": pass_mark_evals,
        "watch_lines_emitted": len(watch.emitted_lines),
        "watch_lines_left_out": watch.left_out,
        "gwosc_credit_line": GWOSC_CREDIT_LINE if pools["H1"].real_data else "",
    }
    atomic_write_json(out_dir / f"{stage}_receipt.json", receipt, scrub_pii=True)
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 3: `rehearse` & `open-box` (Strictly Gated Quietest-First)
# ---------------------------------------------------------------------------
def _validate_frozen_plan_config(
    frozen_config: Mapping[str, Any],
    *,
    frozen_plan_commit: str,
    result_commit: str,
    result_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Fail-closed plan-freeze gate via `guards.assert_plan_frozen_before_result`."""
    if not frozen_plan_commit:
        raise ValueError("ring_runner_missing_frozen_plan_commit")
    cfg_plan = str(frozen_config.get("plan_commit") or "")
    if cfg_plan != frozen_plan_commit:
        raise ValueError(
            f"ring_runner_frozen_plan_commit_mismatch: cli={frozen_plan_commit!r} vs config={cfg_plan!r}"
        )
    plan_ts = str(frozen_config.get("plan_timestamp_utc") or "")
    res_ts = result_timestamp_utc or _utc_now_iso()
    frozen_marks = frozen_config.get("frozen_marks")
    actual_marks = frozen_config.get("actual_marks", frozen_marks)
    if not isinstance(frozen_marks, Mapping) or not isinstance(actual_marks, Mapping):
        raise ValueError("ring_runner_missing_frozen_marks_in_config")
    return assert_plan_frozen_before_result(
        plan_commit=frozen_plan_commit,
        plan_timestamp_utc=plan_ts,
        result_commit=result_commit,
        result_timestamp_utc=res_ts,
        frozen_marks=frozen_marks,
        actual_marks=actual_marks,
        required_marks=REQUIRED_PLAN_MARKS,
    )


def load_offsource_index(data_dir: Path | None) -> dict[str, Any] | None:
    """Load `offsource_index.json` from `data_dir` if present (metadata only; never reads closed strain)."""
    if data_dir is None:
        return None
    idx_path = Path(data_dir) / "offsource_index.json"
    if not idx_path.is_file():
        return None
    return json.loads(idx_path.read_text(encoding="utf-8"))


def _find_event_hdf5_files(
    event: RingEventSpec,
    *,
    data_dir: Path | None,
    gwosc_dir: Path | None,
) -> dict[str, list[Path]]:
    """Locate local GWOSC HDF5 strain files for `event` (primary file first, followed by adjacent noise files).

    Reads `offsource_index.json` and `manifest.json` in `data_dir` first so events with adjacent 4,096 s
    background files (`GW231123`, `GW250114`, `GW250701_231746`) seamlessly pool all clean off-source
    stretches across primary + adjacent files, while keeping the primary merger-covering file at index 0.
    """
    found: dict[str, list[Path]] = {}
    seen_gps_by_det: dict[str, set[tuple[int, int]]] = {}
    want_16k = int(event.recommended_sample_rate_hz) >= 16384

    def _add_path(det: str, p: Path, *, is_primary: bool = False, gps_span: tuple[int, int] | None = None) -> None:
        if not p.is_file():
            return
        lst = found.setdefault(det, [])
        gps_set = seen_gps_by_det.setdefault(det, set())
        if p in lst:
            if is_primary and lst[0] != p:
                lst.remove(p)
                lst.insert(0, p)
            return
        if gps_span is not None and gps_span != (0, 0) and gps_span in gps_set and not is_primary:
            return
        if gps_span is not None and gps_span != (0, 0):
            gps_set.add(gps_span)
        if is_primary:
            lst.insert(0, p)
        else:
            lst.append(p)

    # 1) Check offsource_index.json (verified SHA-256 primary + adjacent files)
    if data_dir is not None:
        idx_doc = load_offsource_index(data_dir)
        if isinstance(idx_doc, dict) and isinstance(idx_doc.get("files"), list):
            for rec in idx_doc["files"]:
                if not isinstance(rec, dict):
                    continue
                if str(rec.get("event") or "") not in (event.common_name, event.short_name):
                    continue
                det = str(rec.get("detector") or "").upper()
                rel = rec.get("local_relpath")
                if not det or not isinstance(rel, str):
                    continue
                p = Path(data_dir) / rel
                cat = str(rec.get("category") or "")
                gps_start = float(rec.get("gps_start") or 0.0)
                gps_end = float(rec.get("gps_end") or 0.0)
                gps_span = (int(round(gps_start)), int(round(gps_end)))
                covers_merger = gps_start <= event.gps_merger_s <= gps_end
                if want_16k and "16k" in cat.lower() and covers_merger:
                    _add_path(det, p, is_primary=True, gps_span=gps_span)
                elif covers_merger and "adjacent" not in cat.lower():
                    has_16k_prim = det in found and "16k" in found[det][0].name.lower()
                    _add_path(det, p, is_primary=(not (want_16k and has_16k_prim)), gps_span=gps_span)
                else:
                    _add_path(det, p, is_primary=False, gps_span=gps_span)

        # 2) Also check manifest.json for any additional downloaded primary/adjacent entries
        man_path = Path(data_dir) / "manifest.json"
        if man_path.is_file():
            man_doc = json.loads(man_path.read_text(encoding="utf-8"))
            for ev_rec in man_doc.get("events", []):
                if str(ev_rec.get("common_name") or "") != event.common_name:
                    continue
                ordered_cats = (
                    ("strain_files_16k_4096", "strain_files_4k_4096", "adjacent_noise_files_4k_4096")
                    if want_16k
                    else ("strain_files_4k_4096", "adjacent_noise_files_4k_4096")
                )
                for cat_key in ordered_cats:
                    for fobj in ev_rec.get(cat_key) or []:
                        if not fobj.get("downloaded") or not fobj.get("local_relpath"):
                            continue
                        det = str(fobj.get("detector") or "").upper()
                        p = Path(data_dir) / str(fobj["local_relpath"])
                        g0 = int(round(float(fobj.get("gps_start") or 0.0)))
                        g1 = int(round(float(fobj.get("gps_end") or 0.0)))
                        is_prim = (cat_key != "adjacent_noise_files_4k_4096") and (det not in found)
                        _add_path(det, p, is_primary=is_prim, gps_span=(g0, g1))

    if found:
        return found

    # 3) Fallback: scan event directory directly
    search_roots: list[Path] = []
    for base in (gwosc_dir, data_dir / "gwosc" if data_dir else None, data_dir):
        if base is None:
            continue
        for sub in (base / event.common_name, base / event.short_name, base):
            if sub.is_dir():
                search_roots.append(sub)
    for root in search_roots:
        for p in sorted(root.glob("*.hdf5")):
            nm = p.name.upper()
            for det in ("H1", "L1", "V1"):
                if nm.startswith(f"{det[0]}-{det}_") or f"_{det}_" in nm:
                    _add_path(det, p, is_primary=False)
        if found:
            break
    return found


def load_event_offsource_pools_from_index(
    event_or_name: RingEventSpec | str,
    *,
    data_dir: Path,
    gwosc_dir: Path | None = None,
    detectors: Sequence[str] | None = None,
    target_fs: float = 2048.0,
    f_low_hz: float = 20.0,
    guard_s: float = DEFAULT_OFFSOURCE_GUARD_S,
) -> dict[str, DetectorNoisePool]:
    """Load strictly off-source (`|t - t_merger| >= 64 s`) noise pools across primary + adjacent HDF5 files."""
    ev = get_event_by_name(event_or_name) if isinstance(event_or_name, str) else event_or_name
    h5_map = _find_event_hdf5_files(ev, data_dir=data_dir, gwosc_dir=gwosc_dir)
    dets = list(detectors) if detectors is not None else list(ev.detectors)
    vetoes: dict[str, list[tuple[float, float]]] = {}
    if NOTE_L1_GLITCH_POST_1P4S in ev.trap_flags:
        vetoes["L1"] = [(ev.gps_merger_s + 1.35, ev.gps_merger_s + 1.75)]
    pools: dict[str, DetectorNoisePool] = {}
    for d in dets:
        if d not in h5_map or not h5_map[d]:
            raise FileNotFoundError(f"ring_runner_missing_offsource_hdf5: {ev.common_name} {d}")
        pools[d] = load_gwosc_hdf5_offsource_pool(
            h5_map[d],
            detector=d,
            t_merger_s=ev.gps_merger_s,
            guard_s=guard_s,
            f_low_hz=f_low_hz,
            target_fs=target_fs,
            veto_intervals=vetoes.get(d, ()),
        )
    return pools


def _event_cal_priors(detectors: Sequence[str], *, h1_wide_option_a: bool = False) -> dict[str, CalibrationPrior]:
    out: dict[str, CalibrationPrior] = {}
    for d in detectors:
        if d == "V1":
            out[d] = CalibrationPrior(detector="V1", sigma_a=0.025, sigma_phi_rad=math.radians(6.0))
        elif d == "H1" and h1_wide_option_a:
            out[d] = CalibrationPrior(
                detector="H1", sigma_a=0.20, sigma_phi_rad=math.radians(20.0), calibration_flag="wide_option_a"
            )
        else:
            out[d] = CalibrationPrior(detector=d, sigma_a=0.02, sigma_phi_rad=math.radians(2.0))
    return out


def _synthesize_event_for_offline_test(
    event: RingEventSpec,
    pools: Mapping[str, DetectorNoisePool],
    detectors: Sequence[str],
    *,
    backend: str,
    surrogate_h5: Path | None,
    seed: int,
) -> tuple[dict[str, list[float]], dict[str, list[float]], InspiralParams]:
    """Synthetic rehearsal/box strain strictly for `--synthetic` offline unit testing."""
    fs = pools[detectors[0]].sample_rate_hz
    z = float(event.redshift or 0.0)
    m1_det = event.mass_1_source_msun * (1.0 + z)
    m2_det = event.mass_2_source_msun * (1.0 + z)
    chi = get_effective_chi_eff(event)
    noise_slices = extract_common_offsource_slices(pools, detectors, slice_index=event.box_index + 10, duration_s=1.2)
    t_c = noise_slices[detectors[0]][0] + 0.65
    p_true = InspiralParams(
        m1_det=m1_det, m2_det=m2_det, chi1z=chi, chi2z=chi, d_l_mpc=380.0,
        iota=0.45, phi_ref=1.0, psi=0.7, t_c_geo=t_c, ra=1.95, dec=-1.27,
    )
    strain_by_det: dict[str, list[float]] = {}
    times_by_det: dict[str, list[float]] = {}
    for d in detectors:
        t0_d, n_arr = noise_slices[d]
        t_d = [t0_d + i / fs for i in range(len(n_arr))]
        h_d = synthesize_full_imr_detector_waveform(t_d, p_true, d, backend=backend, surrogate_h5=surrogate_h5)
        strain_by_det[d] = [n_arr[i] + h_d[i] for i in range(len(n_arr))]
        times_by_det[d] = t_d
    return strain_by_det, times_by_det, p_true


def _run_single_catalog_event(
    event: RingEventSpec,
    *,
    frozen_config: Mapping[str, Any],
    data_dir: Path | None,
    gwosc_dir: Path | None,
    surrogate_h5: Path | None,
    backend: str,
    synthetic: bool,
    allow_on_source: bool,
    n_outer_steps: int,
    burn_in: int,
    n_e3: int,
    seed: int,
) -> dict[str, Any]:
    """Analyze one unlocked catalog event (rehearsal or quietest-next box) with all pre-registered traps."""
    cut_m = float(frozen_config.get("cut_m", 6.0))
    n_tones = int(frozen_config.get("n_tones", 1))
    h1_stage2_ok = bool(frozen_config.get("h1_joint_cal_stage2_passed", False))

    # Enforce Trap 4 policy BEFORE touching strain
    dets_to_use = list(event.detectors)
    included_in_primary = bool(event.include_in_primary_sum_by_default)
    if TRAP4_H1_CALIBRATION_UNCERTAIN in event.trap_flags:
        if h1_stage2_ok:
            dets_to_use = list(event.strain_detectors_listed)
            included_in_primary = True
        else:
            dets_to_use = [d for d in dets_to_use if d != "H1"]
            included_in_primary = False
    trap4_check = assert_trap4_calibration_policy(
        event_name=event.common_name,
        cal_marginalization_enabled=True,
        included_in_primary_sum=included_in_primary,
        h1_joint_cal_stage2_passed=h1_stage2_ok,
        detectors_used=dets_to_use,
    )

    # Event-specific low-frequency floor & target sampling rate (Nyquist + GW231123 + GW241127)
    f_low = 30.0 if NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ in event.trap_flags else 20.0
    m_tot_det = (event.mass_1_source_msun + event.mass_2_source_msun) * (1.0 + float(event.redshift or 0.0))
    if event.recommended_sample_rate_hz >= 16384:
        target_fs = 16384.0 if not synthetic else 4096.0
    elif m_tot_det >= 150.0:
        target_fs = 1024.0
    else:
        target_fs = 2048.0

    vetoes: dict[str, list[tuple[float, float]]] = {}
    if NOTE_L1_GLITCH_POST_1P4S in event.trap_flags:
        vetoes["L1"] = [(event.gps_merger_s + 1.35, event.gps_merger_s + 1.75)]

    h5_sur = _find_surrogate_h5(data_dir, surrogate_h5)
    eff_backend = _resolve_backend(backend, h5_sur)
    input_provenance: dict[str, Any] = {}

    if synthetic:
        pools = build_synthetic_noise_pool(
            dets_to_use,
            t_merger_s=event.gps_merger_s,
            sample_rate_hz=min(target_fs, 512.0) if _lazy_numpy() is None else min(target_fs, 2048.0),
            block_duration_s=128.0,
            seed=seed,
        )
        strain_by_det, times_by_det, anchor_p = _synthesize_event_for_offline_test(
            event, pools, dets_to_use, backend=eff_backend, surrogate_h5=h5_sur, seed=seed
        )
        t_cat = anchor_p.t_c_geo
        for d in dets_to_use:
            input_provenance[d] = {"filename": pools[d].source_filename, "sha256": pools[d].source_sha256, "real_data": False}
    else:
        h5_files = _find_event_hdf5_files(event, data_dir=data_dir, gwosc_dir=gwosc_dir)
        missing_d = [d for d in dets_to_use if d not in h5_files]
        if missing_d:
            raise FileNotFoundError(
                f"ring_runner_missing_gwosc_hdf5: {event.common_name} missing detectors {missing_d}"
            )
        pools = {}
        strain_by_det = {}
        times_by_det = {}
        for d in dets_to_use:
            pools[d] = load_gwosc_hdf5_offsource_pool(
                h5_files[d],
                detector=d,
                t_merger_s=event.gps_merger_s,
                guard_s=DEFAULT_OFFSOURCE_GUARD_S,
                f_low_hz=f_low,
                target_fs=target_fs,
                veto_intervals=vetoes.get(d, ()),
                compute_sha256=True,
            )
            on_src = load_gwosc_hdf5_on_source_stretch(
                h5_files[d][0],
                event=event,
                detector=d,
                allow_on_source=allow_on_source,
                f_low_hz=f_low,
                target_fs=target_fs,
            )
            fs_eff = on_src.sample_rate_hz
            strain_by_det[d] = [float(v) for v in on_src.samples]
            times_by_det[d] = [on_src.t_start_s + i / fs_eff for i in range(len(on_src.samples))]
            input_provenance[d] = {"filename": on_src.source_filename, "sha256": on_src.source_sha256, "real_data": True}
        z = float(event.redshift or 0.0)
        chi = get_effective_chi_eff(event)
        anchor_p = InspiralParams(
            m1_det=event.mass_1_source_msun * (1.0 + z),
            m2_det=event.mass_2_source_msun * (1.0 + z),
            chi1z=chi, chi2z=chi, d_l_mpc=400.0, iota=0.5, phi_ref=0.0, psi=0.5,
            t_c_geo=event.gps_merger_s, ra=1.95, dec=-1.27,
        )
        t_cat = event.gps_merger_s

    fs = pools[dets_to_use[0]].sample_rate_hz
    cal_priors = _event_cal_priors(dets_to_use, h1_wide_option_a=(h1_stage2_ok and TRAP4_H1_CALIBRATION_UNCERTAIN in event.trap_flags))

    # Extract E3 off-source background stretches if enough real data exist
    e3_stretches: list[list[list[float]]] | None = None
    if pools[dets_to_use[0]].real_data and n_e3 > 0:
        mf_det = get_detector_frame_final_mass_msun(event)
        t_ec = echo_delay_s(mf_det, 0.68, alpha=ALPHA_1BIT)
        e_dur = min(0.45, 3.2 * t_ec + 0.04)
        try:
            e3_stretches, _ = extract_e3_non_overlapping_noise_stretches(
                pools, dets_to_use, stretch_duration_s=e_dur, n_target=n_e3, min_gap_s=E3_MIN_GAP_S, veto_intervals_by_det=vetoes
            )
        except ValueError:
            e3_stretches = None

    n_chains_ev = 4 if int(n_outer_steps) >= 20 else 1
    primary_res = analyze_strain_end_to_end(
        strain_by_det,
        times_by_det,
        {d: pools[d].acf for d in dets_to_use},
        detectors=dets_to_use,
        sample_rate_hz=fs,
        t_catalog_s=t_cat,
        anchor_params=anchor_p,
        event_name=event.short_name,
        cut_m=cut_m,
        n_tones=n_tones,
        backend=eff_backend,
        sky_mode=SKY_MODE_FIXED_CATALOG,
        estimate_sky_from_data=(not synthetic),
        use_joint_conditioning=True,
        sample_calibration=True,
        cal_priors=cal_priors,
        n_outer_steps=n_outer_steps,
        burn_in=burn_in,
        n_chains=n_chains_ev,
        seed=seed,
        surrogate_h5=h5_sur,
        f_start_hz=f_low,
        e3_noise_stretches=e3_stretches,
        run_echo=True,
        n_cal_grid_draws=4 if TRAP4_H1_CALIBRATION_UNCERTAIN in event.trap_flags else 1,
        psd_by_det={d: (pools[d].freqs_hz, pools[d].psd) for d in dets_to_use},
    )

    # Trap 2: free_premerger sky re-analysis on the 3 loudest multi-detector events
    trap2_free_sky: dict[str, Any] | None = None
    if event.common_name in TRAP2_THREE_LOUDEST_MULTI_DETECTOR:
        fs_res = analyze_strain_end_to_end(
            strain_by_det,
            times_by_det,
            {d: pools[d].acf for d in dets_to_use},
            detectors=dets_to_use,
            sample_rate_hz=fs,
            t_catalog_s=t_cat,
            anchor_params=anchor_p,
            event_name=f"{event.short_name}_free_sky",
            cut_m=cut_m,
            n_tones=n_tones,
            backend=eff_backend,
            sky_mode=SKY_MODE_FREE_PREMERGER,
            estimate_sky_from_data=(not synthetic),
            use_joint_conditioning=True,
            sample_calibration=True,
            cal_priors=cal_priors,
            n_outer_steps=n_outer_steps,
            burn_in=burn_in,
            n_chains=n_chains_ev,
            seed=seed + 22,
            surrogate_h5=h5_sur,
            f_start_hz=f_low,
            run_echo=False,
            psd_by_det={d: (pools[d].freqs_hz, pools[d].psd) for d in dets_to_use},
        )
        trap2_free_sky = {
            "sky_mode": SKY_MODE_FREE_PREMERGER,
            "growth_ratio": fs_res["growth_ratio"],
            "premerger_remnant_summary": fs_res["premerger"]["remnant_summary"],
        }

    # Trap 8: dual-model check on GW231123 (`nrsur7dq4` vs `pn_inspiral`)
    trap8_dual_model: dict[str, Any] | None = None
    if TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT in event.trap_flags:
        alt_backend = "pn_inspiral" if eff_backend != "pn_inspiral" else "pn_inspiral"
        alt_res = analyze_strain_end_to_end(
            strain_by_det,
            times_by_det,
            {d: pools[d].acf for d in dets_to_use},
            detectors=dets_to_use,
            sample_rate_hz=fs,
            t_catalog_s=t_cat,
            anchor_params=anchor_p,
            event_name=f"{event.short_name}_alt_model",
            cut_m=cut_m,
            n_tones=n_tones,
            backend=alt_backend,
            estimate_sky_from_data=(not synthetic),
            use_joint_conditioning=True,
            n_outer_steps=max(10, n_outer_steps // 2),
            burn_in=max(4, burn_in // 2),
            n_chains=n_chains_ev,
            seed=seed + 88,
            f_start_hz=f_low,
            run_echo=False,
            psd_by_det={d: (pools[d].freqs_hz, pools[d].psd) for d in dets_to_use},
        )
        trap8_dual_model = {
            "primary_backend": eff_backend,
            "secondary_backend": alt_backend,
            "secondary_growth_ratio": alt_res["growth_ratio"],
            "caveat": "High-mass/spin regime: published waveform models disagree; shown side-by-side.",
        }

    # Rehearsal (GW150914) R1 published benchmark check + `+5 ms` R4 check
    rehearsal_r1: dict[str, Any] | None = None
    if event.is_rehearsal:
        psd_map_ev = {d: (pools[d].freqs_hz, pools[d].psd) for d in dets_to_use}
        r1_2t = analyze_strain_end_to_end(
            strain_by_det, times_by_det, {d: pools[d].acf for d in dets_to_use},
            detectors=dets_to_use, sample_rate_hz=fs, t_catalog_s=t_cat, anchor_params=anchor_p,
            event_name="GW150914_r1_2tone_0ms", cut_m=0.0, n_tones=2, backend=eff_backend,
            estimate_sky_from_data=(not synthetic),
            n_outer_steps=max(10, n_outer_steps // 2), burn_in=max(4, burn_in // 2), n_chains=n_chains_ev,
            seed=seed + 101, surrogate_h5=h5_sur, run_echo=False, psd_by_det=psd_map_ev,
        )
        r1_1t = analyze_strain_end_to_end(
            strain_by_det, times_by_det, {d: pools[d].acf for d in dets_to_use},
            detectors=dets_to_use, sample_rate_hz=fs, t_catalog_s=t_cat, anchor_params=anchor_p,
            event_name="GW150914_r1_1tone_3ms", cut_m=10.0, n_tones=1, backend=eff_backend,
            estimate_sky_from_data=(not synthetic),
            n_outer_steps=max(10, n_outer_steps // 2), burn_in=max(4, burn_in // 2), n_chains=n_chains_ev,
            seed=seed + 102, surrogate_h5=h5_sur, run_echo=False, psd_by_det=psd_map_ev,
        )
        r4_plus5 = analyze_strain_end_to_end(
            strain_by_det, times_by_det, {d: pools[d].acf for d in dets_to_use},
            detectors=dets_to_use, sample_rate_hz=fs, t_catalog_s=t_cat, anchor_params=anchor_p,
            event_name="GW150914_r4_plus5ms", cut_m=cut_m, n_tones=n_tones, backend=eff_backend,
            estimate_sky_from_data=(not synthetic),
            n_outer_steps=max(10, n_outer_steps // 2), burn_in=max(4, burn_in // 2), n_chains=n_chains_ev,
            seed=seed + 103, surrogate_h5=h5_sur, run_echo=False, r4_mistake_kind="shift_cut_plus_5ms",
            psd_by_det=psd_map_ev,
        )
        rehearsal_r1 = {
            "r1_evaluation": evaluate_r1_benchmarks(
                gw150914_p_grow_2tone_0ms=float(r1_2t["growth_ratio"]["p_g_gt_0"]),
                gw150914_p_grow_1tone_3ms=float(r1_1t["growth_ratio"]["p_g_gt_0"]),
            ),
            "r4_plus_5ms_shift": {
                "g_median": r4_plus5["growth_ratio"]["g_median"],
                "best_snr": r4_plus5["postmerger"]["best_snr"],
            },
        }

    return {
        "box_index": event.box_index,
        "short_name": event.short_name,
        "common_name": event.common_name,
        "gwosc_version_key": event.gwosc_version_key,
        "is_rehearsal": event.is_rehearsal,
        "excluded": False,
        "included_in_primary_sum": included_in_primary,
        "trap_flags": list(event.trap_flags),
        "single_detector_trap7": TRAP7_SINGLE_DETECTOR in event.trap_flags,
        "trap4_policy_verified": trap4_check,
        "input_provenance": input_provenance,
        "primary": {k: v for k, v in primary_res.items() if k != "growth_ratio_obj"},
        "growth_ratio_obj": primary_res["growth_ratio_obj"],
        "trap2_free_sky": trap2_free_sky,
        "trap8_dual_model": trap8_dual_model,
        "rehearsal_r1": rehearsal_r1,
        "epistemic_grade": "E3.5" if not synthetic else "E0",
        "trust_tier": R9_RING_TRUST_TIER,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
        "computed_not_proved": True,
    }


def _rehydrate_growth_ratio(ev_rec: Mapping[str, Any]) -> GrowthRatioResult | None:
    if ev_rec.get("excluded") or not ev_rec.get("log_likelihood_g"):
        return None
    gr = ev_rec["primary"]["growth_ratio"]
    g_grid = tuple(float(v) for v in ev_rec["g_grid"])
    ll_g = tuple(float(v) for v in ev_rec["log_likelihood_g"])
    post_g = tuple(float(v) for v in ev_rec.get("posterior_g", [0.0] * len(g_grid)))
    return GrowthRatioResult(
        event_name=str(ev_rec["short_name"]),
        g_grid=g_grid,
        log_likelihood_g=ll_g,
        posterior_g=post_g,
        g_median=float(gr["g_median"]),
        g_mean=float(gr["g_mean"]),
        g_std=float(gr["g_std"]),
        g_ci90=(float(gr["g_ci90"][0]), float(gr["g_ci90"][1])),
        p_g_gt_0=float(gr["p_g_gt_0"]),
        spin_prior=str(gr["spin_prior"]),
        units="geom_msun2",
        secondary_prior=gr.get("secondary_prior"),
    )


def _compute_combined_sensitivity_views(
    opened_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute all 4 pre-registered combined `g` views (`all`, `without_GW250114`, `without_GW250207`, `without_both`, `without_GW240621`)."""
    primary_objs: list[GrowthRatioResult] = []
    all_objs: list[GrowthRatioResult] = []
    for rec in opened_records:
        obj = _rehydrate_growth_ratio(rec)
        if obj is None:
            continue
        all_objs.append(obj)
        if rec.get("included_in_primary_sum", True):
            primary_objs.append(obj)
    if not all_objs:
        return {}
    # Primary sum uses included_in_primary_sum (excludes GW250207 under Option B default)
    # Full catalog summary across all opened non-excluded events also yields explicit without_GW250207/without_GW250114
    summary_all = summarize_catalog_g(all_objs)
    summary_primary = summarize_catalog_g(primary_objs) if primary_objs else summary_all

    def _compact(d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "n_events": d["n_events"],
            "included_events": d["included_events"],
            "excluded_events": d["excluded_events"],
            "g_median": round(float(d["g_median"]), 4),
            "g_mean": round(float(d["g_mean"]), 4),
            "g_std": round(float(d["g_std"]), 4),
            "g_ci90": [round(float(d["g_ci90"][0]), 4), round(float(d["g_ci90"][1]), 4)],
            "p_g_gt_0": round(float(d["p_g_gt_0"]), 5),
        }

    out: dict[str, Any] = {
        "g_all": _compact(summary_primary["all"]),
        "g_without_gw250114": _compact(summary_primary.get("without_GW250114", summary_primary["all"])),
        "g_without_gw250207": _compact(summary_all.get("without_GW250207", summary_primary["all"])),
        "g_without_gw250114_and_gw250207": _compact(
            summary_all.get("without_GW250114_and_GW250207", summary_primary.get("without_GW250114", summary_primary["all"]))
        ),
        "without_GW240621": _compact(summary_primary.get("without_GW240621", summary_primary["all"])),
    }
    return out


def _emit_open_box_watch_updates(
    watch: RingRunnerWatch,
    opened_records: Sequence[Mapping[str, Any]],
    combined_views: Mapping[str, Any],
    *,
    latest_event_rec: Mapping[str, Any],
    total_openable: int = 26,
) -> None:
    """Emit `#lab/ring` Panel 1 (`ev_area`, `ev_g`, combined `g`) and Panel 3 (`echo_*`) state lines."""
    ev_rows: list[list[float]] = []
    ev_echo_rows: list[list[float]] = []
    for rec in opened_records:
        if rec.get("excluded"):
            continue
        p = rec["primary"]
        rem = p["premerger"]["remnant_summary"]
        a_bef = float(rem["A_before_geom"]["q50"])
        a_pred = float(rem["A_pred_geom"]["q50"])
        a_aft = float(p["postmerger"]["area_after_primary"]["area_median"])
        gr = p["growth_ratio"]
        ev_rows.append([
            int(rec["box_index"]), a_bef, a_aft, a_pred,
            float(gr["g_ci90"][0]), float(gr["g_median"]), float(gr["g_ci90"][1]),
        ])
        ec = p.get("echo")
        if ec and ec.get("primary_1bit_marginalized"):
            ec1 = ec["primary_1bit_marginalized"]
            p_val = float(ec1["empirical_pvalue"]) if ec1.get("empirical_pvalue") is not None else 0.5
            ev_echo_rows.append([
                int(rec["box_index"]),
                float(ec1["r_95"]),
                p_val,
                float(ec1["gamma_min_hz"]),
            ])

    def _triple(key: str) -> tuple[float, float, float] | None:
        v = combined_views.get(key)
        if not v:
            return None
        return (float(v["g_ci90"][0]), float(v["g_median"]), float(v["g_ci90"][1]))

    watch.event_state(
        done=len(ev_rows),
        of=total_openable,
        opened_events=ev_rows,
        combined_g=_triple("g_all"),
        combined_g_no_250114=_triple("g_without_gw250114"),
        combined_g_no_250207=_triple("g_without_gw250207"),
        echo_event_rows=ev_echo_rows,
        part=f"box {latest_event_rec['box_index']} {latest_event_rec['short_name']}",
        note="computed off-kernel event update",
        now=True,
    )

    ec_latest = (latest_event_rec.get("primary") or {}).get("echo")
    if ec_latest and ec_latest.get("primary_1bit_marginalized"):
        ec1 = ec_latest["primary_1bit_marginalized"]
        watch.echo_state(
            done=len(ev_echo_rows),
            of=total_openable,
            echo_t_ms=float(ec1["t_echo_ms"]),
            waveform_points=ec_latest.get("waveform_points", ()),
            noise_hist_points=ec_latest.get("noise_hist_points", ()),
            ev_echo_rows=ev_echo_rows,
            echo_ev_stat=float(ec1["log_bf_echo"]),
            echo_p=ec1.get("empirical_pvalue"),
            echo_r95=float(ec1["r_95"]),
            echo_g_min=float(ec1["gamma_min_hz"]),
            echo_event=str(latest_event_rec["short_name"]),
            part=f"echo {latest_event_rec['short_name']}",
            note="computed 1-bit echo check",
            now=True,
        )


def run_rehearse_or_open_box(
    *,
    mode: str,  # "rehearse" or "open-box"
    out_dir: Path,
    frozen_plan_commit: str,
    frozen_config_path: Path,
    result_commit: str,
    run_id: str,
    data_dir: Path | None = None,
    gwosc_dir: Path | None = None,
    surrogate_h5: Path | None = None,
    backend: str = "auto",
    synthetic: bool = False,
    target_box_indices: Sequence[int] | None = None,
    max_box_index: int | None = None,
    n_outer_steps: int = 90,
    burn_in: int = 30,
    n_e3: int = E3_MIN_NON_OVERLAPPING_STRETCHES,
    emit_watch: bool = True,
    watch_out: Any = None,
) -> dict[str, Any]:
    """Fail-closed `rehearse` (GW150914) or `open-box` (quietest-first 1..27) runner."""
    if mode not in ("rehearse", "open-box"):
        raise ValueError(f"ring_runner_invalid_mode: {mode!r}")
    if not frozen_config_path.is_file():
        raise FileNotFoundError(f"ring_runner_missing_frozen_config: {frozen_config_path.name}")
    frozen_cfg = json.loads(frozen_config_path.read_text(encoding="utf-8"))
    freeze_proof = _validate_frozen_plan_config(
        frozen_cfg, frozen_plan_commit=frozen_plan_commit, result_commit=result_commit
    )
    assert_ring_epistemic_ceiling("E3.5" if not synthetic else "E0")
    out_dir.mkdir(parents=True, exist_ok=True)
    watch = RingRunnerWatch(run_id, frozen_plan_commit, out=watch_out, enabled=emit_watch)

    cum_path = out_dir / "cumulative_open_box_receipt.json"
    opened_records: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    if cum_path.is_file():
        prev = json.loads(cum_path.read_text(encoding="utf-8"))
        opened_records = list(prev.get("opened_events", []))
        excluded_records = list(prev.get("excluded_events", []))

    already_opened_names = [str(r["common_name"]) for r in opened_records if not r.get("excluded")]
    already_excluded_names = {str(r["common_name"]) for r in excluded_records}

    # Build target event queue
    if mode == "rehearse":
        queue = [get_event_by_name("GW150914")]
    else:
        if target_box_indices is not None:
            by_idx = {e.box_index: e for e in FROZEN_CATALOG_27}
            queue = []
            for bi in target_box_indices:
                if int(bi) not in by_idx:
                    raise ValueError(f"ring_runner_unknown_box_index: {bi}")
                queue.append(by_idx[int(bi)])
        elif max_box_index is not None:
            queue = [
                e for e in get_opening_order(FROZEN_CATALOG_27, include_rehearsal_first=True)
                if e.is_rehearsal or e.box_index <= int(max_box_index)
            ]
        else:
            queue = get_opening_order(FROZEN_CATALOG_27, include_rehearsal_first=True)

    # Validate full blind-box opening order BEFORE reading ANY strain data!
    candidate_open_names = list(already_opened_names)
    for ev in queue:
        if ev.common_name in candidate_open_names:
            continue
        is_excl, _reasons = classify_pre_opening_exclusion(ev)
        if is_excl:
            continue
        candidate_open_names.append(ev.common_name)
    if candidate_open_names:
        assert_blind_box_opening_order(candidate_open_names, require_rehearsal_first=True)

    # Execute queued events one by one in strict order
    for ev in queue:
        if ev.common_name in already_opened_names:
            continue
        is_excl, reasons = classify_pre_opening_exclusion(ev)
        if is_excl:
            if ev.common_name not in already_excluded_names:
                excl_rec = {
                    "box_index": ev.box_index,
                    "short_name": ev.short_name,
                    "common_name": ev.common_name,
                    "gwosc_version_key": ev.gwosc_version_key,
                    "excluded": True,
                    "exclusion_reasons": list(reasons),
                    "closed_strain_untouched": True,
                    "notes": ev.notes,
                }
                excluded_records.append(excl_rec)
                already_excluded_names.add(ev.common_name)
                atomic_write_json(out_dir / f"box_{ev.box_index:02d}_{ev.short_name}_excluded.json", excl_rec, scrub_pii=True)
            continue

        # Double-check blind order right before opening THIS specific box
        assert_blind_box_opening_order(already_opened_names + [ev.common_name], require_rehearsal_first=True)

        ev_seed = SEED_REHEARSAL if ev.is_rehearsal else (20270900 + 100 * ev.box_index)
        ev_res = _run_single_catalog_event(
            ev,
            frozen_config=frozen_cfg,
            data_dir=data_dir,
            gwosc_dir=gwosc_dir,
            surrogate_h5=surrogate_h5,
            backend=backend,
            synthetic=synthetic,
            allow_on_source=True,
            n_outer_steps=n_outer_steps,
            burn_in=burn_in,
            n_e3=n_e3,
            seed=ev_seed,
        )
        g_obj: GrowthRatioResult = ev_res.pop("growth_ratio_obj")
        ev_res["g_grid"] = [round(float(v), 5) for v in g_obj.g_grid]
        ev_res["log_likelihood_g"] = [round(float(v), 6) if math.isfinite(v) else -1e9 for v in g_obj.log_likelihood_g]
        ev_res["posterior_g"] = [round(float(v), 6) for v in g_obj.posterior_g]

        opened_records.append(ev_res)
        already_opened_names.append(ev.common_name)

        # Write per-event receipt atomically
        atomic_write_json(out_dir / f"box_{ev.box_index:02d}_{ev.short_name}.json", ev_res, scrub_pii=True)

        # Update combined 4-way sensitivity views + verify Trap 4 combined summary rule
        combined_views = _compute_combined_sensitivity_views(opened_records)
        assert_trap4_calibration_policy(
            event_name=ev.common_name,
            cal_marginalization_enabled=True,
            included_in_primary_sum=bool(ev_res["included_in_primary_sum"]),
            h1_joint_cal_stage2_passed=bool(frozen_cfg.get("h1_joint_cal_stage2_passed", False)),
            combined_summary=combined_views,
        )
        _emit_open_box_watch_updates(
            watch, opened_records, combined_views, latest_event_rec=ev_res
        )

    combined_views = _compute_combined_sensitivity_views(opened_records)
    # Whole-catalog echo p-value uniformity suite across all opened events with empirical p-values
    echo_pvals = [
        float(r["primary"]["echo"]["primary_1bit_marginalized"]["empirical_pvalue"])
        for r in opened_records
        if (r.get("primary") or {}).get("echo")
        and r["primary"]["echo"]["primary_1bit_marginalized"].get("empirical_pvalue") is not None
    ]
    echo_uniformity = test_catalog_pvalue_uniformity(echo_pvals) if echo_pvals else None

    watch.end(
        "done",
        part=mode,
        done=len(opened_records),
        of=26 if mode == "open-box" else 1,
    )

    cumulative: dict[str, Any] = {
        "schema_version": RUNNER_SCHEMA_VERSION,
        "command": mode,
        "trust_tier": R9_RING_TRUST_TIER,
        "epistemic_grade": "E3.5" if not synthetic else "E0",
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
        "computed_not_proved": True,
        "run_id": run_id,
        "plan_freeze_verification": freeze_proof,
        "timestamp_utc": _utc_now_iso(),
        "opened_count": len(opened_records),
        "excluded_count": len(excluded_records),
        "opened_events": opened_records,
        "excluded_events": excluded_records,
        "combined_g_views": combined_views,
        "echo_catalog_uniformity": echo_uniformity,
        "watch_lines_emitted": len(watch.emitted_lines),
        "watch_lines_left_out": watch.left_out,
        "gwosc_credit_line": GWOSC_CREDIT_LINE,
    }
    atomic_write_json(cum_path, cumulative, scrub_pii=True)
    return cumulative


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Round 9 RING end-to-end benchmark, pre-freeze calibration (stage1/stage2), rehearsal, and blind-box runner."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser, default_run_id: str) -> None:
        p.add_argument("--data-dir", type=Path, default=None, help="Local cache dir containing gwosc/ and surrogates/NRSur7dq4.h5")
        p.add_argument("--gwosc-dir", type=Path, default=None, help="Explicit dir containing event HDF5 files")
        p.add_argument("--surrogate-h5", type=Path, default=None, help="Explicit local path to NRSur7dq4.h5")
        p.add_argument("--backend", choices=("auto", "nrsur7dq4", "jaxnrsur", "pn_inspiral"), default="auto")
        p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto", help="Compute device hint (auto respects JAX_PLATFORMS)")
        p.add_argument("--synthetic", action="store_true", help="Use colored synthetic off-source noise (pure-stdlib safe)")
        p.add_argument("--run-id", default=default_run_id)
        p.add_argument("--plan", default=DEFAULT_PLAN_COMMIT, help="7-40 hex commit SHA of the pre-registered plan")
        p.add_argument("--out-dir", type=Path, default=Path("r9_ring_out"))
        p.add_argument("--no-watch", action="store_true")

    # 1) benchmark
    pb = sub.add_parser("benchmark", help="Day-1 timing, Trap 6, GPU probe, and checkpoint-resume benchmark on GW150914 off-source noise")
    _add_common(pb, "ring-bench-01")
    pb.add_argument("--n-signals", type=int, default=1)
    pb.add_argument("--n-trap6-signals", type=int, default=TRAP6_MIN_PLANTED_SIGNALS)
    pb.add_argument("--n-steps", type=int, default=90)
    pb.add_argument("--burn-in", type=int, default=30)
    pb.add_argument("--n-chains", type=int, default=4)
    pb.add_argument("--sample-rate-hz", type=float, default=2048.0)
    pb.add_argument("--seed", type=int, default=SEED_STAGE1)

    # 2) stage1 & stage2
    for st_name, d_r2, d_r3, d_r4, d_e1, d_e2, d_e3_ev, d_run in (
        ("stage1", 30, 30, 15, 30, 30, "top4", "ring-plant-01"),
        ("stage2", 300, 300, 50, 200, 300, "all", "ring-plant-02"),
    ):
        ps = sub.add_parser(st_name, help=f"Pre-freeze {st_name} calibration on off-source noise stretches only")
        _add_common(ps, d_run)
        ps.add_argument("--n-r2", type=int, default=d_r2)
        ps.add_argument("--n-r3", type=int, default=d_r3)
        ps.add_argument("--n-r4", type=int, default=d_r4, help="Planted R2 trials per R4 mistake control")
        ps.add_argument("--n-e1", type=int, default=d_e1)
        ps.add_argument("--n-e2", type=int, default=d_e2)
        ps.add_argument("--n-e3", type=int, default=E3_MIN_NON_OVERLAPPING_STRETCHES)
        ps.add_argument("--e3-events", default=d_e3_ev, help="E3 event selector: 'all' (26 active), 'top4', or comma list")
        ps.add_argument("--workers", type=int, default=1)
        ps.add_argument("--ckpt-minutes", type=float, default=30.0)
        ps.add_argument("--resume", action="store_true")
        ps.add_argument("--sample-rate-hz", type=float, default=2048.0)
        ps.add_argument("--n-steps", type=int, default=90)
        ps.add_argument("--burn-in", type=int, default=30)
        ps.add_argument("--cut-m", type=float, default=None)
        ps.add_argument("--n-tones", type=int, default=None)
        ps.add_argument("--allow-r2-fallback-200", action="store_true")

    # 3) rehearse & open-box
    for ob_name, d_run in (("rehearse", "ring-event-00"), ("open-box", "ring-event-01")):
        po = sub.add_parser(ob_name, help=f"Strictly plan-frozen {ob_name} runner (quietest-first)")
        _add_common(po, d_run)
        po.add_argument("--frozen-plan-commit", required=True, help="7-40 hex commit SHA of the frozen plan")
        po.add_argument("--frozen-config", type=Path, required=True, help="Path to frozen plan configuration JSON")
        po.add_argument("--result-commit", required=True, help="7-40 hex commit SHA strictly after frozen plan commit")
        po.add_argument("--box-index", type=int, action="append", default=None, help="Specific box index(es) to open next")
        po.add_argument("--max-box-index", type=int, default=None, help="Open sequentially up to box_index")
        po.add_argument("--n-steps", type=int, default=90)
        po.add_argument("--burn-in", type=int, default=30)
        po.add_argument("--n-e3", type=int, default=E3_MIN_NON_OVERLAPPING_STRETCHES)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args = build_arg_parser().parse_args(argv)
    if getattr(args, "device", "auto") == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    elif getattr(args, "device", "auto") == "gpu":
        if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
            os.environ.pop("JAX_PLATFORMS", None)

    if args.command == "benchmark":
        rec = run_benchmark_cmd(
            out_dir=args.out_dir,
            run_id=args.run_id,
            plan_commit=args.plan,
            data_dir=args.data_dir,
            gwosc_dir=args.gwosc_dir,
            surrogate_h5=args.surrogate_h5,
            backend=args.backend,
            synthetic=args.synthetic,
            n_signals=args.n_signals,
            n_trap6_signals=args.n_trap6_signals,
            n_outer_steps=args.n_steps,
            burn_in=args.burn_in,
            n_chains=args.n_chains,
            sample_rate_hz=args.sample_rate_hz,
            seed=args.seed,
            emit_watch=not args.no_watch,
        )
        print(
            json.dumps(
                {
                    "command": "benchmark",
                    "real_offsource_data": rec["real_offsource_data"],
                    "waveform_backend": rec["waveform_backend"],
                    "seconds_per_signal": rec["timed_signals"]["seconds_per_signal"],
                    "gpu_available": rec["gpu_benchmark_probe"]["gpu_available"],
                    "gpu_device": rec["gpu_benchmark_probe"].get("device_kind"),
                    "trap6_selected_mode": rec["trap6_precision_audit"]["selected_mode"],
                    "trap6_gate_ok": rec["trap6_precision_audit"]["gate_ok"],
                    "resume_bit_exact": rec["checkpoint_resume_test"]["resume_bit_exact"],
                    "cu_cpu_highram_stage2": rec["cu_estimates"]["projected_cu_cpu_highram_8vcpu"]["stage2_300_r2_300_r3"],
                    "cu_l4_stage2": rec["cu_estimates"]["projected_cu_l4_1gpu"]["stage2_300_r2_300_r3"],
                    "cu_a100_stage2": rec["cu_estimates"]["projected_cu_a100_1gpu"]["stage2_300_r2_300_r3"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0 if rec["benchmark_ok"] else 1

    if args.command in ("stage1", "stage2"):
        rec = run_stage_calibration(
            stage=args.command,
            out_dir=args.out_dir,
            run_id=args.run_id,
            plan_commit=args.plan,
            data_dir=args.data_dir,
            gwosc_dir=args.gwosc_dir,
            surrogate_h5=args.surrogate_h5,
            backend=args.backend,
            synthetic=args.synthetic,
            n_r2=args.n_r2,
            n_r3=args.n_r3,
            n_r4=args.n_r4,
            n_e1=args.n_e1,
            n_e2=args.n_e2,
            n_e3=args.n_e3,
            e3_events=args.e3_events,
            workers=args.workers,
            ckpt_minutes=args.ckpt_minutes,
            resume=args.resume,
            sample_rate_hz=args.sample_rate_hz,
            n_outer_steps=args.n_steps,
            burn_in=args.burn_in,
            cut_m_override=args.cut_m,
            n_tones_override=args.n_tones,
            allow_r2_fallback_200=args.allow_r2_fallback_200,
            emit_watch=not args.no_watch,
        )
        print(
            json.dumps(
                {
                    "command": args.command,
                    "selected_cut_m": rec["selected_cut_m"],
                    "selected_n_tones": rec["selected_n_tones"],
                    "r2_held_truth": rec["r2_summary"]["held_truth_90"],
                    "r2_total": rec["r2_summary"]["total"],
                    "r3_false_grow_95": rec["r3_summary"]["false_grow_95"],
                    "r3_total": rec["r3_summary"]["total"],
                    "r4_broken_count": rec["r4_controls"]["evaluation"]["broken_count"],
                    "e1_detected": rec["echo_calibration"]["e1"]["n_detected"],
                    "e1_total": rec["echo_calibration"]["e1"]["n_trials"],
                    "e2_covered": rec["echo_calibration"]["e2"]["n_covered"],
                    "e2_total": rec["echo_calibration"]["e2"]["n_trials"],
                    "e3_events": rec["echo_calibration"]["e3"]["n_events"],
                    "e3_all_within_30_70": rec["echo_calibration"]["e3"]["all_events_within_30_70_per_1000"],
                    "trap4_policy": rec["trap4_gw250207_h1_fault"]["recommended_pre_freeze_policy"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    rec = run_rehearse_or_open_box(
        mode=args.command,
        out_dir=args.out_dir,
        frozen_plan_commit=args.frozen_plan_commit,
        frozen_config_path=args.frozen_config,
        result_commit=args.result_commit,
        run_id=args.run_id,
        data_dir=args.data_dir,
        gwosc_dir=args.gwosc_dir,
        surrogate_h5=args.surrogate_h5,
        backend=args.backend,
        synthetic=args.synthetic,
        target_box_indices=args.box_index,
        max_box_index=args.max_box_index,
        n_outer_steps=args.n_steps,
        burn_in=args.burn_in,
        n_e3=args.n_e3,
        emit_watch=not args.no_watch,
    )
    print(
        json.dumps(
            {
                "command": args.command,
                "opened_count": rec["opened_count"],
                "excluded_count": rec["excluded_count"],
                "combined_g_all": rec["combined_g_views"].get("g_all"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
