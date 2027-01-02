"""Fail-closed epistemic, blind-box, trap (1/4/5/6), SPDX, and pass-mark guards for Round 9 RING.

Pure Python >= 3.10 standard library only. Enforces:
  - Plan freeze before results and zero silent post-hoc pass-mark mutations
  - Quietest-first blind box opening order (rehearsal GW150914 first, GW250114 last)
  - Trap 1 joint pre/post covariance check
  - Trap 4 GW250207 / GW240925 calibration policy & mandatory 3-way combined summary
  - Trap 5 noise-window event exclusion across all detector segments
  - Trap 6 FP32-vs-FP64 log-likelihood parity (`|delta_lnL| < 0.01` over >= 20 planted signals)
  - Epistemic grade ceiling `E3.5`, `kernel_authority == 0`, zero-PII, banned-claim filter, and SPDX hygiene
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Any, Mapping, Sequence

from campaigns.r9_ring.catalog import (
    FROZEN_CATALOG_27,
    TRAP4_H1_CALIBRATION_UNCERTAIN,
    RingEventSpec,
    classify_pre_opening_exclusion,
    get_event_by_name,
)
from campaigns.r9_ring.noise import (
    DEFAULT_GUARD_POST_S,
    DEFAULT_GUARD_PRE_S,
    E3_MIN_NON_OVERLAPPING_STRETCHES,
    assert_noise_window_excludes_event,
    check_cross_block_coupling,
)
from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER, assert_zero_pii
from guards.spdx_audit import (
    BANNED_PACKAGES,
    SPDX_TIER_CC0,
    SPDX_TIER_HARD_BLOCKED,
    classify_spdx_policy,
)

R9_RING_SCHEMA_VERSION = "physproof-r9-ring/v1"
R9_RING_MAX_EPISTEMIC_GRADE = "E3.5"
R9_RING_ALLOWED_EPISTEMIC_GRADES: frozenset[str] = frozenset({"E0", "E3", "E3.5"})
R9_RING_TRUST_TIER = REQUIRED_CLASS_C_TRUST_TIER
R9_RING_KERNEL_AUTHORITY = 0

TRAP1_MIN_PLANTED_SIGNALS = 30
TRAP6_MIN_PLANTED_SIGNALS = 20
TRAP6_MAX_ABS_DELTA_LNL = 0.01
NON_FP64_GPU_SKUS: frozenset[str] = frozenset({"l4", "g4", "t4"})
REQUIRED_PLAN_MARKS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "E1", "E2", "E3")
REQUIRED_R4_MISTAKES: tuple[str, ...] = (
    "shift_cut_minus_5ms",
    "flip_detector_sign",
    "contaminate_psd_local_4s_mean",
    "swap_detector_delay",
)

# Published R1 benchmarks opened directly from arXiv:2012.04486 and arXiv:2509.08054
R1_GW150914_2TONE_BAND = (0.90, 0.995)  # arXiv:2012.04486: 97% at t0 = t_peak, (2,2,0)+(2,2,1)
R1_GW150914_1TONE_BAND = (0.85, 0.995)  # arXiv:2012.04486: 95% at t0 = t_peak + 3 ms, (2,2,0)
R1_GW250114_MF_DET_CI90 = (67.2, 68.9)  # arXiv:2509.08054: NRSur7dq4 (1+z)M_f = 68.1 +0.8/-0.9 M_sun
R1_GW250114_CHIF_CI90 = (0.67, 0.69)    # arXiv:2509.08054: NRSur7dq4 chi_f = 0.68 +/- 0.01
R1_GW250114_F220_CI90_HZ = (241.0, 253.0)       # arXiv:2509.08054: 247 +/- 6 Hz at 10.5 t_Mf
R1_GW250114_GAMMA220_CI90_SINV = (189.0, 260.0) # arXiv:2509.08054: 221 +39/-32 s^-1 at 10.5 t_Mf

_COMMIT_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")

# Forbidden hype / overclaiming phrases from RING-PLAN §9 & SHARED §6
BANNED_RING_CLAIM_RE = re.compile(
    r"\b(?:"
    r"proves?\s+(?:the\s+)?(?:hawking(?:'s)?\s+)?area\s+(?:theorem|law)|"
    r"confirms?\s+hawking|"
    r"hawking(?:'s)?\s+(?:area\s+)?(?:theorem|law)\s+(?:is\s+)?(?:proved|confirmed|verified)|"
    r"black\s+holes\s+are\s+made\s+of\s+bits|"
    r"no\s+echoes\s+exist|"
    r"rules?\s+out\s+(?:quantum\s+gravity|echoes|area\s+quantization)|"
    r"quantum\s+gravity\s+(?:is\s+)?ruled\s+out|"
    r"proves?\s+(?:einstein|general\s+relativity)|"
    r"disproves?\s+(?:einstein|general\s+relativity|hawking)|"
    r"violates?\s+(?:hawking|general\s+relativity|area\s+law)\s+with\s+certainty|"
    r"kernel[- ]proved|"
    r"for\s+the\s+first\s+time|"
    r"first\s+ever|"
    r"new\s+physics|"
    r"ai\s+discovered"
    r")\b",
    re.IGNORECASE,
)

# Copyleft / non-permissive gravitational-wave packages forbidden from pyproject.toml [ring]
# (verified via PyPI transitive dependency audit on 2027-01-02)
FORBIDDEN_RING_PACKAGES: frozenset[str] = frozenset(
    {
        "lalsuite",
        "pycbc",
        "gwpy",
        "ripplegw",
        "ringdown",  # direct dependency on lalsuite
        "surfinbh",  # direct dependency on lalsuite
        "jimgw",  # direct dependencies on gwpy and ripplegw
        "igwn-ligolw",
        "igwn-segments",
        "lscsoft-glue",
        "dqsegdb2",
        "gwdatafind",
        "ligotimegps",
        "safe-netrc",
    }
)


def _canon_pkg(spec: str) -> str:
    base = re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def assert_ring_epistemic_ceiling(
    epistemic_grade: str,
    *,
    trust_tier: str = R9_RING_TRUST_TIER,
    kernel_authority: int = R9_RING_KERNEL_AUTHORITY,
) -> None:
    """Fail-closed guard enforcing grade <= E3.5, Class-C tier, and strictly zero kernel authority."""
    if epistemic_grade not in R9_RING_ALLOWED_EPISTEMIC_GRADES:
        raise ValueError(
            f"ring_grade_ceiling_exceeded: grade={epistemic_grade!r} exceeds ceiling "
            f"{R9_RING_MAX_EPISTEMIC_GRADE!r}"
        )
    if trust_tier != R9_RING_TRUST_TIER or kernel_authority != 0:
        raise ValueError(
            f"ring_kernel_authority_violation: trust_tier={trust_tier!r}, kernel_authority={kernel_authority}"
        )


def assert_ring_clean_text(text: str, *, context: str = "ring_artifact") -> None:
    """Enforce zero-PII/local-paths and reject forbidden RING hype claims."""
    assert_zero_pii(text, context=context)
    m = BANNED_RING_CLAIM_RE.search(text)
    if m is not None:
        raise ValueError(f"ring_banned_claim_in_{context}: matched {m.group(0)!r}")


def assert_ring_spdx_clean(
    spdx: str | None,
    *,
    dataset_id: str = "",
    source_ref: str = "",
    target_surface: str = "forge_runtime",
) -> str:
    """Delegate SPDX classification to Gate G0-SPDX and block non-CC0 data on CC0/R2 surfaces."""
    tier = classify_spdx_policy(spdx, dataset_id=dataset_id, source_ref=source_ref)
    if tier == SPDX_TIER_HARD_BLOCKED:
        raise ValueError(f"ring_spdx_hard_blocked: dataset={dataset_id!r} spdx={spdx!r}")
    if tier != SPDX_TIER_CC0 and target_surface in ("physproof_cc0", "r2_public"):
        raise ValueError(
            f"ring_non_cc0_surface_violation: dataset={dataset_id!r} tier={tier} forbidden on {target_surface!r}"
        )
    return tier


def assert_no_copyleft_ring_packages(package_specs: Sequence[str]) -> list[str]:
    """Fail closed if any package spec targets a banned or copyleft-tainted GW package."""
    canonical = [_canon_pkg(s) for s in package_specs]
    bad = sorted(p for p in canonical if p in FORBIDDEN_RING_PACKAGES or p in BANNED_PACKAGES)
    if bad:
        raise ValueError(f"ring_forbidden_copyleft_packages: {bad}")
    return canonical


def _parse_iso_utc(ts: str, *, field: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"ring_invalid_utc_timestamp: {field} must be a non-empty ISO-8601 UTC string")
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"ring_invalid_utc_timestamp: {field}={ts!r} ({exc})") from exc
    if dt.tzinfo is None:
        raise ValueError(f"ring_naive_timestamp_forbidden: {field}={ts!r} must include timezone (UTC 'Z' or offset)")
    return dt.astimezone(timezone.utc)


def _mark_value_non_empty(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, (str, bytes, Sequence, Mapping)):
        return len(val) > 0
    return True


def assert_plan_frozen_before_result(
    *,
    plan_commit: str,
    plan_timestamp_utc: str,
    result_commit: str,
    result_timestamp_utc: str,
    frozen_marks: Mapping[str, Any],
    actual_marks: Mapping[str, Any],
    required_marks: Sequence[str] = REQUIRED_PLAN_MARKS,
) -> dict[str, Any]:
    """Fail closed if result precedes/equals plan commit, required marks are missing, or marks changed post-hoc."""
    if not isinstance(plan_commit, str) or not _COMMIT_HEX_RE.match(plan_commit):
        raise ValueError(f"ring_invalid_plan_commit: {plan_commit!r}")
    if not isinstance(result_commit, str) or not _COMMIT_HEX_RE.match(result_commit):
        raise ValueError(f"ring_invalid_result_commit: {result_commit!r}")
    if plan_commit == result_commit:
        raise ValueError("ring_plan_and_result_same_commit: plan must be committed before results")
    plan_dt = _parse_iso_utc(plan_timestamp_utc, field="plan_timestamp_utc")
    result_dt = _parse_iso_utc(result_timestamp_utc, field="result_timestamp_utc")
    if result_dt <= plan_dt:
        raise ValueError(
            f"ring_result_not_after_plan: result={result_dt.isoformat()} <= plan={plan_dt.isoformat()}"
        )
    missing_or_empty = [
        m for m in required_marks if (m not in frozen_marks) or (not _mark_value_non_empty(frozen_marks.get(m)))
    ]
    if missing_or_empty:
        raise ValueError(
            f"ring_incomplete_frozen_marks: missing or empty required marks {missing_or_empty}"
        )
    if dict(frozen_marks) != dict(actual_marks):
        raise ValueError(
            "ring_post_hoc_mark_change: pass marks or thresholds differ from frozen plan commit"
        )
    return {
        "plan_commit": plan_commit,
        "result_commit": result_commit,
        "plan_timestamp_utc": plan_dt.isoformat(),
        "result_timestamp_utc": result_dt.isoformat(),
        "plan_frozen_verified": True,
        "computed_not_proved": True,
    }


def assert_blind_box_opening_order(
    opened_event_names: Sequence[str],
    *,
    catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
    require_rehearsal_first: bool = True,
) -> list[int]:
    """Fail closed if closed boxes are opened out of quietest-first order or rehearsal is skipped.

    Rules (RING-PLAN §5):
      - Rehearsal (`GW150914`) MUST appear first (at position 0) when `require_rehearsal_first=True` (default).
      - All remaining opened events must have strictly increasing `box_index` (quietest-first),
        never skipping a non-excluded lower-index box, and `GW250114` (`box_index=27`) must be last.
      - Pre-opening excluded events must not be opened as standard boxes.
    """
    if len(opened_event_names) == 0:
        raise ValueError("ring_empty_opening_sequence")

    seen: set[str] = set()
    resolved: list[RingEventSpec] = []
    for name in opened_event_names:
        ev = get_event_by_name(name, catalog=catalog)
        if ev.common_name in seen:
            raise ValueError(f"ring_duplicate_box_open: {ev.common_name}")
        seen.add(ev.common_name)
        excluded, reasons = classify_pre_opening_exclusion(ev)
        if excluded:
            raise ValueError(
                f"ring_excluded_event_opened: {ev.common_name} excluded pre-opening ({reasons})"
            )
        resolved.append(ev)

    if require_rehearsal_first and not resolved[0].is_rehearsal:
        raise ValueError(
            f"ring_rehearsal_skipped: first opened event must be rehearsal GW150914, got {resolved[0].common_name}"
        )

    # Separate rehearsal at index 0
    start_idx = 1 if resolved[0].is_rehearsal else 0

    non_rehearsal_openable = [
        ev
        for ev in sorted(catalog, key=lambda e: e.box_index)
        if (not ev.is_rehearsal) and (not classify_pre_opening_exclusion(ev)[0])
    ]
    opened_non_rehearsal = resolved[start_idx:]
    for ev in opened_non_rehearsal:
        if ev.is_rehearsal:
            raise ValueError("ring_rehearsal_opened_after_closed_boxes: GW150914 must be opened first")

    expected_prefix = non_rehearsal_openable[: len(opened_non_rehearsal)]
    for pos, (actual_ev, exp_ev) in enumerate(zip(opened_non_rehearsal, expected_prefix)):
        if actual_ev.common_name != exp_ev.common_name:
            raise ValueError(
                f"ring_blind_order_violation: at step {pos + 1} opened {actual_ev.common_name} "
                f"(box {actual_ev.box_index}) instead of quietest-next {exp_ev.common_name} "
                f"(box {exp_ev.box_index})"
            )

    return [ev.box_index for ev in resolved]


def assert_trap1_joint_covariance(
    *,
    use_joint_covariance: bool,
    cov_matrix: Sequence[Sequence[float]] | None = None,
    n_pre: int | None = None,
    planted_coverage_bias: float | None = None,
    n_planted_signals: int | None = None,
    max_allowed_coverage_bias: float = 0.02,
    require_nonzero_cross_block: bool = True,
) -> dict[str, Any]:
    """Fail-closed Trap 1 guard: require joint pre+post covariance OR bounded bias across >= 30 planted signals."""
    if use_joint_covariance:
        if cov_matrix is None or n_pre is None:
            raise ValueError("ring_trap1_missing_covariance: provide cov_matrix and n_pre when joint enabled")
        diag = check_cross_block_coupling(cov_matrix, n_pre)
        if require_nonzero_cross_block and diag["max_abs_cross"] <= 0.0:
            raise ValueError(
                "ring_trap1_zeroed_cross_block: joint covariance was requested but Sigma_{pre,post} is identically zero"
            )
        return {"mode": "joint_covariance", **diag}

    if planted_coverage_bias is None or not math.isfinite(planted_coverage_bias):
        raise ValueError(
            "ring_trap1_unjustified_independence: independent halves forbidden without finite planted_coverage_bias"
        )
    if (
        n_planted_signals is None
        or isinstance(n_planted_signals, bool)
        or int(n_planted_signals) < TRAP1_MIN_PLANTED_SIGNALS
    ):
        raise ValueError(
            f"ring_trap1_insufficient_planted_signals: independent-halves bias check requires "
            f"n_planted_signals >= {TRAP1_MIN_PLANTED_SIGNALS}, got {n_planted_signals!r}"
        )
    if abs(planted_coverage_bias) > max_allowed_coverage_bias:
        raise ValueError(
            f"ring_trap1_excessive_independence_bias: |{planted_coverage_bias:.4f}| > {max_allowed_coverage_bias:.4f}"
        )
    return {
        "mode": "independent_halves_bounded_by_planted_check",
        "planted_coverage_bias": planted_coverage_bias,
        "n_planted_signals": int(n_planted_signals),
    }


def assert_trap4_calibration_policy(
    *,
    event_name: str,
    cal_marginalization_enabled: bool,
    included_in_primary_sum: bool,
    h1_joint_cal_stage2_passed: bool = False,
    detectors_used: Sequence[str] | None = None,
    combined_summary: Mapping[str, Any] | None = None,
    catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
) -> dict[str, Any]:
    """Fail-closed Trap 4 guard for detector calibration uncertainty, GW250207 H1 ban, and 3-way combined reporting."""
    ev = get_event_by_name(event_name, catalog=catalog)
    if not cal_marginalization_enabled:
        raise ValueError(
            f"ring_trap4_calibration_disabled: {ev.common_name} requires calibration uncertainty marginalization"
        )
    if TRAP4_H1_CALIBRATION_UNCERTAIN in ev.trap_flags:
        if detectors_used is not None:
            norm_dets = {str(d).strip().upper() for d in detectors_used}
            if "H1" in norm_dets and not h1_joint_cal_stage2_passed:
                raise ValueError(
                    f"ring_trap4_gw250207_h1_forbidden_without_stage2_cal: H1 cannot be used for "
                    f"{ev.common_name} unless joint H1 calibration marginalization passed Stage 2 controls"
                )
        if included_in_primary_sum and not h1_joint_cal_stage2_passed:
            raise ValueError(
                f"ring_trap4_gw250207_in_primary_sum_without_stage2_cal: {ev.common_name} must be "
                "excluded from primary sum unless joint H1 calibration marginalization passed Stage 2 controls"
            )

    if combined_summary is not None:
        required_keys = ("g_all", "g_without_gw250114", "g_without_gw250207")
        missing = [k for k in required_keys if k not in combined_summary or combined_summary[k] is None]
        if missing:
            raise ValueError(
                f"ring_trap4_incomplete_combined_summary: missing required views {missing} "
                "(RING-PLAN §6 forbids reporting combined g alone)"
            )

    return {
        "event": ev.common_name,
        "cal_marginalization_enabled": True,
        "included_in_primary_sum": included_in_primary_sum,
        "h1_joint_cal_stage2_passed": h1_joint_cal_stage2_passed,
        "detectors_used": list(detectors_used) if detectors_used is not None else None,
    }


def assert_trap5_noise_exclusion(
    segments_by_detector: Mapping[str, Sequence[tuple[float, float]]],
    *,
    t_merger_s: float,
    guard_pre_s: float = DEFAULT_GUARD_PRE_S,
    guard_post_s: float = DEFAULT_GUARD_POST_S,
    veto_intervals_by_detector: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> dict[str, int]:
    """Fail-closed Trap 5 guard across every detector's noise estimation windows."""
    if not segments_by_detector:
        raise ValueError("ring_trap5_no_detectors")
    vetoes = veto_intervals_by_detector or {}
    counts: dict[str, int] = {}
    for det, segs in segments_by_detector.items():
        if not segs:
            raise ValueError(f"ring_trap5_empty_detector_segments: {det}")
        det_vetoes = vetoes.get(det, ())
        for s_start, s_end in segs:
            assert_noise_window_excludes_event(
                s_start,
                s_end,
                t_merger_s=t_merger_s,
                guard_pre_s=guard_pre_s,
                guard_post_s=guard_post_s,
                veto_intervals=det_vetoes,
            )
        counts[det] = len(segs)
    return counts


def assert_trap6_fp32_fp64_parity(
    lnl_pairs_fp32_fp64: Sequence[tuple[float, float]],
    *,
    gpu_sku: str,
    cpu_fp64_noise_precomputed: bool = False,
    min_signals: int = TRAP6_MIN_PLANTED_SIGNALS,
    max_abs_diff: float = TRAP6_MAX_ABS_DELTA_LNL,
) -> dict[str, Any]:
    """Fail-closed Trap 6 guard: non-FP64 cards (L4/G4/T4) require `|delta_lnL| < 0.01` across >= 20 planted signals."""
    sku_norm = gpu_sku.strip().lower()
    if not sku_norm:
        raise ValueError("ring_trap6_missing_gpu_sku")
    if len(lnl_pairs_fp32_fp64) < min_signals:
        raise ValueError(
            f"ring_trap6_insufficient_signals: got {len(lnl_pairs_fp32_fp64)} < required {min_signals}"
        )
    diffs: list[float] = []
    for idx, (v32, v64) in enumerate(lnl_pairs_fp32_fp64):
        if not (math.isfinite(float(v32)) and math.isfinite(float(v64))):
            raise ValueError(f"ring_trap6_nonfinite_lnl at index {idx}")
        diffs.append(abs(float(v32) - float(v64)))
    worst = max(diffs)
    if worst >= max_abs_diff:
        raise ValueError(
            f"ring_trap6_fp32_drift_exceeded: max |delta_lnL|={worst:.6f} >= {max_abs_diff} on {sku_norm!r} "
            "(precompute noise covariance in FP64 on CPU or switch to FP64 hardware)"
        )
    return {
        "gpu_sku": sku_norm,
        "non_fp64_sku": sku_norm in NON_FP64_GPU_SKUS,
        "cpu_fp64_noise_precomputed": cpu_fp64_noise_precomputed,
        "n_signals": len(diffs),
        "max_abs_delta_lnl": worst,
        "parity_ok": True,
        "computed_not_proved": True,
    }


def evaluate_r2_coverage(
    *,
    covered: int,
    total: int,
    fallback_200_declared_before_run: bool = False,
) -> dict[str, Any]:
    """Evaluate R2 planted-signal 90% coverage band (255..285 of 300; or 168..192 of 200 if declared pre-run)."""
    if total == 300:
        lo, hi = 255, 285
    elif total == 200:
        if not fallback_200_declared_before_run:
            raise ValueError("ring_r2_fallback_200_not_declared_before_run")
        lo, hi = 168, 192
    else:
        raise ValueError(f"ring_r2_invalid_total: {total} (allowed: 300, or 200 if pre-declared)")
    if covered < 0 or covered > total:
        raise ValueError(f"ring_r2_invalid_covered: {covered} outside [0, {total}]")
    return {
        "mark": "R2",
        "covered": covered,
        "total": total,
        "band": [lo, hi],
        "meets_mark": lo <= covered <= hi,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_r3_false_growth(*, false_growth_95_count: int, total: int = 300) -> dict[str, Any]:
    """Evaluate R3 null-growth (g=0) false-positive mark: at most 26 of 300 at 95% credibility."""
    if total != 300:
        raise ValueError(f"ring_r3_invalid_total: expected 300, got {total}")
    if false_growth_95_count < 0 or false_growth_95_count > total:
        raise ValueError(f"ring_r3_invalid_count: {false_growth_95_count}")
    return {
        "mark": "R3",
        "false_growth_95_count": false_growth_95_count,
        "total": total,
        "max_allowed": 26,
        "meets_mark": false_growth_95_count <= 26,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_e1_echo_recovery(*, detected: int, total: int = 200) -> dict[str, Any]:
    """Evaluate E1 planted echo recovery mark (strength 0.6): at least 180 of 200 found."""
    if total != 200:
        raise ValueError(f"ring_e1_invalid_total: expected 200, got {total}")
    if detected < 0 or detected > total:
        raise ValueError(f"ring_e1_invalid_detected: {detected}")
    return {
        "mark": "E1",
        "detected": detected,
        "total": total,
        "min_required": 180,
        "meets_mark": detected >= 180,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_e2_echo_upper_limit(*, covered: int, total: int = 300) -> dict[str, Any]:
    """Evaluate E2 95% upper-limit coverage on random-strength echoes: at least 274 of 300."""
    if total != 300:
        raise ValueError(f"ring_e2_invalid_total: expected 300, got {total}")
    if covered < 0 or covered > total:
        raise ValueError(f"ring_e2_invalid_covered: {covered}")
    return {
        "mark": "E2",
        "covered": covered,
        "total": total,
        "min_required": 274,
        "meets_mark": covered >= 274,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def _intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    if not (
        math.isfinite(a[0]) and math.isfinite(a[1]) and math.isfinite(b[0]) and math.isfinite(b[1])
    ) or a[0] >= a[1] or b[0] >= b[1]:
        raise ValueError(f"ring_invalid_credible_interval: a={a!r}, b={b!r}")
    return max(a[0], b[0]) <= min(a[1], b[1])


def evaluate_r1_benchmarks(
    *,
    gw150914_p_grow_2tone_0ms: float,
    gw150914_p_grow_1tone_3ms: float,
    gw250114_mf_det_ci90: tuple[float, float] | None = None,
    gw250114_chif_ci90: tuple[float, float] | None = None,
    gw250114_f220_ci90_hz: tuple[float, float] | None = None,
    gw250114_gamma220_ci90_sinv: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Evaluate R1 published benchmark recovery for GW150914 (arXiv:2012.04486) and GW250114 (arXiv:2509.08054)."""
    for label, p in (
        ("gw150914_p_grow_2tone_0ms", gw150914_p_grow_2tone_0ms),
        ("gw150914_p_grow_1tone_3ms", gw150914_p_grow_1tone_3ms),
    ):
        if not math.isfinite(float(p)) or not (0.0 <= float(p) <= 1.0):
            raise ValueError(f"ring_r1_invalid_probability: {label}={p!r}")

    gw150914_2t_ok = R1_GW150914_2TONE_BAND[0] <= float(gw150914_p_grow_2tone_0ms) <= R1_GW150914_2TONE_BAND[1]
    gw150914_1t_ok = R1_GW150914_1TONE_BAND[0] <= float(gw150914_p_grow_1tone_3ms) <= R1_GW150914_1TONE_BAND[1]
    gw150914_ok = gw150914_2t_ok and gw150914_1t_ok

    gw250114_ok: bool | None = None
    if gw250114_mf_det_ci90 is not None or gw250114_chif_ci90 is not None:
        if gw250114_mf_det_ci90 is None or gw250114_chif_ci90 is None:
            raise ValueError("ring_r1_incomplete_gw250114_region: supply both mf_det_ci90 and chif_ci90")
        mf_ok = _intervals_overlap(gw250114_mf_det_ci90, R1_GW250114_MF_DET_CI90)
        cf_ok = _intervals_overlap(gw250114_chif_ci90, R1_GW250114_CHIF_CI90)
        f_ok = (
            True
            if gw250114_f220_ci90_hz is None
            else _intervals_overlap(gw250114_f220_ci90_hz, R1_GW250114_F220_CI90_HZ)
        )
        g_ok = (
            True
            if gw250114_gamma220_ci90_sinv is None
            else _intervals_overlap(gw250114_gamma220_ci90_sinv, R1_GW250114_GAMMA220_CI90_SINV)
        )
        gw250114_ok = mf_ok and cf_ok and f_ok and g_ok

    meets_mark = gw150914_ok and (gw250114_ok if gw250114_ok is not None else True)
    return {
        "mark": "R1",
        "gw150914_2tone_0ms_ok": gw150914_2t_ok,
        "gw150914_1tone_3ms_ok": gw150914_1t_ok,
        "gw250114_overlap_ok": gw250114_ok,
        "meets_mark": meets_mark,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_r4_planted_mistakes(
    mistake_broken_map: Mapping[str, bool],
    *,
    required_mistakes: Sequence[str] = REQUIRED_R4_MISTAKES,
) -> dict[str, Any]:
    """Evaluate R4 planted-mistake control suite: all 4 mandatory faults MUST demonstrably break R1 or R2."""
    missing = [m for m in required_mistakes if m not in mistake_broken_map]
    if missing:
        raise ValueError(f"ring_r4_missing_controls: missing required planted mistakes {missing}")
    not_broken: list[str] = []
    for m in required_mistakes:
        val = mistake_broken_map[m]
        if not isinstance(val, bool):
            raise ValueError(f"ring_r4_non_bool_status: {m}={val!r}")
        if not val:
            not_broken.append(m)
    return {
        "mark": "R4",
        "required_mistakes": list(required_mistakes),
        "broken_count": len(required_mistakes) - len(not_broken),
        "not_broken": not_broken,
        "meets_mark": len(not_broken) == 0,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_r5_second_implementation(
    event_comparisons: Sequence[Mapping[str, Any]],
    *,
    min_events: int = 5,
    max_median_shift_frac_of_ci90: float = 0.25,
) -> dict[str, Any]:
    """Evaluate R5 independent second-codebase agreement on the 5 loudest events (`|d_med| <= 0.25 * W_90`)."""
    if len(event_comparisons) < min_events:
        raise ValueError(
            f"ring_r5_insufficient_events: got {len(event_comparisons)} < required {min_events}"
        )
    if not math.isfinite(max_median_shift_frac_of_ci90) or max_median_shift_frac_of_ci90 <= 0.0:
        raise ValueError(f"ring_r5_invalid_threshold: {max_median_shift_frac_of_ci90}")
    per_event: list[dict[str, Any]] = []
    all_ok = True
    for row in event_comparisons:
        ev_name = str(row.get("event") or "")
        med1 = float(row["g_median_primary"])
        med2 = float(row["g_median_second"])
        lo = float(row["g_ci90_lo"])
        hi = float(row["g_ci90_hi"])
        if not all(math.isfinite(v) for v in (med1, med2, lo, hi)) or hi <= lo:
            raise ValueError(f"ring_r5_invalid_event_row: {row!r}")
        width = hi - lo
        frac = abs(med1 - med2) / width
        ok = frac <= max_median_shift_frac_of_ci90
        if not ok:
            all_ok = False
        per_event.append({"event": ev_name, "abs_diff_over_ci90_width": round(frac, 4), "ok": ok})
    return {
        "mark": "R5",
        "n_events": len(event_comparisons),
        "max_allowed_frac": max_median_shift_frac_of_ci90,
        "per_event": per_event,
        "meets_mark": all_ok,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }


def evaluate_e3_noise_pvalues(
    *,
    p_lt_005_count: int,
    total_stretches: int,
) -> dict[str, Any]:
    """Evaluate E3 pure-noise calibration: >= 2,000 non-overlapping stretches, 30..70 per 1,000 with p < 0.05."""
    if total_stretches < E3_MIN_NON_OVERLAPPING_STRETCHES:
        raise ValueError(
            f"ring_e3_insufficient_stretches: {total_stretches} < {E3_MIN_NON_OVERLAPPING_STRETCHES}"
        )
    if p_lt_005_count < 0 or p_lt_005_count > total_stretches:
        raise ValueError(f"ring_e3_invalid_count: {p_lt_005_count}")
    per_1000 = 1000.0 * float(p_lt_005_count) / float(total_stretches)
    return {
        "mark": "E3",
        "p_lt_005_count": p_lt_005_count,
        "total_stretches": total_stretches,
        "per_1000": round(per_1000, 3),
        "band_per_1000": [30.0, 70.0],
        "meets_mark": 30.0 <= per_1000 <= 70.0,
        "computed_not_proved": True,
        "kernel_authority": R9_RING_KERNEL_AUTHORITY,
    }
