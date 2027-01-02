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

TRAP6_MIN_PLANTED_SIGNALS = 20
TRAP6_MAX_ABS_DELTA_LNL = 0.01
NON_FP64_GPU_SKUS: frozenset[str] = frozenset({"l4", "g4", "t4"})

_COMMIT_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")

# Forbidden hype / overclaiming phrases from RING-PLAN §9 & SHARED §6
BANNED_RING_CLAIM_RE = re.compile(
    r"\b(?:"
    r"proves\s+the\s+area\s+theorem|"
    r"confirms\s+hawking|"
    r"black\s+holes\s+are\s+made\s+of\s+bits|"
    r"no\s+echoes\s+exist|"
    r"quantum\s+gravity\s+ruled\s+out|"
    r"proves\s+einstein|"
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


def assert_plan_frozen_before_result(
    *,
    plan_commit: str,
    plan_timestamp_utc: str,
    result_commit: str,
    result_timestamp_utc: str,
    frozen_marks: Mapping[str, Any],
    actual_marks: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed if result precedes/equals plan commit or if any pass mark was altered post-hoc."""
    if not isinstance(plan_commit, str) or not _COMMIT_HEX_RE.match(plan_commit):
        raise ValueError(f"ring_invalid_plan_commit: {plan_commit!r}")
    if not isinstance(result_commit, str) or not _COMMIT_HEX_RE.match(result_commit):
        raise ValueError(f"ring_invalid_result_commit: {result_commit!r}")
    if plan_commit == result_commit:
        raise ValueError("ring_plan_and_result_same_commit: plan must be committed before results")
    if not _ISO_UTC_RE.match(plan_timestamp_utc) or not _ISO_UTC_RE.match(result_timestamp_utc):
        raise ValueError("ring_invalid_utc_timestamp: expected ISO-8601 UTC ending in 'Z'")
    if result_timestamp_utc <= plan_timestamp_utc:
        raise ValueError(
            f"ring_result_not_after_plan: result={result_timestamp_utc} <= plan={plan_timestamp_utc}"
        )
    if dict(frozen_marks) != dict(actual_marks):
        raise ValueError(
            "ring_post_hoc_mark_change: pass marks or thresholds differ from frozen plan commit"
        )
    return {
        "plan_commit": plan_commit,
        "result_commit": result_commit,
        "plan_frozen_verified": True,
        "computed_not_proved": True,
    }


def assert_blind_box_opening_order(
    opened_event_names: Sequence[str],
    *,
    catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
) -> list[int]:
    """Fail closed if closed boxes are opened out of quietest-first order or if GW250114 is opened early.

    Rules (RING-PLAN §5):
      - Rehearsal (`GW150914`) may appear first (at position 0) before box 1.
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

    # Separate optional rehearsal at index 0
    start_idx = 0
    if resolved[0].is_rehearsal:
        start_idx = 1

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
    max_allowed_coverage_bias: float = 0.02,
    require_nonzero_cross_block: bool = True,
) -> dict[str, Any]:
    """Fail-closed Trap 1 guard: require joint pre+post covariance OR bounded planted-signal bias."""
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
    if abs(planted_coverage_bias) > max_allowed_coverage_bias:
        raise ValueError(
            f"ring_trap1_excessive_independence_bias: |{planted_coverage_bias:.4f}| > {max_allowed_coverage_bias:.4f}"
        )
    return {
        "mode": "independent_halves_bounded_by_planted_check",
        "planted_coverage_bias": planted_coverage_bias,
    }


def assert_trap4_calibration_policy(
    *,
    event_name: str,
    cal_marginalization_enabled: bool,
    included_in_primary_sum: bool,
    h1_joint_cal_stage2_passed: bool = False,
    combined_summary: Mapping[str, Any] | None = None,
    catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
) -> dict[str, Any]:
    """Fail-closed Trap 4 guard for detector calibration uncertainty and GW250207 / 3-way combined reporting."""
    ev = get_event_by_name(event_name, catalog=catalog)
    if not cal_marginalization_enabled:
        raise ValueError(
            f"ring_trap4_calibration_disabled: {ev.common_name} requires calibration uncertainty marginalization"
        )
    if TRAP4_H1_CALIBRATION_UNCERTAIN in ev.trap_flags:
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


def evaluate_e3_noise_pvalues(
    *,
    p_lt_005_count: int,
    total_stretches: int,
) -> dict[str, Any]:
    """Evaluate E3 pure-noise calibration: >= 1,000 non-overlapping stretches, 30..70 per 1,000 with p < 0.05."""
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
